#pragma once

#include "cuda_utils.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cufft.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace vdna {
namespace evo2 {

// ============================================================================
// Typed Conversion Helpers
// ============================================================================

template <typename T>
__device__ __forceinline__ float to_f32(T v) {
    if constexpr (std::is_same<T, __nv_bfloat16>::value) {
        return __bfloat162float(v);
    } else {
        return v;
    }
}

template <typename T>
__device__ __forceinline__ T from_f32(float v) {
    if constexpr (std::is_same<T, __nv_bfloat16>::value) {
        return __float2bfloat16_rn(v);
    } else {
        return v;
    }
}

// ============================================================================
// 1. Embedding & Token-Table Lookup
// ============================================================================

template <typename ActT>
__global__ void embed_lookup_kernel(
    const int32_t* __restrict__ token_ids,   // [L]
    const __nv_bfloat16* __restrict__ table, // [V, D]
    ActT* __restrict__ out,                  // [L, D]
    int L, int D, int V) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * D;
    if (idx >= total) return;
    int t = static_cast<int>(idx / D);
    int d = static_cast<int>(idx % D);
    int tok = token_ids[t];
    if (tok < 0 || tok >= V) tok = 0;
    float v = __bfloat162float(table[static_cast<size_t>(tok) * D + d]);
    out[idx] = from_f32<ActT>(v);
}

// ============================================================================
// 2. Evo2RMSNorm (+ Optional Fused Residual Add)
//    s = x (+ residual)
//    y = weight * (s / (||s||_2 * H^-0.5 + eps))
//    NOTE: eps is OUTSIDE sqrt, and sum-of-squares uses FP64 so residuals up to
//    1e17+ never overflow FP32 (FLT_MAX ~ 3.4e38).
// ============================================================================

template <typename ActT>
__global__ void evo2_rms_norm_kernel(
    const ActT* __restrict__ x,               // [L, H]
    const ActT* __restrict__ residual,        // [L, H] or nullptr
    const __nv_bfloat16* __restrict__ weight, // [H]
    ActT* __restrict__ out_norm,              // [L, H]
    ActT* __restrict__ out_res,               // [L, H] or nullptr (writes x + residual)
    int L, int H, float eps) {
    int row = blockIdx.x;
    if (row >= L) return;

    const ActT* xr = x + static_cast<size_t>(row) * H;
    const ActT* rr = residual ? (residual + static_cast<size_t>(row) * H) : nullptr;
    ActT* yr = out_norm + static_cast<size_t>(row) * H;
    ActT* sr = out_res ? (out_res + static_cast<size_t>(row) * H) : nullptr;

    double sum_sq = 0.0;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = to_f32(xr[i]);
        if (rr) {
            v = to_f32(from_f32<ActT>(v + to_f32(rr[i])));
            if (sr) sr[i] = from_f32<ActT>(v);
        }
        double dv = static_cast<double>(v);
        sum_sq += dv * dv;
    }

    __shared__ double smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, off);
    }
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();

    int nwarps = (blockDim.x + 31) >> 5;
    if (wid == 0) {
        double tot = (lane < nwarps) ? smem[lane] : 0.0;
        for (int off = 16; off > 0; off >>= 1) {
            tot += __shfl_down_sync(0xffffffff, tot, off);
        }
        if (lane == 0) {
            double norm = sqrt(tot) / sqrt(static_cast<double>(H)) + static_cast<double>(eps);
            smem[0] = 1.0 / norm;
        }
    }
    __syncthreads();
    double inv_denom = smem[0];

    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = (rr && sr) ? to_f32(sr[i]) : to_f32(xr[i]);
        float w = __bfloat162float(weight[i]);
        float res = static_cast<float>(static_cast<double>(v) * inv_denom) * w;
        yr[i] = from_f32<ActT>(res);
    }
}

template <typename ActT>
inline void launch_evo2_rms_norm(const ActT* x, const ActT* residual,
                                 const __nv_bfloat16* weight,
                                 ActT* out_norm, ActT* out_res,
                                 int L, int H, float eps, cudaStream_t stream) {
    if (L <= 0) return;
    int threads = (H >= 4096) ? 512 : 256;
    evo2_rms_norm_kernel<ActT><<<L, threads, 0, stream>>>(
        x, residual, weight, out_norm, out_res, L, H, eps);
}

// ============================================================================
// 3. Evo2MLP Gated Activation & Residual Add
//    Layer 0: gelu_exact(z1) * z2
//    Layer > 0: z1 * z2 (pure bilinear gate)
// ============================================================================

__device__ __forceinline__ float gelu_exact_f32(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

// In-place gated MLP activation (zero __restrict__ aliasing UB): z1_inout *= z2 (after optional GELU)
template <typename ActT>
__global__ void evo2_mlp_gate_inplace_kernel(
    ActT* __restrict__ z1_inout,
    const ActT* __restrict__ z2,
    size_t n, bool use_gelu) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float a = to_f32(z1_inout[idx]);
    if (use_gelu) {
        a = to_f32(from_f32<ActT>(gelu_exact_f32(a)));
    }
    float b = to_f32(z2[idx]);
    z1_inout[idx] = from_f32<ActT>(a * b);
}

template <typename ActT>
__global__ void residual_add_inplace_kernel(
    ActT* __restrict__ x,
    const ActT* __restrict__ delta,
    size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        x[idx] = from_f32<ActT>(to_f32(x[idx]) + to_f32(delta[idx]));
    }
}

// ============================================================================
// 4. Fused Hyena Outer Short FIR (K=3) + De-interleave (x2, x1, v) + u = x1*v
//    Input:  z[L, 3H], short_w[3H, 3] (cross-correlation order: w[c, 2] = current)
//    Output: x2[L, H], u[L, H]
// ============================================================================

template <typename ActT>
__global__ void hyena_short_fir_gate_kernel(
    const ActT* __restrict__ z,               // [L, 3H]
    const __nv_bfloat16* __restrict__ short_w, // [3H, 3]
    ActT* __restrict__ x2_out,                // [L, H]
    ActT* __restrict__ u_out,                 // [L, H]
    int L, int H) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * H;
    if (idx >= total) return;

    int t = static_cast<int>(idx / H);
    int c = static_cast<int>(idx % H);
    int stride = 3 * H;

    auto tap3 = [&](int ch) -> float {
        const __nv_bfloat16* w = short_w + static_cast<size_t>(ch) * 3;
        float acc = 0.0f;
        if (t >= 2) {
            acc += to_f32(z[static_cast<size_t>(t - 2) * stride + ch]) * __bfloat162float(w[0]);
        }
        if (t >= 1) {
            acc += to_f32(z[static_cast<size_t>(t - 1) * stride + ch]) * __bfloat162float(w[1]);
        }
        acc += to_f32(z[static_cast<size_t>(t) * stride + ch]) * __bfloat162float(w[2]);
        return to_f32(from_f32<ActT>(acc));
    };

    float x2 = tap3(3 * c);
    float x1 = tap3(3 * c + 1);
    float v  = tap3(3 * c + 2);

    x2_out[idx] = from_f32<ActT>(x2);
    u_out[idx]  = from_f32<ActT>(x1 * v);
}

// ============================================================================
// 5. Fused Hyena Inner FIR (SE K=7 & MR K=128) + optional D*u + *x2
// ============================================================================

// SE (K=7): register-resident direct causal depthwise cross-correlation
template <typename ActT>
__global__ void hyena_fir_k7_epilogue_kernel(
    const ActT* __restrict__ u,               // [L, H]
    const ActT* __restrict__ x2,              // [L, H]
    const __nv_bfloat16* __restrict__ w,      // [H, 7]
    const __nv_bfloat16* __restrict__ D,      // [H] or nullptr
    ActT* __restrict__ out,                   // [L, H]
    int L, int H) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * H;
    if (idx >= total) return;

    int t = static_cast<int>(idx / H);
    int c = static_cast<int>(idx % H);
    const __nv_bfloat16* wc = w + static_cast<size_t>(c) * 7;

    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 7; ++k) {
        int src = t - (6 - k);
        if (src >= 0) {
            acc += to_f32(u[static_cast<size_t>(src) * H + c]) * __bfloat162float(wc[k]);
        }
    }
    float y = to_f32(from_f32<ActT>(acc));
    if (D) {
        y = to_f32(from_f32<ActT>(y + __bfloat162float(D[c]) * to_f32(u[idx])));
    }
    out[idx] = from_f32<ActT>(y * to_f32(x2[idx]));
}

// MR (K=128): shared-memory tiled causal depthwise cross-correlation + D*u + *x2
// Tile: BT=32 time rows x BC=32 channels (1024 outputs/CTA, 32x32? Use 32x8=256 threads!)
template <typename ActT>
__global__ void hyena_fir_k128_epilogue_kernel(
    const ActT* __restrict__ u,               // [L, H]
    const ActT* __restrict__ x2,              // [L, H]
    const __nv_bfloat16* __restrict__ w,      // [H, 128]
    const __nv_bfloat16* __restrict__ D,      // [H] or nullptr
    ActT* __restrict__ out,                   // [L, H]
    int L, int H) {
    constexpr int K = 128;
    constexpr int BT = 32;
    constexpr int BC = 32;

    __shared__ float sU[BT + K - 1][BC];  // 159 x 32 = 5088 floats (~20 KB)
    __shared__ float sW[K][BC];           // 128 x 32 = 4096 floats (~16 KB)

    int c0 = blockIdx.x * BC;
    int t0 = blockIdx.y * BT;
    int tx = threadIdx.x;  // 0..31 -> channel
    int ty = threadIdx.y;  // 0..7  -> strided time rows
    int c = c0 + tx;

    // Load filter weights sW[k][tx] = w[c, k]
    for (int k = ty; k < K; k += blockDim.y) {
        sW[k][tx] = (c < H) ? __bfloat162float(w[static_cast<size_t>(c) * K + k]) : 0.0f;
    }

    // Load u window [t0 - (K-1), t0 + BT)
    constexpr int U_ROWS = BT + K - 1;
    for (int r = ty; r < U_ROWS; r += blockDim.y) {
        int src_t = t0 - (K - 1) + r;
        sU[r][tx] = (c < H && src_t >= 0 && src_t < L)
                        ? to_f32(u[static_cast<size_t>(src_t) * H + c])
                        : 0.0f;
    }
    __syncthreads();

    if (c >= H) return;
    float d_val = D ? __bfloat162float(D[c]) : 0.0f;

    for (int tl = ty; tl < BT; tl += blockDim.y) {
        int t = t0 + tl;
        if (t >= L) break;
        float acc = 0.0f;
        #pragma unroll 8
        for (int k = 0; k < K; ++k) {
            acc += sU[tl + k][tx] * sW[k][tx];
        }
        float y = to_f32(from_f32<ActT>(acc));
        if (D) {
            float u_cur = sU[tl + K - 1][tx];
            y = to_f32(from_f32<ActT>(y + d_val * u_cur));
        }
        size_t out_idx = static_cast<size_t>(t) * H + c;
        out[out_idx] = from_f32<ActT>(y * to_f32(x2[out_idx]));
    }
}

// ============================================================================
// 6. Hyena-LI (Modal Filter + cuFFT Causal Convolution + Epilogue)
//    Supports channel-chunking [c0, c0 + H_chunk) so peak VRAM stays bounded
//    even at 1M sequence length!
// ============================================================================

template <typename ActT>
__global__ void hcl_transpose_pad_u_kernel(
    const ActT* __restrict__ u,   // [L, H]
    float* __restrict__ u_pad,    // [H_chunk, N_fft]
    int L, int H, int c0, int H_chunk, int N_fft) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(H_chunk) * N_fft;
    if (idx >= total) return;
    int cl = static_cast<int>(idx / N_fft);
    int t = static_cast<int>(idx % N_fft);
    int c = c0 + cl;
    u_pad[idx] = (t < L && c < H) ? to_f32(u[static_cast<size_t>(t) * H + c]) : 0.0f;
}

// Register-accumulated modal filter: h[cl, t] = sum_{s=0}^{S-1} res[c, s] * exp(lp[c, s] * t)
// Zero (H, S, L) temporary!
__global__ inline void hcl_modal_filter_padded_kernel(
    const float* __restrict__ residues,  // [H, S]
    const float* __restrict__ log_poles, // [H, S]
    float* __restrict__ h_pad,           // [H_chunk, N_fft]
    int L, int H, int S, int c0, int H_chunk, int N_fft) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(H_chunk) * N_fft;
    if (idx >= total) return;
    int cl = static_cast<int>(idx / N_fft);
    int t = static_cast<int>(idx % N_fft);
    if (t >= L) {
        h_pad[idx] = 0.0f;
        return;
    }
    int c = c0 + cl;
    if (c >= H) {
        h_pad[idx] = 0.0f;
        return;
    }
    const float* rc = residues + static_cast<size_t>(c) * S;
    const float* lc = log_poles + static_cast<size_t>(c) * S;
    float tf = static_cast<float>(t);
    float acc = 0.0f;
    for (int s = 0; s < S; ++s) {
        acc += rc[s] * expf(lc[s] * tf);
    }
    h_pad[idx] = acc;
}

__global__ inline void hcl_complex_mul_scale_kernel(
    cufftComplex* __restrict__ U_freq,
    const cufftComplex* __restrict__ H_freq,
    float inv_nfft,
    size_t total_bins) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_bins) return;
    cufftComplex a = U_freq[idx];
    cufftComplex b = H_freq[idx];
    cufftComplex out;
    out.x = (a.x * b.x - a.y * b.y) * inv_nfft;
    out.y = (a.x * b.y + a.y * b.x) * inv_nfft;
    U_freq[idx] = out;
}

template <typename ActT>
__global__ void hcl_epilogue_transpose_kernel(
    const float* __restrict__ y_pad,     // [H_chunk, N_fft]
    const ActT* __restrict__ u,          // [L, H]
    const ActT* __restrict__ x2,         // [L, H]
    const __nv_bfloat16* __restrict__ D, // [H]
    ActT* __restrict__ out,              // [L, H]
    int L, int H, int c0, int H_chunk, int N_fft) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * H_chunk;
    if (idx >= total) return;
    int t = static_cast<int>(idx / H_chunk);
    int cl = static_cast<int>(idx % H_chunk);
    int c = c0 + cl;
    if (c >= H) return;

    size_t lh_idx = static_cast<size_t>(t) * H + c;
    float y = to_f32(from_f32<ActT>(y_pad[static_cast<size_t>(cl) * N_fft + t]));
    float du = __bfloat162float(D[c]) * to_f32(u[lh_idx]);
    float y_plus_d = to_f32(from_f32<ActT>(y + du));
    out[lh_idx] = from_f32<ActT>(y_plus_d * to_f32(x2[lh_idx]));
}

// ============================================================================
// 7. Attention: Split QKV + Linear-Interpolated NeoX RoPE -> Head-Major Q, K, V
//    Stores Q, K, V in ActT (BF16 in --fast -> 2x less VRAM & BW at long context!)
// ============================================================================

template <typename ActT>
__global__ void split_qkv_neox_rope_kernel(
    const ActT* __restrict__ qkv,  // [L, (nH + 2*nKV) * dh]
    ActT* __restrict__ Q,          // [nH, L, dh]
    ActT* __restrict__ K,          // [nKV, L, dh]
    ActT* __restrict__ V,          // [nKV, L, dh]
    int L, int nH, int nKV, int dh,
    double rope_theta, double rope_scale) {
    int half = dh >> 1;
    size_t total = static_cast<size_t>(L) * (nH + nKV) * half;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int j = static_cast<int>(idx % half);
    size_t rem = idx / half;
    int head_global = static_cast<int>(rem % (nH + nKV));
    int t = static_cast<int>(rem / (nH + nKV));

    int qkv_stride = (nH + 2 * nKV) * dh;
    const ActT* row = qkv + static_cast<size_t>(t) * qkv_stride;

    double inv_freq = pow(rope_theta, -2.0 * static_cast<double>(j) / static_cast<double>(dh));
    double angle = (static_cast<double>(t) / rope_scale) * inv_freq;
    float c = static_cast<float>(cos(angle));
    float s = static_cast<float>(sin(angle));

    if (head_global < nH) {
        int h = head_global;
        int off = h * dh;
        float x0 = to_f32(row[off + j]);
        float x1 = to_f32(row[off + j + half]);
        ActT* q_dst = Q + (static_cast<size_t>(h) * L + t) * dh;
        q_dst[j]        = from_f32<ActT>(x0 * c - x1 * s);
        q_dst[j + half] = from_f32<ActT>(x0 * s + x1 * c);
    } else {
        int h = head_global - nH;
        int k_off = nH * dh + h * dh;
        float x0 = to_f32(row[k_off + j]);
        float x1 = to_f32(row[k_off + j + half]);
        ActT* k_dst = K + (static_cast<size_t>(h) * L + t) * dh;
        k_dst[j]        = from_f32<ActT>(x0 * c - x1 * s);
        k_dst[j + half] = from_f32<ActT>(x0 * s + x1 * c);

        int v_off = (nH + nKV) * dh + h * dh;
        ActT* v_dst = V + (static_cast<size_t>(h) * L + t) * dh;
        v_dst[j]        = row[v_off + j];
        v_dst[j + half] = row[v_off + j + half];
    }
}

// ============================================================================
// 8. Causal FlashAttention (Online FP32 Softmax, O(L) memory, dh = 128)
//    Reads ActT Q, K, V (BF16 in --fast -> 2x less VRAM & HBM BW)
// ============================================================================

template <typename ActT>
__global__ void causal_flash_attn_d128_kernel(
    const ActT* __restrict__ Q, // [nH, L, 128]
    const ActT* __restrict__ K, // [nKV, L, 128]
    const ActT* __restrict__ V, // [nKV, L, 128]
    ActT* __restrict__ out,     // [L, nH * 128]
    int L, int nH, int nKV, float scale) {
    constexpr int BR = 16;
    constexpr int BC = 16;
    constexpr int DH = 128;

    __shared__ float sK[BC][DH];
    __shared__ float sV[BC][DH];

    int tx = threadIdx.x;  // 0..31 (lane within warp)
    int ty = threadIdx.y;  // 0..15 (query row within tile)
    int q0 = blockIdx.x * BR;
    int qi = q0 + ty;
    int h = blockIdx.y;
    int kv_h = (nKV == nH) ? h : (h / (nH / nKV));

    const ActT* q_head = Q + static_cast<size_t>(h) * L * DH;
    const ActT* k_head = K + static_cast<size_t>(kv_h) * L * DH;
    const ActT* v_head = V + static_cast<size_t>(kv_h) * L * DH;

    float q0r = 0.0f, q1r = 0.0f, q2r = 0.0f, q3r = 0.0f;
    if (qi < L) {
        const ActT* qr = q_head + static_cast<size_t>(qi) * DH;
        q0r = to_f32(qr[tx]);
        q1r = to_f32(qr[tx + 32]);
        q2r = to_f32(qr[tx + 64]);
        q3r = to_f32(qr[tx + 96]);
    }

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_i = -INFINITY;
    float l_i = 0.0f;

    int max_kv = min(L, q0 + BR);
    for (int kv0 = 0; kv0 < max_kv; kv0 += BC) {
        int kj_load = kv0 + ty;
        if (kj_load < L) {
            const ActT* kr = k_head + static_cast<size_t>(kj_load) * DH;
            const ActT* vr = v_head + static_cast<size_t>(kj_load) * DH;
            sK[ty][tx]      = to_f32(kr[tx]);
            sK[ty][tx + 32] = to_f32(kr[tx + 32]);
            sK[ty][tx + 64] = to_f32(kr[tx + 64]);
            sK[ty][tx + 96] = to_f32(kr[tx + 96]);
            sV[ty][tx]      = to_f32(vr[tx]);
            sV[ty][tx + 32] = to_f32(vr[tx + 32]);
            sV[ty][tx + 64] = to_f32(vr[tx + 64]);
            sV[ty][tx + 96] = to_f32(vr[tx + 96]);
        } else {
            sK[ty][tx] = sK[ty][tx + 32] = sK[ty][tx + 64] = sK[ty][tx + 96] = 0.0f;
            sV[ty][tx] = sV[ty][tx + 32] = sV[ty][tx + 64] = sV[ty][tx + 96] = 0.0f;
        }
        __syncthreads();

        if (qi < L) {
            int j_end = min(BC, qi - kv0 + 1);
            for (int j = 0; j < j_end; ++j) {
                float dot = q0r * sK[j][tx] +
                            q1r * sK[j][tx + 32] +
                            q2r * sK[j][tx + 64] +
                            q3r * sK[j][tx + 96];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xffffffff, dot, off);
                }
                float score = dot * scale;
                float m_new = fmaxf(m_i, score);
                float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
                float p = expf(score - m_new);
                l_i = l_i * alpha + p;
                o0 = o0 * alpha + p * sV[j][tx];
                o1 = o1 * alpha + p * sV[j][tx + 32];
                o2 = o2 * alpha + p * sV[j][tx + 64];
                o3 = o3 * alpha + p * sV[j][tx + 96];
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (qi < L) {
        float inv_l = 1.0f / l_i;
        ActT* dst = out + static_cast<size_t>(qi) * nH * DH + h * DH;
        dst[tx]      = from_f32<ActT>(o0 * inv_l);
        dst[tx + 32] = from_f32<ActT>(o1 * inv_l);
        dst[tx + 64] = from_f32<ActT>(o2 * inv_l);
        dst[tx + 96] = from_f32<ActT>(o3 * inv_l);
    }
}

// ============================================================================
// 9. FP32 Log-Softmax + Next-Token Scoring Kernel
//    Computes log p(token_ids[t+1] | x_<=t) and argmax match for t in [0, L-1)
// ============================================================================

__global__ inline void score_next_token_f32_kernel(
    const float* __restrict__ logits,     // [L, V]
    const int32_t* __restrict__ token_ids, // [L]
    float* __restrict__ out_logprobs,     // [L - 1]
    int32_t* __restrict__ out_correct,    // [L - 1]
    int L, int V) {
    int t = blockIdx.x;
    if (t >= L - 1) return;

    const float* row = logits + static_cast<size_t>(t) * V;
    int target = token_ids[t + 1];

    // 1. Max & argmax across V
    float local_max = -INFINITY;
    int local_arg = 0;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        float val = row[v];
        if (val > local_max) {
            local_max = val;
            local_arg = v;
        }
    }

    __shared__ float s_max[32];
    __shared__ int s_arg[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_down_sync(0xffffffff, local_max, off);
        int oa = __shfl_down_sync(0xffffffff, local_arg, off);
        if (om > local_max || (om == local_max && oa < local_arg)) {
            local_max = om;
            local_arg = oa;
        }
    }
    if (lane == 0) {
        s_max[wid] = local_max;
        s_arg[wid] = local_arg;
    }
    __syncthreads();
    int nwarps = (blockDim.x + 31) >> 5;
    if (wid == 0) {
        float gm = (lane < nwarps) ? s_max[lane] : -INFINITY;
        int ga = (lane < nwarps) ? s_arg[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) {
            float om = __shfl_down_sync(0xffffffff, gm, off);
            int oa = __shfl_down_sync(0xffffffff, ga, off);
            if (om > gm || (om == gm && oa < ga)) {
                gm = om;
                ga = oa;
            }
        }
        if (lane == 0) {
            s_max[0] = gm;
            s_arg[0] = ga;
        }
    }
    __syncthreads();
    float max_val = s_max[0];
    int argmax_val = s_arg[0];

    // 2. Sum exp(x - max)
    float local_sum = 0.0f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        local_sum += expf(row[v] - max_val);
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_down_sync(0xffffffff, local_sum, off);
    }
    if (lane == 0) s_max[wid] = local_sum;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < nwarps) ? s_max[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            tot += __shfl_down_sync(0xffffffff, tot, off);
        }
        if (lane == 0) {
            if (target >= 0 && target < V) {
                float lse = max_val + logf(tot);
                out_logprobs[t] = row[target] - lse;
                out_correct[t] = (argmax_val == target) ? 1 : 0;
            } else {
                out_logprobs[t] = -INFINITY;
                out_correct[t] = 0;
            }
        }
    }
}

}  // namespace evo2
}  // namespace vdna
