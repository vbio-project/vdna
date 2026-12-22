#pragma once

#include "evo2_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace vdna {
namespace evo2 {

// ============================================================================
// Phase 2A: Prefill-to-Decode State Capture Kernels
// ============================================================================

// Save last (K_short - 1 = 2) rows of z[L, 3H] into tap-major short_state[2, 3H]
template <typename ActT>
__global__ void save_short_state_kernel(
    const ActT* __restrict__ z,  // [L, 3H]
    ActT* __restrict__ state,    // [2, 3H]
    int L, int H3) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= H3) return;
    state[c] = (L >= 2) ? z[static_cast<size_t>(L - 2) * H3 + c] : from_f32<ActT>(0.0f);
    state[H3 + c] = (L >= 1) ? z[static_cast<size_t>(L - 1) * H3 + c] : from_f32<ActT>(0.0f);
}

// Save last (K - 1) rows of u[L, H] into tap-major FP32 inner_fir_state[K - 1, H].
// When RING == true (MR K=128): stores sample at global position `src_t` into
// ring slot `((src_t % Km1) + Km1) % Km1`, eliminating 127x HBM state shifts on decode!
// When RING == false (SE K=7): stores oldest-first linear window [0..5].
template <typename ActT, bool RING>
__global__ void save_inner_fir_state_kernel(
    const ActT* __restrict__ u,  // [L, H]
    float* __restrict__ state,   // [K - 1, H] FP32
    int L, int H, int K) {
    int Km1 = K - 1;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(Km1) * H;
    if (idx >= total) return;
    int k = static_cast<int>(idx / H);
    int c = static_cast<int>(idx % H);
    int src_t = L - Km1 + k;
    int slot = k;
    if constexpr (RING) {
        slot = src_t % Km1;
        if (slot < 0) slot += Km1;
    }
    state[static_cast<size_t>(slot) * H + c] =
        (src_t >= 0 && src_t < L) ? to_f32(u[static_cast<size_t>(src_t) * H + c]) : 0.0f;
}

// Compute exact closed-form Hyena-LI final modal state from prefill u[L, H]:
//   s_last[c, s] = sum_{t=0}^{L-1} u[t, c] * exp(log_poles[c, s] * (L - 1 - t))
// Loops backwards from t = L-1 with early exit when decay < exp(-104) (~0 in FP32).
template <typename ActT>
__global__ void hcl_final_state_kernel(
    const ActT* __restrict__ u,          // [L, H]
    const float* __restrict__ log_poles, // [H, S]
    float* __restrict__ state_out,       // [H, S] FP32
    int L, int H, int S) {
    int c = blockIdx.x;
    int s = blockIdx.y;
    if (c >= H || s >= S) return;

    float lp = log_poles[static_cast<size_t>(c) * S + s];
    float acc = 0.0f;
    for (int lag = threadIdx.x; lag < L; lag += blockDim.x) {
        float ex = lp * static_cast<float>(lag);
        if (lp < 0.0f && ex < -104.0f) break;
        int t = L - 1 - lag;
        acc += to_f32(u[static_cast<size_t>(t) * H + c]) * expf(ex);
    }

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, off);
    }
    if (lane == 0) smem[wid] = acc;
    __syncthreads();
    int nwarps = (blockDim.x + 31) >> 5;
    if (wid == 0) {
        float tot = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            tot += __shfl_down_sync(0xffffffff, tot, off);
        }
        if (lane == 0) {
            state_out[static_cast<size_t>(c) * S + s] = tot;
        }
    }
}

// Copy head-major prefill K/V [nKV, L, dh] (ActT) into KV cache [nKV, max_len, dh] (ActT)
template <typename ActT>
__global__ void copy_kv_prefill_to_cache_kernel(
    const ActT* __restrict__ K_src, // [nKV, L, dh]
    const ActT* __restrict__ V_src, // [nKV, L, dh]
    ActT* __restrict__ K_cache,     // [nKV, max_len, dh]
    ActT* __restrict__ V_cache,     // [nKV, max_len, dh]
    int nKV, int L, int max_len, int dh) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(nKV) * L * dh;
    if (idx >= total) return;
    int d = static_cast<int>(idx % dh);
    size_t rem = idx / dh;
    int t = static_cast<int>(rem % L);
    int h = static_cast<int>(rem / L);
    size_t dst_idx = (static_cast<size_t>(h) * max_len + t) * dh + d;
    K_cache[dst_idx] = K_src[idx];
    V_cache[dst_idx] = V_src[idx];
}

// ============================================================================
// Phase 2B: Fused Single-Launch Hyena Decode Kernel (SE K=7, MR K=128 Ring, LI S=16)
//   MR (MODE=1) uses a zero-shift ring buffer indexed by d_pos[0] % 127,
//   cutting HBM state writes by 127x while remaining 100% CUDA-Graph safe!
// ============================================================================

template <typename ActT, int MODE>
// MODE: 0 = SE (K=7, no D), 1 = MR (K=128 ring buffer, with D), 2 = LI (S=16, with D)
__global__ void hyena_decode_fused_kernel(
    const ActT* __restrict__ z,                // [3H]
    const __nv_bfloat16* __restrict__ short_w, // [3H, 3]
    ActT* __restrict__ short_state,            // [2, 3H] in-place
    const __nv_bfloat16* __restrict__ conv_w,  // [H, K] (MODE 0/1)
    const float* __restrict__ log_poles,       // [H, S] (MODE 2)
    const float* __restrict__ residues,        // [H, S] (MODE 2)
    float* __restrict__ inner_state,           // [K-1, H] (MODE 0/1) or [H, S] (MODE 2)
    const __nv_bfloat16* __restrict__ D,       // [H] or nullptr
    const int32_t* __restrict__ d_pos,         // [1] current token position (used by MR ring)
    ActT* __restrict__ g_out,                  // [H]
    int H, int S) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= H) return;
    int H3 = 3 * H;

    auto step_short = [&](int ch) -> float {
        float c0 = to_f32(short_state[ch]);
        float c1 = to_f32(short_state[H3 + ch]);
        float xn = to_f32(z[ch]);
        const __nv_bfloat16* w = short_w + static_cast<size_t>(ch) * 3;
        float out = c0 * __bfloat162float(w[0]) +
                    c1 * __bfloat162float(w[1]) +
                    xn * __bfloat162float(w[2]);
        short_state[ch] = from_f32<ActT>(c1);
        short_state[H3 + ch] = from_f32<ActT>(xn);
        return to_f32(from_f32<ActT>(out));
    };

    float x2 = step_short(3 * c);
    float x1 = step_short(3 * c + 1);
    float v  = step_short(3 * c + 2);
    float u  = to_f32(from_f32<ActT>(x1 * v));

    float y = 0.0f;
    if constexpr (MODE == 0) {
        // Hyena-SE: K = 7, linear state[6, H]
        constexpr int K = 7;
        const __nv_bfloat16* wc = conv_w + static_cast<size_t>(c) * K;
        float acc = inner_state[c] * __bfloat162float(wc[0]);
        #pragma unroll
        for (int k = 1; k < K - 1; ++k) {
            float cur = inner_state[static_cast<size_t>(k) * H + c];
            acc += cur * __bfloat162float(wc[k]);
            inner_state[static_cast<size_t>(k - 1) * H + c] = cur;
        }
        inner_state[static_cast<size_t>(K - 2) * H + c] = u;
        acc += u * __bfloat162float(wc[K - 1]);
        y = to_f32(from_f32<ActT>(acc));
    } else if constexpr (MODE == 1) {
        // Hyena-MR: K = 128, zero-shift ring buffer state[127, H]
        constexpr int K = 128;
        constexpr int KM1 = 127;
        int head = d_pos[0] % KM1;  // slot of oldest sample (pos - 127), also write slot for pos
        const __nv_bfloat16* wc = conv_w + static_cast<size_t>(c) * K;
        float acc = 0.0f;
        int slot = head;
        for (int k = 0; k < KM1; ++k) {
            acc += inner_state[static_cast<size_t>(slot) * H + c] * __bfloat162float(wc[k]);
            ++slot;
            if (slot == KM1) slot = 0;
        }
        acc += u * __bfloat162float(wc[K - 1]);
        inner_state[static_cast<size_t>(head) * H + c] = u;  // 1 write instead of 127!
        y = to_f32(from_f32<ActT>(acc));
    } else {
        // Hyena-LI: S = 16 diagonal LTI SSM, state[H, S]
        float* sc = inner_state + static_cast<size_t>(c) * S;
        const float* lc = log_poles + static_cast<size_t>(c) * S;
        const float* rc = residues + static_cast<size_t>(c) * S;
        float acc = 0.0f;
        for (int s = 0; s < S; ++s) {
            float st = sc[s] * expf(lc[s]) + u;
            sc[s] = st;
            acc += rc[s] * st;
        }
        y = to_f32(from_f32<ActT>(acc));
    }

    if (D != nullptr) {
        y = to_f32(from_f32<ActT>(y + __bfloat162float(D[c]) * u));
    }
    g_out[c] = from_f32<ActT>(y * x2);
}

// ============================================================================
// Phase 2C: Fused Single-Token Attention Decode Kernel (CUDA-Graph & GQA Safe!)
//   Computes rotated K_cur/V_cur in local shared memory so even GQA (nKV < nH)
//   has zero cross-CTA read-after-write race on kj == pos!
// ============================================================================

template <typename ActT>
__global__ void attn_decode_d128_kernel(
    const ActT* __restrict__ qkv,  // [(nH + 2*nKV) * 128]
    ActT* __restrict__ K_cache,    // [nKV, max_len, 128]
    ActT* __restrict__ V_cache,    // [nKV, max_len, 128]
    const int32_t* __restrict__ d_pos,
    ActT* __restrict__ out,        // [nH * 128]
    int nH, int nKV, int max_len,
    double rope_theta, double rope_scale, float attn_scale) {
    constexpr int DH = 128;
    constexpr int HALF = 64;
    constexpr int NWARPS = 8;

    int h = blockIdx.x;
    int group_size = nH / nKV;
    int kv_h = h / group_size;
    int lane = threadIdx.x;  // 0..31
    int wid = threadIdx.y;   // 0..7
    int tid = wid * 32 + lane;
    int pos = d_pos[0];

    __shared__ float sQ[DH];
    __shared__ float sK_cur[DH];
    __shared__ float sV_cur[DH];
    __shared__ float sM[NWARPS];
    __shared__ float sL[NWARPS];
    __shared__ float sO[NWARPS][DH];

    // 1. Apply NeoX RoPE to Q[h], K[kv_h], and load V[kv_h] locally; first CTA in group writes cache
    if (tid < HALF) {
        int j = tid;
        double inv_freq = pow(rope_theta, -2.0 * static_cast<double>(j) / static_cast<double>(DH));
        double angle = (static_cast<double>(pos) / rope_scale) * inv_freq;
        float c = static_cast<float>(cos(angle));
        float s = static_cast<float>(sin(angle));

        int q_off = h * DH;
        float q0 = to_f32(qkv[q_off + j]);
        float q1 = to_f32(qkv[q_off + j + HALF]);
        sQ[j]        = to_f32(from_f32<ActT>(q0 * c - q1 * s));
        sQ[j + HALF] = to_f32(from_f32<ActT>(q0 * s + q1 * c));

        int k_off = nH * DH + kv_h * DH;
        float k0 = to_f32(qkv[k_off + j]);
        float k1 = to_f32(qkv[k_off + j + HALF]);
        ActT rk0 = from_f32<ActT>(k0 * c - k1 * s);
        ActT rk1 = from_f32<ActT>(k0 * s + k1 * c);
        sK_cur[j]        = to_f32(rk0);
        sK_cur[j + HALF] = to_f32(rk1);

        int v_off = (nH + nKV) * DH + kv_h * DH;
        ActT rv0 = qkv[v_off + j];
        ActT rv1 = qkv[v_off + j + HALF];
        sV_cur[j]        = to_f32(rv0);
        sV_cur[j + HALF] = to_f32(rv1);

        if (h % group_size == 0) {
            size_t kv_dst = (static_cast<size_t>(kv_h) * max_len + pos) * DH;
            K_cache[kv_dst + j]        = rk0;
            K_cache[kv_dst + j + HALF] = rk1;
            V_cache[kv_dst + j]        = rv0;
            V_cache[kv_dst + j + HALF] = rv1;
        }
    }
    __syncthreads();

    // 2. Each of the 8 warps scans strided KV positions kj = wid, wid+8, ... <= pos
    float q0r = sQ[lane];
    float q1r = sQ[lane + 32];
    float q2r = sQ[lane + 64];
    float q3r = sQ[lane + 96];

    float m_w = -INFINITY;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const ActT* k_head = K_cache + static_cast<size_t>(kv_h) * max_len * DH;
    const ActT* v_head = V_cache + static_cast<size_t>(kv_h) * max_len * DH;

    for (int kj = wid; kj <= pos; kj += NWARPS) {
        float k0, k1, k2, k3, v0, v1, v2, v3;
        if (kj == pos) {
            k0 = sK_cur[lane];      k1 = sK_cur[lane + 32];
            k2 = sK_cur[lane + 64]; k3 = sK_cur[lane + 96];
            v0 = sV_cur[lane];      v1 = sV_cur[lane + 32];
            v2 = sV_cur[lane + 64]; v3 = sV_cur[lane + 96];
        } else {
            const ActT* kr = k_head + static_cast<size_t>(kj) * DH;
            const ActT* vr = v_head + static_cast<size_t>(kj) * DH;
            k0 = to_f32(kr[lane]);      k1 = to_f32(kr[lane + 32]);
            k2 = to_f32(kr[lane + 64]); k3 = to_f32(kr[lane + 96]);
            v0 = to_f32(vr[lane]);      v1 = to_f32(vr[lane + 32]);
            v2 = to_f32(vr[lane + 64]); v3 = to_f32(vr[lane + 96]);
        }

        float dot = q0r * k0 + q1r * k1 + q2r * k2 + q3r * k3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, off);
        }
        float score = dot * attn_scale;
        float m_new = fmaxf(m_w, score);
        float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
        float p = expf(score - m_new);
        l_w = l_w * alpha + p;
        o0 = o0 * alpha + p * v0;
        o1 = o1 * alpha + p * v1;
        o2 = o2 * alpha + p * v2;
        o3 = o3 * alpha + p * v3;
        m_w = m_new;
    }

    // 3. Cross-warp log-sum-exp reduction in shared memory
    if (lane == 0) {
        sM[wid] = m_w;
        sL[wid] = l_w;
    }
    sO[wid][lane]      = o0;
    sO[wid][lane + 32] = o1;
    sO[wid][lane + 64] = o2;
    sO[wid][lane + 96] = o3;
    __syncthreads();

    if (wid == 0) {
        float m_global = -INFINITY;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            if (sM[w] > m_global) m_global = sM[w];
        }
        float l_tot = 0.0f;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            if (sL[w] > 0.0f) {
                float scale = expf(sM[w] - m_global);
                l_tot += sL[w] * scale;
                r0 += sO[w][lane]      * scale;
                r1 += sO[w][lane + 32] * scale;
                r2 += sO[w][lane + 64] * scale;
                r3 += sO[w][lane + 96] * scale;
            }
        }
        float inv_l = 1.0f / l_tot;
        ActT* dst = out + static_cast<size_t>(h) * DH;
        dst[lane]      = from_f32<ActT>(r0 * inv_l);
        dst[lane + 32] = from_f32<ActT>(r1 * inv_l);
        dst[lane + 64] = from_f32<ActT>(r2 * inv_l);
        dst[lane + 96] = from_f32<ActT>(r3 * inv_l);
    }
}

// ============================================================================
// Phase 2D: Batched B >= 1 Fused Hyena & Attention Decode Kernels (CUDA-Graph Safe!)
//   blockIdx.y = batch index b in [0, B); per-sequence d_pos[b] supports
//   heterogeneous prompt lengths inside a single lockstep CUDA Graph!
// ============================================================================

template <typename ActT, int MODE>
__global__ void hyena_decode_fused_batch_kernel(
    const ActT* __restrict__ z_all,            // [B, 3H]
    const __nv_bfloat16* __restrict__ short_w, // [3H, 3]
    ActT* __restrict__ short_state_all,        // [B, 2, 3H] in-place
    const __nv_bfloat16* __restrict__ conv_w,  // [H, K] (MODE 0/1)
    const float* __restrict__ log_poles,       // [H, S] (MODE 2)
    const float* __restrict__ residues,        // [H, S] (MODE 2)
    float* __restrict__ inner_state_all,       // [B, inner_stride] FP32
    const __nv_bfloat16* __restrict__ D,       // [H] or nullptr
    const int32_t* __restrict__ d_pos,         // [B]
    ActT* __restrict__ g_out_all,              // [B, H]
    int B, int H, int S, size_t inner_stride) {
    int b = static_cast<int>(blockIdx.y);
    int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= B || c >= H) return;
    int H3 = 3 * H;

    const ActT* z = z_all + static_cast<size_t>(b) * H3;
    ActT* short_state = short_state_all + static_cast<size_t>(b) * 2 * H3;
    float* inner_state = inner_state_all + static_cast<size_t>(b) * inner_stride;
    ActT* g_out = g_out_all + static_cast<size_t>(b) * H;

    auto step_short = [&](int ch) -> float {
        float c0 = to_f32(short_state[ch]);
        float c1 = to_f32(short_state[H3 + ch]);
        float xn = to_f32(z[ch]);
        const __nv_bfloat16* w = short_w + static_cast<size_t>(ch) * 3;
        float out = c0 * __bfloat162float(w[0]) +
                    c1 * __bfloat162float(w[1]) +
                    xn * __bfloat162float(w[2]);
        short_state[ch] = from_f32<ActT>(c1);
        short_state[H3 + ch] = from_f32<ActT>(xn);
        return to_f32(from_f32<ActT>(out));
    };

    float x2 = step_short(3 * c);
    float x1 = step_short(3 * c + 1);
    float v  = step_short(3 * c + 2);
    float u  = to_f32(from_f32<ActT>(x1 * v));

    float y = 0.0f;
    if constexpr (MODE == 0) {
        constexpr int K = 7;
        const __nv_bfloat16* wc = conv_w + static_cast<size_t>(c) * K;
        float acc = inner_state[c] * __bfloat162float(wc[0]);
        #pragma unroll
        for (int k = 1; k < K - 1; ++k) {
            float cur = inner_state[static_cast<size_t>(k) * H + c];
            acc += cur * __bfloat162float(wc[k]);
            inner_state[static_cast<size_t>(k - 1) * H + c] = cur;
        }
        inner_state[static_cast<size_t>(K - 2) * H + c] = u;
        acc += u * __bfloat162float(wc[K - 1]);
        y = to_f32(from_f32<ActT>(acc));
    } else if constexpr (MODE == 1) {
        constexpr int K = 128;
        constexpr int KM1 = 127;
        int head = d_pos[b] % KM1;
        const __nv_bfloat16* wc = conv_w + static_cast<size_t>(c) * K;
        float acc = 0.0f;
        int slot = head;
        for (int k = 0; k < KM1; ++k) {
            acc += inner_state[static_cast<size_t>(slot) * H + c] * __bfloat162float(wc[k]);
            ++slot;
            if (slot == KM1) slot = 0;
        }
        acc += u * __bfloat162float(wc[K - 1]);
        inner_state[static_cast<size_t>(head) * H + c] = u;
        y = to_f32(from_f32<ActT>(acc));
    } else {
        float* sc = inner_state + static_cast<size_t>(c) * S;
        const float* lc = log_poles + static_cast<size_t>(c) * S;
        const float* rc = residues + static_cast<size_t>(c) * S;
        float acc = 0.0f;
        for (int s = 0; s < S; ++s) {
            float st = sc[s] * expf(lc[s]) + u;
            sc[s] = st;
            acc += rc[s] * st;
        }
        y = to_f32(from_f32<ActT>(acc));
    }

    if (D != nullptr) {
        y = to_f32(from_f32<ActT>(y + __bfloat162float(D[c]) * u));
    }
    g_out[c] = from_f32<ActT>(y * x2);
}

template <typename ActT>
__global__ void attn_decode_d128_batch_kernel(
    const ActT* __restrict__ qkv_all,  // [B, (nH + 2*nKV) * 128]
    ActT* __restrict__ K_cache_all,    // [B, nKV, max_len, 128]
    ActT* __restrict__ V_cache_all,    // [B, nKV, max_len, 128]
    const int32_t* __restrict__ d_pos, // [B]
    ActT* __restrict__ out_all,        // [B, nH * 128]
    int B, int nH, int nKV, int max_len,
    double rope_theta, double rope_scale, float attn_scale) {
    constexpr int DH = 128;
    constexpr int HALF = 64;
    constexpr int NWARPS = 8;

    int h = static_cast<int>(blockIdx.x);
    int b = static_cast<int>(blockIdx.y);
    if (b >= B || h >= nH) return;

    int group_size = nH / nKV;
    int kv_h = h / group_size;
    int lane = threadIdx.x;  // 0..31
    int wid = threadIdx.y;   // 0..7
    int tid = wid * 32 + lane;
    int pos = d_pos[b];

    const ActT* qkv = qkv_all + static_cast<size_t>(b) * (nH + 2 * nKV) * DH;
    size_t kv_batch_stride = static_cast<size_t>(nKV) * max_len * DH;
    ActT* K_cache = K_cache_all + static_cast<size_t>(b) * kv_batch_stride;
    ActT* V_cache = V_cache_all + static_cast<size_t>(b) * kv_batch_stride;
    ActT* out = out_all + static_cast<size_t>(b) * nH * DH;

    __shared__ float sQ[DH];
    __shared__ float sK_cur[DH];
    __shared__ float sV_cur[DH];
    __shared__ float sM[NWARPS];
    __shared__ float sL[NWARPS];
    __shared__ float sO[NWARPS][DH];

    if (tid < HALF) {
        int j = tid;
        double inv_freq = pow(rope_theta, -2.0 * static_cast<double>(j) / static_cast<double>(DH));
        double angle = (static_cast<double>(pos) / rope_scale) * inv_freq;
        float c = static_cast<float>(cos(angle));
        float s = static_cast<float>(sin(angle));

        int q_off = h * DH;
        float q0 = to_f32(qkv[q_off + j]);
        float q1 = to_f32(qkv[q_off + j + HALF]);
        sQ[j]        = to_f32(from_f32<ActT>(q0 * c - q1 * s));
        sQ[j + HALF] = to_f32(from_f32<ActT>(q0 * s + q1 * c));

        int k_off = nH * DH + kv_h * DH;
        float k0 = to_f32(qkv[k_off + j]);
        float k1 = to_f32(qkv[k_off + j + HALF]);
        ActT rk0 = from_f32<ActT>(k0 * c - k1 * s);
        ActT rk1 = from_f32<ActT>(k0 * s + k1 * c);
        sK_cur[j]        = to_f32(rk0);
        sK_cur[j + HALF] = to_f32(rk1);

        int v_off = (nH + nKV) * DH + kv_h * DH;
        ActT rv0 = qkv[v_off + j];
        ActT rv1 = qkv[v_off + j + HALF];
        sV_cur[j]        = to_f32(rv0);
        sV_cur[j + HALF] = to_f32(rv1);

        if (h % group_size == 0) {
            size_t kv_dst = (static_cast<size_t>(kv_h) * max_len + pos) * DH;
            K_cache[kv_dst + j]        = rk0;
            K_cache[kv_dst + j + HALF] = rk1;
            V_cache[kv_dst + j]        = rv0;
            V_cache[kv_dst + j + HALF] = rv1;
        }
    }
    __syncthreads();

    float q0r = sQ[lane];
    float q1r = sQ[lane + 32];
    float q2r = sQ[lane + 64];
    float q3r = sQ[lane + 96];

    float m_w = -INFINITY;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const ActT* k_head = K_cache + static_cast<size_t>(kv_h) * max_len * DH;
    const ActT* v_head = V_cache + static_cast<size_t>(kv_h) * max_len * DH;

    for (int kj = wid; kj <= pos; kj += NWARPS) {
        float k0, k1, k2, k3, v0, v1, v2, v3;
        if (kj == pos) {
            k0 = sK_cur[lane];      k1 = sK_cur[lane + 32];
            k2 = sK_cur[lane + 64]; k3 = sK_cur[lane + 96];
            v0 = sV_cur[lane];      v1 = sV_cur[lane + 32];
            v2 = sV_cur[lane + 64]; v3 = sV_cur[lane + 96];
        } else {
            const ActT* kr = k_head + static_cast<size_t>(kj) * DH;
            const ActT* vr = v_head + static_cast<size_t>(kj) * DH;
            k0 = to_f32(kr[lane]);      k1 = to_f32(kr[lane + 32]);
            k2 = to_f32(kr[lane + 64]); k3 = to_f32(kr[lane + 96]);
            v0 = to_f32(vr[lane]);      v1 = to_f32(vr[lane + 32]);
            v2 = to_f32(vr[lane + 64]); v3 = to_f32(vr[lane + 96]);
        }

        float dot = q0r * k0 + q1r * k1 + q2r * k2 + q3r * k3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, off);
        }
        float score = dot * attn_scale;
        float m_new = fmaxf(m_w, score);
        float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
        float p = expf(score - m_new);
        l_w = l_w * alpha + p;
        o0 = o0 * alpha + p * v0;
        o1 = o1 * alpha + p * v1;
        o2 = o2 * alpha + p * v2;
        o3 = o3 * alpha + p * v3;
        m_w = m_new;
    }

    if (lane == 0) {
        sM[wid] = m_w;
        sL[wid] = l_w;
    }
    sO[wid][lane]      = o0;
    sO[wid][lane + 32] = o1;
    sO[wid][lane + 64] = o2;
    sO[wid][lane + 96] = o3;
    __syncthreads();

    if (wid == 0) {
        float m_global = -INFINITY;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            if (sM[w] > m_global) m_global = sM[w];
        }
        float l_tot = 0.0f;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            if (sL[w] > 0.0f) {
                float scale = expf(sM[w] - m_global);
                l_tot += sL[w] * scale;
                r0 += sO[w][lane]      * scale;
                r1 += sO[w][lane + 32] * scale;
                r2 += sO[w][lane + 64] * scale;
                r3 += sO[w][lane + 96] * scale;
            }
        }
        float inv_l = 1.0f / l_tot;
        ActT* dst = out + static_cast<size_t>(h) * DH;
        dst[lane]      = from_f32<ActT>(r0 * inv_l);
        dst[lane + 32] = from_f32<ActT>(r1 * inv_l);
        dst[lane + 64] = from_f32<ActT>(r2 * inv_l);
        dst[lane + 96] = from_f32<ActT>(r3 * inv_l);
    }
}

}  // namespace evo2
}  // namespace vdna
