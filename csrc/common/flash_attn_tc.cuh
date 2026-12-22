#pragma once

#include "cuda_utils.cuh"
#include "mma_ptx.cuh"
#include "norm_ops.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace vdna {
namespace ops {

// Shared Multi-Family FlashAttention-2 (BF16 Tensor Core + FP32 Online Oracle).
// Designed as the single attention entrypoint shared across:
//   - Evo 2 (StripedHyena2): causal=true,  bias=None,   dh=128
//   - DNABERT-2:             causal=false, bias=ALiBi,  dh=64
//   - Enformer / Borzoi:     causal=false, bias=RelPos, dh=64|128
//
// BF16 (`--fast`) dispatches to `flash_attn_tc_bf16_kernel` (`mma.sync.aligned.m16n8k16`,
// double-buffered `cp.async`, conflict-free 128B XOR swizzle, FP32 online softmax),
// while FP32 (`--exact`) uses `flash_attn_online_kernel` as the strict parity oracle.

enum class AttnBiasMode : uint8_t {
    None = 0,    // Standard scaled dot-product (e.g. Evo 2 w/ pre-applied RoPE)
    ALiBi = 1,   // On-the-fly `-alibi_slopes[h] * |qi - kj|` (DNABERT-2)
    RelPos = 2,  // On-the-fly `q · rel_k[h, qi - kj + (L - 1)]` (Enformer / Borzoi)
};

struct FlashAttnParams {
    int L = 0;               // Sequence length (single sequence; varlen cu_seqlens planned)
    int nH = 0;              // Query heads
    int nKV = 0;             // KV heads (nKV == nH for MHA, nKV < nH for GQA)
    int dh = 64;             // Head dimension (64 or 128)
    float scale = 0.0f;      // Usually 1 / sqrt(dh)
    bool causal = false;
    AttnBiasMode bias_mode = AttnBiasMode::None;

    // Optional bias buffers (nullptr when unused):
    //   ALiBi:  alibi_slopes[nH] (FP32)
    //   RelPos: rel_k[nH, 2*L - 1, dh] (same ActT as Q/K/V) + rel_q_bias[nH, dh] (optional FP32)
    const float* alibi_slopes = nullptr;
    const void* rel_k = nullptr;
    const float* rel_q_bias = nullptr;
};

// Online-softmax FlashAttention kernel parameterized by (ActT, DH, CAUSAL, BIAS).
// Keeps O(L) memory footprint across all sequence lengths and supports DH=64 and DH=128.
template <typename ActT, int DH, bool CAUSAL, AttnBiasMode BIAS>
__global__ void flash_attn_online_kernel(
    const ActT* __restrict__ Q,          // [nH, L, DH]
    const ActT* __restrict__ K,          // [nKV, L, DH]
    const ActT* __restrict__ V,          // [nKV, L, DH]
    const float* __restrict__ slopes,    // [nH] (ALiBi)
    const ActT* __restrict__ rel_k,      // [nH, 2*L - 1, DH] (RelPos)
    const float* __restrict__ rel_qbias, // [nH, DH] or nullptr (RelPos)
    ActT* __restrict__ out,              // [L, nH * DH]
    int L, int nH, int nKV, float scale) {
    static_assert(DH == 64 || DH == 128, "flash_attn_online_kernel supports DH=64 or DH=128");
    constexpr int BR = 16;
    constexpr int BC = 16;
    constexpr int ELEMS = DH / 32;  // 2 for DH=64, 4 for DH=128

    __shared__ float sK[BC][DH];
    __shared__ float sV[BC][DH];

    int tx = threadIdx.x;  // 0..31 (lane)
    int ty = threadIdx.y;  // 0..15 (query row in tile)
    int q0 = blockIdx.x * BR;
    int qi = q0 + ty;
    int h = blockIdx.y;
    int kv_h = (nKV == nH) ? h : (h / (nH / nKV));

    const ActT* q_head = Q + static_cast<size_t>(h) * L * DH;
    const ActT* k_head = K + static_cast<size_t>(kv_h) * L * DH;
    const ActT* v_head = V + static_cast<size_t>(kv_h) * L * DH;
    const ActT* rk_head =
        (BIAS == AttnBiasMode::RelPos && rel_k)
            ? (rel_k + static_cast<size_t>(h) * (2 * L - 1) * DH)
            : nullptr;
    const float slope = (BIAS == AttnBiasMode::ALiBi && slopes) ? slopes[h] : 0.0f;

    float qr_reg[ELEMS];
    float rq_reg[ELEMS];
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
        qr_reg[e] = 0.0f;
        rq_reg[e] = 0.0f;
    }
    if (qi < L) {
        const ActT* qr = q_head + static_cast<size_t>(qi) * DH;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            int d = tx + e * 32;
            qr_reg[e] = to_f32(qr[d]);
            if constexpr (BIAS == AttnBiasMode::RelPos) {
                float qb = rel_qbias ? rel_qbias[h * DH + d] : 0.0f;
                rq_reg[e] = qr_reg[e] + qb;
            }
        }
    }

    float o_reg[ELEMS];
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) o_reg[e] = 0.0f;
    float m_i = -INFINITY;
    float l_i = 0.0f;

    int max_kv = CAUSAL ? min(L, q0 + BR) : L;
    for (int kv0 = 0; kv0 < max_kv; kv0 += BC) {
        int kj_load = kv0 + ty;
        if (kj_load < L) {
            const ActT* kr = k_head + static_cast<size_t>(kj_load) * DH;
            const ActT* vr = v_head + static_cast<size_t>(kj_load) * DH;
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
                int d = tx + e * 32;
                sK[ty][d] = to_f32(kr[d]);
                sV[ty][d] = to_f32(vr[d]);
            }
        } else {
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
                int d = tx + e * 32;
                sK[ty][d] = 0.0f;
                sV[ty][d] = 0.0f;
            }
        }
        __syncthreads();

        if (qi < L) {
            int j_end = CAUSAL ? min(BC, qi - kv0 + 1) : min(BC, L - kv0);
            for (int j = 0; j < j_end; ++j) {
                int kj = kv0 + j;
                float dot = 0.0f;
                #pragma unroll
                for (int e = 0; e < ELEMS; ++e) {
                    dot += qr_reg[e] * sK[j][tx + e * 32];
                }
                if constexpr (BIAS == AttnBiasMode::RelPos) {
                    if (rk_head) {
                        int rel_idx = (qi - kj) + (L - 1);
                        const ActT* rkr = rk_head + static_cast<size_t>(rel_idx) * DH;
                        #pragma unroll
                        for (int e = 0; e < ELEMS; ++e) {
                            dot += rq_reg[e] * to_f32(rkr[tx + e * 32]);
                        }
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xffffffff, dot, off);
                }
                float score = dot * scale;
                if constexpr (BIAS == AttnBiasMode::ALiBi) {
                    score -= slope * static_cast<float>(abs(qi - kj));
                }

                float m_new = fmaxf(m_i, score);
                float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
                float p = expf(score - m_new);
                l_i = l_i * alpha + p;
                #pragma unroll
                for (int e = 0; e < ELEMS; ++e) {
                    o_reg[e] = o_reg[e] * alpha + p * sV[j][tx + e * 32];
                }
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (qi < L) {
        float inv_l = 1.0f / l_i;
        ActT* dst = out + static_cast<size_t>(qi) * nH * DH + h * DH;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            dst[tx + e * 32] = from_f32<ActT>(o_reg[e] * inv_l);
        }
    }
}

// ============================================================================
// BF16 Tensor Core FlashAttention-2 (`mma.sync.aligned.m16n8k16`, sm_80+)
// Supports DH=64 (BK=64) and DH=128 (BK=32), CAUSAL=true/false, GQA, and
// AttnBiasMode::None / AttnBiasMode::ALiBi. Uses 32 KiB shared memory (2-stage
// cp.async pipeline, 128B XOR swizzle) and FP32 online softmax accumulation.
// ============================================================================

template <int DH>
__device__ __forceinline__ int fa_tc_kv_off(int r, int c) {
    static_assert(DH == 64 || DH == 128, "fa_tc_kv_off supports DH=64 or DH=128");
    return r * DH + (c ^ ((r & 7) << 3));
}

template <int DH, bool CAUSAL, AttnBiasMode BIAS>
__global__ void __launch_bounds__(128) flash_attn_tc_bf16_kernel(
    const __nv_bfloat16* __restrict__ Q,       // [nH, L, DH]
    const __nv_bfloat16* __restrict__ K,       // [nKV, L, DH]
    const __nv_bfloat16* __restrict__ V,       // [nKV, L, DH]
    const float* __restrict__ slopes,          // [nH] (ALiBi) or nullptr
    __nv_bfloat16* __restrict__ out,           // [L, nH * DH]
    int L, int nH, int nKV, float scale) {
    static_assert(DH == 64 || DH == 128, "flash_attn_tc_bf16_kernel supports DH=64 or DH=128");
    static_assert(BIAS == AttnBiasMode::None || BIAS == AttnBiasMode::ALiBi,
                  "flash_attn_tc_bf16_kernel supports None or ALiBi bias");

    constexpr int WARPS = 4;
    constexpr int NT = WARPS * 32;  // 128 threads
    constexpr int BQ = WARPS * 16;  // 64 query rows per CTA
    constexpr int BK = (DH == 128) ? 32 : 64;
    constexpr int CHUNKS_PER_ROW = DH / 8;
    constexpr int KV_CHUNKS = BK * CHUNKS_PER_ROW;
    static_assert(KV_CHUNKS % NT == 0, "KV_CHUNKS must be divisible by NT");
    constexpr int KV_PER = KV_CHUNKS / NT;

    // 2 stages × (K[BK, DH] + V[BK, DH]) = 32 KiB for both DH=128/BK=32 and DH=64/BK=64
    __shared__ __align__(16) __nv_bfloat16 smem[2][2][BK * DH];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;    // 0..7
    const int tig = lane & 3;   // 0..3

    const int q0 = static_cast<int>(blockIdx.x) * BQ;
    const int h = static_cast<int>(blockIdx.y);
    const int kv_h = (nKV == nH) ? h : (h / (nH / nKV));

    const __nv_bfloat16* q_head = Q + static_cast<size_t>(h) * L * DH;
    const __nv_bfloat16* k_head = K + static_cast<size_t>(kv_h) * L * DH;
    const __nv_bfloat16* v_head = V + static_cast<size_t>(kv_h) * L * DH;

    const float scale_log2e = scale * ptx::kLog2E;
    const float slope_log2e = (BIAS == AttnBiasMode::ALiBi && slopes)
                                  ? (slopes[h] * ptx::kLog2E)
                                  : 0.0f;

    const int max_kv = CAUSAL ? min(L, q0 + BQ) : L;
    const int tiles = (max_kv + BK - 1) / BK;

    auto issue = [&](int j0, int st) {
        __nv_bfloat16* Ks = smem[st][0];
        __nv_bfloat16* Vs = smem[st][1];
        #pragma unroll
        for (int k = 0; k < KV_PER; ++k) {
            int u = k * NT + static_cast<int>(threadIdx.x);
            int jj = u / CHUNKS_PER_ROW;
            int c = (u % CHUNKS_PER_ROW) * 8;
            int jg = j0 + jj;
            bool ok = (jg < L);
            int dst_off = fa_tc_kv_off<DH>(jj, c);
            const __nv_bfloat16* kp = ok ? (k_head + static_cast<size_t>(jg) * DH + c) : k_head;
            const __nv_bfloat16* vp = ok ? (v_head + static_cast<size_t>(jg) * DH + c) : v_head;
            ptx::cp_async16(Ks + dst_off, kp, ok);
            ptx::cp_async16(Vs + dst_off, vp, ok);
        }
        ptx::cp_commit();
    };

    // Prefetch tile 0 while loading raw BF16 Q fragments into registers (no pre-scale rounding loss)
    if (tiles > 0) issue(0, 0);

    const int warp_q0 = q0 + warp * 16;
    const int i0 = warp_q0 + g;
    const int i1 = i0 + 8;
    const __nv_bfloat16* q_row0 = (i0 < L) ? (q_head + static_cast<size_t>(i0) * DH) : nullptr;
    const __nv_bfloat16* q_row1 = (i1 < L) ? (q_head + static_cast<size_t>(i1) * DH) : nullptr;

    uint32_t qa[DH / 16][4];
    #pragma unroll
    for (int ks = 0; ks < DH / 16; ++ks) {
        int e = ks * 16 + tig * 2;
        qa[ks][0] = q_row0 ? *reinterpret_cast<const uint32_t*>(q_row0 + e) : 0u;
        qa[ks][1] = q_row1 ? *reinterpret_cast<const uint32_t*>(q_row1 + e) : 0u;
        qa[ks][2] = q_row0 ? *reinterpret_cast<const uint32_t*>(q_row0 + e + 8) : 0u;
        qa[ks][3] = q_row1 ? *reinterpret_cast<const uint32_t*>(q_row1 + e + 8) : 0u;
    }

    float o[DH / 8][4];
    #pragma unroll
    for (int et = 0; et < DH / 8; ++et) {
        o[et][0] = 0.0f;
        o[et][1] = 0.0f;
        o[et][2] = 0.0f;
        o[et][3] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float lsum0 = 0.0f, lsum1 = 0.0f;

    for (int tile = 0; tile < tiles; ++tile) {
        const int st = tile & 1;
        const int j0 = tile * BK;
        if (tile + 1 < tiles) {
            issue((tile + 1) * BK, st ^ 1);
            ptx::cp_wait<1>();
        } else {
            ptx::cp_wait<0>();
        }
        __syncthreads();

        const bool warp_active = (warp_q0 < L) && (!CAUSAL || j0 <= warp_q0 + 15);
        if (warp_active) {
            const __nv_bfloat16* Ks = smem[st][0];
            const __nv_bfloat16* Vs = smem[st][1];

            // 1. S = Q @ K^T via BF16 Tensor Cores (FP32 accumulate)
            float sv[BK / 8][4];
            #pragma unroll
            for (int nt = 0; nt < BK / 8; ++nt) {
                sv[nt][0] = 0.0f;
                sv[nt][1] = 0.0f;
                sv[nt][2] = 0.0f;
                sv[nt][3] = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < DH / 16; ks += 2) {
                    uint32_t kb[4];
                    ptx::ldsm4(kb, Ks + fa_tc_kv_off<DH>(
                        nt * 8 + (lane & 7), ks * 16 + (lane >> 3) * 8));
                    ptx::mma16816_f32_bf16(sv[nt], qa[ks],     kb[0], kb[1]);
                    ptx::mma16816_f32_bf16(sv[nt], qa[ks + 1], kb[2], kb[3]);
                }
            }

            // 2. Scale (log2 domain), optional ALiBi, and causal/tail masking
            const bool need_mask = (j0 + BK > L) || (CAUSAL && (j0 + BK - 1 > warp_q0));
            float t0 = -INFINITY, t1 = -INFINITY;
            #pragma unroll
            for (int nt = 0; nt < BK / 8; ++nt) {
                float s00 = sv[nt][0] * scale_log2e;
                float s01 = sv[nt][1] * scale_log2e;
                float s10 = sv[nt][2] * scale_log2e;
                float s11 = sv[nt][3] * scale_log2e;
                const int jg0 = j0 + nt * 8 + tig * 2;
                const int jg1 = jg0 + 1;
                if constexpr (BIAS == AttnBiasMode::ALiBi) {
                    s00 -= slope_log2e * static_cast<float>(abs(i0 - jg0));
                    s01 -= slope_log2e * static_cast<float>(abs(i0 - jg1));
                    s10 -= slope_log2e * static_cast<float>(abs(i1 - jg0));
                    s11 -= slope_log2e * static_cast<float>(abs(i1 - jg1));
                }
                if (need_mask) {
                    if (jg0 >= L || (CAUSAL && jg0 > i0)) s00 = -INFINITY;
                    if (jg1 >= L || (CAUSAL && jg1 > i0)) s01 = -INFINITY;
                    if (jg0 >= L || (CAUSAL && jg0 > i1)) s10 = -INFINITY;
                    if (jg1 >= L || (CAUSAL && jg1 > i1)) s11 = -INFINITY;
                }
                sv[nt][0] = s00;
                sv[nt][1] = s01;
                sv[nt][2] = s10;
                sv[nt][3] = s11;
                t0 = fmaxf(t0, fmaxf(s00, s01));
                t1 = fmaxf(t1, fmaxf(s10, s11));
            }

            // 3. Online softmax row-max reduction across the 4 lanes sharing a row
            t0 = fmaxf(t0, __shfl_xor_sync(0xffffffff, t0, 1));
            t0 = fmaxf(t0, __shfl_xor_sync(0xffffffff, t0, 2));
            t1 = fmaxf(t1, __shfl_xor_sync(0xffffffff, t1, 1));
            t1 = fmaxf(t1, __shfl_xor_sync(0xffffffff, t1, 2));

            uint32_t vb[2][4];
            ptx::ldsm4t(vb[0], Vs + fa_tc_kv_off<DH>(
                ((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8));

            const float n0 = fmaxf(m0, t0);
            const float n1 = fmaxf(m1, t1);
            const float c0 = (m0 == -INFINITY || n0 == -INFINITY) ? 0.0f : exp2f(m0 - n0);
            const float c1 = (m1 == -INFINITY || n1 == -INFINITY) ? 0.0f : exp2f(m1 - n1);
            m0 = n0;
            m1 = n1;
            lsum0 *= c0;
            lsum1 *= c1;
            #pragma unroll
            for (int et = 0; et < DH / 8; ++et) {
                o[et][0] *= c0;
                o[et][1] *= c0;
                o[et][2] *= c1;
                o[et][3] *= c1;
            }

            // 4. P = exp2(S - m) in FP32, pack BF16, and accumulate O += P @ V via Tensor Cores
            float psum0 = 0.0f, psum1 = 0.0f;
            #pragma unroll
            for (int t = 0; t < BK / 16; ++t) {
                const float p00 = (n0 == -INFINITY) ? 0.0f : exp2f(sv[2 * t][0] - n0);
                const float p01 = (n0 == -INFINITY) ? 0.0f : exp2f(sv[2 * t][1] - n0);
                const float p10 = (n1 == -INFINITY) ? 0.0f : exp2f(sv[2 * t][2] - n1);
                const float p11 = (n1 == -INFINITY) ? 0.0f : exp2f(sv[2 * t][3] - n1);
                const float p02 = (n0 == -INFINITY) ? 0.0f : exp2f(sv[2 * t + 1][0] - n0);
                const float p03 = (n0 == -INFINITY) ? 0.0f : exp2f(sv[2 * t + 1][1] - n0);
                const float p12 = (n1 == -INFINITY) ? 0.0f : exp2f(sv[2 * t + 1][2] - n1);
                const float p13 = (n1 == -INFINITY) ? 0.0f : exp2f(sv[2 * t + 1][3] - n1);
                psum0 += (p00 + p01) + (p02 + p03);
                psum1 += (p10 + p11) + (p12 + p13);

                uint32_t pa[4] = {
                    ptx::pack_bf16x2(p00, p01),
                    ptx::pack_bf16x2(p10, p11),
                    ptx::pack_bf16x2(p02, p03),
                    ptx::pack_bf16x2(p12, p13),
                };

                #pragma unroll
                for (int et = 0; et < DH / 8; et += 2) {
                    const int cur = (t * (DH / 16) + (et >> 1)) & 1;
                    if (et + 2 < DH / 8) {
                        ptx::ldsm4t(vb[cur ^ 1], Vs + fa_tc_kv_off<DH>(
                            t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7),
                            (et + 2 + (lane >> 4)) * 8));
                    } else if (t + 1 < BK / 16) {
                        ptx::ldsm4t(vb[cur ^ 1], Vs + fa_tc_kv_off<DH>(
                            (t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7),
                            (lane >> 4) * 8));
                    }
                    ptx::mma16816_f32_bf16(o[et],     pa, vb[cur][0], vb[cur][1]);
                    ptx::mma16816_f32_bf16(o[et + 1], pa, vb[cur][2], vb[cur][3]);
                }
            }
            psum0 += __shfl_xor_sync(0xffffffff, psum0, 1);
            psum0 += __shfl_xor_sync(0xffffffff, psum0, 2);
            psum1 += __shfl_xor_sync(0xffffffff, psum1, 1);
            psum1 += __shfl_xor_sync(0xffffffff, psum1, 2);
            lsum0 += psum0;
            lsum1 += psum1;
        }
        __syncthreads();
    }

    if (i0 < L) {
        const float inv0 = 1.0f / lsum0;
        __nv_bfloat16* dst0 = out + static_cast<size_t>(i0) * nH * DH + h * DH;
        #pragma unroll
        for (int et = 0; et < DH / 8; ++et) {
            *reinterpret_cast<uint32_t*>(dst0 + et * 8 + tig * 2) =
                ptx::pack_bf16x2(o[et][0] * inv0, o[et][1] * inv0);
        }
    }
    if (i1 < L) {
        const float inv1 = 1.0f / lsum1;
        __nv_bfloat16* dst1 = out + static_cast<size_t>(i1) * nH * DH + h * DH;
        #pragma unroll
        for (int et = 0; et < DH / 8; ++et) {
            *reinterpret_cast<uint32_t*>(dst1 + et * 8 + tig * 2) =
                ptx::pack_bf16x2(o[et][2] * inv1, o[et][3] * inv1);
        }
    }
}

template <typename ActT, int DH, bool CAUSAL>
inline void dispatch_flash_attn_bias(const ActT* Q, const ActT* K, const ActT* V,
                                     ActT* out, const FlashAttnParams& p,
                                     cudaStream_t stream) {
    if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
        if (p.bias_mode == AttnBiasMode::None) {
            dim3 grid((p.L + 63) / 64, p.nH);
            flash_attn_tc_bf16_kernel<DH, CAUSAL, AttnBiasMode::None>
                <<<grid, 128, 0, stream>>>(Q, K, V, nullptr, out, p.L, p.nH, p.nKV, p.scale);
            return;
        }
        if (p.bias_mode == AttnBiasMode::ALiBi) {
            dim3 grid((p.L + 63) / 64, p.nH);
            flash_attn_tc_bf16_kernel<DH, CAUSAL, AttnBiasMode::ALiBi>
                <<<grid, 128, 0, stream>>>(Q, K, V, p.alibi_slopes, out, p.L, p.nH, p.nKV, p.scale);
            return;
        }
    }

    dim3 block(32, 16);
    dim3 grid((p.L + 15) / 16, p.nH);
    const auto* rk = static_cast<const ActT*>(p.rel_k);
    switch (p.bias_mode) {
        case AttnBiasMode::None:
            flash_attn_online_kernel<ActT, DH, CAUSAL, AttnBiasMode::None>
                <<<grid, block, 0, stream>>>(
                    Q, K, V, nullptr, nullptr, nullptr, out, p.L, p.nH, p.nKV, p.scale);
            break;
        case AttnBiasMode::ALiBi:
            flash_attn_online_kernel<ActT, DH, CAUSAL, AttnBiasMode::ALiBi>
                <<<grid, block, 0, stream>>>(
                    Q, K, V, p.alibi_slopes, nullptr, nullptr, out, p.L, p.nH, p.nKV, p.scale);
            break;
        case AttnBiasMode::RelPos:
            flash_attn_online_kernel<ActT, DH, CAUSAL, AttnBiasMode::RelPos>
                <<<grid, block, 0, stream>>>(
                    Q, K, V, nullptr, rk, p.rel_q_bias, out, p.L, p.nH, p.nKV, p.scale);
            break;
    }
}

template <typename ActT>
inline void launch_flash_attn(const ActT* Q, const ActT* K, const ActT* V,
                              ActT* out, const FlashAttnParams& p,
                              cudaStream_t stream) {
    if (p.L <= 0) return;
    if (p.dh == 64) {
        if (p.causal) dispatch_flash_attn_bias<ActT, 64, true>(Q, K, V, out, p, stream);
        else dispatch_flash_attn_bias<ActT, 64, false>(Q, K, V, out, p, stream);
    } else if (p.dh == 128) {
        if (p.causal) dispatch_flash_attn_bias<ActT, 128, true>(Q, K, V, out, p, stream);
        else dispatch_flash_attn_bias<ActT, 128, false>(Q, K, V, out, p, stream);
    } else {
        throw std::runtime_error("launch_flash_attn: unsupported head_dim " + std::to_string(p.dh));
    }
}

}  // namespace ops
}  // namespace vdna
