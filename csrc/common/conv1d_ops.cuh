#pragma once

#include "cuda_utils.cuh"
#include "norm_ops.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace vdna {
namespace ops {

// Shared 1D Convolution, Pooling, and U-Net Upsampling Primitives.
// Targets Enformer (196 kb Conv1D + AttentionPool) and Borzoi (524 kb U-Net Conv1D + MaxPool + Upsample).
// Convention:
//   - Sequence-major layout `[L, C]` so pointwise (`K=1`) convs map 1:1 to cuBLAS GEMM
//     and Transformer layers operate with zero transpose!
//   - All BatchNorm layers are folded offline into `(W, b)` during `.cudw` packing.

// ============================================================================
// 1. Same-Padded 1D Convolution (BN-folded) + Optional Fused GELU & Residual
//    Input:  x[L, C_in], weight[C_out, K, C_in] (BF16), bias[C_out] (BF16 or nullptr)
//    Output: y[L, C_out]
//    Note: Reference / small-K kernel; wide channels (C >= 128) will plug into
//    implicit-GEMM / tiled Tensor Core specialization in Phase 3B.
// ============================================================================

template <typename ActT, bool FUSE_GELU>
__global__ void conv1d_same_kernel(
    const ActT* __restrict__ x,               // [L, C_in]
    const __nv_bfloat16* __restrict__ weight, // [C_out, K, C_in]
    const __nv_bfloat16* __restrict__ bias,   // [C_out] or nullptr
    const ActT* __restrict__ residual,        // [L, C_out] or nullptr
    ActT* __restrict__ y,                     // [L, C_out]
    int L, int C_in, int C_out, int K) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * C_out;
    if (idx >= total) return;

    int t = static_cast<int>(idx / C_out);
    int co = static_cast<int>(idx % C_out);
    int pad = K / 2;

    float acc = bias ? __bfloat162float(bias[co]) : 0.0f;
    const __nv_bfloat16* w_co = weight + static_cast<size_t>(co) * K * C_in;
    for (int k = 0; k < K; ++k) {
        int src_t = t + k - pad;
        if (src_t < 0 || src_t >= L) continue;
        const ActT* xr = x + static_cast<size_t>(src_t) * C_in;
        const __nv_bfloat16* wk = w_co + static_cast<size_t>(k) * C_in;
        for (int ci = 0; ci < C_in; ++ci) {
            acc += to_f32(xr[ci]) * __bfloat162float(wk[ci]);
        }
    }
    if constexpr (FUSE_GELU) {
        acc = gelu_exact_f32(acc);
    }
    if (residual) {
        acc += to_f32(residual[idx]);
    }
    y[idx] = from_f32<ActT>(acc);
}

template <typename ActT, bool FUSE_GELU = false>
inline void launch_conv1d_same(const ActT* x, const __nv_bfloat16* weight,
                               const __nv_bfloat16* bias, const ActT* residual,
                               ActT* y, int L, int C_in, int C_out, int K,
                               cudaStream_t stream) {
    size_t total = static_cast<size_t>(L) * C_out;
    if (total == 0) return;
    conv1d_same_kernel<ActT, FUSE_GELU><<<(total + 255) / 256, 256, 0, stream>>>(
        x, weight, bias, residual, y, L, C_in, C_out, K);
}

// ============================================================================
// 2. 2x MaxPool1D (Borzoi U-Net Encoder): [L, C] -> [L/2, C]
// ============================================================================

template <typename ActT>
__global__ void maxpool1d_2x_kernel(
    const ActT* __restrict__ x, // [L, C]
    ActT* __restrict__ y,       // [L/2, C]
    int L_out, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L_out) * C;
    if (idx >= total) return;
    int t = static_cast<int>(idx / C);
    int c = static_cast<int>(idx % C);
    float a = to_f32(x[static_cast<size_t>(2 * t) * C + c]);
    float b = to_f32(x[static_cast<size_t>(2 * t + 1) * C + c]);
    y[idx] = from_f32<ActT>(fmaxf(a, b));
}

template <typename ActT>
inline void launch_maxpool1d_2x(const ActT* x, ActT* y, int L_in, int C, cudaStream_t stream) {
    int L_out = L_in / 2;
    size_t total = static_cast<size_t>(L_out) * C;
    if (total == 0) return;
    maxpool1d_2x_kernel<ActT><<<(total + 255) / 256, 256, 0, stream>>>(x, y, L_out, C);
}

// ============================================================================
// 3. 2x Diagonal AttentionPool1D (Enformer ConvTower): [L, C] -> [L/2, C]
//    Computes per-channel softmax over each adjacent pair (2t, 2t+1):
//      w = softmax([a * s_c, b * s_c])
//      y[t, c] = w0 * a + w1 * b
//    (Full C x C AttentionPool uses a pointwise cuBLAS GEMM for logits + pair softmax.)
// ============================================================================

template <typename ActT>
__global__ void attnpool1d_2x_from_logits_kernel(
    const ActT* __restrict__ x,      // [L, C]
    const ActT* __restrict__ logits, // [L, C] (already projected by W_pool)
    ActT* __restrict__ y,            // [L/2, C]
    int L_out, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L_out) * C;
    if (idx >= total) return;
    int t = static_cast<int>(idx / C);
    int c = static_cast<int>(idx % C);
    size_t i0 = static_cast<size_t>(2 * t) * C + c;
    size_t i1 = static_cast<size_t>(2 * t + 1) * C + c;
    float l0 = to_f32(logits[i0]);
    float l1 = to_f32(logits[i1]);
    float m = fmaxf(l0, l1);
    float e0 = expf(l0 - m);
    float e1 = expf(l1 - m);
    float inv = 1.0f / (e0 + e1);
    float val = (e0 * to_f32(x[i0]) + e1 * to_f32(x[i1])) * inv;
    y[idx] = from_f32<ActT>(val);
}

template <typename ActT>
inline void launch_attnpool1d_2x(const ActT* x, const ActT* logits, ActT* y,
                                 int L_in, int C, cudaStream_t stream) {
    int L_out = L_in / 2;
    size_t total = static_cast<size_t>(L_out) * C;
    if (total == 0) return;
    attnpool1d_2x_from_logits_kernel<ActT><<<(total + 255) / 256, 256, 0, stream>>>(
        x, logits, y, L_out, C);
}

// ============================================================================
// 4. 2x Nearest Upsample + Skip Connection Add + Optional GELU (Borzoi U-Net Decoder)
//    x_low[L/2, C] upsampled 2x -> + skip[L, C] -> y[L, C]
// ============================================================================

template <typename ActT, bool FUSE_GELU>
__global__ void unet_upsample2x_skip_add_kernel(
    const ActT* __restrict__ x_low, // [L_out / 2, C]
    const ActT* __restrict__ skip,  // [L_out, C] or nullptr
    ActT* __restrict__ y,           // [L_out, C]
    int L_out, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L_out) * C;
    if (idx >= total) return;
    int t = static_cast<int>(idx / C);
    int c = static_cast<int>(idx % C);
    float v = to_f32(x_low[static_cast<size_t>(t >> 1) * C + c]);
    if (skip) v += to_f32(skip[idx]);
    if constexpr (FUSE_GELU) v = gelu_exact_f32(v);
    y[idx] = from_f32<ActT>(v);
}

template <typename ActT, bool FUSE_GELU = false>
inline void launch_unet_upsample2x_skip_add(const ActT* x_low, const ActT* skip,
                                            ActT* y, int L_out, int C,
                                            cudaStream_t stream) {
    size_t total = static_cast<size_t>(L_out) * C;
    if (total == 0) return;
    unet_upsample2x_skip_add_kernel<ActT, FUSE_GELU><<<(total + 255) / 256, 256, 0, stream>>>(
        x_low, skip, y, L_out, C);
}

}  // namespace ops
}  // namespace vdna
