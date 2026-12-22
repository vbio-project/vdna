#pragma once

#include "cuda_utils.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace vdna {
namespace ops {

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

__device__ __forceinline__ float gelu_exact_f32(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

__device__ __forceinline__ float gelu_tanh_f32(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

// ============================================================================
// Standard LayerNorm (+ optional fused residual add), FP32 statistics
// Used by DNABERT-2, Enformer, and Borzoi Transformer blocks.
// ============================================================================

template <typename ActT>
__global__ void layernorm_kernel(
    const ActT* __restrict__ x,               // [rows, C]
    const ActT* __restrict__ residual,        // [rows, C] or nullptr
    const __nv_bfloat16* __restrict__ weight, // [C]
    const __nv_bfloat16* __restrict__ bias,   // [C] or nullptr
    ActT* __restrict__ out_norm,              // [rows, C]
    ActT* __restrict__ out_res,               // [rows, C] or nullptr
    int rows, int C, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;

    const ActT* xr = x + static_cast<size_t>(r) * C;
    const ActT* rr = residual ? (residual + static_cast<size_t>(r) * C) : nullptr;
    ActT* yr = out_norm + static_cast<size_t>(r) * C;
    ActT* sr = out_res ? (out_res + static_cast<size_t>(r) * C) : nullptr;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        float v = to_f32(xr[i]);
        if (rr) {
            v = to_f32(from_f32<ActT>(v + to_f32(rr[i])));
            if (sr) sr[i] = from_f32<ActT>(v);
        }
        sum += v;
    }

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffff, tot, off);
        if (lane == 0) smem[0] = tot / static_cast<float>(C);
    }
    __syncthreads();
    float mean = smem[0];

    float var = 0.0f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        float v = (rr && sr) ? to_f32(sr[i]) : (rr ? (to_f32(xr[i]) + to_f32(rr[i])) : to_f32(xr[i]));
        float d = v - mean;
        var += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) var += __shfl_down_sync(0xffffffff, var, off);
    if (lane == 0) smem[wid] = var;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffff, tot, off);
        if (lane == 0) smem[0] = rsqrtf(tot / static_cast<float>(C) + eps);
    }
    __syncthreads();
    float inv_std = smem[0];

    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        float v = (rr && sr) ? to_f32(sr[i]) : (rr ? (to_f32(xr[i]) + to_f32(rr[i])) : to_f32(xr[i]));
        float n = (v - mean) * inv_std;
        float w = __bfloat162float(weight[i]);
        float b = bias ? __bfloat162float(bias[i]) : 0.0f;
        yr[i] = from_f32<ActT>(n * w + b);
    }
}

template <typename ActT>
inline void launch_layernorm(const ActT* x, const ActT* residual,
                             const __nv_bfloat16* weight, const __nv_bfloat16* bias,
                             ActT* out_norm, ActT* out_res,
                             int rows, int C, float eps, cudaStream_t stream) {
    if (rows <= 0) return;
    int threads = (C >= 2048) ? 512 : 256;
    layernorm_kernel<ActT><<<rows, threads, 0, stream>>>(
        x, residual, weight, bias, out_norm, out_res, rows, C, eps);
}

// ============================================================================
// Gated MLP Activation In-Place (GeGLU / SwiGLU / Bilinear)
// ============================================================================

enum class GateAct : uint8_t {
    Bilinear = 0,
    GeGLU = 1,
    SwiGLU = 2,
};

template <typename ActT, GateAct ACT>
__global__ void gated_mlp_inplace_kernel(
    ActT* __restrict__ z1_inout,
    const ActT* __restrict__ z2,
    size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float a = to_f32(z1_inout[idx]);
    if constexpr (ACT == GateAct::GeGLU) {
        a = to_f32(from_f32<ActT>(gelu_exact_f32(a)));
    } else if constexpr (ACT == GateAct::SwiGLU) {
        a = to_f32(from_f32<ActT>(silu_f32(a)));
    }
    float b = to_f32(z2[idx]);
    z1_inout[idx] = from_f32<ActT>(a * b);
}

template <typename ActT, GateAct ACT>
inline void launch_gated_mlp_inplace(ActT* z1_inout, const ActT* z2,
                                     size_t n, cudaStream_t stream) {
    if (n == 0) return;
    gated_mlp_inplace_kernel<ActT, ACT><<<(n + 255) / 256, 256, 0, stream>>>(z1_inout, z2, n);
}

}  // namespace ops
}  // namespace vdna
