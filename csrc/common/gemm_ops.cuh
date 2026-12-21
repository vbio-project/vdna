#pragma once

#include "cuda_utils.cuh"

#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace vdna {

// ============================================================================
// Conversion & Bias Helpers
// ============================================================================

__global__ inline void cast_f32_to_bf16_kernel(const float* __restrict__ src,
                                               __nv_bfloat16* __restrict__ dst,
                                               size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __float2bfloat16_rn(src[idx]);
}

__global__ inline void cast_bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src,
                                               float* __restrict__ dst,
                                               size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __bfloat162float(src[idx]);
}

inline void launch_cast_f32_to_bf16(const float* src, __nv_bfloat16* dst,
                                    size_t n, cudaStream_t stream) {
    if (n == 0) return;
    cast_f32_to_bf16_kernel<<<(n + 255) / 256, 256, 0, stream>>>(src, dst, n);
}

inline void launch_cast_bf16_to_f32(const __nv_bfloat16* src, float* dst,
                                    size_t n, cudaStream_t stream) {
    if (n == 0) return;
    cast_bf16_to_f32_kernel<<<(n + 255) / 256, 256, 0, stream>>>(src, dst, n);
}

__global__ inline void add_bias_bf16_bf16_kernel(__nv_bfloat16* __restrict__ Y,
                                                 const __nv_bfloat16* __restrict__ bias,
                                                 size_t M, int N) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = M * static_cast<size_t>(N);
    if (idx < total) {
        Y[idx] = __float2bfloat16_rn(__bfloat162float(Y[idx]) + __bfloat162float(bias[idx % N]));
    }
}

__global__ inline void add_bias_f32_bf16_kernel(float* __restrict__ Y,
                                                const __nv_bfloat16* __restrict__ bias,
                                                size_t M, int N) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = M * static_cast<size_t>(N);
    if (idx < total) {
        Y[idx] += __bfloat162float(bias[idx % N]);
    }
}

// Quantize BF16 [M, K] -> padded FP8 E4M3 [M_pad, K] using static dequantization scale:
//   xq = clamp(x / input_scale, -448, 448) -> e4m3fn
__global__ inline void quantize_bf16_to_fp8_padded_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_fp8_e4m3* __restrict__ dst,
    const float* __restrict__ d_input_scale,
    int M, int M_pad, int K) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(M_pad) * K;
    if (idx >= total) return;
    int r = static_cast<int>(idx / K);
    if (r >= M) {
        dst[idx] = __nv_fp8_e4m3(0.0f);
        return;
    }
    float scale = d_input_scale[0];
    float v = (scale > 0.0f) ? (__bfloat162float(src[idx]) / scale) : 0.0f;
    v = fminf(fmaxf(v, -448.0f), 448.0f);
    dst[idx] = __nv_fp8_e4m3(v);
}

__global__ inline void quantize_f32_to_fp8_padded_kernel(
    const float* __restrict__ src,
    __nv_fp8_e4m3* __restrict__ dst,
    const float* __restrict__ d_input_scale,
    int M, int M_pad, int K) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(M_pad) * K;
    if (idx >= total) return;
    int r = static_cast<int>(idx / K);
    if (r >= M) {
        dst[idx] = __nv_fp8_e4m3(0.0f);
        return;
    }
    float scale = d_input_scale[0];
    float v = (scale > 0.0f) ? (src[idx] / scale) : 0.0f;
    v = fminf(fmaxf(v, -448.0f), 448.0f);
    dst[idx] = __nv_fp8_e4m3(v);
}

__global__ inline void dequant_fp8_to_bf16_kernel(
    const __nv_fp8_e4m3* __restrict__ src,
    const float* __restrict__ d_weight_scale,
    __nv_bfloat16* __restrict__ dst,
    size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2bfloat16_rn(static_cast<float>(src[idx]) * d_weight_scale[0]);
    }
}

__global__ inline void dequant_fp8_to_f32_kernel(
    const __nv_fp8_e4m3* __restrict__ src,
    const float* __restrict__ d_weight_scale,
    float* __restrict__ dst,
    size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = static_cast<float>(src[idx]) * d_weight_scale[0];
    }
}

// Fused M=1 FP8-weight GEMV (1 byte/weight HBM traffic, zero scratch dequant buffer):
//   y[n] = (sum_k float(W_fp8[n, k]) * float(x[k])) * weight_scale[0]
// One warp (32 threads) per output row n; alignment-checked 4B/16B vectorized loads.
template <typename ActT>
__global__ void gemv_fp8_dequant_kernel(
    const ActT* __restrict__ x,               // [K]
    const __nv_fp8_e4m3* __restrict__ W_fp8,  // [N, K]
    const float* __restrict__ d_weight_scale, // [1]
    ActT* __restrict__ y,                     // [N]
    int N, int K) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= N) return;

    const __nv_fp8_e4m3* wrow = W_fp8 + static_cast<size_t>(warp_id) * K;
    bool aligned4 = ((reinterpret_cast<uintptr_t>(wrow) & 3u) == 0);
    float acc = 0.0f;

    auto read_x = [&](int kk) -> float {
        if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
            return __bfloat162float(x[kk]);
        } else {
            return x[kk];
        }
    };

    if (aligned4) {
        for (int k = lane * 4; k < K; k += 128) {
            if (k + 3 < K) {
                uint32_t packed = *reinterpret_cast<const uint32_t*>(wrow + k);
                __nv_fp8_e4m3 w0, w1, w2, w3;
                w0.__x = static_cast<uint8_t>(packed & 0xFFu);
                w1.__x = static_cast<uint8_t>((packed >> 8) & 0xFFu);
                w2.__x = static_cast<uint8_t>((packed >> 16) & 0xFFu);
                w3.__x = static_cast<uint8_t>((packed >> 24) & 0xFFu);
                acc += static_cast<float>(w0) * read_x(k) +
                       static_cast<float>(w1) * read_x(k + 1) +
                       static_cast<float>(w2) * read_x(k + 2) +
                       static_cast<float>(w3) * read_x(k + 3);
            } else {
                for (int kk = k; kk < K; ++kk) {
                    acc += static_cast<float>(wrow[kk]) * read_x(kk);
                }
            }
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            acc += static_cast<float>(wrow[k]) * read_x(k);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, off);
    }
    if (lane == 0) {
        float val = acc * d_weight_scale[0];
        if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
            y[warp_id] = __float2bfloat16_rn(val);
        } else {
            y[warp_id] = val;
        }
    }
}

// ============================================================================
// Exact Software Model of Hopper FP8 "Fast Accumulation" GEMM
// Matches evo2_flash/fp8_emul.py bit-for-bit:
//   - Groups of 32 consecutive k (ascending)
//   - Alignment exponent e = max(max_k(floor(log2|a_k|) + floor(log2|b_k|)), floor(log2|acc|))
//   - 13 fraction bits, truncation toward zero, accumulator renormalized to 13 bits
//   - Final epilogue: out = acc * input_scale * weight_scale
// ============================================================================

__device__ __forceinline__ int fp8_exp_floor(float x) {
    if (x == 0.0f) return -100000;
    uint32_t bits = __float_as_uint(x);
    return static_cast<int>((bits >> 23) & 0xFFu) - 127;
}

__device__ __forceinline__ float fp8_pow2(int e) {
    if (e < -126) e = -126;
    if (e > 127) e = 127;
    uint32_t bits = static_cast<uint32_t>(e + 127) << 23;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float fp8_trunc_to_ulp(float x, float inv_ulp, float ulp) {
    // trunc(x / ulp) * ulp, exact in fp32 for all aligned E4M3 group sums
    return truncf(x * inv_ulp) * ulp;
}

// One thread computes one output element (row m, col n) of C[M, N] = X_q[M, K] @ W_q[N, K]^T.
// Uses shared-memory tiling over K in chunks of 32 so global bandwidth stays coalesced.
template <typename OutT>
__global__ void hopper_fast_accum_fp8_gemm_kernel(
    const __nv_fp8_e4m3* __restrict__ X_q,   // [M, K]
    const __nv_fp8_e4m3* __restrict__ W_q,   // [N, K]
    const float* __restrict__ d_input_scale,
    const float* __restrict__ d_weight_scale,
    OutT* __restrict__ Y,                    // [M, N]
    int M, int N, int K) {
    constexpr int BM = 16;
    constexpr int BN = 16;
    constexpr int G = 32;
    constexpr int F = 13;

    __shared__ float sX[BM][G];
    __shared__ float sW[BN][G];
    __shared__ int sEx[BM][G];
    __shared__ int sEw[BN][G];

    int tx = threadIdx.x;  // 0..15 -> col within tile
    int ty = threadIdx.y;  // 0..15 -> row within tile
    // Put M on blockIdx.x (limit 2^31-1) so 1M-token sequences never exceed grid.y=65535!
    int row = blockIdx.x * BM + ty;
    int col = blockIdx.y * BN + tx;

    float acc = 0.0f;

    for (int k0 = 0; k0 < K; k0 += G) {
        // Cooperatively load BM x 32 tile of X_q and BN x 32 tile of W_q (2 elems per thread)
        for (int s = 0; s < 2; ++s) {
            int kk = tx + s * 16;
            int g_k = k0 + kk;
            float xv = (row < M && g_k < K) ? static_cast<float>(X_q[static_cast<size_t>(row) * K + g_k]) : 0.0f;
            sX[ty][kk] = xv;
            sEx[ty][kk] = fp8_exp_floor(xv);

            int w_col = blockIdx.y * BN + ty;
            float wv = (w_col < N && g_k < K) ? static_cast<float>(W_q[static_cast<size_t>(w_col) * K + g_k]) : 0.0f;
            sW[ty][kk] = wv;
            sEw[ty][kk] = fp8_exp_floor(wv);
        }
        __syncthreads();

        if (row < M && col < N) {
            int emax = fp8_exp_floor(acc);
            #pragma unroll
            for (int kk = 0; kk < G; ++kk) {
                int e = sEx[ty][kk] + sEw[tx][kk];
                if (e > emax) emax = e;
            }
            if (emax > -50000) {
                float ulp = fp8_pow2(emax - F);
                float inv = fp8_pow2(F - emax);
                float s = fp8_trunc_to_ulp(acc, inv, ulp);
                #pragma unroll
                for (int kk = 0; kk < G; ++kk) {
                    float prod = sX[ty][kk] * sW[tx][kk];
                    s += fp8_trunc_to_ulp(prod, inv, ulp);
                }
                if (s == 0.0f) {
                    acc = 0.0f;
                } else {
                    int ea = fp8_exp_floor(s);
                    acc = fp8_trunc_to_ulp(s, fp8_pow2(F - ea), fp8_pow2(ea - F));
                }
            }
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        float val = acc * d_input_scale[0] * d_weight_scale[0];
        if constexpr (std::is_same<OutT, __nv_bfloat16>::value) {
            Y[static_cast<size_t>(row) * N + col] = __float2bfloat16_rn(val);
        } else {
            Y[static_cast<size_t>(row) * N + col] = val;
        }
    }
}

// Gather-scatter subset of columns for 20B hybrid surgery layers
__global__ inline void scatter_cols_bf16_kernel(
    __nv_bfloat16* __restrict__ Y,         // [M, N_full]
    const __nv_bfloat16* __restrict__ sub, // [M, N_sub]
    const int64_t* __restrict__ cols,      // [N_sub]
    int M, int N_full, int N_sub) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(M) * N_sub;
    if (idx < total) {
        int r = static_cast<int>(idx / N_sub);
        int c = static_cast<int>(idx % N_sub);
        Y[static_cast<size_t>(r) * N_full + cols[c]] = sub[idx];
    }
}

// ============================================================================
// Unified cuBLAS / cuBLASLt GEMM Context
// ============================================================================

class GemmContext {
public:
    static constexpr size_t kLtWorkspaceBytes = 32ULL << 20;  // 32 MiB

    GemmContext() = default;
    ~GemmContext() { release(); }

    GemmContext(const GemmContext&) = delete;
    GemmContext& operator=(const GemmContext&) = delete;

    void init(cudaStream_t stream) {
        release();
        stream_ = stream;
        sm_ = get_device_sm();
        CUBLAS_CHECK(cublasCreate(&cublas_));
        CUBLAS_CHECK(cublasSetStream(cublas_, stream_));
        CUBLAS_CHECK(cublasLtCreate(&lt_));
        CUDA_CHECK(cudaMalloc(&d_lt_workspace_, kLtWorkspaceBytes));
    }

    void release() {
        if (d_lt_workspace_) {
            cudaFree(d_lt_workspace_);
            d_lt_workspace_ = nullptr;
        }
        if (lt_) {
            cublasLtDestroy(lt_);
            lt_ = nullptr;
        }
        if (cublas_) {
            cublasDestroy(cublas_);
            cublas_ = nullptr;
        }
    }

    void set_exact_math(bool exact) {
        CUBLAS_CHECK(cublasSetMathMode(
            cublas_, exact ? CUBLAS_PEDANTIC_MATH : CUBLAS_DEFAULT_MATH));
    }

    int sm() const { return sm_; }
    bool has_fp8_tc() const { return sm_ >= 89; }
    cublasHandle_t cublas() const { return cublas_; }
    cublasLtHandle_t lt() const { return lt_; }
    cudaStream_t stream() const { return stream_; }

    // Row-major BF16 GEMM: Y[M, N] = X[M, K] @ W[N, K]^T (+ optional bf16 bias)
    void linear_bf16(const __nv_bfloat16* X, const __nv_bfloat16* W,
                     const __nv_bfloat16* bias, __nv_bfloat16* Y,
                     int M, int N, int K) const {
        if (M <= 0 || N <= 0 || K <= 0) return;
        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(
            cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K, &alpha,
            W, CUDA_R_16BF, K,
            X, CUDA_R_16BF, K,
            &beta,
            Y, CUDA_R_16BF, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        if (bias) {
            size_t total = static_cast<size_t>(M) * N;
            add_bias_bf16_bf16_kernel<<<(total + 255) / 256, 256, 0, stream_>>>(Y, bias, M, N);
        }
    }

    // Row-major BF16 GEMM -> FP32 output (used for LM head logits scoring)
    void linear_bf16_f32out(const __nv_bfloat16* X, const __nv_bfloat16* W,
                            const __nv_bfloat16* bias, float* Y,
                            int M, int N, int K) const {
        if (M <= 0 || N <= 0 || K <= 0) return;
        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(
            cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K, &alpha,
            W, CUDA_R_16BF, K,
            X, CUDA_R_16BF, K,
            &beta,
            Y, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        if (bias) {
            size_t total = static_cast<size_t>(M) * N;
            add_bias_f32_bf16_kernel<<<(total + 255) / 256, 256, 0, stream_>>>(Y, bias, M, N);
        }
    }

    // Row-major strict IEEE FP32 GEMM: Y[M, N] = X[M, K] @ W_bf16[N, K]^T (+ bias)
    // Dequantizes W_bf16 -> FP32 in scratch arena so we never double weight VRAM.
    void linear_f32_from_bf16w(const float* X, const __nv_bfloat16* W_bf16,
                               const __nv_bfloat16* bias, float* Y,
                               int M, int N, int K, DeviceArena& scratch) const {
        if (M <= 0 || N <= 0 || K <= 0) return;
        ArenaScope sc(scratch);
        size_t wn = static_cast<size_t>(N) * K;
        float* W_f32 = scratch.alloc<float>(wn);
        launch_cast_bf16_to_f32(W_bf16, W_f32, wn, stream_);
        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(
            cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K, &alpha,
            W_f32, CUDA_R_32F, K,
            X, CUDA_R_32F, K,
            &beta,
            Y, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
        if (bias) {
            size_t total = static_cast<size_t>(M) * N;
            add_bias_f32_bf16_kernel<<<(total + 255) / 256, 256, 0, stream_>>>(Y, bias, M, N);
        }
    }

    // Native cuBLASLt static per-tensor E4M3 W8A8 GEMM (sm_89+):
    //   X_bf16 [M, K], W_fp8 [N, K], d_input_scale [1], d_weight_scale [1] -> Y_bf16 [M, N]
    void linear_fp8_static_bf16(const __nv_bfloat16* X,
                                const __nv_fp8_e4m3* W_fp8,
                                const float* d_input_scale,
                                const float* d_weight_scale,
                                __nv_bfloat16* Y,
                                int M, int N, int K,
                                DeviceArena& scratch) const {
        if (M <= 0 || N <= 0 || K <= 0) return;
        if (!has_fp8_tc()) {
            throw std::runtime_error("linear_fp8_static_bf16 requires sm_89+ (FP8 Tensor Cores)");
        }
        ArenaScope sc(scratch);
        // cuBLASLt FP8 requires M_pad divisible by 16 for universal heuristic coverage
        int M_pad = (M + 15) & ~15;
        size_t xq_n = static_cast<size_t>(M_pad) * K;
        __nv_fp8_e4m3* X_q = scratch.alloc<__nv_fp8_e4m3>(xq_n);
        quantize_bf16_to_fp8_padded_kernel<<<(xq_n + 255) / 256, 256, 0, stream_>>>(
            X, X_q, d_input_scale, M, M_pad, K);

        __nv_bfloat16* Y_dst = Y;
        if (M_pad != M) {
            Y_dst = scratch.alloc<__nv_bfloat16>(static_cast<size_t>(M_pad) * N);
        }

        struct LtGuard {
            cublasLtMatmulDesc_t op = nullptr;
            cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
            cublasLtMatmulPreference_t pref = nullptr;
            ~LtGuard() noexcept {
                if (pref) cublasLtMatmulPreferenceDestroy(pref);
                if (c) cublasLtMatrixLayoutDestroy(c);
                if (b) cublasLtMatrixLayoutDestroy(b);
                if (a) cublasLtMatrixLayoutDestroy(a);
                if (op) cublasLtMatmulDescDestroy(op);
            }
        } lg;

        CUBLAS_CHECK(cublasLtMatmulDescCreate(&lg.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t trans_a = CUBLAS_OP_T;
        cublasOperation_t trans_b = CUBLAS_OP_N;
        int8_t fast_accum = 1;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            lg.op, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            lg.op, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            lg.op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            lg.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_weight_scale, sizeof(d_weight_scale)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            lg.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_input_scale, sizeof(d_input_scale)));

        // Column-major view: A = W_fp8[K, N] (T -> [N, K]), B = X_q[K, M_pad], C = Y[N, M_pad]
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lg.a, CUDA_R_8F_E4M3, K, N, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lg.b, CUDA_R_8F_E4M3, K, M_pad, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lg.c, CUDA_R_16BF, N, M_pad, N));

        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&lg.pref));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            lg.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            &kLtWorkspaceBytes, sizeof(kLtWorkspaceBytes)));

        cublasLtMatmulHeuristicResult_t heuristic{};
        int returned = 0;
        CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
            lt_, lg.op, lg.a, lg.b, lg.c, lg.c, lg.pref, 1, &heuristic, &returned));
        if (returned == 0) {
            throw std::runtime_error("cuBLASLt found no FP8 E4M3 heuristic for shape (" +
                                     std::to_string(M_pad) + "," + std::to_string(N) + "," +
                                     std::to_string(K) + ")");
        }

        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasLtMatmul(
            lt_, lg.op, &alpha,
            W_fp8, lg.a,
            X_q, lg.b,
            &beta,
            Y_dst, lg.c,
            Y_dst, lg.c,
            &heuristic.algo, d_lt_workspace_, kLtWorkspaceBytes, stream_));

        if (M_pad != M) {
            CUDA_CHECK(cudaMemcpyAsync(
                Y, Y_dst, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_));
        }
    }

    // Software-emulated Hopper fast-accum FP8 GEMM (runs on ANY GPU including sm_80 A100)
    void linear_fp8_emul_bf16(const __nv_bfloat16* X,
                              const __nv_fp8_e4m3* W_fp8,
                              const float* d_input_scale,
                              const float* d_weight_scale,
                              __nv_bfloat16* Y,
                              int M, int N, int K,
                              DeviceArena& scratch) const {
        if (M <= 0 || N <= 0 || K <= 0) return;
        ArenaScope sc(scratch);
        size_t xq_n = static_cast<size_t>(M) * K;
        __nv_fp8_e4m3* X_q = scratch.alloc<__nv_fp8_e4m3>(xq_n);
        quantize_bf16_to_fp8_padded_kernel<<<(xq_n + 255) / 256, 256, 0, stream_>>>(
            X, X_q, d_input_scale, M, M, K);
        dim3 block(16, 16);
        dim3 grid((M + 15) / 16, (N + 15) / 16);
        hopper_fast_accum_fp8_gemm_kernel<__nv_bfloat16><<<grid, block, 0, stream_>>>(
            X_q, W_fp8, d_input_scale, d_weight_scale, Y, M, N, K);
    }

    void linear_fp8_emul_f32(const float* X,
                             const __nv_fp8_e4m3* W_fp8,
                             const float* d_input_scale,
                             const float* d_weight_scale,
                             float* Y,
                             int M, int N, int K,
                             DeviceArena& scratch) const {
        if (M <= 0 || N <= 0 || K <= 0) return;
        ArenaScope sc(scratch);
        size_t xq_n = static_cast<size_t>(M) * K;
        __nv_fp8_e4m3* X_q = scratch.alloc<__nv_fp8_e4m3>(xq_n);
        quantize_f32_to_fp8_padded_kernel<<<(xq_n + 255) / 256, 256, 0, stream_>>>(
            X, X_q, d_input_scale, M, M, K);
        dim3 block(16, 16);
        dim3 grid((M + 15) / 16, (N + 15) / 16);
        hopper_fast_accum_fp8_gemm_kernel<float><<<grid, block, 0, stream_>>>(
            X_q, W_fp8, d_input_scale, d_weight_scale, Y, M, N, K);
    }

    // Dequantize E4M3 weight to BF16/FP32 and run standard GEMM (for sm_80 surgery layers > 0)
    // Uses zero-scratch fused FP8 GEMV for M=1 decode (6x less HBM traffic, CUDA-Graph safe!).
    void linear_fp8_dequant_bf16(const __nv_bfloat16* X,
                                 const __nv_fp8_e4m3* W_fp8,
                                 const float* d_weight_scale,
                                 __nv_bfloat16* Y,
                                 int M, int N, int K,
                                 DeviceArena& scratch) const {
        if (M <= 0 || N <= 0 || K <= 0) return;
        if (M == 1) {
            int warps_per_block = 8;
            int threads = warps_per_block * 32;
            int blocks = (N + warps_per_block - 1) / warps_per_block;
            gemv_fp8_dequant_kernel<__nv_bfloat16><<<blocks, threads, 0, stream_>>>(
                X, W_fp8, d_weight_scale, Y, N, K);
            return;
        }
        ArenaScope sc(scratch);
        size_t wn = static_cast<size_t>(N) * K;
        __nv_bfloat16* W_bf16 = scratch.alloc<__nv_bfloat16>(wn);
        dequant_fp8_to_bf16_kernel<<<(wn + 255) / 256, 256, 0, stream_>>>(
            W_fp8, d_weight_scale, W_bf16, wn);
        linear_bf16(X, W_bf16, nullptr, Y, M, N, K);
    }

    void linear_fp8_dequant_f32(const float* X,
                                const __nv_fp8_e4m3* W_fp8,
                                const float* d_weight_scale,
                                float* Y,
                                int M, int N, int K,
                                DeviceArena& scratch) const {
        if (M <= 0 || N <= 0 || K <= 0) return;
        if (M == 1) {
            int warps_per_block = 8;
            int threads = warps_per_block * 32;
            int blocks = (N + warps_per_block - 1) / warps_per_block;
            gemv_fp8_dequant_kernel<float><<<blocks, threads, 0, stream_>>>(
                X, W_fp8, d_weight_scale, Y, N, K);
            return;
        }
        ArenaScope sc(scratch);
        size_t wn = static_cast<size_t>(N) * K;
        float* W_f32 = scratch.alloc<float>(wn);
        dequant_fp8_to_f32_kernel<<<(wn + 255) / 256, 256, 0, stream_>>>(
            W_fp8, d_weight_scale, W_f32, wn);
        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(
            cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K, &alpha,
            W_f32, CUDA_R_32F, K,
            X, CUDA_R_32F, K,
            &beta,
            Y, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
    }

private:
    cudaStream_t stream_ = nullptr;
    cublasHandle_t cublas_ = nullptr;
    cublasLtHandle_t lt_ = nullptr;
    void* d_lt_workspace_ = nullptr;
    int sm_ = 0;
};

}  // namespace vdna
