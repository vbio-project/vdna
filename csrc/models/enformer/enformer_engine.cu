#include "enformer_engine.cuh"
#include "conv1d_ops.cuh"
#include "norm_ops.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <unordered_set>

namespace vdna {
namespace enformer {

namespace {

using vdna::ops::from_f32;
using vdna::ops::to_f32;

__device__ __forceinline__ float quick_gelu_f32(float x) {
    return x / (1.0f + expf(-1.702f * x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// ============================================================================
// 1. Direct ASCII DNA -> Stem K=15 Im2Col Matrix [L_bp, 64]
//    Each row t holds the 15-bp window [t - 7 .. t + 7] encoded as 4-channel ACGT
//    one-hot (60 floats) + 4 trailing zeros for 16-byte Tensor Core alignment.
// ============================================================================

template <typename ActT>
__global__ void dna_stem_im2col_k15_kernel(
    const uint8_t* __restrict__ seq,  // [L_bp]
    ActT* __restrict__ out,           // [L_bp, 64]
    int L_bp) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= L_bp) return;

    ActT* row = out + static_cast<size_t>(t) * 64;
    ActT z = from_f32<ActT>(0.0f);
    ActT one = from_f32<ActT>(1.0f);
    ActT qtr = from_f32<ActT>(0.25f);

    #pragma unroll
    for (int k = 0; k < 15; ++k) {
        int src = t + k - 7;
        ActT a = z, c = z, g = z, tt = z;
        if (src >= 0 && src < L_bp) {
            uint8_t ch = seq[src];
            if (ch == 'A' || ch == 'a') a = one;
            else if (ch == 'C' || ch == 'c') c = one;
            else if (ch == 'G' || ch == 'g') g = one;
            else if (ch == 'T' || ch == 't') tt = one;
            else if (ch == '.') { a = qtr; c = qtr; g = qtr; tt = qtr; }
        }
        row[k * 4 + 0] = a;
        row[k * 4 + 1] = c;
        row[k * 4 + 2] = g;
        row[k * 4 + 3] = tt;
    }
    row[60] = z;
    row[61] = z;
    row[62] = z;
    row[63] = z;
}

// ============================================================================
// 2. Fused Folded-BatchNorm + QuickGELU (with optional zero-padding rows top/bottom)
//    out[pad + t, c] = quick_gelu(x[t, c] * bn_scale[c] + bn_shift[c])
//    out[0..pad-1, :] = 0, out[pad+L..L+2*pad-1, :] = 0
// ============================================================================

template <typename ActT>
__global__ void bn_quick_gelu_padded_kernel(
    const ActT* __restrict__ x,          // [L, C]
    const float* __restrict__ bn_scale,  // [C]
    const float* __restrict__ bn_shift,  // [C]
    ActT* __restrict__ out,              // [L + 2*pad, C]
    int L, int C, int pad) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int L_tot = L + 2 * pad;
    size_t total = static_cast<size_t>(L_tot) * C;
    if (idx >= total) return;

    int row = static_cast<int>(idx / C);
    int c = static_cast<int>(idx % C);
    int src_row = row - pad;
    if (src_row < 0 || src_row >= L) {
        out[idx] = from_f32<ActT>(0.0f);
        return;
    }
    float v = to_f32(x[static_cast<size_t>(src_row) * C + c]);
    float u = v * bn_scale[c] + bn_shift[c];
    out[idx] = from_f32<ActT>(quick_gelu_f32(u));
}

// Cast FP32 accumulator + BF16 bias -> ActT (optionally apply QuickGELU or ReLU)
template <typename ActT, int ACT_MODE>
__global__ void f32_add_bias_act_cast_kernel(
    const float* __restrict__ src,           // [L, C]
    const __nv_bfloat16* __restrict__ bias,  // [C] or nullptr
    ActT* __restrict__ dst,                  // [L, C]
    int L, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * C;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    float v = src[idx] + (bias ? __bfloat162float(bias[c]) : 0.0f);
    if constexpr (ACT_MODE == 1) {
        v = quick_gelu_f32(v);
    } else if constexpr (ACT_MODE == 2) {
        v = (v > 0.0f) ? v : 0.0f;
    } else if constexpr (ACT_MODE == 3) {
        v = softplus_f32(v);
    }
    dst[idx] = from_f32<ActT>(v);
}

// Add bias + ReLU in-place
template <typename ActT>
__global__ void add_bias_relu_inplace_kernel(
    ActT* __restrict__ x,                    // [L, C]
    const __nv_bfloat16* __restrict__ bias,  // [C]
    int L, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * C;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    float v = to_f32(x[idx]) + __bfloat162float(bias[c]);
    x[idx] = from_f32<ActT>((v > 0.0f) ? v : 0.0f);
}

// Mean-pool [L, C] -> [C] in FP32 on GPU (avoids copying [L, C] to host when !return_embeddings)
template <typename ActT>
__global__ void mean_pool_rows_kernel(
    const ActT* __restrict__ x,  // [L, C]
    float* __restrict__ out,     // [C]
    int L, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float sum = 0.0f;
    for (int t = 0; t < L; ++t) {
        sum += to_f32(x[static_cast<size_t>(t) * C + c]);
    }
    out[c] = sum / static_cast<float>(L);
}

// Add bias + QuickGELU in-place
template <typename ActT>
__global__ void add_bias_quick_gelu_inplace_kernel(
    ActT* __restrict__ x,                    // [L, C]
    const __nv_bfloat16* __restrict__ bias,  // [C]
    int L, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * C;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    float v = to_f32(x[idx]) + __bfloat162float(bias[c]);
    x[idx] = from_f32<ActT>(quick_gelu_f32(v));
}

// AttentionPool1D 2x handling both even and odd L (pads last element with -inf mask if odd)
template <typename ActT>
__global__ void attnpool1d_2x_safe_kernel(
    const ActT* __restrict__ x,       // [L_in, C]
    const ActT* __restrict__ logits,  // [L_in, C]
    ActT* __restrict__ y,             // [L_out, C] where L_out = (L_in + 1) / 2
    int L_in, int L_out, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L_out) * C;
    if (idx >= total) return;
    int t = static_cast<int>(idx / C);
    int c = static_cast<int>(idx % C);
    int p0 = 2 * t;
    int p1 = p0 + 1;
    size_t i0 = static_cast<size_t>(p0) * C + c;
    if (p1 >= L_in) {
        y[idx] = x[i0];
        return;
    }
    size_t i1 = static_cast<size_t>(p1) * C + c;
    float l0 = to_f32(logits[i0]);
    float l1 = to_f32(logits[i1]);
    float m = fmaxf(l0, l1);
    float e0 = expf(l0 - m);
    float e1 = expf(l1 - m);
    float inv = 1.0f / (e0 + e1);
    float val = (e0 * to_f32(x[i0]) + e1 * to_f32(x[i1])) * inv;
    y[idx] = from_f32<ActT>(val);
}

// ============================================================================
// 3. RelPos Attention Kernels (Transpose, Scale+Bias, Fused RelShift+Softmax)
// ============================================================================

// Split & transpose Q [L, H*d_qk] -> Q_c[H, L, d_qk] and Q_p[H, L, d_qk]:
//   q_scaled = Q * scale
//   Q_c = q_scaled + rel_content_bias[h, d]
//   Q_p = q_scaled + rel_pos_bias[h, d]
template <typename ActT>
__global__ void prep_relpos_q_kernel(
    const ActT* __restrict__ Q,             // [L, H * d_qk]
    const float* __restrict__ r_content,    // [H, d_qk]
    const float* __restrict__ r_pos,        // [H, d_qk]
    ActT* __restrict__ Q_c,                 // [H, L, d_qk]
    ActT* __restrict__ Q_p,                 // [H, L, d_qk]
    int L, int H, int d_qk, float scale) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * H * d_qk;
    if (idx >= total) return;
    int d = static_cast<int>(idx % d_qk);
    int tmp = static_cast<int>(idx / d_qk);
    int h = tmp % H;
    int i = tmp / H;

    float qv = to_f32(Q[idx]) * scale;
    int bidx = h * d_qk + d;
    size_t dst = (static_cast<size_t>(h) * L + i) * d_qk + d;
    Q_c[dst] = from_f32<ActT>(qv + r_content[bidx]);
    Q_p[dst] = from_f32<ActT>(qv + r_pos[bidx]);
}

// Transpose [N, H, D] -> [H, N, D]
template <typename ActT>
__global__ void transpose_nhd_to_hnd_kernel(
    const ActT* __restrict__ src,  // [N, H * D]
    ActT* __restrict__ dst,        // [H, N, D]
    int N, int H, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * H * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    int tmp = static_cast<int>(idx / D);
    int h = tmp % H;
    int n = tmp / H;
    dst[(static_cast<size_t>(h) * N + n) * D + d] = src[idx];
}

// Transpose [H, N, D] -> [N, H * D]
template <typename ActT>
__global__ void transpose_hnd_to_nhd_kernel(
    const ActT* __restrict__ src,  // [H, N, D]
    ActT* __restrict__ dst,        // [N, H * D]
    int N, int H, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * H * D;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    int tmp = static_cast<int>(idx / D);
    int n = tmp % N;
    int h = tmp / N;
    dst[(static_cast<size_t>(n) * H + h) * D + d] = src[idx];
}

// Fused relative_shift + add + FP32 softmax over j in [0, L):
//   logit[h, i, j] = content_logits[h, i, j] + rel_logits_raw[h, i, (L - 1) + j - i]
//   attn[h, i, j]  = softmax_j(logit[h, i, j])
// One CTA per (h, i) row; 256 threads per block.
template <typename ActT>
__global__ void fused_relshift_softmax_kernel(
    const float* __restrict__ content_logits,  // [H, L, L]
    const float* __restrict__ rel_logits_raw,  // [H, L, 2*L - 1]
    ActT* __restrict__ attn_out,               // [H, L, L]
    int H, int L) {
    int row_id = blockIdx.x;
    if (row_id >= H * L) return;
    int i = row_id % L;

    const int rel_stride = 2 * L - 1;
    const float* c_row = content_logits + static_cast<size_t>(row_id) * L;
    const float* r_row = rel_logits_raw + static_cast<size_t>(row_id) * rel_stride;
    ActT* a_row = attn_out + static_cast<size_t>(row_id) * L;
    const int rel_base = (L - 1) - i;

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;

    float max_v = -1e30f;
    for (int j = threadIdx.x; j < L; j += blockDim.x) {
        float v = c_row[j] + r_row[rel_base + j];
        if (v > max_v) max_v = v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        max_v = fmaxf(max_v, __shfl_down_sync(0xffffffff, max_v, off));
    }
    if (lane == 0) smem[wid] = max_v;
    __syncthreads();
    if (wid == 0) {
        float mv = (lane < nwarps) ? smem[lane] : -1e30f;
        for (int off = 16; off > 0; off >>= 1) {
            mv = fmaxf(mv, __shfl_down_sync(0xffffffff, mv, off));
        }
        if (lane == 0) smem[0] = mv;
    }
    __syncthreads();
    float row_max = smem[0];

    float sum_e = 0.0f;
    for (int j = threadIdx.x; j < L; j += blockDim.x) {
        sum_e += expf((c_row[j] + r_row[rel_base + j]) - row_max);
    }
    for (int off = 16; off > 0; off >>= 1) {
        sum_e += __shfl_down_sync(0xffffffff, sum_e, off);
    }
    if (lane == 0) smem[wid] = sum_e;
    __syncthreads();
    if (wid == 0) {
        float sv = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            sv += __shfl_down_sync(0xffffffff, sv, off);
        }
        if (lane == 0) smem[0] = 1.0f / sv;
    }
    __syncthreads();
    float inv_sum = smem[0];

    for (int j = threadIdx.x; j < L; j += blockDim.x) {
        float p = expf((c_row[j] + r_row[rel_base + j]) - row_max) * inv_sum;
        a_row[j] = from_f32<ActT>(p);
    }
}

// Build relative positional basis matrix on host: [2*L - 1, R] (R = 192, 6 * 32)
// Uses exact embedded TF gammas when available and L == 1536; otherwise uses the
// TF-compatible dim-0-normalized Gamma PDF formula (matches tf_gammas to ~3e-6).
std::vector<float> build_rel_pos_basis(int L, int R, const std::vector<float>* tf_gammas_host) {
    const int n_pos = 2 * L - 1;
    const int nb = R / 6;  // 32 basis functions per class (exp, central_mask, gamma) * 2 (sym, asym)
    std::vector<float> out(static_cast<size_t>(n_pos) * R, 0.0f);

    // Precompute exponential half-lives: 2^linspace(3.0, log2(L), nb)
    std::vector<double> half_life(nb);
    double max_range = std::log(static_cast<double>(L)) / std::log(2.0);
    for (int c = 0; c < nb; ++c) {
        double t = (nb > 1) ? (3.0 + (max_range - 3.0) * c / static_cast<double>(nb - 1)) : 3.0;
        half_life[c] = std::pow(2.0, t);
    }

    // Precompute central mask widths: 2^(c+1) - 1
    std::vector<double> center_widths(nb);
    for (int c = 0; c < nb; ++c) {
        center_widths[c] = std::pow(2.0, static_cast<double>(c + 1)) - 1.0;
    }

    // Precompute gamma features [n_pos, nb]
    std::vector<float> gamma_feat;
    if (tf_gammas_host && static_cast<int>(tf_gammas_host->size()) == n_pos * nb) {
        gamma_feat = *tf_gammas_host;
    } else {
        gamma_feat.resize(static_cast<size_t>(n_pos) * nb, 0.0f);
        double stddev = static_cast<double>(L) / (2.0 * nb);
        double start_mean = static_cast<double>(L) / static_cast<double>(nb);
        std::vector<double> col_max(nb, 0.0);
        std::vector<double> prob(static_cast<size_t>(n_pos) * nb, 0.0);
        constexpr double eps = 1e-8;
        for (int c = 0; c < nb; ++c) {
            double mean = (nb > 1)
                              ? (start_mean + (static_cast<double>(L) - start_mean) * c / static_cast<double>(nb - 1))
                              : start_mean;
            double conc = (mean / stddev) * (mean / stddev);
            double rate = mean / (stddev * stddev);
            double log_z = std::lgamma(conc) - conc * std::log(rate);
            double cmax = 0.0;
            for (int p = 0; p < n_pos; ++p) {
                double x = std::abs(static_cast<double>(p - (L - 1)));
                double pr = eps;
                if (x > 0.0) {
                    double log_u = (conc - 1.0) * std::log(x) - rate * x;
                    pr += std::exp(log_u - log_z);
                }
                prob[static_cast<size_t>(p) * nb + c] = pr;
                if (pr > cmax) cmax = pr;
            }
            col_max[c] = cmax;
        }
        for (int p = 0; p < n_pos; ++p) {
            for (int c = 0; c < nb; ++c) {
                gamma_feat[static_cast<size_t>(p) * nb + c] =
                    static_cast<float>(prob[static_cast<size_t>(p) * nb + c] / col_max[c]);
            }
        }
    }

    const double ln2 = std::log(2.0);
    for (int p = 0; p < n_pos; ++p) {
        int dist = p - (L - 1);
        double ad = std::abs(static_cast<double>(dist));
        float sgn = (dist > 0) ? 1.0f : ((dist < 0) ? -1.0f : 0.0f);
        float* row = out.data() + static_cast<size_t>(p) * R;
        for (int c = 0; c < nb; ++c) {
            float e_val = static_cast<float>(std::exp(-ln2 / half_life[c] * ad));
            float m_val = (center_widths[c] > ad) ? 1.0f : 0.0f;
            float g_val = gamma_feat[static_cast<size_t>(p) * nb + c];
            row[0 * nb + c] = e_val;
            row[1 * nb + c] = m_val;
            row[2 * nb + c] = g_val;
            row[3 * nb + c] = sgn * e_val;
            row[4 * nb + c] = sgn * m_val;
            row[5 * nb + c] = sgn * g_val;
        }
    }
    return out;
}

template <typename ActT>
void capture_tensor_f32(const ActT* d_ptr, int rows, int cols,
                        const std::string& name,
                        std::unordered_map<std::string, LayerCapture>& out,
                        DeviceArena& scratch, cudaStream_t stream) {
    LayerCapture cap;
    cap.name = name;
    cap.rows = rows;
    cap.cols = cols;
    size_t n = static_cast<size_t>(rows) * cols;
    cap.data_f32.resize(n);
    if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
        ArenaScope sc(scratch);
        float* tmp = scratch.alloc<float>(n);
        launch_cast_bf16_to_f32(d_ptr, tmp, n, stream);
        CUDA_CHECK(cudaMemcpyAsync(cap.data_f32.data(), tmp, n * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    } else {
        CUDA_CHECK(cudaMemcpyAsync(cap.data_f32.data(), d_ptr, n * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    out[name] = std::move(cap);
}

// Helper: dispatch linear Y = X @ W^T + beta * Y (+ optional bias)
template <typename ActT>
void run_linear(const GemmContext& gemm, DeviceArena& scratch,
                const ActT* X, const __nv_bfloat16* W, const __nv_bfloat16* bias,
                ActT* Y, int M, int N, int K, float beta = 0.0f) {
    if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
        gemm.linear_bf16(X, W, bias, Y, M, N, K, beta);
    } else {
        gemm.linear_f32_from_bf16w(X, W, bias, Y, M, N, K, scratch, beta);
    }
}

// Helper: dispatch linear -> FP32 output Y_f32 = X @ W^T + beta * Y_f32 (+ optional bias)
template <typename ActT>
void run_linear_f32out(const GemmContext& gemm, DeviceArena& scratch,
                       const ActT* X, const __nv_bfloat16* W, const __nv_bfloat16* bias,
                       float* Y_f32, int M, int N, int K, float beta = 0.0f) {
    if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
        gemm.linear_bf16_f32out(X, W, bias, Y_f32, M, N, K, beta);
    } else {
        gemm.linear_f32_from_bf16w(X, W, bias, Y_f32, M, N, K, scratch, beta);
    }
}

}  // namespace

EnformerEngine::~EnformerEngine() { release(); }

void EnformerEngine::release() {
    gemm_.release();
    scratch_.release();
    weights_.release();
    if (stream_) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
    conv_tower_.clear();
    transformer_.clear();
    d_tf_gammas_ = nullptr;
    tf_gammas_rows_ = 0;
    loaded_ = false;
}

void EnformerEngine::load(const std::string& cudw_path, PrecisionMode precision) {
    release();
    precision_ = precision;
    CUDA_CHECK(cudaStreamCreate(&stream_));
    gemm_.init(stream_);
    gemm_.set_exact_math(precision_ == PrecisionMode::Exact);

    weights_.load(cudw_path, stream_);
    cfg_ = EnformerConfig::from_json(weights_.meta_json());

    // Reserve initial 256 MiB VMM arena (grows lazily on demand & trims cleanly on idle)
    scratch_.reserve(256ULL << 20);
    resolve_weight_pointers();
    loaded_ = true;
}

void EnformerEngine::resolve_weight_pointers() {
    stem_conv15_w_ = weights_.get("stem.0.weight_im2col").bf16();
    stem_conv15_b_ = weights_.get("stem.0.bias").bf16();
    stem_res_conv1_.bn_scale = weights_.get("stem.1.bn_scale").f32();
    stem_res_conv1_.bn_shift = weights_.get("stem.1.bn_shift").f32();
    stem_res_conv1_.conv_w = weights_.get("stem.1.conv.weight").bf16();
    stem_res_conv1_.conv_b = weights_.get("stem.1.conv.bias").bf16();
    stem_pool_w_ = weights_.get("stem.2.pool.weight").bf16();

    int n_blocks = cfg_.num_conv_tower_blocks();
    conv_tower_.resize(n_blocks);
    for (int b = 0; b < n_blocks; ++b) {
        std::string p = "conv_tower." + std::to_string(b) + ".";
        auto& blk = conv_tower_[b];
        blk.c_in = cfg_.conv_channels[b];
        blk.c_out = cfg_.conv_channels[b + 1];
        blk.conv5.bn_scale = weights_.get(p + "0.bn_scale").f32();
        blk.conv5.bn_shift = weights_.get(p + "0.bn_shift").f32();
        blk.conv5.conv_w = weights_.get(p + "0.conv.weight").bf16();
        blk.conv5.conv_b = weights_.get(p + "0.conv.bias").bf16();
        blk.res_conv1.bn_scale = weights_.get(p + "1.bn_scale").f32();
        blk.res_conv1.bn_shift = weights_.get(p + "1.bn_shift").f32();
        blk.res_conv1.conv_w = weights_.get(p + "1.conv.weight").bf16();
        blk.res_conv1.conv_b = weights_.get(p + "1.conv.bias").bf16();
        blk.pool_w = weights_.get(p + "2.pool.weight").bf16();
    }

    transformer_.resize(cfg_.depth);
    for (int l = 0; l < cfg_.depth; ++l) {
        std::string p = "transformer." + std::to_string(l) + ".";
        auto& tl = transformer_[l];
        tl.attn_ln_w = weights_.get(p + "attn_ln.weight").bf16();
        tl.attn_ln_b = weights_.get(p + "attn_ln.bias").bf16();
        tl.to_q_w = weights_.get(p + "attn.to_q.weight").bf16();
        tl.to_k_w = weights_.get(p + "attn.to_k.weight").bf16();
        tl.to_v_w = weights_.get(p + "attn.to_v.weight").bf16();
        tl.to_out_w = weights_.get(p + "attn.to_out.weight").bf16();
        tl.to_out_b = weights_.get(p + "attn.to_out.bias").bf16();
        tl.to_rel_k_w = weights_.get(p + "attn.to_rel_k.weight").bf16();
        tl.rel_content_bias = weights_.get(p + "attn.rel_content_bias").f32();
        tl.rel_pos_bias = weights_.get(p + "attn.rel_pos_bias").f32();

        tl.mlp_ln_w = weights_.get(p + "mlp_ln.weight").bf16();
        tl.mlp_ln_b = weights_.get(p + "mlp_ln.bias").bf16();
        tl.mlp_fc1_w = weights_.get(p + "mlp.fc1.weight").bf16();
        tl.mlp_fc1_b = weights_.get(p + "mlp.fc1.bias").bf16();
        tl.mlp_fc2_w = weights_.get(p + "mlp.fc2.weight").bf16();
        tl.mlp_fc2_b = weights_.get(p + "mlp.fc2.bias").bf16();
    }

    final_pw_.bn_scale = weights_.get("final_pointwise.bn_scale").f32();
    final_pw_.bn_shift = weights_.get("final_pointwise.bn_shift").f32();
    final_pw_.conv_w = weights_.get("final_pointwise.conv.weight").bf16();
    final_pw_.conv_b = weights_.get("final_pointwise.conv.bias").bf16();

    human_w_ = weights_.get("heads.human.weight").bf16();
    human_b_ = weights_.get("heads.human.bias").bf16();
    mouse_w_ = weights_.get("heads.mouse.weight").bf16();
    mouse_b_ = weights_.get("heads.mouse.bias").bf16();

    if (weights_.has("rel_pos.tf_gammas")) {
        const auto& tv = weights_.get("rel_pos.tf_gammas");
        d_tf_gammas_ = tv.f32();
        tf_gammas_rows_ = static_cast<int>(tv.shape[0]);
    }
}

PredictResult EnformerEngine::predict(const std::string& seq,
                                      const std::string& head,
                                      int target_length_override,
                                      const std::vector<std::string>& capture_layers,
                                      bool return_embeddings) {
    if (!loaded_) throw std::runtime_error("EnformerEngine::predict called before load()");
    if (static_cast<int>(seq.size()) < cfg_.total_downsample()) {
        throw std::runtime_error("Enformer input sequence length must be >= " +
                                 std::to_string(cfg_.total_downsample()) + " bp");
    }
    PredictResult res;
    if (precision_ == PrecisionMode::Fast) {
        run_forward_impl<__nv_bfloat16>(seq, head, target_length_override, capture_layers, return_embeddings, res);
    } else {
        run_forward_impl<float>(seq, head, target_length_override, capture_layers, return_embeddings, res);
    }
    return res;
}

template <typename ActT>
void EnformerEngine::run_forward_impl(const std::string& seq,
                                      const std::string& head,
                                      int target_length_override,
                                      const std::vector<std::string>& capture_layers,
                                      bool return_embeddings,
                                      PredictResult& res) {
    auto t0 = std::chrono::steady_clock::now();
    std::unordered_set<std::string> want_set(capture_layers.begin(), capture_layers.end());
    auto maybe_capture = [&](const std::string& name, const ActT* ptr, int rows, int cols) {
        if (want_set.count(name)) {
            capture_tensor_f32(ptr, rows, cols, name, res.layers, scratch_, stream_);
        }
    };

    const int L_bp = static_cast<int>(seq.size());
    const int half_dim = cfg_.half_dim();
    const int D = cfg_.dim;
    const int twice_dim = cfg_.twice_dim();
    const int H = cfg_.heads;
    const int d_qk = cfg_.attn_dim_key;
    const int d_v = cfg_.dim_value();
    const int R = cfg_.num_rel_pos_features();

    res.seq_len_bp = L_bp;
    res.emb_dim = twice_dim;
    res.human_tracks = cfg_.human_tracks;
    res.mouse_tracks = cfg_.mouse_tracks;

    scratch_.reset();

    // =========================================================================
    // 1. Stem: Conv1D(4 -> 768, K=15) -> Residual(ConvBlock K=1) -> AttnPool(2x)
    // =========================================================================
    int cur_L = L_bp;
    int cur_C = half_dim;
    int stem_L_out = (cur_L + 1) / 2;
    ActT* x_cur = scratch_.alloc<ActT>(static_cast<size_t>(stem_L_out) * half_dim);
    {
        ArenaScope sc(scratch_);
        uint8_t* d_seq = scratch_.alloc<uint8_t>(static_cast<size_t>(L_bp));
        CUDA_CHECK(cudaMemcpyAsync(d_seq, seq.data(), static_cast<size_t>(L_bp),
                                   cudaMemcpyHostToDevice, stream_));

        ActT* im2col = scratch_.alloc<ActT>(static_cast<size_t>(L_bp) * 64);
        dna_stem_im2col_k15_kernel<ActT><<<(L_bp + 255) / 256, 256, 0, stream_>>>(d_seq, im2col, L_bp);

        ActT* stem_buf = scratch_.alloc<ActT>(static_cast<size_t>(L_bp) * half_dim);
        run_linear<ActT>(gemm_, scratch_, im2col, stem_conv15_w_, stem_conv15_b_,
                         stem_buf, L_bp, half_dim, 64, 0.0f);
        maybe_capture("stem.0", stem_buf, L_bp, half_dim);

        // Residual(ConvBlock(768 -> 768, K=1)): stem_buf += Conv1(QuickGELU(BN(stem_buf)))
        ActT* act_buf = scratch_.alloc<ActT>(static_cast<size_t>(L_bp) * half_dim);
        size_t tot_stem = static_cast<size_t>(L_bp) * half_dim;
        bn_quick_gelu_padded_kernel<ActT><<<(tot_stem + 255) / 256, 256, 0, stream_>>>(
            stem_buf, stem_res_conv1_.bn_scale, stem_res_conv1_.bn_shift, act_buf, L_bp, half_dim, 0);
        // Accumulate directly into stem_buf (beta=1.0 saves 302 MiB!)
        run_linear<ActT>(gemm_, scratch_, act_buf, stem_res_conv1_.conv_w, stem_res_conv1_.conv_b,
                         stem_buf, L_bp, half_dim, half_dim, 1.0f);
        maybe_capture("stem.1", stem_buf, L_bp, half_dim);

        // AttentionPool(768, pool_size=2): logits into act_buf, pool into x_cur
        run_linear<ActT>(gemm_, scratch_, stem_buf, stem_pool_w_, nullptr,
                         act_buf, L_bp, half_dim, half_dim, 0.0f);
        size_t tot_out = static_cast<size_t>(stem_L_out) * half_dim;
        attnpool1d_2x_safe_kernel<ActT><<<(tot_out + 255) / 256, 256, 0, stream_>>>(
            stem_buf, act_buf, x_cur, L_bp, stem_L_out, half_dim);
    }
    cur_L = stem_L_out;
    maybe_capture("stem", x_cur, cur_L, cur_C);

    // =========================================================================
    // 2. ConvTower (6 blocks): ConvBlock(K=5) -> Residual(ConvBlock K=1) -> AttnPool(2x)
    // =========================================================================
    for (int b = 0; b < static_cast<int>(conv_tower_.size()); ++b) {
        const auto& blk = conv_tower_[b];
        int next_L = (cur_L + 1) / 2;
        ActT* x_next = scratch_.alloc<ActT>(static_cast<size_t>(next_L) * blk.c_out);
        {
            ArenaScope sc(scratch_);
            // Zero-padded BN + QuickGELU: [cur_L + 4, c_in]
            ActT* x_pad = scratch_.alloc<ActT>(static_cast<size_t>(cur_L + 4) * blk.c_in);
            size_t tot_pad = static_cast<size_t>(cur_L + 4) * blk.c_in;
            bn_quick_gelu_padded_kernel<ActT><<<(tot_pad + 255) / 256, 256, 0, stream_>>>(
                x_cur, blk.conv5.bn_scale, blk.conv5.bn_shift, x_pad, cur_L, blk.c_in, 2);

            // 5-slice Tensor Core GEMM accumulated in FP32 (zero intermediate BF16 rounding!)
            float* y_f32 = scratch_.alloc<float>(static_cast<size_t>(cur_L) * blk.c_out);
            const size_t tap_stride = static_cast<size_t>(blk.c_out) * blk.c_in;
            for (int k = 0; k < 5; ++k) {
                const ActT* x_slice = x_pad + static_cast<size_t>(k) * blk.c_in;
                const __nv_bfloat16* w_slice = blk.conv5.conv_w + static_cast<size_t>(k) * tap_stride;
                run_linear_f32out<ActT>(gemm_, scratch_, x_slice, w_slice, nullptr,
                                        y_f32, cur_L, blk.c_out, blk.c_in, (k == 0) ? 0.0f : 1.0f);
            }

            ActT* y_buf = scratch_.alloc<ActT>(static_cast<size_t>(cur_L) * blk.c_out);
            size_t tot_y = static_cast<size_t>(cur_L) * blk.c_out;
            f32_add_bias_act_cast_kernel<ActT, 0><<<(tot_y + 255) / 256, 256, 0, stream_>>>(
                y_f32, blk.conv5.conv_b, y_buf, cur_L, blk.c_out);

            // Residual(ConvBlock(c_out -> c_out, K=1))
            ActT* act_buf = scratch_.alloc<ActT>(static_cast<size_t>(cur_L) * blk.c_out);
            bn_quick_gelu_padded_kernel<ActT><<<(tot_y + 255) / 256, 256, 0, stream_>>>(
                y_buf, blk.res_conv1.bn_scale, blk.res_conv1.bn_shift, act_buf, cur_L, blk.c_out, 0);
            run_linear<ActT>(gemm_, scratch_, act_buf, blk.res_conv1.conv_w, blk.res_conv1.conv_b,
                             y_buf, cur_L, blk.c_out, blk.c_out, 1.0f);

            // AttentionPool(c_out, pool_size=2)
            run_linear<ActT>(gemm_, scratch_, y_buf, blk.pool_w, nullptr,
                             act_buf, cur_L, blk.c_out, blk.c_out, 0.0f);
            size_t tot_next = static_cast<size_t>(next_L) * blk.c_out;
            attnpool1d_2x_safe_kernel<ActT><<<(tot_next + 255) / 256, 256, 0, stream_>>>(
                y_buf, act_buf, x_next, cur_L, next_L, blk.c_out);
        }
        x_cur = x_next;
        cur_L = next_L;
        cur_C = blk.c_out;
        maybe_capture("conv_tower." + std::to_string(b), x_cur, cur_L, cur_C);
    }

    res.trunk_bins = cur_L;

    // =========================================================================
    // 3. Transformer Trunk (11 layers, RelPos Multi-Head Attention + ReLU MLP)
    // =========================================================================
    const int L = cur_L;
    const int n_pos = 2 * L - 1;

    // Build [2*L - 1, R] relative positional basis once and upload to GPU
    std::vector<float> tf_gammas_host;
    const std::vector<float>* tf_gammas_ptr = nullptr;
    if (d_tf_gammas_ && tf_gammas_rows_ == n_pos) {
        tf_gammas_host.resize(static_cast<size_t>(n_pos) * (R / 6));
        CUDA_CHECK(cudaMemcpyAsync(tf_gammas_host.data(), d_tf_gammas_,
                                   tf_gammas_host.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        tf_gammas_ptr = &tf_gammas_host;
    }
    auto pos_host_f32 = build_rel_pos_basis(L, R, tf_gammas_ptr);
    ActT* d_positions = scratch_.alloc<ActT>(static_cast<size_t>(n_pos) * R);
    {
        ArenaScope sc(scratch_);
        if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
            float* pos_f32 = scratch_.alloc<float>(pos_host_f32.size());
            CUDA_CHECK(cudaMemcpyAsync(pos_f32, pos_host_f32.data(),
                                       pos_host_f32.size() * sizeof(float),
                                       cudaMemcpyHostToDevice, stream_));
            launch_cast_f32_to_bf16(pos_f32, d_positions, pos_host_f32.size(), stream_);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(d_positions, pos_host_f32.data(),
                                       pos_host_f32.size() * sizeof(float),
                                       cudaMemcpyHostToDevice, stream_));
        }
    }

    const float q_scale = 1.0f / std::sqrt(static_cast<float>(d_qk));
    const int qk_dim = H * d_qk;
    const int v_dim = H * d_v;

    // Allocate reusable Transformer scratch outside layer loop
    {
        ArenaScope sc_tr(scratch_);
        ActT* ln_buf = scratch_.alloc<ActT>(static_cast<size_t>(L) * D);
        ActT* Q_flat = scratch_.alloc<ActT>(static_cast<size_t>(L) * qk_dim);
        ActT* K_flat = scratch_.alloc<ActT>(static_cast<size_t>(L) * qk_dim);
        ActT* V_flat = scratch_.alloc<ActT>(static_cast<size_t>(L) * v_dim);
        ActT* Rk_flat = scratch_.alloc<ActT>(static_cast<size_t>(n_pos) * qk_dim);

        ActT* Q_c = scratch_.alloc<ActT>(static_cast<size_t>(H) * L * d_qk);
        ActT* Q_p = scratch_.alloc<ActT>(static_cast<size_t>(H) * L * d_qk);
        ActT* K_h = scratch_.alloc<ActT>(static_cast<size_t>(H) * L * d_qk);
        ActT* V_h = scratch_.alloc<ActT>(static_cast<size_t>(H) * L * d_v);
        ActT* Rk_h = scratch_.alloc<ActT>(static_cast<size_t>(H) * n_pos * d_qk);

        float* content_logits = scratch_.alloc<float>(static_cast<size_t>(H) * L * L);
        float* rel_logits_raw = scratch_.alloc<float>(static_cast<size_t>(H) * L * n_pos);
        ActT* attn_probs = scratch_.alloc<ActT>(static_cast<size_t>(H) * L * L);
        ActT* attn_out_h = scratch_.alloc<ActT>(static_cast<size_t>(H) * L * d_v);
        ActT* attn_out_flat = scratch_.alloc<ActT>(static_cast<size_t>(L) * v_dim);
        ActT* mlp_mid = scratch_.alloc<ActT>(static_cast<size_t>(L) * twice_dim);

        for (int l = 0; l < cfg_.depth; ++l) {
            const auto& tl = transformer_[l];

            // --- Attention sub-block ---
            vdna::ops::launch_layernorm<ActT>(x_cur, nullptr, tl.attn_ln_w, tl.attn_ln_b,
                                              ln_buf, nullptr, L, D, cfg_.layer_norm_eps, stream_);

            run_linear<ActT>(gemm_, scratch_, ln_buf, tl.to_q_w, nullptr, Q_flat, L, qk_dim, D, 0.0f);
            run_linear<ActT>(gemm_, scratch_, ln_buf, tl.to_k_w, nullptr, K_flat, L, qk_dim, D, 0.0f);
            run_linear<ActT>(gemm_, scratch_, ln_buf, tl.to_v_w, nullptr, V_flat, L, v_dim, D, 0.0f);
            run_linear<ActT>(gemm_, scratch_, d_positions, tl.to_rel_k_w, nullptr, Rk_flat, n_pos, qk_dim, R, 0.0f);

            size_t tot_qk = static_cast<size_t>(L) * qk_dim;
            prep_relpos_q_kernel<ActT><<<(tot_qk + 255) / 256, 256, 0, stream_>>>(
                Q_flat, tl.rel_content_bias, tl.rel_pos_bias, Q_c, Q_p, L, H, d_qk, q_scale);
            transpose_nhd_to_hnd_kernel<ActT><<<(tot_qk + 255) / 256, 256, 0, stream_>>>(
                K_flat, K_h, L, H, d_qk);
            size_t tot_v = static_cast<size_t>(L) * v_dim;
            transpose_nhd_to_hnd_kernel<ActT><<<(tot_v + 255) / 256, 256, 0, stream_>>>(
                V_flat, V_h, L, H, d_v);
            size_t tot_rk = static_cast<size_t>(n_pos) * qk_dim;
            transpose_nhd_to_hnd_kernel<ActT><<<(tot_rk + 255) / 256, 256, 0, stream_>>>(
                Rk_flat, Rk_h, n_pos, H, d_qk);

            gemm_.batched_matmul_nt_f32out<ActT>(
                Q_c, K_h, content_logits, H, L, L, d_qk,
                static_cast<long long>(L) * d_qk,
                static_cast<long long>(L) * d_qk,
                static_cast<long long>(L) * L);

            gemm_.batched_matmul_nt_f32out<ActT>(
                Q_p, Rk_h, rel_logits_raw, H, L, n_pos, d_qk,
                static_cast<long long>(L) * d_qk,
                static_cast<long long>(n_pos) * d_qk,
                static_cast<long long>(L) * n_pos);

            fused_relshift_softmax_kernel<ActT><<<H * L, 256, 0, stream_>>>(
                content_logits, rel_logits_raw, attn_probs, H, L);

            gemm_.batched_matmul_nn<ActT>(
                attn_probs, V_h, attn_out_h, H, L, d_v, L,
                static_cast<long long>(L) * L,
                static_cast<long long>(L) * d_v,
                static_cast<long long>(L) * d_v);

            transpose_hnd_to_nhd_kernel<ActT><<<(tot_v + 255) / 256, 256, 0, stream_>>>(
                attn_out_h, attn_out_flat, L, H, d_v);

            // Residual add: x_cur += attn_out_flat @ to_out_w^T + to_out_b
            run_linear<ActT>(gemm_, scratch_, attn_out_flat, tl.to_out_w, tl.to_out_b,
                             x_cur, L, D, v_dim, 1.0f);

            // --- MLP sub-block ---
            vdna::ops::launch_layernorm<ActT>(x_cur, nullptr, tl.mlp_ln_w, tl.mlp_ln_b,
                                              ln_buf, nullptr, L, D, cfg_.layer_norm_eps, stream_);
            run_linear<ActT>(gemm_, scratch_, ln_buf, tl.mlp_fc1_w, nullptr, mlp_mid, L, twice_dim, D, 0.0f);
            size_t tot_mlp = static_cast<size_t>(L) * twice_dim;
            add_bias_relu_inplace_kernel<ActT><<<(tot_mlp + 255) / 256, 256, 0, stream_>>>(
                mlp_mid, tl.mlp_fc1_b, L, twice_dim);
            run_linear<ActT>(gemm_, scratch_, mlp_mid, tl.mlp_fc2_w, tl.mlp_fc2_b,
                             x_cur, L, D, twice_dim, 1.0f);

            maybe_capture("transformer." + std::to_string(l), x_cur, L, D);
        }
    }

    // =========================================================================
    // 4. TargetLengthCrop + Final Pointwise (1536 -> 3072 + QuickGELU)
    // =========================================================================
    int target_len = target_length_override;
    if (target_len < 0) {
        target_len = (L >= cfg_.target_length) ? cfg_.target_length : L;
    } else if (target_len > L) {
        throw std::runtime_error("Requested target_length (" + std::to_string(target_len) +
                                 ") exceeds trunk bins (" + std::to_string(L) + ")");
    }
    int crop_start = 0;
    int L_crop = L;
    if (target_len < L) {
        // Matches Python: trim = (target_len - seq_len) // 2; x[:, -trim:trim]
        int diff = L - target_len;
        int neg_trim = (diff + 1) / 2;
        crop_start = neg_trim;
        L_crop = L - 2 * neg_trim;
    }
    res.target_bins = L_crop;

    const ActT* x_crop = x_cur + static_cast<size_t>(crop_start) * D;
    ActT* fp_in = scratch_.alloc<ActT>(static_cast<size_t>(L_crop) * D);
    size_t tot_crop = static_cast<size_t>(L_crop) * D;
    bn_quick_gelu_padded_kernel<ActT><<<(tot_crop + 255) / 256, 256, 0, stream_>>>(
        x_crop, final_pw_.bn_scale, final_pw_.bn_shift, fp_in, L_crop, D, 0);

    ActT* emb_buf = scratch_.alloc<ActT>(static_cast<size_t>(L_crop) * twice_dim);
    run_linear<ActT>(gemm_, scratch_, fp_in, final_pw_.conv_w, nullptr,
                     emb_buf, L_crop, twice_dim, D, 0.0f);
    size_t tot_emb = static_cast<size_t>(L_crop) * twice_dim;
    add_bias_quick_gelu_inplace_kernel<ActT><<<(tot_emb + 255) / 256, 256, 0, stream_>>>(
        emb_buf, final_pw_.conv_b, L_crop, twice_dim);
    maybe_capture("final_pointwise", emb_buf, L_crop, twice_dim);

    // Compute mean embedding on GPU; only copy full [L_crop, 3072] if requested
    {
        ArenaScope sc(scratch_);
        float* d_mean = scratch_.alloc<float>(twice_dim);
        mean_pool_rows_kernel<ActT><<<(twice_dim + 255) / 256, 256, 0, stream_>>>(
            emb_buf, d_mean, L_crop, twice_dim);
        res.mean_embedding.resize(twice_dim);
        CUDA_CHECK(cudaMemcpyAsync(res.mean_embedding.data(), d_mean,
                                   static_cast<size_t>(twice_dim) * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream_));
        if (return_embeddings) {
            res.embeddings_f32.resize(tot_emb);
            if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
                float* emb_f32 = scratch_.alloc<float>(tot_emb);
                launch_cast_bf16_to_f32(emb_buf, emb_f32, tot_emb, stream_);
                CUDA_CHECK(cudaMemcpyAsync(res.embeddings_f32.data(), emb_f32,
                                           tot_emb * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream_));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(res.embeddings_f32.data(), emb_buf,
                                           tot_emb * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream_));
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    // =========================================================================
    // 5. Species Output Heads (Linear + Softplus)
    // =========================================================================
    bool do_human = (head == "human" || head == "both");
    bool do_mouse = (head == "mouse" || head == "both");
    if (do_human) {
        ArenaScope sc(scratch_);
        size_t n_h = static_cast<size_t>(L_crop) * cfg_.human_tracks;
        float* h_raw = scratch_.alloc<float>(n_h);
        run_linear_f32out<ActT>(gemm_, scratch_, emb_buf, human_w_, nullptr,
                                h_raw, L_crop, cfg_.human_tracks, twice_dim, 0.0f);
        f32_add_bias_act_cast_kernel<float, 3><<<(n_h + 255) / 256, 256, 0, stream_>>>(
            h_raw, human_b_, h_raw, L_crop, cfg_.human_tracks);
        res.human_f32.resize(n_h);
        CUDA_CHECK(cudaMemcpyAsync(res.human_f32.data(), h_raw, n_h * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    if (do_mouse) {
        ArenaScope sc(scratch_);
        size_t n_m = static_cast<size_t>(L_crop) * cfg_.mouse_tracks;
        float* m_raw = scratch_.alloc<float>(n_m);
        run_linear_f32out<ActT>(gemm_, scratch_, emb_buf, mouse_w_, nullptr,
                                m_raw, L_crop, cfg_.mouse_tracks, twice_dim, 0.0f);
        f32_add_bias_act_cast_kernel<float, 3><<<(n_m + 255) / 256, 256, 0, stream_>>>(
            m_raw, mouse_b_, m_raw, L_crop, cfg_.mouse_tracks);
        res.mouse_f32.resize(n_m);
        CUDA_CHECK(cudaMemcpyAsync(res.mouse_f32.data(), m_raw, n_m * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    auto t1 = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
}

}  // namespace enformer
}  // namespace vdna
