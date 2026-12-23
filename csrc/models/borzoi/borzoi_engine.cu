#include "borzoi_engine.cuh"
#include "conv1d_ops.cuh"
#include "norm_ops.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

namespace vdna {
namespace borzoi {

namespace {

using vdna::ops::from_f32;
using vdna::ops::gelu_tanh_f32;
using vdna::ops::to_f32;

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// Direct ASCII DNA -> Stem K=15 Im2Col Matrix [L_bp, 64]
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

// Fused Folded-BatchNorm + GELU(approximate='tanh') with optional zero-padding rows
template <typename ActT>
__global__ void bn_gelu_tanh_padded_kernel(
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
    out[idx] = from_f32<ActT>(gelu_tanh_f32(u));
}

// Cast FP32 accumulator + BF16 bias -> ActT (ACT_MODE: 0=none, 1=gelu_tanh, 2=relu, 3=softplus)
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
        v = gelu_tanh_f32(v);
    } else if constexpr (ACT_MODE == 2) {
        v = (v > 0.0f) ? v : 0.0f;
    } else if constexpr (ACT_MODE == 3) {
        v = softplus_f32(v);
    }
    dst[idx] = from_f32<ActT>(v);
}

// Depthwise Conv1D (K=3, padding=1, no bias): [L, C] * [C, 3] -> [L, C]
template <typename ActT>
__global__ void depthwise_conv1d_k3_kernel(
    const ActT* __restrict__ x,               // [L, C]
    const __nv_bfloat16* __restrict__ weight, // [C, 3]
    ActT* __restrict__ y,                     // [L, C]
    int L, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * C;
    if (idx >= total) return;
    int t = static_cast<int>(idx / C);
    int c = static_cast<int>(idx % C);
    const __nv_bfloat16* wc = weight + static_cast<size_t>(c) * 3;
    float acc = __bfloat162float(wc[1]) * to_f32(x[idx]);
    if (t > 0) acc += __bfloat162float(wc[0]) * to_f32(x[idx - C]);
    if (t + 1 < L) acc += __bfloat162float(wc[2]) * to_f32(x[idx + C]);
    y[idx] = from_f32<ActT>(acc);
}

template <typename ActT>
__global__ void add_bias_relu_inplace_kernel(
    ActT* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int L, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * C;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    float v = to_f32(x[idx]) + __bfloat162float(bias[c]);
    x[idx] = from_f32<ActT>((v > 0.0f) ? v : 0.0f);
}

template <typename ActT>
__global__ void add_bias_gelu_tanh_inplace_kernel(
    ActT* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int L, int C) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * C;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    float v = to_f32(x[idx]) + __bfloat162float(bias[c]);
    x[idx] = from_f32<ActT>(gelu_tanh_f32(v));
}

template <typename ActT>
__global__ void mean_pool_rows_kernel(
    const ActT* __restrict__ x,
    float* __restrict__ out,
    int L, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float sum = 0.0f;
    for (int t = 0; t < L; ++t) {
        sum += to_f32(x[static_cast<size_t>(t) * C + c]);
    }
    out[c] = sum / static_cast<float>(L);
}

// RelPos Attention kernels (identical math to Borzoi fast_relative_shift)
template <typename ActT>
__global__ void prep_relpos_q_kernel(
    const ActT* __restrict__ Q,
    const float* __restrict__ r_content,
    const float* __restrict__ r_pos,
    ActT* __restrict__ Q_c,
    ActT* __restrict__ Q_p,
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

template <typename ActT>
__global__ void transpose_nhd_to_hnd_kernel(
    const ActT* __restrict__ src,
    ActT* __restrict__ dst,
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

template <typename ActT>
__global__ void transpose_hnd_to_nhd_kernel(
    const ActT* __restrict__ src,
    ActT* __restrict__ dst,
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

// Borzoi central-mask relative positional basis: [2*L - 1, R] (R = 32 -> 16 sym + 16 asym)
// Matches pytorch_borzoi_transformer.py: pow_rate = exp(log(seq_len_train + 1) / nb)
std::vector<float> build_borzoi_rel_pos_basis(int L, int seq_len_train, int R) {
    const int n_pos = 2 * L - 1;
    const int nb = R / 2;  // 16
    std::vector<float> out(static_cast<size_t>(n_pos) * R, 0.0f);

    double pow_rate = std::exp(std::log(static_cast<double>(seq_len_train) + 1.0) / static_cast<double>(nb));
    std::vector<float> center_widths(nb);
    for (int c = 0; c < nb; ++c) {
        center_widths[c] = static_cast<float>(std::pow(pow_rate, static_cast<double>(c + 1))) - 1.0f;
    }

    for (int p = 0; p < n_pos; ++p) {
        int dist = p - (L - 1);
        float ad = static_cast<float>(std::abs(dist));
        float sgn = (dist > 0) ? 1.0f : ((dist < 0) ? -1.0f : 0.0f);
        float* row = out.data() + static_cast<size_t>(p) * R;
        for (int c = 0; c < nb; ++c) {
            float m = (center_widths[c] > ad) ? 1.0f : 0.0f;
            row[c] = m;
            row[nb + c] = sgn * m;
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

// Run standard Borzoi ConvBlock (K=5) via zero-im2col 5-slice GEMM with FP32 tap accumulation
template <typename ActT>
void run_conv_block_k5(const GemmContext& gemm, DeviceArena& scratch, cudaStream_t stream,
                       const ActT* x_in, ActT* y_out, int L, int c_in, int c_out,
                       const float* bn_scale, const float* bn_shift,
                       const __nv_bfloat16* conv_w, const __nv_bfloat16* conv_b) {
    ArenaScope sc(scratch);
    ActT* x_pad = scratch.alloc<ActT>(static_cast<size_t>(L + 4) * c_in);
    size_t tot_pad = static_cast<size_t>(L + 4) * c_in;
    bn_gelu_tanh_padded_kernel<ActT><<<(tot_pad + 255) / 256, 256, 0, stream>>>(
        x_in, bn_scale, bn_shift, x_pad, L, c_in, 2);

    float* y_f32 = scratch.alloc<float>(static_cast<size_t>(L) * c_out);
    const size_t tap_stride = static_cast<size_t>(c_out) * c_in;
    for (int k = 0; k < 5; ++k) {
        const ActT* x_slice = x_pad + static_cast<size_t>(k) * c_in;
        const __nv_bfloat16* w_slice = conv_w + static_cast<size_t>(k) * tap_stride;
        run_linear_f32out<ActT>(gemm, scratch, x_slice, w_slice, nullptr,
                                y_f32, L, c_out, c_in, (k == 0) ? 0.0f : 1.0f);
    }
    size_t tot_y = static_cast<size_t>(L) * c_out;
    f32_add_bias_act_cast_kernel<ActT, 0><<<(tot_y + 255) / 256, 256, 0, stream>>>(
        y_f32, conv_b, y_out, L, c_out);
}

// Run standard Borzoi ConvBlock (K=1): BN -> GELU(tanh) -> Linear(c_in -> c_out) + bias
template <typename ActT>
void run_conv_block_k1(const GemmContext& gemm, DeviceArena& scratch, cudaStream_t stream,
                       const ActT* x_in, ActT* y_out, int L, int c_in, int c_out,
                       const float* bn_scale, const float* bn_shift,
                       const __nv_bfloat16* conv_w, const __nv_bfloat16* conv_b) {
    ArenaScope sc(scratch);
    ActT* act = scratch.alloc<ActT>(static_cast<size_t>(L) * c_in);
    size_t tot = static_cast<size_t>(L) * c_in;
    bn_gelu_tanh_padded_kernel<ActT><<<(tot + 255) / 256, 256, 0, stream>>>(
        x_in, bn_scale, bn_shift, act, L, c_in, 0);
    run_linear<ActT>(gemm, scratch, act, conv_w, conv_b, y_out, L, c_out, c_in, 0.0f);
}

}  // namespace

BorzoiEngine::~BorzoiEngine() { release(); }

void BorzoiEngine::release() {
    gemm_.release();
    scratch_.release();
    weights_.release();
    if (stream_) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
    res_tower_.clear();
    transformer_.clear();
    loaded_ = false;
}

void BorzoiEngine::load(const std::string& cudw_path, PrecisionMode precision) {
    release();
    precision_ = precision;
    CUDA_CHECK(cudaStreamCreate(&stream_));
    gemm_.init(stream_);
    gemm_.set_exact_math(precision_ == PrecisionMode::Exact);

    weights_.load(cudw_path, stream_);
    cfg_ = BorzoiConfig::from_json(weights_.meta_json());
    scratch_.reserve(256ULL << 20);
    resolve_weight_pointers();
    loaded_ = true;
}

void BorzoiEngine::resolve_weight_pointers() {
    auto load_cb = [&](const std::string& p, int ci, int co) {
        ConvBlockPtrs cb;
        cb.c_in = ci;
        cb.c_out = co;
        cb.bn_scale = weights_.get(p + ".bn_scale").f32();
        cb.bn_shift = weights_.get(p + ".bn_shift").f32();
        cb.conv_w = weights_.get(p + ".conv.weight").bf16();
        cb.conv_b = weights_.get(p + ".conv.bias").bf16();
        return cb;
    };

    conv_dna_w_ = weights_.get("conv_dna.weight_im2col").bf16();
    conv_dna_b_ = weights_.get("conv_dna.bias").bf16();

    res_tower_.clear();
    for (int i = 0; i < 5; ++i) {
        res_tower_.push_back(load_cb("res_tower." + std::to_string(i),
                                     cfg_.res_tower_channels[i],
                                     cfg_.res_tower_channels[i + 1]));
    }
    unet1_ = load_cb("unet1", cfg_.res_tower_channels[5], cfg_.dim);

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

    horiz0_ = load_cb("horizontal_conv0", cfg_.res_tower_channels[5], cfg_.dim);
    horiz1_ = load_cb("horizontal_conv1", cfg_.dim, cfg_.dim);
    upsamp1_ = load_cb("upsampling_unet1", cfg_.dim, cfg_.dim);
    upsamp0_ = load_cb("upsampling_unet0", cfg_.dim, cfg_.dim);

    sep1_.dw_w = weights_.get("separable1.dw.weight").bf16();
    sep1_.pw_w = weights_.get("separable1.pw.weight").bf16();
    sep1_.pw_b = weights_.get("separable1.pw.bias").bf16();
    sep0_.dw_w = weights_.get("separable0.dw.weight").bf16();
    sep0_.pw_w = weights_.get("separable0.pw.weight").bf16();
    sep0_.pw_b = weights_.get("separable0.pw.bias").bf16();

    final_joined_ = load_cb("final_joined_convs", cfg_.dim, cfg_.final_channels);

    if (weights_.has("heads.human.weight")) {
        human_w_ = weights_.get("heads.human.weight").bf16();
        human_b_ = weights_.get("heads.human.bias").bf16();
    }
    if (weights_.has("heads.mouse.weight")) {
        mouse_w_ = weights_.get("heads.mouse.weight").bf16();
        mouse_b_ = weights_.get("heads.mouse.bias").bf16();
    }
}

PredictResult BorzoiEngine::predict(const std::string& seq,
                                    const std::string& head,
                                    int target_length_override,
                                    const std::vector<std::string>& capture_layers,
                                    bool return_embeddings) {
    if (!loaded_) throw std::runtime_error("BorzoiEngine::predict called before load()");
    if (static_cast<int>(seq.size()) < cfg_.total_downsample() ||
        (seq.size() % static_cast<size_t>(cfg_.total_downsample())) != 0) {
        throw std::runtime_error("Borzoi input length must be a positive multiple of 128 bp (got " +
                                 std::to_string(seq.size()) + ")");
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
void BorzoiEngine::run_forward_impl(const std::string& seq,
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
    const int D = cfg_.dim;
    const int H = cfg_.heads;
    const int d_qk = cfg_.attn_dim_key;
    const int d_v = cfg_.attn_dim_value;
    const int R = cfg_.num_rel_pos_features;
    const int C_fin = cfg_.final_channels;

    res.seq_len_bp = L_bp;
    res.emb_dim = C_fin;
    res.human_tracks = cfg_.human_tracks;
    res.mouse_tracks = cfg_.mouse_tracks;

    scratch_.reset();

    // =========================================================================
    // 1. Stem: conv_dna (4 -> 512, K=15) + MaxPool1d(2) -> [L_bp/2, 512]
    // =========================================================================
    const int L0 = L_bp / 2;
    const int L_unet0 = L_bp / 32;   // 16384 for 524,288 bp
    const int L_unet1 = L_bp / 64;   // 8192 for 524,288 bp
    const int L_tr = L_bp / 128;     // 4096 for 524,288 bp
    res.trunk_bins = L_tr;
    res.unet_bins = L_unet0;

    // Pre-allocate the two U-Net skip buffers & Transformer input so encoder temps stay in ArenaScope!
    ActT* x_unet0 = scratch_.alloc<ActT>(static_cast<size_t>(L_unet0) * cfg_.res_tower_channels[5]);
    ActT* x_unet1 = scratch_.alloc<ActT>(static_cast<size_t>(L_unet1) * D);
    ActT* x_tr = scratch_.alloc<ActT>(static_cast<size_t>(L_tr) * D);

    {
        ArenaScope sc_enc(scratch_);
        ActT* x_cur = scratch_.alloc<ActT>(static_cast<size_t>(L0) * cfg_.stem_channels);
        {
            ArenaScope sc_stem(scratch_);
            uint8_t* d_seq = scratch_.alloc<uint8_t>(static_cast<size_t>(L_bp));
            CUDA_CHECK(cudaMemcpyAsync(d_seq, seq.data(), static_cast<size_t>(L_bp),
                                       cudaMemcpyHostToDevice, stream_));

            ActT* im2col = scratch_.alloc<ActT>(static_cast<size_t>(L_bp) * 64);
            dna_stem_im2col_k15_kernel<ActT><<<(L_bp + 255) / 256, 256, 0, stream_>>>(d_seq, im2col, L_bp);

            ActT* conv_out = scratch_.alloc<ActT>(static_cast<size_t>(L_bp) * cfg_.stem_channels);
            run_linear<ActT>(gemm_, scratch_, im2col, conv_dna_w_, conv_dna_b_,
                             conv_out, L_bp, cfg_.stem_channels, 64, 0.0f);
            vdna::ops::launch_maxpool1d_2x<ActT>(conv_out, x_cur, L_bp, cfg_.stem_channels, stream_);
        }
        maybe_capture("conv_dna", x_cur, L0, cfg_.stem_channels);

        // =====================================================================
        // 2. ResTower (5 ConvBlock K=5; first 4 followed by MaxPool1d(2))
        // =====================================================================
        int cur_L = L0;
        for (int i = 0; i < 5; ++i) {
            const auto& blk = res_tower_[i];
            if (i < 4) {
                int next_L = cur_L / 2;
                ActT* x_next = scratch_.alloc<ActT>(static_cast<size_t>(next_L) * blk.c_out);
                {
                    ArenaScope sc_b(scratch_);
                    ActT* conv_y = scratch_.alloc<ActT>(static_cast<size_t>(cur_L) * blk.c_out);
                    run_conv_block_k5<ActT>(gemm_, scratch_, stream_, x_cur, conv_y,
                                            cur_L, blk.c_in, blk.c_out,
                                            blk.bn_scale, blk.bn_shift, blk.conv_w, blk.conv_b);
                    vdna::ops::launch_maxpool1d_2x<ActT>(conv_y, x_next, cur_L, blk.c_out, stream_);
                }
                x_cur = x_next;
                cur_L = next_L;
            } else {
                // Block 4 writes directly into x_unet0 (no MaxPool yet!)
                run_conv_block_k5<ActT>(gemm_, scratch_, stream_, x_cur, x_unet0,
                                        cur_L, blk.c_in, blk.c_out,
                                        blk.bn_scale, blk.bn_shift, blk.conv_w, blk.conv_b);
            }
        }
        maybe_capture("x_unet0", x_unet0, L_unet0, cfg_.res_tower_channels[5]);

        // =====================================================================
        // 3. UNet1: MaxPool1d(2) -> ConvBlock(1280 -> 1536, K=5) -> x_unet1
        //    then MaxPool1d(2) -> x_tr [4096, 1536]
        // =====================================================================
        ActT* p_u1 = scratch_.alloc<ActT>(static_cast<size_t>(L_unet1) * unet1_.c_in);
        vdna::ops::launch_maxpool1d_2x<ActT>(x_unet0, p_u1, L_unet0, unet1_.c_in, stream_);
        run_conv_block_k5<ActT>(gemm_, scratch_, stream_, p_u1, x_unet1,
                                L_unet1, unet1_.c_in, unet1_.c_out,
                                unet1_.bn_scale, unet1_.bn_shift, unet1_.conv_w, unet1_.conv_b);
        maybe_capture("x_unet1", x_unet1, L_unet1, D);

        vdna::ops::launch_maxpool1d_2x<ActT>(x_unet1, x_tr, L_unet1, D, stream_);
    }  // Frees all large high-res encoder buffers before Transformer!

    // =========================================================================
    // 4. Transformer Trunk (8 layers, RelPos Central-Mask Attention + ReLU MLP)
    // =========================================================================
    const int L = L_tr;
    const int n_pos = 2 * L - 1;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(d_qk));
    const int qk_dim = H * d_qk;
    const int v_dim = H * d_v;
    const int twice_dim = D * 2;

    {
        ArenaScope sc_tr(scratch_);
        auto pos_host_f32 = build_borzoi_rel_pos_basis(L, cfg_.seq_len_train, R);
        ActT* d_positions = scratch_.alloc<ActT>(static_cast<size_t>(n_pos) * R);
        if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
            ArenaScope sc_p(scratch_);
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

            vdna::ops::launch_layernorm<ActT>(x_tr, nullptr, tl.attn_ln_w, tl.attn_ln_b,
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

            run_linear<ActT>(gemm_, scratch_, attn_out_flat, tl.to_out_w, tl.to_out_b,
                             x_tr, L, D, v_dim, 1.0f);

            vdna::ops::launch_layernorm<ActT>(x_tr, nullptr, tl.mlp_ln_w, tl.mlp_ln_b,
                                              ln_buf, nullptr, L, D, cfg_.layer_norm_eps, stream_);
            run_linear<ActT>(gemm_, scratch_, ln_buf, tl.mlp_fc1_w, nullptr, mlp_mid, L, twice_dim, D, 0.0f);
            size_t tot_mlp = static_cast<size_t>(L) * twice_dim;
            add_bias_relu_inplace_kernel<ActT><<<(tot_mlp + 255) / 256, 256, 0, stream_>>>(
                mlp_mid, tl.mlp_fc1_b, L, twice_dim);
            run_linear<ActT>(gemm_, scratch_, mlp_mid, tl.mlp_fc2_w, tl.mlp_fc2_b,
                             x_tr, L, D, twice_dim, 1.0f);

            maybe_capture("transformer." + std::to_string(l), x_tr, L, D);
        }
    }  // Frees Transformer attention scratch!

    // =========================================================================
    // 5. U-Net Decoder (4096 -> 8192 -> 16384 bins)
    // =========================================================================
    ActT* dec_out = scratch_.alloc<ActT>(static_cast<size_t>(L_unet0) * D);
    {
        ArenaScope sc_dec(scratch_);
        // Stage 1: upsampling_unet1 + horizontal_conv1 -> separable1 [8192, 1536]
        ActT* h1 = scratch_.alloc<ActT>(static_cast<size_t>(L_unet1) * D);
        run_conv_block_k1<ActT>(gemm_, scratch_, stream_, x_unet1, h1,
                                L_unet1, horiz1_.c_in, horiz1_.c_out,
                                horiz1_.bn_scale, horiz1_.bn_shift, horiz1_.conv_w, horiz1_.conv_b);

        ActT* u1 = scratch_.alloc<ActT>(static_cast<size_t>(L_tr) * D);
        run_conv_block_k1<ActT>(gemm_, scratch_, stream_, x_tr, u1,
                                L_tr, upsamp1_.c_in, upsamp1_.c_out,
                                upsamp1_.bn_scale, upsamp1_.bn_shift, upsamp1_.conv_w, upsamp1_.conv_b);

        ActT* s1_in = scratch_.alloc<ActT>(static_cast<size_t>(L_unet1) * D);
        vdna::ops::launch_unet_upsample2x_skip_add<ActT, false>(u1, h1, s1_in, L_unet1, D, stream_);

        ActT* s1_dw = scratch_.alloc<ActT>(static_cast<size_t>(L_unet1) * D);
        size_t tot_u1 = static_cast<size_t>(L_unet1) * D;
        depthwise_conv1d_k3_kernel<ActT><<<(tot_u1 + 255) / 256, 256, 0, stream_>>>(
            s1_in, sep1_.dw_w, s1_dw, L_unet1, D);
        ActT* s1_out = scratch_.alloc<ActT>(static_cast<size_t>(L_unet1) * D);
        run_linear<ActT>(gemm_, scratch_, s1_dw, sep1_.pw_w, sep1_.pw_b, s1_out, L_unet1, D, D, 0.0f);
        maybe_capture("separable1", s1_out, L_unet1, D);

        // Stage 0: upsampling_unet0 + horizontal_conv0 -> separable0 [16384, 1536]
        ActT* h0 = scratch_.alloc<ActT>(static_cast<size_t>(L_unet0) * D);
        run_conv_block_k1<ActT>(gemm_, scratch_, stream_, x_unet0, h0,
                                L_unet0, horiz0_.c_in, horiz0_.c_out,
                                horiz0_.bn_scale, horiz0_.bn_shift, horiz0_.conv_w, horiz0_.conv_b);

        ActT* u0 = scratch_.alloc<ActT>(static_cast<size_t>(L_unet1) * D);
        run_conv_block_k1<ActT>(gemm_, scratch_, stream_, s1_out, u0,
                                L_unet1, upsamp0_.c_in, upsamp0_.c_out,
                                upsamp0_.bn_scale, upsamp0_.bn_shift, upsamp0_.conv_w, upsamp0_.conv_b);

        ActT* s0_in = scratch_.alloc<ActT>(static_cast<size_t>(L_unet0) * D);
        vdna::ops::launch_unet_upsample2x_skip_add<ActT, false>(u0, h0, s0_in, L_unet0, D, stream_);

        ActT* s0_dw = scratch_.alloc<ActT>(static_cast<size_t>(L_unet0) * D);
        size_t tot_u0 = static_cast<size_t>(L_unet0) * D;
        depthwise_conv1d_k3_kernel<ActT><<<(tot_u0 + 255) / 256, 256, 0, stream_>>>(
            s0_in, sep0_.dw_w, s0_dw, L_unet0, D);
        run_linear<ActT>(gemm_, scratch_, s0_dw, sep0_.pw_w, sep0_.pw_b, dec_out, L_unet0, D, D, 0.0f);
    }
    maybe_capture("separable0", dec_out, L_unet0, D);

    // =========================================================================
    // 6. TargetLengthCrop + Final Joined Convs (1536 -> 1920 + GELU tanh)
    // =========================================================================
    int default_crop = cfg_.return_center_bins_only ? cfg_.bins_to_return : (L_unet0 - 32);
    int target_len = target_length_override;
    if (target_len < 0) {
        target_len = (L_unet0 >= default_crop) ? default_crop : L_unet0;
    } else if (target_len > L_unet0) {
        throw std::runtime_error("Requested target_length (" + std::to_string(target_len) +
                                 ") exceeds U-Net bins (" + std::to_string(L_unet0) + ")");
    }
    int crop_start = 0;
    int L_crop = L_unet0;
    if (target_len < L_unet0) {
        int diff = L_unet0 - target_len;
        int neg_trim = (diff + 1) / 2;
        crop_start = neg_trim;
        L_crop = L_unet0 - 2 * neg_trim;
    }
    res.target_bins = L_crop;

    const ActT* x_crop = dec_out + static_cast<size_t>(crop_start) * D;
    ActT* fj_in = scratch_.alloc<ActT>(static_cast<size_t>(L_crop) * D);
    size_t tot_crop = static_cast<size_t>(L_crop) * D;
    bn_gelu_tanh_padded_kernel<ActT><<<(tot_crop + 255) / 256, 256, 0, stream_>>>(
        x_crop, final_joined_.bn_scale, final_joined_.bn_shift, fj_in, L_crop, D, 0);

    ActT* emb_buf = scratch_.alloc<ActT>(static_cast<size_t>(L_crop) * C_fin);
    run_linear<ActT>(gemm_, scratch_, fj_in, final_joined_.conv_w, nullptr,
                     emb_buf, L_crop, C_fin, D, 0.0f);
    size_t tot_emb = static_cast<size_t>(L_crop) * C_fin;
    add_bias_gelu_tanh_inplace_kernel<ActT><<<(tot_emb + 255) / 256, 256, 0, stream_>>>(
        emb_buf, final_joined_.conv_b, L_crop, C_fin);
    maybe_capture("final_joined_convs", emb_buf, L_crop, C_fin);

    // Mean-pool embedding on GPU; only copy full [L_crop, 1920] if requested
    {
        ArenaScope sc(scratch_);
        float* d_mean = scratch_.alloc<float>(C_fin);
        mean_pool_rows_kernel<ActT><<<(C_fin + 255) / 256, 256, 0, stream_>>>(
            emb_buf, d_mean, L_crop, C_fin);
        res.mean_embedding.resize(C_fin);
        CUDA_CHECK(cudaMemcpyAsync(res.mean_embedding.data(), d_mean,
                                   static_cast<size_t>(C_fin) * sizeof(float),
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
    // 7. Output Head(s) (Linear + Softplus in FP32, matching Borzoi autocast=False)
    // =========================================================================
    bool do_human = (head == "human" || head == "both") && human_w_ != nullptr;
    bool do_mouse = (head == "mouse" || head == "both") && mouse_w_ != nullptr;
    if (do_human) {
        ArenaScope sc(scratch_);
        size_t n_h = static_cast<size_t>(L_crop) * cfg_.human_tracks;
        float* h_raw = scratch_.alloc<float>(n_h);
        run_linear_f32out<ActT>(gemm_, scratch_, emb_buf, human_w_, nullptr,
                                h_raw, L_crop, cfg_.human_tracks, C_fin, 0.0f);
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
                                m_raw, L_crop, cfg_.mouse_tracks, C_fin, 0.0f);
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

}  // namespace borzoi
}  // namespace vdna
