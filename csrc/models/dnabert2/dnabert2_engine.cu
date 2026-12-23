#include "dnabert2_engine.cuh"
#include "common/flash_attn_tc.cuh"
#include "common/norm_ops.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

namespace vdna {
namespace dnabert2 {

namespace {

using ops::from_f32;
using ops::gelu_exact_f32;
using ops::to_f32;

// Embedding lookup + token_type_embeddings[0] addition: [L, H]
template <typename ActT>
__global__ void dnabert2_embed_kernel(
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ word_emb,
    const __nv_bfloat16* __restrict__ tok_type0,
    ActT* __restrict__ out,
    int L, int H, int V) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * H;
    if (idx >= total) return;
    int t = static_cast<int>(idx / H);
    int c = static_cast<int>(idx % H);
    int tid = token_ids[t];
    if (tid < 0 || tid >= V) tid = 0;
    float w = __bfloat162float(word_emb[static_cast<size_t>(tid) * H + c]);
    float tt = tok_type0 ? __bfloat162float(tok_type0[c]) : 0.0f;
    out[idx] = from_f32<ActT>(w + tt);
}

// Split packed QKV [L, 3 * nH * dh] -> head-major Q, K, V each [nH, L, dh]
template <typename ActT>
__global__ void dnabert2_split_qkv_kernel(
    const ActT* __restrict__ qkv,  // [L, 3 * H] where H = nH * dh
    ActT* __restrict__ Q,          // [nH, L, dh]
    ActT* __restrict__ K,          // [nH, L, dh]
    ActT* __restrict__ V,          // [nH, L, dh]
    int L, int nH, int dh) {
    int H = nH * dh;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * H;
    if (idx >= total) return;
    int t = static_cast<int>(idx / H);
    int rem = static_cast<int>(idx % H);
    int h = rem / dh;
    int d = rem % dh;
    size_t dst = (static_cast<size_t>(h) * L + t) * dh + d;
    size_t src_base = static_cast<size_t>(t) * (3 * H);
    Q[dst] = qkv[src_base + rem];
    K[dst] = qkv[src_base + H + rem];
    V[dst] = qkv[src_base + 2 * H + rem];
}

// MosaicBERT GEGLU split: in[L, 2 * D] -> out[L, D] = gelu_exact(in[:, :D]) * in[:, D:]
template <typename ActT>
__global__ void dnabert2_geglu_split_kernel(
    const ActT* __restrict__ gated_both,  // [L, 2 * D]
    ActT* __restrict__ out,               // [L, D]
    int L, int D) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(L) * D;
    if (idx >= total) return;
    int t = static_cast<int>(idx / D);
    int c = static_cast<int>(idx % D);
    size_t row_off = static_cast<size_t>(t) * (2 * D);
    float a = gelu_exact_f32(to_f32(gated_both[row_off + c]));
    if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
        a = __bfloat162float(__float2bfloat16_rn(a));
    }
    float b = to_f32(gated_both[row_off + D + c]);
    out[idx] = from_f32<ActT>(a * b);
}

// In-place exact GELU for MLM prediction head transform
template <typename ActT>
__global__ void dnabert2_gelu_inplace_kernel(ActT* __restrict__ x, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        x[idx] = from_f32<ActT>(gelu_exact_f32(to_f32(x[idx])));
    }
}

template <typename ActT>
void capture_tensor_f32(const std::string& key,
                        const ActT* d_ptr,
                        int rows, int cols,
                        cudaStream_t stream,
                        std::unordered_map<std::string, LayerCapture>& out) {
    LayerCapture cap;
    cap.name = key;
    cap.rows = rows;
    cap.cols = cols;
    size_t n = static_cast<size_t>(rows) * cols;
    cap.data_f32.resize(n);
    if constexpr (std::is_same<ActT, float>::value) {
        CUDA_CHECK(cudaMemcpyAsync(cap.data_f32.data(), d_ptr, n * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    } else {
        std::vector<__nv_bfloat16> tmp(n);
        CUDA_CHECK(cudaMemcpyAsync(tmp.data(), d_ptr, n * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (size_t i = 0; i < n; ++i) cap.data_f32[i] = __bfloat162float(tmp[i]);
    }
    out[key] = std::move(cap);
}

}  // namespace

DnaBert2Engine::~DnaBert2Engine() {
    release();
}

void DnaBert2Engine::release() {
    if (d_alibi_slopes_) {
        cudaFree(d_alibi_slopes_);
        d_alibi_slopes_ = nullptr;
    }
    scratch_.release();
    gemm_.release();
    weights_.release();
    if (stream_) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
    layers_.clear();
    loaded_ = false;
}

void DnaBert2Engine::load(const std::string& cudw_path, PrecisionMode precision) {
    release();
    precision_ = precision;
    CUDA_CHECK(cudaStreamCreate(&stream_));
    gemm_.init(stream_);
    gemm_.set_exact_math(precision == PrecisionMode::Exact);

    weights_.load(cudw_path, stream_);
    cfg_ = DnaBert2Config::from_json(weights_.meta_json());
    resolve_weight_pointers();

    auto slopes = DnaBert2Config::compute_alibi_slopes(cfg_.num_attention_heads);
    CUDA_CHECK(cudaMalloc(&d_alibi_slopes_, slopes.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpyAsync(d_alibi_slopes_, slopes.data(),
                               slopes.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    scratch_.reserve(64ULL << 20);
    loaded_ = true;
}

void DnaBert2Engine::resolve_weight_pointers() {
    word_emb_w_ = weights_.bf16("bert.embeddings.word_embeddings.weight");
    if (weights_.has("bert.embeddings.token_type_embeddings.weight")) {
        tok_type_emb_w_ = weights_.bf16("bert.embeddings.token_type_embeddings.weight");
    }
    emb_ln_w_ = weights_.bf16("bert.embeddings.LayerNorm.weight");
    emb_ln_b_ = weights_.bf16("bert.embeddings.LayerNorm.bias");

    layers_.resize(cfg_.num_hidden_layers);
    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        auto& lp = layers_[i];
        std::string p = "bert.encoder.layer." + std::to_string(i) + ".";
        lp.wqkv_w = weights_.bf16(p + "attention.self.Wqkv.weight");
        lp.wqkv_b = weights_.bf16(p + "attention.self.Wqkv.bias");
        lp.attn_out_w = weights_.bf16(p + "attention.output.dense.weight");
        lp.attn_out_b = weights_.bf16(p + "attention.output.dense.bias");
        lp.attn_ln_w = weights_.bf16(p + "attention.output.LayerNorm.weight");
        lp.attn_ln_b = weights_.bf16(p + "attention.output.LayerNorm.bias");

        lp.mlp_gate_w = weights_.bf16(p + "mlp.gated_layers.weight");
        lp.mlp_wo_w = weights_.bf16(p + "mlp.wo.weight");
        lp.mlp_wo_b = weights_.bf16(p + "mlp.wo.bias");
        lp.mlp_ln_w = weights_.bf16(p + "mlp.layernorm.weight");
        lp.mlp_ln_b = weights_.bf16(p + "mlp.layernorm.bias");
    }

    has_mlm_head_ = weights_.has("cls.predictions.transform.dense.weight") &&
                    weights_.has("cls.predictions.decoder.weight");
    if (has_mlm_head_) {
        mlm_dense_w_ = weights_.bf16("cls.predictions.transform.dense.weight");
        mlm_dense_b_ = weights_.bf16("cls.predictions.transform.dense.bias");
        mlm_ln_w_ = weights_.bf16("cls.predictions.transform.LayerNorm.weight");
        mlm_ln_b_ = weights_.bf16("cls.predictions.transform.LayerNorm.bias");
        mlm_dec_w_ = weights_.bf16("cls.predictions.decoder.weight");
        if (weights_.has("cls.predictions.decoder.bias")) {
            mlm_dec_b_ = weights_.bf16("cls.predictions.decoder.bias");
        }
    }
}

template <typename ActT>
void DnaBert2Engine::run_forward_impl(const std::vector<int32_t>& tokens,
                                      const std::vector<std::string>& capture_layers,
                                      bool return_mlm_logits,
                                      EmbedResult& res) {
    const int L = static_cast<int>(tokens.size());
    const int H = cfg_.hidden_size;
    const int nH = cfg_.num_attention_heads;
    const int dh = cfg_.head_dim();
    const int D_mlp = cfg_.intermediate_size;
    const int V = cfg_.vocab_size;

    std::unordered_set<std::string> cap_set(capture_layers.begin(), capture_layers.end());
    auto maybe_capture = [&](const std::string& key, const ActT* ptr, int cols) {
        if (!cap_set.empty() && cap_set.count(key)) {
            capture_tensor_f32<ActT>(key, ptr, L, cols, stream_, res.layers);
        }
    };

    ArenaScope sc(scratch_);
    int32_t* d_tokens = scratch_.alloc<int32_t>(L);
    CUDA_CHECK(cudaMemcpyAsync(d_tokens, tokens.data(), L * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_));

    size_t lh = static_cast<size_t>(L) * H;
    ActT* x = scratch_.alloc<ActT>(lh);
    ActT* tmp_x = scratch_.alloc<ActT>(lh);
    ActT* sub_out = scratch_.alloc<ActT>(lh);

    // 1. Embeddings + token_type_embeddings[0] + LayerNorm
    dnabert2_embed_kernel<ActT><<<(lh + 255) / 256, 256, 0, stream_>>>(
        d_tokens, word_emb_w_, tok_type_emb_w_, tmp_x, L, H, V);
    ops::launch_layernorm<ActT>(tmp_x, nullptr, emb_ln_w_, emb_ln_b_,
                                x, nullptr, L, H, cfg_.layer_norm_eps, stream_);
    maybe_capture("embeddings", x, H);

    // 2. Encoder stack (Post-LN ALiBi Attention + Post-LN GEGLU MLP)
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(dh));
    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        const auto& lp = layers_[i];
        std::string blk = "layer." + std::to_string(i);

        // 2a. Bidirectional ALiBi Self-Attention
        {
            ArenaScope attn_sc(scratch_);
            ActT* qkv = scratch_.alloc<ActT>(static_cast<size_t>(L) * 3 * H);
            if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
                gemm_.linear_bf16(x, lp.wqkv_w, lp.wqkv_b, qkv, L, 3 * H, H);
            } else {
                gemm_.linear_f32_from_bf16w(x, lp.wqkv_w, lp.wqkv_b, qkv, L, 3 * H, H, scratch_);
            }

            ActT* Q = scratch_.alloc<ActT>(lh);
            ActT* K = scratch_.alloc<ActT>(lh);
            ActT* V_buf = scratch_.alloc<ActT>(lh);
            dnabert2_split_qkv_kernel<ActT><<<(lh + 255) / 256, 256, 0, stream_>>>(
                qkv, Q, K, V_buf, L, nH, dh);

            ActT* attn_ctx = scratch_.alloc<ActT>(lh);
            ops::FlashAttnParams fa;
            fa.L = L;
            fa.nH = nH;
            fa.nKV = nH;
            fa.dh = dh;
            fa.scale = attn_scale;
            fa.causal = false;
            fa.bias_mode = ops::AttnBiasMode::ALiBi;
            fa.alibi_slopes = d_alibi_slopes_;
            ops::launch_flash_attn<ActT>(Q, K, V_buf, attn_ctx, fa, stream_);

            if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
                gemm_.linear_bf16(attn_ctx, lp.attn_out_w, lp.attn_out_b, sub_out, L, H, H);
            } else {
                gemm_.linear_f32_from_bf16w(attn_ctx, lp.attn_out_w, lp.attn_out_b, sub_out, L, H, H, scratch_);
            }
        }
        // Post-LN: x = LayerNorm(sub_out + x)
        ops::launch_layernorm<ActT>(sub_out, x, lp.attn_ln_w, lp.attn_ln_b,
                                    tmp_x, nullptr, L, H, cfg_.layer_norm_eps, stream_);
        std::swap(x, tmp_x);

        // 2b. GEGLU MLP
        {
            ArenaScope mlp_sc(scratch_);
            ActT* gated_both = scratch_.alloc<ActT>(static_cast<size_t>(L) * 2 * D_mlp);
            if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
                gemm_.linear_bf16(x, lp.mlp_gate_w, nullptr, gated_both, L, 2 * D_mlp, H);
            } else {
                gemm_.linear_f32_from_bf16w(x, lp.mlp_gate_w, nullptr, gated_both, L, 2 * D_mlp, H, scratch_);
            }

            size_t ld = static_cast<size_t>(L) * D_mlp;
            ActT* gated_out = scratch_.alloc<ActT>(ld);
            dnabert2_geglu_split_kernel<ActT><<<(ld + 255) / 256, 256, 0, stream_>>>(
                gated_both, gated_out, L, D_mlp);

            if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
                gemm_.linear_bf16(gated_out, lp.mlp_wo_w, lp.mlp_wo_b, sub_out, L, H, D_mlp);
            } else {
                gemm_.linear_f32_from_bf16w(gated_out, lp.mlp_wo_w, lp.mlp_wo_b, sub_out, L, H, D_mlp, scratch_);
            }
        }
        // Post-LN: x = LayerNorm(sub_out + x)
        ops::launch_layernorm<ActT>(sub_out, x, lp.mlp_ln_w, lp.mlp_ln_b,
                                    tmp_x, nullptr, L, H, cfg_.layer_norm_eps, stream_);
        std::swap(x, tmp_x);
        maybe_capture(blk, x, H);
    }

    maybe_capture("last_hidden", x, H);

    // Copy final hidden states [L, H] to host FP32
    res.last_hidden_f32.resize(lh);
    if constexpr (std::is_same<ActT, float>::value) {
        CUDA_CHECK(cudaMemcpyAsync(res.last_hidden_f32.data(), x, lh * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream_));
    } else {
        std::vector<__nv_bfloat16> tmp_h(lh);
        CUDA_CHECK(cudaMemcpyAsync(tmp_h.data(), x, lh * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        for (size_t i = 0; i < lh; ++i) res.last_hidden_f32[i] = __bfloat162float(tmp_h[i]);
    }

    // Optional MLM head: LayerNorm(GELU(dense(x))) @ decoder^T + bias
    if (return_mlm_logits) {
        if (!has_mlm_head_) {
            throw std::runtime_error("DNABERT-2 checkpoint does not contain cls.predictions MLM head");
        }
        ArenaScope mlm_sc(scratch_);
        ActT* t1 = scratch_.alloc<ActT>(lh);
        ActT* t2 = scratch_.alloc<ActT>(lh);
        if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
            gemm_.linear_bf16(x, mlm_dense_w_, mlm_dense_b_, t1, L, H, H);
        } else {
            gemm_.linear_f32_from_bf16w(x, mlm_dense_w_, mlm_dense_b_, t1, L, H, H, scratch_);
        }
        dnabert2_gelu_inplace_kernel<ActT><<<(lh + 255) / 256, 256, 0, stream_>>>(t1, lh);
        ops::launch_layernorm<ActT>(t1, nullptr, mlm_ln_w_, mlm_ln_b_,
                                    t2, nullptr, L, H, cfg_.layer_norm_eps, stream_);

        float* d_logits = scratch_.alloc<float>(static_cast<size_t>(L) * V);
        if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
            gemm_.linear_bf16_f32out(t2, mlm_dec_w_, mlm_dec_b_, d_logits, L, V, H);
        } else {
            gemm_.linear_f32_from_bf16w(t2, mlm_dec_w_, mlm_dec_b_, d_logits, L, V, H, scratch_);
        }
        res.mlm_logits_f32.resize(static_cast<size_t>(L) * V);
        CUDA_CHECK(cudaMemcpyAsync(res.mlm_logits_f32.data(), d_logits,
                                   static_cast<size_t>(L) * V * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream_));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    CUDA_CHECK(cudaGetLastError());
}

EmbedResult DnaBert2Engine::forward_tokens(const std::vector<int32_t>& tokens,
                                           const std::vector<std::string>& capture_layers,
                                           bool return_mlm_logits) {
    if (!loaded_) throw std::runtime_error("DnaBert2Engine not loaded");
    if (tokens.empty()) throw std::runtime_error("forward_tokens requires non-empty tokens");

    auto t0 = std::chrono::steady_clock::now();
    EmbedResult res;
    res.L = static_cast<int>(tokens.size());
    res.H = cfg_.hidden_size;
    res.V = cfg_.vocab_size;
    res.token_ids = tokens;

    if (precision_ == PrecisionMode::Fast) {
        run_forward_impl<__nv_bfloat16>(tokens, capture_layers, return_mlm_logits, res);
    } else {
        run_forward_impl<float>(tokens, capture_layers, return_mlm_logits, res);
    }

    auto t1 = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // Compute CLS (token 0) and mean-pooled [H] embeddings
    res.cls_embedding.assign(res.last_hidden_f32.begin(), res.last_hidden_f32.begin() + res.H);
    res.mean_embedding.assign(res.H, 0.0f);
    for (int t = 0; t < res.L; ++t) {
        const float* row = res.last_hidden_f32.data() + static_cast<size_t>(t) * res.H;
        for (int c = 0; c < res.H; ++c) res.mean_embedding[c] += row[c];
    }
    float inv_l = 1.0f / static_cast<float>(res.L);
    for (float& v : res.mean_embedding) v *= inv_l;
    return res;
}

}  // namespace dnabert2
}  // namespace vdna
