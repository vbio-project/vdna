#include "dnabert2_metal.hpp"

#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <unordered_set>

namespace vdna {
namespace metal {

extern const char* COMMON_OPS_MSL;
extern const char* DNABERT2_MSL;

void DnaBert2MetalEngine::release() {
    alibi_slopes_.release();
    scratch_.release();
    weights_.release();
    loaded_ = false;
}

void DnaBert2MetalEngine::load(const std::string& cudw_path, PrecisionMode precision) {
    release();
    precision_ = precision;
    bool exact = (precision == PrecisionMode::Exact);
    ctx_.register_source("common_ops", COMMON_OPS_MSL, exact);
    ctx_.register_source("dnabert2", DNABERT2_MSL, exact);

    weights_.load(cudw_path, !exact);
    cfg_ = vdna::dnabert2::DnaBert2Config::from_json(weights_.meta_json());
    has_tok_type_ = weights_.has("bert.embeddings.token_type_embeddings.weight");
    has_mlm_head_ = weights_.has("cls.predictions.transform.dense.weight") &&
                    weights_.has("cls.predictions.decoder.weight");

    auto slopes = vdna::dnabert2::DnaBert2Config::compute_alibi_slopes(cfg_.num_attention_heads);
    alibi_slopes_.allocate(slopes.size() * sizeof(float));
    std::memcpy(alibi_slopes_.cpu_ptr, slopes.data(), slopes.size() * sizeof(float));
    loaded_ = true;
}

DnaBert2EmbedResult DnaBert2MetalEngine::embed_sequence(
    const std::string& seq,
    const std::vector<std::string>& capture_layers,
    bool return_mlm_logits) {
    if (!loaded_) throw std::runtime_error("DnaBert2MetalEngine not loaded");
    auto tokens = cfg_.encode(seq, true);
    int L = static_cast<int>(tokens.size());
    int H = cfg_.hidden_size;
    int nH = cfg_.num_attention_heads;
    int dh = cfg_.head_dim();
    int D_mlp = cfg_.intermediate_size;
    int V = cfg_.vocab_size;
    bool use_f16 = (precision_ == PrecisionMode::Fast);

    auto t0 = std::chrono::steady_clock::now();

    // Pre-reserve scratch before batching so MTLBuffer never relocates mid-command-buffer!
    size_t est_bytes = (static_cast<size_t>(L) * (H * 12 + D_mlp * 6 + V) +
                        static_cast<size_t>(nH) * L * L * 2) *
                           sizeof(float) +
                       (16ULL << 20);
    scratch_.reset();
    scratch_.reserve(est_bytes);

    std::unordered_set<std::string> want(capture_layers.begin(), capture_layers.end());
    DnaBert2EmbedResult res;
    res.L = L;
    res.H = H;
    res.V = V;
    res.token_ids = tokens;

    auto maybe_capture = [&](const std::string& name, const MetalSlice& sl, int rows, int cols) {
        if (!want.count(name)) return;
        ctx_.commit_and_wait();
        LayerCapture cap;
        cap.name = name;
        cap.rows = rows;
        cap.cols = cols;
        cap.data_f32.resize(static_cast<size_t>(rows) * cols);
        std::memcpy(cap.data_f32.data(), sl.ptr<float>(), cap.data_f32.size() * sizeof(float));
        res.layers[name] = std::move(cap);
        ctx_.begin_batch();
    };

    MetalSlice d_tok = scratch_.alloc<int32_t>(L);
    std::memcpy(d_tok.ptr<int32_t>(), tokens.data(), static_cast<size_t>(L) * sizeof(int32_t));

    MetalSlice x = scratch_.alloc<float>(static_cast<size_t>(L) * H);
    MetalSlice tmp_h = scratch_.alloc<float>(static_cast<size_t>(L) * H);
    MetalSlice qkv = scratch_.alloc<float>(static_cast<size_t>(L) * 3 * H);
    MetalSlice Q = scratch_.alloc<float>(static_cast<size_t>(nH) * L * dh);
    MetalSlice K = scratch_.alloc<float>(static_cast<size_t>(nH) * L * dh);
    MetalSlice V_buf = scratch_.alloc<float>(static_cast<size_t>(nH) * L * dh);
    MetalSlice scores = scratch_.alloc<float>(static_cast<size_t>(nH) * L * L);
    MetalSlice ctx_h = scratch_.alloc<float>(static_cast<size_t>(nH) * L * dh);
    MetalSlice ctx_flat = scratch_.alloc<float>(static_cast<size_t>(L) * H);
    MetalSlice mlp_2d = scratch_.alloc<float>(static_cast<size_t>(L) * 2 * D_mlp);
    MetalSlice mlp_d = scratch_.alloc<float>(static_cast<size_t>(L) * D_mlp);

    MetalSlice slopes_sl{alibi_slopes_.mtl_buf, alibi_slopes_.cpu_ptr, 0, alibi_slopes_.bytes};
    MetalSlice word_emb = weights_.f32("bert.embeddings.word_embeddings.weight");
    MetalSlice tok_emb = has_tok_type_ ? weights_.f32("bert.embeddings.token_type_embeddings.weight") : word_emb;
    MetalSlice emb_ln_w = weights_.f32("bert.embeddings.LayerNorm.weight");
    MetalSlice emb_ln_b = weights_.f32("bert.embeddings.LayerNorm.bias");

    ctx_.begin_batch();

    // 1. Embeddings + LayerNorm
    struct { uint32_t L, H, V; int32_t has_tt; } ep{
        static_cast<uint32_t>(L), static_cast<uint32_t>(H), static_cast<uint32_t>(V), has_tok_type_ ? 1 : 0};
    ctx_.dispatch_1d("db2_word_emb_lookup", static_cast<size_t>(L) * H, 256,
                     {{d_tok, 0}, {word_emb, 1}, {tok_emb, 2}, {tmp_h, 3}}, &ep, sizeof(ep), 4);
    ctx_.layernorm(tmp_h, nullptr, emb_ln_w, &emb_ln_b, x, nullptr, L, H, cfg_.layer_norm_eps);
    maybe_capture("embeddings", x, L, H);

    // 2. Encoder layers
    float attn_scale = 1.0f / std::sqrt(static_cast<float>(dh));
    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        std::string p = "bert.encoder.layer." + std::to_string(i) + ".";
        const auto& wqkv_tv = weights_.get(p + "attention.self.Wqkv.weight");
        MetalSlice wqkv_b = weights_.f32(p + "attention.self.Wqkv.bias");
        const auto& wo_tv = weights_.get(p + "attention.output.dense.weight");
        MetalSlice wo_b = weights_.f32(p + "attention.output.dense.bias");
        MetalSlice attn_ln_w = weights_.f32(p + "attention.output.LayerNorm.weight");
        MetalSlice attn_ln_b = weights_.f32(p + "attention.output.LayerNorm.bias");

        ctx_.linear(L, 3 * H, H, x, wqkv_tv, &wqkv_b, qkv, precision_, scratch_);

        struct { uint32_t L, nH, dh; } sp{static_cast<uint32_t>(L), static_cast<uint32_t>(nH), static_cast<uint32_t>(dh)};
        ctx_.dispatch_1d("db2_split_qkv", static_cast<size_t>(L) * H, 256,
                         {{qkv, 0}, {Q, 1}, {K, 2}, {V_buf, 3}}, &sp, sizeof(sp), 4);

        if (use_f16) {
            MetalArenaScope sc(scratch_);
            MetalSlice Q16 = scratch_.alloc<uint16_t>(static_cast<size_t>(nH) * L * dh);
            MetalSlice K16 = scratch_.alloc<uint16_t>(static_cast<size_t>(nH) * L * dh);
            MetalSlice V16 = scratch_.alloc<uint16_t>(static_cast<size_t>(nH) * L * dh);
            MetalSlice P16 = scratch_.alloc<uint16_t>(static_cast<size_t>(nH) * L * L);
            ctx_.cast_f32_to_f16(Q, Q16, static_cast<size_t>(nH) * L * dh);
            ctx_.cast_f32_to_f16(K, K16, static_cast<size_t>(nH) * L * dh);
            ctx_.cast_f32_to_f16(V_buf, V16, static_cast<size_t>(nH) * L * dh);
            ctx_.gemm_batched(nH, false, true, L, L, dh, Q16, L * dh, K16, L * dh, scores, L * L, 1.0f, 0.0f, true);
            struct { uint32_t nH, L; float scale; } ap{static_cast<uint32_t>(nH), static_cast<uint32_t>(L), attn_scale};
            ctx_.dispatch_grid("db2_alibi_softmax_inplace", static_cast<uint32_t>(nH * L), 1, 1, 256, 1, 1,
                               {{scores, 0}, {slopes_sl, 1}}, &ap, sizeof(ap), 2);
            ctx_.cast_f32_to_f16(scores, P16, static_cast<size_t>(nH) * L * L);
            ctx_.gemm_batched(nH, false, false, L, dh, L, P16, L * L, V16, L * dh, ctx_h, L * dh, 1.0f, 0.0f, true);
        } else {
            ctx_.gemm_batched(nH, false, true, L, L, dh, Q, L * dh, K, L * dh, scores, L * L, 1.0f, 0.0f, false);
            struct { uint32_t nH, L; float scale; } ap{static_cast<uint32_t>(nH), static_cast<uint32_t>(L), attn_scale};
            ctx_.dispatch_grid("db2_alibi_softmax_inplace", static_cast<uint32_t>(nH * L), 1, 1, 256, 1, 1,
                               {{scores, 0}, {slopes_sl, 1}}, &ap, sizeof(ap), 2);
            ctx_.gemm_batched(nH, false, false, L, dh, L, scores, L * L, V_buf, L * dh, ctx_h, L * dh, 1.0f, 0.0f, false);
        }

        struct { uint32_t N, H, D; } tp{static_cast<uint32_t>(L), static_cast<uint32_t>(nH), static_cast<uint32_t>(dh)};
        ctx_.dispatch_1d("db2_hnd_to_nhd", static_cast<size_t>(L) * H, 256, {{ctx_h, 0}, {ctx_flat, 1}}, &tp, sizeof(tp), 2);
        ctx_.linear(L, H, H, ctx_flat, wo_tv, &wo_b, tmp_h, precision_, scratch_);
        // Post-LN residual: x = LayerNorm(tmp_h + x)
        ctx_.layernorm(tmp_h, &x, attn_ln_w, &attn_ln_b, x, nullptr, L, H, cfg_.layer_norm_eps);

        // GEGLU MLP + Post-LN residual
        const auto& gate_tv = weights_.get(p + "mlp.gated_layers.weight");
        const auto& mlp_wo_tv = weights_.get(p + "mlp.wo.weight");
        MetalSlice mlp_wo_b = weights_.f32(p + "mlp.wo.bias");
        MetalSlice mlp_ln_w = weights_.f32(p + "mlp.layernorm.weight");
        MetalSlice mlp_ln_b = weights_.f32(p + "mlp.layernorm.bias");

        ctx_.linear(L, 2 * D_mlp, H, x, gate_tv, nullptr, mlp_2d, precision_, scratch_);
        struct { uint32_t L, D; } gp{static_cast<uint32_t>(L), static_cast<uint32_t>(D_mlp)};
        ctx_.dispatch_1d("db2_geglu_split", static_cast<size_t>(L) * D_mlp, 256,
                         {{mlp_2d, 0}, {mlp_d, 1}}, &gp, sizeof(gp), 2);
        ctx_.linear(L, H, D_mlp, mlp_d, mlp_wo_tv, &mlp_wo_b, tmp_h, precision_, scratch_);
        ctx_.layernorm(tmp_h, &x, mlp_ln_w, &mlp_ln_b, x, nullptr, L, H, cfg_.layer_norm_eps);

        maybe_capture("layer." + std::to_string(i), x, L, H);
    }
    maybe_capture("last_hidden", x, L, H);

    MetalSlice mean_sl = scratch_.alloc<float>(H);
    ctx_.mean_pool_rows(x, mean_sl, L, H);

    MetalSlice mlm_logits_sl{};
    if (return_mlm_logits && has_mlm_head_) {
        const auto& d_tv = weights_.get("cls.predictions.transform.dense.weight");
        MetalSlice d_b = weights_.f32("cls.predictions.transform.dense.bias");
        MetalSlice ln_w = weights_.f32("cls.predictions.transform.LayerNorm.weight");
        MetalSlice ln_b = weights_.f32("cls.predictions.transform.LayerNorm.bias");
        const auto& dec_tv = weights_.get("cls.predictions.decoder.weight");
        MetalSlice dec_b = weights_.f32("cls.predictions.decoder.bias");

        ctx_.linear(L, H, H, x, d_tv, &d_b, tmp_h, precision_, scratch_, 2);  // act_mode=2: GELU exact
        ctx_.layernorm(tmp_h, nullptr, ln_w, &ln_b, ctx_flat, nullptr, L, H, cfg_.layer_norm_eps);
        mlm_logits_sl = scratch_.alloc<float>(static_cast<size_t>(L) * V);
        ctx_.linear(L, V, H, ctx_flat, dec_tv, &dec_b, mlm_logits_sl, precision_, scratch_);
    }

    ctx_.commit_and_wait();

    // Zero-copy read directly from unified shared memory!
    res.last_hidden_f32.resize(static_cast<size_t>(L) * H);
    std::memcpy(res.last_hidden_f32.data(), x.ptr<float>(), res.last_hidden_f32.size() * sizeof(float));
    res.mean_embedding.resize(H);
    std::memcpy(res.mean_embedding.data(), mean_sl.ptr<float>(), static_cast<size_t>(H) * sizeof(float));
    res.cls_embedding.assign(res.last_hidden_f32.begin(), res.last_hidden_f32.begin() + H);
    if (return_mlm_logits && mlm_logits_sl.valid()) {
        res.mlm_logits_f32.resize(static_cast<size_t>(L) * V);
        std::memcpy(res.mlm_logits_f32.data(), mlm_logits_sl.ptr<float>(),
                    res.mlm_logits_f32.size() * sizeof(float));
    }

    auto t1 = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

}  // namespace metal
}  // namespace vdna
