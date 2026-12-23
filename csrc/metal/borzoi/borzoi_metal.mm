#include "borzoi_metal.hpp"

#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <unordered_set>

namespace vdna {
namespace metal {

extern const char* COMMON_OPS_MSL;
extern const char* CONV_RELPOS_MSL;

namespace {

std::vector<float> build_borzoi_rel_pos(int L, int seq_len_train, int R) {
    const int n_pos = 2 * L - 1;
    const int nb = R / 2;
    std::vector<float> out(static_cast<size_t>(n_pos) * R, 0.0f);
    double pow_rate = std::exp(std::log(static_cast<double>(seq_len_train) + 1.0) / static_cast<double>(nb));
    std::vector<float> cw(nb);
    for (int c = 0; c < nb; ++c) {
        cw[c] = static_cast<float>(std::pow(pow_rate, static_cast<double>(c + 1))) - 1.0f;
    }
    for (int p = 0; p < n_pos; ++p) {
        int dist = p - (L - 1);
        float ad = static_cast<float>(std::abs(dist));
        float sgn = (dist > 0) ? 1.0f : ((dist < 0) ? -1.0f : 0.0f);
        float* row = out.data() + static_cast<size_t>(p) * R;
        for (int c = 0; c < nb; ++c) {
            float m = (cw[c] > ad) ? 1.0f : 0.0f;
            row[c] = m;
            row[nb + c] = sgn * m;
        }
    }
    return out;
}

void run_cb_k5(MetalContext& ctx, MetalWeightSlab& w, MetalArena& scratch,
               const MetalSlice& x_in, const MetalSlice& y_out,
               const std::string& p, int L, int c_in, int c_out, PrecisionMode mode) {
    MetalArenaScope sc(scratch);
    MetalSlice x_pad = scratch.alloc<float>(static_cast<size_t>(L + 4) * c_in);
    struct { uint32_t L, C, pad; int32_t act; } bnp{
        static_cast<uint32_t>(L), static_cast<uint32_t>(c_in), 2, 1};  // act=1: gelu_tanh
    ctx.dispatch_1d("bn_act_padded_f32", static_cast<size_t>(L + 4) * c_in, 256,
                    {{x_in, 0}, {w.f32(p + ".bn_scale"), 1}, {w.f32(p + ".bn_shift"), 2}, {x_pad, 3}},
                    &bnp, sizeof(bnp), 4);
    const auto& w5_tv = w.get(p + ".conv.weight");
    size_t tap_elems = static_cast<size_t>(c_out) * c_in;
    if (mode == PrecisionMode::Fast && w5_tv.slice_f16.valid()) {
        MetalArenaScope sc_k(scratch);
        MetalSlice x_pad16 = scratch.alloc<uint16_t>(static_cast<size_t>(L + 4) * c_in);
        ctx.cast_f32_to_f16(x_pad, x_pad16, static_cast<size_t>(L + 4) * c_in);
        for (int k = 0; k < 5; ++k) {
            MetalSlice xs = x_pad16.subslice(static_cast<size_t>(k) * c_in * 2, static_cast<size_t>(L) * c_in * 2);
            MetalSlice ws = w5_tv.slice_f16.subslice(static_cast<size_t>(k) * tap_elems * 2, tap_elems * 2);
            ctx.gemm_nt(L, c_out, c_in, xs, ws, y_out, 1.0f, (k == 0) ? 0.0f : 1.0f, true);
        }
    } else {
        for (int k = 0; k < 5; ++k) {
            MetalSlice xs = x_pad.subslice(static_cast<size_t>(k) * c_in * 4, static_cast<size_t>(L) * c_in * 4);
            MetalSlice ws = w5_tv.slice_f32.subslice(static_cast<size_t>(k) * tap_elems * 4, tap_elems * 4);
            ctx.gemm_nt(L, c_out, c_in, xs, ws, y_out, 1.0f, (k == 0) ? 0.0f : 1.0f, false);
        }
    }
    MetalSlice b = w.f32(p + ".conv.bias");
    ctx.add_bias_act_inplace(y_out, &b, L, c_out, 0);
}

void run_cb_k1(MetalContext& ctx, MetalWeightSlab& w, MetalArena& scratch,
               const MetalSlice& x_in, const MetalSlice& y_out,
               const std::string& p, int L, int c_in, int c_out, PrecisionMode mode) {
    MetalArenaScope sc(scratch);
    MetalSlice act = scratch.alloc<float>(static_cast<size_t>(L) * c_in);
    struct { uint32_t L, C, pad; int32_t act; } bnp{
        static_cast<uint32_t>(L), static_cast<uint32_t>(c_in), 0, 1};
    ctx.dispatch_1d("bn_act_padded_f32", static_cast<size_t>(L) * c_in, 256,
                    {{x_in, 0}, {w.f32(p + ".bn_scale"), 1}, {w.f32(p + ".bn_shift"), 2}, {act, 3}},
                    &bnp, sizeof(bnp), 4);
    MetalSlice b = w.f32(p + ".conv.bias");
    ctx.linear(L, c_out, c_in, act, w.get(p + ".conv.weight"), &b, y_out, mode, scratch);
}

}  // namespace

void BorzoiMetalEngine::release() {
    scratch_.release();
    weights_.release();
    loaded_ = false;
}

void BorzoiMetalEngine::load(const std::string& cudw_path, PrecisionMode precision) {
    release();
    precision_ = precision;
    bool exact = (precision == PrecisionMode::Exact);
    ctx_.register_source("common_ops", COMMON_OPS_MSL, exact);
    ctx_.register_source("conv_relpos", CONV_RELPOS_MSL, exact);

    weights_.load(cudw_path, !exact);
    cfg_ = vdna::borzoi::BorzoiConfig::from_json(weights_.meta_json());
    loaded_ = true;
}

BorzoiPredictResult BorzoiMetalEngine::predict(const std::string& seq,
                                               const std::string& head,
                                               int target_length_override,
                                               const std::vector<std::string>& capture_layers,
                                               bool return_embeddings) {
    if (!loaded_) throw std::runtime_error("BorzoiMetalEngine not loaded");
    const int L_bp = static_cast<int>(seq.size());
    if (L_bp < 128 || (L_bp % 128) != 0) {
        throw std::runtime_error("Borzoi input length must be a positive multiple of 128 bp");
    }

    auto t0 = std::chrono::steady_clock::now();
    const int D = cfg_.dim;
    const int H = cfg_.heads;
    const int d_qk = cfg_.attn_dim_key;
    const int d_v = cfg_.attn_dim_value;
    const int R = cfg_.num_rel_pos_features;
    const int C_fin = cfg_.final_channels;
    const bool use_f16 = (precision_ == PrecisionMode::Fast);

    const int L0 = L_bp / 2;
    const int L_unet0 = L_bp / 32;
    const int L_unet1 = L_bp / 64;
    const int L_tr = L_bp / 128;

    size_t est_bytes = std::max<size_t>(
        static_cast<size_t>(L_bp) * (cfg_.stem_channels * 2 + 128) * sizeof(float),
        static_cast<size_t>(H) * L_tr * (L_tr * 4 + 256) * sizeof(float)) + (256ULL << 20);
    scratch_.reset();
    scratch_.reserve(est_bytes);

    std::unordered_set<std::string> want(capture_layers.begin(), capture_layers.end());
    BorzoiPredictResult res;
    res.seq_len_bp = L_bp;
    res.trunk_bins = L_tr;
    res.unet_bins = L_unet0;
    res.emb_dim = C_fin;
    res.human_tracks = cfg_.human_tracks;
    res.mouse_tracks = cfg_.mouse_tracks;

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

    MetalSlice x_unet0 = scratch_.alloc<float>(static_cast<size_t>(L_unet0) * cfg_.res_tower_channels[5]);
    MetalSlice x_unet1 = scratch_.alloc<float>(static_cast<size_t>(L_unet1) * D);
    MetalSlice x_tr = scratch_.alloc<float>(static_cast<size_t>(L_tr) * D);

    // 1. Encoder (conv_dna + res_tower + unet1)
    {
        MetalArenaScope sc_enc(scratch_);
        MetalSlice x_cur = scratch_.alloc<float>(static_cast<size_t>(L0) * cfg_.stem_channels);
        {
            MetalArenaScope sc_s(scratch_);
            MetalSlice d_seq = scratch_.alloc<uint8_t>(L_bp);
            std::memcpy(d_seq.ptr<uint8_t>(), seq.data(), static_cast<size_t>(L_bp));
            MetalSlice im2col = scratch_.alloc<float>(static_cast<size_t>(L_bp) * 64);
            MetalSlice conv_out = scratch_.alloc<float>(static_cast<size_t>(L_bp) * cfg_.stem_channels);

            ctx_.begin_batch();
            struct { uint32_t L_bp; } sp{static_cast<uint32_t>(L_bp)};
            ctx_.dispatch_1d("dna_stem_im2col_k15_f32", L_bp, 256, {{d_seq, 0}, {im2col, 1}}, &sp, sizeof(sp), 2);
            MetalSlice dna_b = weights_.f32("conv_dna.bias");
            ctx_.linear(L_bp, cfg_.stem_channels, 64, im2col, weights_.get("conv_dna.weight_im2col"), &dna_b,
                        conv_out, precision_, scratch_);
            struct { uint32_t L_out, C; } mp{static_cast<uint32_t>(L0), static_cast<uint32_t>(cfg_.stem_channels)};
            ctx_.dispatch_1d("maxpool1d_2x_f32", static_cast<size_t>(L0) * cfg_.stem_channels, 256,
                             {{conv_out, 0}, {x_cur, 1}}, &mp, sizeof(mp), 2);
        }
        maybe_capture("conv_dna", x_cur, L0, cfg_.stem_channels);

        int cur_L = L0;
        for (int i = 0; i < 5; ++i) {
            int ci = cfg_.res_tower_channels[i];
            int co = cfg_.res_tower_channels[i + 1];
            std::string p = "res_tower." + std::to_string(i);
            if (i < 4) {
                int next_L = cur_L / 2;
                MetalSlice x_next = scratch_.alloc<float>(static_cast<size_t>(next_L) * co);
                {
                    MetalArenaScope sc_b(scratch_);
                    MetalSlice cy = scratch_.alloc<float>(static_cast<size_t>(cur_L) * co);
                    run_cb_k5(ctx_, weights_, scratch_, x_cur, cy, p, cur_L, ci, co, precision_);
                    struct { uint32_t L_out, C; } mp{static_cast<uint32_t>(next_L), static_cast<uint32_t>(co)};
                    ctx_.dispatch_1d("maxpool1d_2x_f32", static_cast<size_t>(next_L) * co, 256,
                                     {{cy, 0}, {x_next, 1}}, &mp, sizeof(mp), 2);
                }
                x_cur = x_next;
                cur_L = next_L;
            } else {
                run_cb_k5(ctx_, weights_, scratch_, x_cur, x_unet0, p, cur_L, ci, co, precision_);
            }
        }
        maybe_capture("x_unet0", x_unet0, L_unet0, cfg_.res_tower_channels[5]);

        MetalSlice p_u1 = scratch_.alloc<float>(static_cast<size_t>(L_unet1) * cfg_.res_tower_channels[5]);
        struct { uint32_t L_out, C; } mp1{static_cast<uint32_t>(L_unet1), static_cast<uint32_t>(cfg_.res_tower_channels[5])};
        ctx_.dispatch_1d("maxpool1d_2x_f32", static_cast<size_t>(L_unet1) * cfg_.res_tower_channels[5], 256,
                         {{x_unet0, 0}, {p_u1, 1}}, &mp1, sizeof(mp1), 2);
        run_cb_k5(ctx_, weights_, scratch_, p_u1, x_unet1, "unet1", L_unet1, cfg_.res_tower_channels[5], D, precision_);
        maybe_capture("x_unet1", x_unet1, L_unet1, D);

        struct { uint32_t L_out, C; } mp2{static_cast<uint32_t>(L_tr), static_cast<uint32_t>(D)};
        ctx_.dispatch_1d("maxpool1d_2x_f32", static_cast<size_t>(L_tr) * D, 256,
                         {{x_unet1, 0}, {x_tr, 1}}, &mp2, sizeof(mp2), 2);
    }

    // 2. Transformer (8 layers)
    const int L = L_tr;
    const int n_pos = 2 * L - 1;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(d_qk));
    const int qk_dim = H * d_qk;
    const int v_dim = H * d_v;
    const int twice_dim = D * 2;
    {
        MetalArenaScope sc_tr(scratch_);
        auto pos_host = build_borzoi_rel_pos(L, cfg_.seq_len_train, R);
        MetalSlice d_pos = scratch_.alloc<float>(pos_host.size());
        std::memcpy(d_pos.ptr<float>(), pos_host.data(), pos_host.size() * sizeof(float));

        MetalSlice ln_buf = scratch_.alloc<float>(static_cast<size_t>(L) * D);
        MetalSlice Q_flat = scratch_.alloc<float>(static_cast<size_t>(L) * qk_dim);
        MetalSlice K_flat = scratch_.alloc<float>(static_cast<size_t>(L) * qk_dim);
        MetalSlice V_flat = scratch_.alloc<float>(static_cast<size_t>(L) * v_dim);
        MetalSlice Rk_flat = scratch_.alloc<float>(static_cast<size_t>(n_pos) * qk_dim);
        MetalSlice Q_c = scratch_.alloc<float>(static_cast<size_t>(H) * L * d_qk);
        MetalSlice Q_p = scratch_.alloc<float>(static_cast<size_t>(H) * L * d_qk);
        MetalSlice K_h = scratch_.alloc<float>(static_cast<size_t>(H) * L * d_qk);
        MetalSlice V_h = scratch_.alloc<float>(static_cast<size_t>(H) * L * d_v);
        MetalSlice Rk_h = scratch_.alloc<float>(static_cast<size_t>(H) * n_pos * d_qk);
        MetalSlice content_logits = scratch_.alloc<float>(static_cast<size_t>(H) * L * L);
        MetalSlice rel_logits_raw = scratch_.alloc<float>(static_cast<size_t>(H) * L * n_pos);
        MetalSlice attn_probs = scratch_.alloc<float>(static_cast<size_t>(H) * L * L);
        MetalSlice attn_out_h = scratch_.alloc<float>(static_cast<size_t>(H) * L * d_v);
        MetalSlice attn_out_flat = scratch_.alloc<float>(static_cast<size_t>(L) * v_dim);
        MetalSlice mlp_mid = scratch_.alloc<float>(static_cast<size_t>(L) * twice_dim);

        for (int l = 0; l < cfg_.depth; ++l) {
            std::string p = "transformer." + std::to_string(l) + ".";
            MetalSlice aln_b = weights_.f32(p + "attn_ln.bias");
            ctx_.layernorm(x_tr, nullptr, weights_.f32(p + "attn_ln.weight"), &aln_b,
                           ln_buf, nullptr, L, D, cfg_.layer_norm_eps);

            ctx_.linear(L, qk_dim, D, ln_buf, weights_.get(p + "attn.to_q.weight"), nullptr, Q_flat, precision_, scratch_);
            ctx_.linear(L, qk_dim, D, ln_buf, weights_.get(p + "attn.to_k.weight"), nullptr, K_flat, precision_, scratch_);
            ctx_.linear(L, v_dim, D, ln_buf, weights_.get(p + "attn.to_v.weight"), nullptr, V_flat, precision_, scratch_);
            ctx_.linear(n_pos, qk_dim, R, d_pos, weights_.get(p + "attn.to_rel_k.weight"), nullptr, Rk_flat, precision_, scratch_);

            struct { uint32_t L, H, d_qk; float scale; } qp{
                static_cast<uint32_t>(L), static_cast<uint32_t>(H), static_cast<uint32_t>(d_qk), q_scale};
            ctx_.dispatch_1d("prep_relpos_q_f32", static_cast<size_t>(L) * qk_dim, 256,
                             {{Q_flat, 0}, {weights_.f32(p + "attn.rel_content_bias"), 1},
                              {weights_.f32(p + "attn.rel_pos_bias"), 2}, {Q_c, 3}, {Q_p, 4}},
                             &qp, sizeof(qp), 5);
            struct { uint32_t N, H, D; } tr_qk{static_cast<uint32_t>(L), static_cast<uint32_t>(H), static_cast<uint32_t>(d_qk)};
            ctx_.dispatch_1d("transpose_nhd_to_hnd_f32", static_cast<size_t>(L) * qk_dim, 256,
                             {{K_flat, 0}, {K_h, 1}}, &tr_qk, sizeof(tr_qk), 2);
            struct { uint32_t N, H, D; } tr_v{static_cast<uint32_t>(L), static_cast<uint32_t>(H), static_cast<uint32_t>(d_v)};
            ctx_.dispatch_1d("transpose_nhd_to_hnd_f32", static_cast<size_t>(L) * v_dim, 256,
                             {{V_flat, 0}, {V_h, 1}}, &tr_v, sizeof(tr_v), 2);
            struct { uint32_t N, H, D; } tr_rk{static_cast<uint32_t>(n_pos), static_cast<uint32_t>(H), static_cast<uint32_t>(d_qk)};
            ctx_.dispatch_1d("transpose_nhd_to_hnd_f32", static_cast<size_t>(n_pos) * qk_dim, 256,
                             {{Rk_flat, 0}, {Rk_h, 1}}, &tr_rk, sizeof(tr_rk), 2);

            if (use_f16) {
                MetalArenaScope sc_a(scratch_);
                MetalSlice Qc16 = scratch_.alloc<uint16_t>(static_cast<size_t>(H) * L * d_qk);
                MetalSlice Qp16 = scratch_.alloc<uint16_t>(static_cast<size_t>(H) * L * d_qk);
                MetalSlice K16 = scratch_.alloc<uint16_t>(static_cast<size_t>(H) * L * d_qk);
                MetalSlice Rk16 = scratch_.alloc<uint16_t>(static_cast<size_t>(H) * n_pos * d_qk);
                MetalSlice V16 = scratch_.alloc<uint16_t>(static_cast<size_t>(H) * L * d_v);
                MetalSlice P16 = scratch_.alloc<uint16_t>(static_cast<size_t>(H) * L * L);
                ctx_.cast_f32_to_f16(Q_c, Qc16, static_cast<size_t>(H) * L * d_qk);
                ctx_.cast_f32_to_f16(Q_p, Qp16, static_cast<size_t>(H) * L * d_qk);
                ctx_.cast_f32_to_f16(K_h, K16, static_cast<size_t>(H) * L * d_qk);
                ctx_.cast_f32_to_f16(Rk_h, Rk16, static_cast<size_t>(H) * n_pos * d_qk);
                ctx_.cast_f32_to_f16(V_h, V16, static_cast<size_t>(H) * L * d_v);
                ctx_.gemm_batched(H, false, true, L, L, d_qk, Qc16, L * d_qk, K16, L * d_qk, content_logits, L * L, 1.0f, 0.0f, true);
                ctx_.gemm_batched(H, false, true, L, n_pos, d_qk, Qp16, L * d_qk, Rk16, n_pos * d_qk, rel_logits_raw, L * n_pos, 1.0f, 0.0f, true);
                struct { uint32_t H, L; } rsp{static_cast<uint32_t>(H), static_cast<uint32_t>(L)};
                ctx_.dispatch_grid("fused_relshift_softmax_f32", static_cast<uint32_t>(H * L), 1, 1, 256, 1, 1,
                                   {{content_logits, 0}, {rel_logits_raw, 1}, {attn_probs, 2}}, &rsp, sizeof(rsp), 3);
                ctx_.cast_f32_to_f16(attn_probs, P16, static_cast<size_t>(H) * L * L);
                ctx_.gemm_batched(H, false, false, L, d_v, L, P16, L * L, V16, L * d_v, attn_out_h, L * d_v, 1.0f, 0.0f, true);
            } else {
                ctx_.gemm_batched(H, false, true, L, L, d_qk, Q_c, L * d_qk, K_h, L * d_qk, content_logits, L * L, 1.0f, 0.0f, false);
                ctx_.gemm_batched(H, false, true, L, n_pos, d_qk, Q_p, L * d_qk, Rk_h, n_pos * d_qk, rel_logits_raw, L * n_pos, 1.0f, 0.0f, false);
                struct { uint32_t H, L; } rsp{static_cast<uint32_t>(H), static_cast<uint32_t>(L)};
                ctx_.dispatch_grid("fused_relshift_softmax_f32", static_cast<uint32_t>(H * L), 1, 1, 256, 1, 1,
                                   {{content_logits, 0}, {rel_logits_raw, 1}, {attn_probs, 2}}, &rsp, sizeof(rsp), 3);
                ctx_.gemm_batched(H, false, false, L, d_v, L, attn_probs, L * L, V_h, L * d_v, attn_out_h, L * d_v, 1.0f, 0.0f, false);
            }

            ctx_.dispatch_1d("transpose_hnd_to_nhd_f32", static_cast<size_t>(L) * v_dim, 256,
                             {{attn_out_h, 0}, {attn_out_flat, 1}}, &tr_v, sizeof(tr_v), 2);
            MetalSlice out_b = weights_.f32(p + "attn.to_out.bias");
            ctx_.linear(L, D, v_dim, attn_out_flat, weights_.get(p + "attn.to_out.weight"), &out_b,
                        x_tr, precision_, scratch_, 0, 1.0f);

            MetalSlice mln_b = weights_.f32(p + "mlp_ln.bias");
            ctx_.layernorm(x_tr, nullptr, weights_.f32(p + "mlp_ln.weight"), &mln_b,
                           ln_buf, nullptr, L, D, cfg_.layer_norm_eps);
            MetalSlice fc1_b = weights_.f32(p + "mlp.fc1.bias");
            ctx_.linear(L, twice_dim, D, ln_buf, weights_.get(p + "mlp.fc1.weight"), &fc1_b,
                        mlp_mid, precision_, scratch_, 1);
            MetalSlice fc2_b = weights_.f32(p + "mlp.fc2.bias");
            ctx_.linear(L, D, twice_dim, mlp_mid, weights_.get(p + "mlp.fc2.weight"), &fc2_b,
                        x_tr, precision_, scratch_, 0, 1.0f);
            maybe_capture("transformer." + std::to_string(l), x_tr, L, D);
        }
    }

    // 3. U-Net Decoder
    MetalSlice dec_out = scratch_.alloc<float>(static_cast<size_t>(L_unet0) * D);
    {
        MetalArenaScope sc_dec(scratch_);
        MetalSlice h1 = scratch_.alloc<float>(static_cast<size_t>(L_unet1) * D);
        run_cb_k1(ctx_, weights_, scratch_, x_unet1, h1, "horizontal_conv1", L_unet1, D, D, precision_);
        MetalSlice u1 = scratch_.alloc<float>(static_cast<size_t>(L_tr) * D);
        run_cb_k1(ctx_, weights_, scratch_, x_tr, u1, "upsampling_unet1", L_tr, D, D, precision_);
        MetalSlice s1_in = scratch_.alloc<float>(static_cast<size_t>(L_unet1) * D);
        struct { uint32_t L_out, C; } us1{static_cast<uint32_t>(L_unet1), static_cast<uint32_t>(D)};
        ctx_.dispatch_1d("unet_upsample2x_skip_add_f32", static_cast<size_t>(L_unet1) * D, 256,
                         {{u1, 0}, {h1, 1}, {s1_in, 2}}, &us1, sizeof(us1), 3);
        MetalSlice s1_dw = scratch_.alloc<float>(static_cast<size_t>(L_unet1) * D);
        ctx_.dispatch_1d("depthwise_conv1d_k3_f32", static_cast<size_t>(L_unet1) * D, 256,
                         {{s1_in, 0}, {weights_.f32("separable1.dw.weight"), 1}, {s1_dw, 2}}, &us1, sizeof(us1), 3);
        MetalSlice s1_out = scratch_.alloc<float>(static_cast<size_t>(L_unet1) * D);
        MetalSlice s1_b = weights_.f32("separable1.pw.bias");
        ctx_.linear(L_unet1, D, D, s1_dw, weights_.get("separable1.pw.weight"), &s1_b, s1_out, precision_, scratch_);
        maybe_capture("separable1", s1_out, L_unet1, D);

        MetalSlice h0 = scratch_.alloc<float>(static_cast<size_t>(L_unet0) * D);
        run_cb_k1(ctx_, weights_, scratch_, x_unet0, h0, "horizontal_conv0", L_unet0, cfg_.res_tower_channels[5], D, precision_);
        MetalSlice u0 = scratch_.alloc<float>(static_cast<size_t>(L_unet1) * D);
        run_cb_k1(ctx_, weights_, scratch_, s1_out, u0, "upsampling_unet0", L_unet1, D, D, precision_);
        MetalSlice s0_in = scratch_.alloc<float>(static_cast<size_t>(L_unet0) * D);
        struct { uint32_t L_out, C; } us0{static_cast<uint32_t>(L_unet0), static_cast<uint32_t>(D)};
        ctx_.dispatch_1d("unet_upsample2x_skip_add_f32", static_cast<size_t>(L_unet0) * D, 256,
                         {{u0, 0}, {h0, 1}, {s0_in, 2}}, &us0, sizeof(us0), 3);
        MetalSlice s0_dw = scratch_.alloc<float>(static_cast<size_t>(L_unet0) * D);
        ctx_.dispatch_1d("depthwise_conv1d_k3_f32", static_cast<size_t>(L_unet0) * D, 256,
                         {{s0_in, 0}, {weights_.f32("separable0.dw.weight"), 1}, {s0_dw, 2}}, &us0, sizeof(us0), 3);
        MetalSlice s0_b = weights_.f32("separable0.pw.bias");
        ctx_.linear(L_unet0, D, D, s0_dw, weights_.get("separable0.pw.weight"), &s0_b, dec_out, precision_, scratch_);
    }
    maybe_capture("separable0", dec_out, L_unet0, D);

    // 4. Crop + Final Joined Convs + Head
    int default_crop = cfg_.return_center_bins_only ? cfg_.bins_to_return : (L_unet0 - 32);
    int target_len = target_length_override;
    if (target_len < 0) target_len = (L_unet0 >= default_crop) ? default_crop : L_unet0;
    int crop_start = 0, L_crop = L_unet0;
    if (target_len < L_unet0) {
        int neg_trim = (L_unet0 - target_len + 1) / 2;
        crop_start = neg_trim;
        L_crop = L_unet0 - 2 * neg_trim;
    }
    res.target_bins = L_crop;

    MetalSlice x_crop = dec_out.subslice(static_cast<size_t>(crop_start) * D * 4, static_cast<size_t>(L_crop) * D * 4);
    MetalSlice fj_in = scratch_.alloc<float>(static_cast<size_t>(L_crop) * D);
    struct { uint32_t L, C, pad; int32_t act; } fp_p{static_cast<uint32_t>(L_crop), static_cast<uint32_t>(D), 0, 1};
    ctx_.dispatch_1d("bn_act_padded_f32", static_cast<size_t>(L_crop) * D, 256,
                     {{x_crop, 0}, {weights_.f32("final_joined_convs.bn_scale"), 1},
                      {weights_.f32("final_joined_convs.bn_shift"), 2}, {fj_in, 3}},
                     &fp_p, sizeof(fp_p), 4);
    MetalSlice emb_buf = scratch_.alloc<float>(static_cast<size_t>(L_crop) * C_fin);
    MetalSlice fj_b = weights_.f32("final_joined_convs.conv.bias");
    ctx_.linear(L_crop, C_fin, D, fj_in, weights_.get("final_joined_convs.conv.weight"), &fj_b,
                emb_buf, precision_, scratch_, 3);  // act_mode=3: GELU tanh
    maybe_capture("final_joined_convs", emb_buf, L_crop, C_fin);

    MetalSlice mean_sl = scratch_.alloc<float>(C_fin);
    ctx_.mean_pool_rows(emb_buf, mean_sl, L_crop, C_fin);

    bool do_human = (head == "human" || head == "both") && weights_.has("heads.human.weight");
    bool do_mouse = (head == "mouse" || head == "both") && weights_.has("heads.mouse.weight");
    MetalSlice human_sl{}, mouse_sl{};
    if (do_human) {
        human_sl = scratch_.alloc<float>(static_cast<size_t>(L_crop) * cfg_.human_tracks);
        MetalSlice hb = weights_.f32("heads.human.bias");
        ctx_.linear(L_crop, cfg_.human_tracks, C_fin, emb_buf, weights_.get("heads.human.weight"), &hb,
                    human_sl, precision_, scratch_, 5);
    }
    if (do_mouse) {
        mouse_sl = scratch_.alloc<float>(static_cast<size_t>(L_crop) * cfg_.mouse_tracks);
        MetalSlice mb = weights_.f32("heads.mouse.bias");
        ctx_.linear(L_crop, cfg_.mouse_tracks, C_fin, emb_buf, weights_.get("heads.mouse.weight"), &mb,
                    mouse_sl, precision_, scratch_, 5);
    }

    ctx_.commit_and_wait();

    res.mean_embedding.resize(C_fin);
    std::memcpy(res.mean_embedding.data(), mean_sl.ptr<float>(), static_cast<size_t>(C_fin) * sizeof(float));
    if (return_embeddings) {
        res.embeddings_f32.resize(static_cast<size_t>(L_crop) * C_fin);
        std::memcpy(res.embeddings_f32.data(), emb_buf.ptr<float>(), res.embeddings_f32.size() * sizeof(float));
    }
    if (do_human) {
        res.human_f32.resize(static_cast<size_t>(L_crop) * cfg_.human_tracks);
        std::memcpy(res.human_f32.data(), human_sl.ptr<float>(), res.human_f32.size() * sizeof(float));
    }
    if (do_mouse) {
        res.mouse_f32.resize(static_cast<size_t>(L_crop) * cfg_.mouse_tracks);
        std::memcpy(res.mouse_f32.data(), mouse_sl.ptr<float>(), res.mouse_f32.size() * sizeof(float));
    }

    auto t1 = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

}  // namespace metal
}  // namespace vdna
