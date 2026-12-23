#include "enformer_metal.hpp"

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

std::vector<float> build_enformer_rel_pos(int L, int R, const float* tf_gammas, int tf_rows) {
    const int n_pos = 2 * L - 1;
    const int nb = R / 6;
    std::vector<float> out(static_cast<size_t>(n_pos) * R, 0.0f);

    std::vector<double> half_life(nb), center_widths(nb);
    double max_range = std::log(static_cast<double>(L)) / std::log(2.0);
    for (int c = 0; c < nb; ++c) {
        double t = (nb > 1) ? (3.0 + (max_range - 3.0) * c / static_cast<double>(nb - 1)) : 3.0;
        half_life[c] = std::pow(2.0, t);
        center_widths[c] = std::pow(2.0, static_cast<double>(c + 1)) - 1.0;
    }

    std::vector<float> gamma_feat(static_cast<size_t>(n_pos) * nb, 0.0f);
    if (tf_gammas && tf_rows == n_pos) {
        std::memcpy(gamma_feat.data(), tf_gammas, gamma_feat.size() * sizeof(float));
    } else {
        double stddev = static_cast<double>(L) / (2.0 * nb);
        double start_mean = static_cast<double>(L) / static_cast<double>(nb);
        std::vector<double> prob(static_cast<size_t>(n_pos) * nb, 0.0);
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
                double pr = 1e-8;
                if (x > 0.0) pr += std::exp((conc - 1.0) * std::log(x) - rate * x - log_z);
                prob[static_cast<size_t>(p) * nb + c] = pr;
                if (pr > cmax) cmax = pr;
            }
            for (int p = 0; p < n_pos; ++p) {
                gamma_feat[static_cast<size_t>(p) * nb + c] =
                    static_cast<float>(prob[static_cast<size_t>(p) * nb + c] / cmax);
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

}  // namespace

void EnformerMetalEngine::release() {
    scratch_.release();
    weights_.release();
    loaded_ = false;
}

void EnformerMetalEngine::load(const std::string& cudw_path, PrecisionMode precision) {
    release();
    precision_ = precision;
    bool exact = (precision == PrecisionMode::Exact);
    ctx_.register_source("common_ops", COMMON_OPS_MSL, exact);
    ctx_.register_source("conv_relpos", CONV_RELPOS_MSL, exact);

    weights_.load(cudw_path, !exact);
    cfg_ = vdna::enformer::EnformerConfig::from_json(weights_.meta_json());
    loaded_ = true;
}

EnformerPredictResult EnformerMetalEngine::predict(const std::string& seq,
                                                   const std::string& head,
                                                   int target_length_override,
                                                   const std::vector<std::string>& capture_layers,
                                                   bool return_embeddings) {
    if (!loaded_) throw std::runtime_error("EnformerMetalEngine not loaded");
    const int L_bp = static_cast<int>(seq.size());
    if (L_bp < cfg_.total_downsample()) {
        throw std::runtime_error("Enformer input length must be >= " + std::to_string(cfg_.total_downsample()));
    }

    auto t0 = std::chrono::steady_clock::now();
    const int half_dim = cfg_.half_dim();
    const int D = cfg_.dim;
    const int twice_dim = cfg_.twice_dim();
    const int H = cfg_.heads;
    const int d_qk = cfg_.attn_dim_key;
    const int d_v = cfg_.dim_value();
    const int R = cfg_.num_rel_pos_features();
    const bool use_f16 = (precision_ == PrecisionMode::Fast);

    // Pre-reserve unified Metal arena so MTLBuffer never relocates mid-batch
    size_t est_bytes = static_cast<size_t>(L_bp) * (half_dim * 4 + 128) * sizeof(float) + (256ULL << 20);
    scratch_.reset();
    scratch_.reserve(est_bytes);

    std::unordered_set<std::string> want(capture_layers.begin(), capture_layers.end());
    EnformerPredictResult res;
    res.seq_len_bp = L_bp;
    res.emb_dim = twice_dim;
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

    // 1. Stem
    int cur_L = L_bp;
    int stem_L_out = (cur_L + 1) / 2;
    MetalSlice x_cur = scratch_.alloc<float>(static_cast<size_t>(stem_L_out) * half_dim);
    {
        MetalArenaScope sc(scratch_);
        MetalSlice d_seq = scratch_.alloc<uint8_t>(L_bp);
        std::memcpy(d_seq.ptr<uint8_t>(), seq.data(), static_cast<size_t>(L_bp));
        MetalSlice im2col = scratch_.alloc<float>(static_cast<size_t>(L_bp) * 64);
        MetalSlice stem_buf = scratch_.alloc<float>(static_cast<size_t>(L_bp) * half_dim);
        MetalSlice act_buf = scratch_.alloc<float>(static_cast<size_t>(L_bp) * half_dim);

        ctx_.begin_batch();
        struct { uint32_t L_bp; } sp{static_cast<uint32_t>(L_bp)};
        ctx_.dispatch_1d("dna_stem_im2col_k15_f32", L_bp, 256, {{d_seq, 0}, {im2col, 1}}, &sp, sizeof(sp), 2);
        MetalSlice stem_b = weights_.f32("stem.0.bias");
        ctx_.linear(L_bp, half_dim, 64, im2col, weights_.get("stem.0.weight_im2col"), &stem_b,
                    stem_buf, precision_, scratch_);

        struct { uint32_t L, C, pad; int32_t act; } bnp{
            static_cast<uint32_t>(L_bp), static_cast<uint32_t>(half_dim), 0, 0};
        ctx_.dispatch_1d("bn_act_padded_f32", static_cast<size_t>(L_bp) * half_dim, 256,
                         {{stem_buf, 0}, {weights_.f32("stem.1.bn_scale"), 1},
                          {weights_.f32("stem.1.bn_shift"), 2}, {act_buf, 3}},
                         &bnp, sizeof(bnp), 4);
        MetalSlice s1_b = weights_.f32("stem.1.conv.bias");
        ctx_.linear(L_bp, half_dim, half_dim, act_buf, weights_.get("stem.1.conv.weight"), &s1_b,
                    stem_buf, precision_, scratch_, 0, 1.0f);

        ctx_.linear(L_bp, half_dim, half_dim, stem_buf, weights_.get("stem.2.pool.weight"), nullptr,
                    act_buf, precision_, scratch_);
        struct { uint32_t L_in, L_out, C; } app{
            static_cast<uint32_t>(L_bp), static_cast<uint32_t>(stem_L_out), static_cast<uint32_t>(half_dim)};
        ctx_.dispatch_1d("attnpool1d_2x_f32", static_cast<size_t>(stem_L_out) * half_dim, 256,
                         {{stem_buf, 0}, {act_buf, 1}, {x_cur, 2}}, &app, sizeof(app), 3);
    }
    cur_L = stem_L_out;
    maybe_capture("stem", x_cur, cur_L, half_dim);

    // 2. ConvTower (6 blocks)
    for (int b = 0; b < cfg_.num_conv_tower_blocks(); ++b) {
        std::string p = "conv_tower." + std::to_string(b) + ".";
        int c_in = cfg_.conv_channels[b];
        int c_out = cfg_.conv_channels[b + 1];
        int next_L = (cur_L + 1) / 2;
        MetalSlice x_next = scratch_.alloc<float>(static_cast<size_t>(next_L) * c_out);
        {
            MetalArenaScope sc(scratch_);
            MetalSlice x_pad = scratch_.alloc<float>(static_cast<size_t>(cur_L + 4) * c_in);
            struct { uint32_t L, C, pad; int32_t act; } bnp{
                static_cast<uint32_t>(cur_L), static_cast<uint32_t>(c_in), 2, 0};
            ctx_.dispatch_1d("bn_act_padded_f32", static_cast<size_t>(cur_L + 4) * c_in, 256,
                             {{x_cur, 0}, {weights_.f32(p + "0.bn_scale"), 1},
                              {weights_.f32(p + "0.bn_shift"), 2}, {x_pad, 3}},
                             &bnp, sizeof(bnp), 4);

            MetalSlice y_buf = scratch_.alloc<float>(static_cast<size_t>(cur_L) * c_out);
            const auto& w5_tv = weights_.get(p + "0.conv.weight");
            size_t tap_elems = static_cast<size_t>(c_out) * c_in;
            if (use_f16 && w5_tv.slice_f16.valid()) {
                MetalArenaScope sc_k(scratch_);
                MetalSlice x_pad_f16 = scratch_.alloc<uint16_t>(static_cast<size_t>(cur_L + 4) * c_in);
                ctx_.cast_f32_to_f16(x_pad, x_pad_f16, static_cast<size_t>(cur_L + 4) * c_in);
                for (int k = 0; k < 5; ++k) {
                    MetalSlice xs = x_pad_f16.subslice(static_cast<size_t>(k) * c_in * 2,
                                                       static_cast<size_t>(cur_L) * c_in * 2);
                    MetalSlice ws = w5_tv.slice_f16.subslice(static_cast<size_t>(k) * tap_elems * 2,
                                                             tap_elems * 2);
                    ctx_.gemm_nt(cur_L, c_out, c_in, xs, ws, y_buf, 1.0f, (k == 0) ? 0.0f : 1.0f, true);
                }
            } else {
                for (int k = 0; k < 5; ++k) {
                    MetalSlice xs = x_pad.subslice(static_cast<size_t>(k) * c_in * 4,
                                                   static_cast<size_t>(cur_L) * c_in * 4);
                    MetalSlice ws = w5_tv.slice_f32.subslice(static_cast<size_t>(k) * tap_elems * 4,
                                                             tap_elems * 4);
                    ctx_.gemm_nt(cur_L, c_out, c_in, xs, ws, y_buf, 1.0f, (k == 0) ? 0.0f : 1.0f, false);
                }
            }
            MetalSlice b5 = weights_.f32(p + "0.conv.bias");
            ctx_.add_bias_act_inplace(y_buf, &b5, cur_L, c_out, 0);

            MetalSlice act_buf = scratch_.alloc<float>(static_cast<size_t>(cur_L) * c_out);
            struct { uint32_t L, C, pad; int32_t act; } bnp2{
                static_cast<uint32_t>(cur_L), static_cast<uint32_t>(c_out), 0, 0};
            ctx_.dispatch_1d("bn_act_padded_f32", static_cast<size_t>(cur_L) * c_out, 256,
                             {{y_buf, 0}, {weights_.f32(p + "1.bn_scale"), 1},
                              {weights_.f32(p + "1.bn_shift"), 2}, {act_buf, 3}},
                             &bnp2, sizeof(bnp2), 4);
            MetalSlice b1 = weights_.f32(p + "1.conv.bias");
            ctx_.linear(cur_L, c_out, c_out, act_buf, weights_.get(p + "1.conv.weight"), &b1,
                        y_buf, precision_, scratch_, 0, 1.0f);

            ctx_.linear(cur_L, c_out, c_out, y_buf, weights_.get(p + "2.pool.weight"), nullptr,
                        act_buf, precision_, scratch_);
            struct { uint32_t L_in, L_out, C; } app{
                static_cast<uint32_t>(cur_L), static_cast<uint32_t>(next_L), static_cast<uint32_t>(c_out)};
            ctx_.dispatch_1d("attnpool1d_2x_f32", static_cast<size_t>(next_L) * c_out, 256,
                             {{y_buf, 0}, {act_buf, 1}, {x_next, 2}}, &app, sizeof(app), 3);
        }
        x_cur = x_next;
        cur_L = next_L;
        maybe_capture("conv_tower." + std::to_string(b), x_cur, cur_L, c_out);
    }

    const int L = cur_L;
    res.trunk_bins = L;
    const int n_pos = 2 * L - 1;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(d_qk));
    const int qk_dim = H * d_qk;
    const int v_dim = H * d_v;

    // 3. Transformer Trunk
    const float* tf_g = nullptr;
    int tf_rows = 0;
    if (weights_.has("rel_pos.tf_gammas")) {
        const auto& tv = weights_.get("rel_pos.tf_gammas");
        tf_g = tv.slice_f32.ptr<float>();
        tf_rows = static_cast<int>(tv.shape[0]);
    }
    auto pos_host = build_enformer_rel_pos(L, R, tf_g, tf_rows);
    MetalSlice d_pos = scratch_.alloc<float>(pos_host.size());
    std::memcpy(d_pos.ptr<float>(), pos_host.data(), pos_host.size() * sizeof(float));

    {
        MetalArenaScope sc_tr(scratch_);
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
            ctx_.layernorm(x_cur, nullptr, weights_.f32(p + "attn_ln.weight"), &aln_b,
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
                        x_cur, precision_, scratch_, 0, 1.0f);

            MetalSlice mln_b = weights_.f32(p + "mlp_ln.bias");
            ctx_.layernorm(x_cur, nullptr, weights_.f32(p + "mlp_ln.weight"), &mln_b,
                           ln_buf, nullptr, L, D, cfg_.layer_norm_eps);
            MetalSlice fc1_b = weights_.f32(p + "mlp.fc1.bias");
            ctx_.linear(L, twice_dim, D, ln_buf, weights_.get(p + "mlp.fc1.weight"), &fc1_b,
                        mlp_mid, precision_, scratch_, 1);  // act_mode=1: ReLU
            MetalSlice fc2_b = weights_.f32(p + "mlp.fc2.bias");
            ctx_.linear(L, D, twice_dim, mlp_mid, weights_.get(p + "mlp.fc2.weight"), &fc2_b,
                        x_cur, precision_, scratch_, 0, 1.0f);
            maybe_capture("transformer." + std::to_string(l), x_cur, L, D);
        }
    }

    // 4. TargetLengthCrop + Final Pointwise
    int target_len = target_length_override;
    if (target_len < 0) target_len = (L >= cfg_.target_length) ? cfg_.target_length : L;
    int crop_start = 0, L_crop = L;
    if (target_len < L) {
        int neg_trim = (L - target_len + 1) / 2;
        crop_start = neg_trim;
        L_crop = L - 2 * neg_trim;
    }
    res.target_bins = L_crop;

    MetalSlice x_crop = x_cur.subslice(static_cast<size_t>(crop_start) * D * 4, static_cast<size_t>(L_crop) * D * 4);
    MetalSlice fp_in = scratch_.alloc<float>(static_cast<size_t>(L_crop) * D);
    struct { uint32_t L, C, pad; int32_t act; } fp_p{static_cast<uint32_t>(L_crop), static_cast<uint32_t>(D), 0, 0};
    ctx_.dispatch_1d("bn_act_padded_f32", static_cast<size_t>(L_crop) * D, 256,
                     {{x_crop, 0}, {weights_.f32("final_pointwise.bn_scale"), 1},
                      {weights_.f32("final_pointwise.bn_shift"), 2}, {fp_in, 3}},
                     &fp_p, sizeof(fp_p), 4);
    MetalSlice emb_buf = scratch_.alloc<float>(static_cast<size_t>(L_crop) * twice_dim);
    MetalSlice fp_b = weights_.f32("final_pointwise.conv.bias");
    ctx_.linear(L_crop, twice_dim, D, fp_in, weights_.get("final_pointwise.conv.weight"), &fp_b,
                emb_buf, precision_, scratch_, 4);  // act_mode=4: QuickGELU
    maybe_capture("final_pointwise", emb_buf, L_crop, twice_dim);

    MetalSlice mean_sl = scratch_.alloc<float>(twice_dim);
    ctx_.mean_pool_rows(emb_buf, mean_sl, L_crop, twice_dim);

    bool do_human = (head == "human" || head == "both");
    bool do_mouse = (head == "mouse" || head == "both");
    MetalSlice human_sl{}, mouse_sl{};
    if (do_human) {
        human_sl = scratch_.alloc<float>(static_cast<size_t>(L_crop) * cfg_.human_tracks);
        MetalSlice hb = weights_.f32("heads.human.bias");
        ctx_.linear(L_crop, cfg_.human_tracks, twice_dim, emb_buf, weights_.get("heads.human.weight"), &hb,
                    human_sl, precision_, scratch_, 5);  // act_mode=5: Softplus
    }
    if (do_mouse) {
        mouse_sl = scratch_.alloc<float>(static_cast<size_t>(L_crop) * cfg_.mouse_tracks);
        MetalSlice mb = weights_.f32("heads.mouse.bias");
        ctx_.linear(L_crop, cfg_.mouse_tracks, twice_dim, emb_buf, weights_.get("heads.mouse.weight"), &mb,
                    mouse_sl, precision_, scratch_, 5);
    }

    ctx_.commit_and_wait();

    res.mean_embedding.resize(twice_dim);
    std::memcpy(res.mean_embedding.data(), mean_sl.ptr<float>(), static_cast<size_t>(twice_dim) * sizeof(float));
    if (return_embeddings) {
        res.embeddings_f32.resize(static_cast<size_t>(L_crop) * twice_dim);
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
