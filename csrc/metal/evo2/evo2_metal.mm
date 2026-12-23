#import <Accelerate/Accelerate.h>
#import <dispatch/dispatch.h>

#include "evo2/evo2_metal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_set>

namespace vdna {
namespace metal {

extern const char* COMMON_OPS_MSL;
extern const char* EVO2_MSL;

namespace {

inline int next_pow2_min4(int n) {
    int p = 4;
    while (p < n) p <<= 1;
    return p;
}

inline int ilog2_exact(int p) {
    int k = 0;
    while ((1 << k) < p) ++k;
    return k;
}

size_t hyena_inner_stride_elems(const evo2::Evo2Config& cfg, int layer_idx) {
    int H = cfg.hidden_size;
    if (cfg.layer_kinds[layer_idx] == evo2::LayerKind::HCS) {
        return static_cast<size_t>(cfg.hcs_filter_length - 1) * H;
    } else if (cfg.layer_kinds[layer_idx] == evo2::LayerKind::HCM) {
        return static_cast<size_t>(cfg.hcm_filter_length - 1) * H;
    }
    return static_cast<size_t>(H) * cfg.state_size;
}

std::pair<int32_t, double> sample_from_logits(const std::vector<float>& logits,
                                              const Evo2MetalSampleConfig& sc,
                                              std::mt19937_64& rng) {
    int V = static_cast<int>(logits.size());
    for (int v = 0; v < V; ++v) {
        if (!std::isfinite(logits[v])) {
            throw std::runtime_error("Non-finite logit encountered during Metal sampling at vocab index " +
                                     std::to_string(v));
        }
    }

    double max_raw = -1e300;
    for (int v = 0; v < V; ++v) {
        if (logits[v] > max_raw) max_raw = logits[v];
    }
    double sum_exp_raw = 0.0;
    for (int v = 0; v < V; ++v) {
        sum_exp_raw += std::exp(static_cast<double>(logits[v]) - max_raw);
    }
    double lse_raw = max_raw + std::log(sum_exp_raw);

    std::vector<int> cands;
    if (sc.dna_only) {
        cands = {65, 67, 71, 84};
    } else {
        cands.resize(V);
        std::iota(cands.begin(), cands.end(), 0);
    }

    if (sc.temperature <= 0.0f || sc.top_k == 1) {
        int best = cands[0];
        float best_val = logits[best];
        for (int v : cands) {
            if (logits[v] > best_val) {
                best_val = logits[v];
                best = v;
            }
        }
        return {best, static_cast<double>(logits[best]) - lse_raw};
    }

    std::sort(cands.begin(), cands.end(), [&](int a, int b) {
        return logits[a] > logits[b];
    });
    if (sc.top_k > 0 && sc.top_k < static_cast<int>(cands.size())) {
        cands.resize(sc.top_k);
    }

    double inv_t = 1.0 / static_cast<double>(sc.temperature);
    double max_c = static_cast<double>(logits[cands[0]]) * inv_t;
    std::vector<double> probs(cands.size());
    double sum_p = 0.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        probs[i] = std::exp(static_cast<double>(logits[cands[i]]) * inv_t - max_c);
        sum_p += probs[i];
    }
    for (double& p : probs) p /= sum_p;

    if (sc.top_p > 0.0f && sc.top_p < 1.0f) {
        double cum = 0.0;
        size_t keep = 1;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            keep = i + 1;
            if (cum >= static_cast<double>(sc.top_p)) break;
        }
        cands.resize(keep);
        probs.resize(keep);
        double renorm = 0.0;
        for (double p : probs) renorm += p;
        for (double& p : probs) p /= renorm;
    }

    std::uniform_real_distribution<double> u01(0.0, 1.0);
    double u = u01(rng);
    double acc = 0.0;
    int chosen = cands.back();
    for (size_t i = 0; i < probs.size(); ++i) {
        acc += probs[i];
        if (u <= acc) {
            chosen = cands[i];
            break;
        }
    }
    return {chosen, static_cast<double>(logits[chosen]) - lse_raw};
}

}  // namespace

// ============================================================================
// DecodeState & PrefixSnapshot
// ============================================================================

void Evo2MetalDecodeState::release() {
    k_cache.clear();
    v_cache.clear();
    short_state.clear();
    inner_state.clear();
    max_seq_len = 0;
    cur_pos = 0;
}

void Evo2MetalDecodeState::allocate(const evo2::Evo2Config& cfg, int max_len) {
    if (max_len <= 0) throw std::invalid_argument("Evo2MetalDecodeState::allocate requires max_len > 0");
    if (max_seq_len >= max_len && !k_cache.empty()) {
        cur_pos = 0;
        return;
    }
    release();
    max_seq_len = max_len;
    cur_pos = 0;

    int L_num = cfg.num_hidden_layers;
    int H = cfg.hidden_size;
    int nKV = cfg.num_key_value_heads;
    int dh = cfg.head_dim();

    k_cache.resize(L_num);
    v_cache.resize(L_num);
    short_state.resize(L_num);
    inner_state.resize(L_num);

    for (int i = 0; i < L_num; ++i) {
        if (cfg.layer_kinds[i] == evo2::LayerKind::Attn) {
            size_t kv_bytes = static_cast<size_t>(nKV) * max_len * dh * sizeof(float);
            k_cache[i].allocate(kv_bytes);
            v_cache[i].allocate(kv_bytes);
        } else {
            short_state[i].allocate(static_cast<size_t>(2) * 3 * H * sizeof(float));
            inner_state[i].allocate(hyena_inner_stride_elems(cfg, i) * sizeof(float));
        }
    }
}

void Evo2MetalPrefixSnapshot::capture_from(const Evo2MetalDecodeState& state,
                                           const std::vector<int32_t>& toks,
                                           const std::vector<float>& logits,
                                           const evo2::Evo2Config& cfg) {
    tokens = toks;
    prefix_len = static_cast<int>(toks.size());
    last_logits = logits;

    int L_num = cfg.num_hidden_layers;
    int H = cfg.hidden_size;
    int nKV = cfg.num_key_value_heads;
    int dh = cfg.head_dim();

    k_cache.assign(L_num, {});
    v_cache.assign(L_num, {});
    short_state.assign(L_num, {});
    inner_state.assign(L_num, {});

    for (int i = 0; i < L_num; ++i) {
        if (cfg.layer_kinds[i] == evo2::LayerKind::Attn) {
            size_t row_elems = static_cast<size_t>(prefix_len) * dh;
            size_t src_pitch = static_cast<size_t>(state.max_seq_len) * dh;
            k_cache[i].resize(static_cast<size_t>(nKV) * row_elems);
            v_cache[i].resize(static_cast<size_t>(nKV) * row_elems);
            const float* src_k = state.k_cache[i].data<float>();
            const float* src_v = state.v_cache[i].data<float>();
            for (int h = 0; h < nKV; ++h) {
                std::memcpy(k_cache[i].data() + static_cast<size_t>(h) * row_elems,
                            src_k + static_cast<size_t>(h) * src_pitch,
                            row_elems * sizeof(float));
                std::memcpy(v_cache[i].data() + static_cast<size_t>(h) * row_elems,
                            src_v + static_cast<size_t>(h) * src_pitch,
                            row_elems * sizeof(float));
            }
        } else {
            size_t ss_elems = static_cast<size_t>(2) * 3 * H;
            size_t is_elems = hyena_inner_stride_elems(cfg, i);
            short_state[i].resize(ss_elems);
            inner_state[i].resize(is_elems);
            std::memcpy(short_state[i].data(), state.short_state[i].data<float>(), ss_elems * sizeof(float));
            std::memcpy(inner_state[i].data(), state.inner_state[i].data<float>(), is_elems * sizeof(float));
        }
    }
}

void Evo2MetalPrefixSnapshot::restore_to(Evo2MetalDecodeState& state,
                                         const evo2::Evo2Config& cfg) const {
    if (prefix_len > state.max_seq_len) {
        throw std::runtime_error("Evo2MetalPrefixSnapshot::restore_to: prefix_len > max_seq_len");
    }
    int L_num = cfg.num_hidden_layers;
    int H = cfg.hidden_size;
    int nKV = cfg.num_key_value_heads;
    int dh = cfg.head_dim();

    for (int i = 0; i < L_num; ++i) {
        if (cfg.layer_kinds[i] == evo2::LayerKind::Attn) {
            size_t row_elems = static_cast<size_t>(prefix_len) * dh;
            size_t dst_pitch = static_cast<size_t>(state.max_seq_len) * dh;
            float* dst_k = state.k_cache[i].data<float>();
            float* dst_v = state.v_cache[i].data<float>();
            for (int h = 0; h < nKV; ++h) {
                std::memcpy(dst_k + static_cast<size_t>(h) * dst_pitch,
                            k_cache[i].data() + static_cast<size_t>(h) * row_elems,
                            row_elems * sizeof(float));
                std::memcpy(dst_v + static_cast<size_t>(h) * dst_pitch,
                            v_cache[i].data() + static_cast<size_t>(h) * row_elems,
                            row_elems * sizeof(float));
            }
        } else {
            size_t ss_elems = static_cast<size_t>(2) * 3 * H;
            size_t is_elems = hyena_inner_stride_elems(cfg, i);
            std::memcpy(state.short_state[i].data<float>(), short_state[i].data(), ss_elems * sizeof(float));
            std::memcpy(state.inner_state[i].data<float>(), inner_state[i].data(), is_elems * sizeof(float));
        }
    }
    state.cur_pos = prefix_len;
}

// ============================================================================
// Evo2MetalEngine Lifecycle
// ============================================================================

Evo2MetalEngine::~Evo2MetalEngine() {
    release();
}

void Evo2MetalEngine::release() {
    if (fft_setup_) {
        vDSP_destroy_fftsetup(static_cast<FFTSetup>(fft_setup_));
        fft_setup_ = nullptr;
        fft_log2n_ = 0;
    }
    prefix_cache_.clear();
    cached_decode_state_.release();
    scratch_.release();
    weights_.release();
    layers_.clear();
    embed_w_tv_ = nullptr;
    lm_head_w_tv_ = nullptr;
    loaded_ = false;
}

void Evo2MetalEngine::load(const std::string& cudw_path, PrecisionMode precision) {
    release();
    precision_ = precision;
    bool exact = (precision == PrecisionMode::Exact);
    ctx_.register_source("common", COMMON_OPS_MSL, exact);
    ctx_.register_source("evo2", EVO2_MSL, exact);

    // In --fast mode, skip redundant FP32 copies of large 2D weight matrices so evo2_7b (~11.3 GiB)
    // fits comfortably inside an 18 GB Apple Silicon Mac's unified memory!
    weights_.load(cudw_path, /*build_f16_weights=*/!exact, /*f16_only_for_large_2d=*/!exact);
    cfg_ = evo2::Evo2Config::from_json(weights_.meta_json());

    embed_w_tv_ = &weights_.get("model.embed_tokens.weight");
    if (cfg_.tie_word_embeddings || !weights_.has("lm_head.weight")) {
        lm_head_w_tv_ = embed_w_tv_;
    } else {
        lm_head_w_tv_ = &weights_.get("lm_head.weight");
    }
    final_norm_w_ = weights_.f32("model.norm.weight");

    layers_.resize(cfg_.num_hidden_layers);
    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        auto& lv = layers_[i];
        lv.kind = cfg_.layer_kinds[i];
        std::string p = "model.layers." + std::to_string(i) + ".";

        lv.pre_norm_w = weights_.f32(p + "pre_norm.weight");
        lv.post_norm_w = weights_.f32(p + "post_norm.weight");
        lv.mlp_l1 = &weights_.get(p + "mlp.l1.weight");
        lv.mlp_l2 = &weights_.get(p + "mlp.l2.weight");
        lv.mlp_l3 = &weights_.get(p + "mlp.l3.weight");

        if (lv.kind == evo2::LayerKind::Attn) {
            lv.qkv_w = &weights_.get(p + "mixer.qkv_proj.weight");
            lv.o_w = &weights_.get(p + "mixer.o_proj.weight");
            if (weights_.has(p + "mixer.o_proj.bias")) {
                lv.o_b = weights_.f32(p + "mixer.o_proj.bias");
                lv.has_o_b = true;
            }
        } else {
            std::string ip = p + "mixer.in_proj";
            if (weights_.has(ip + ".weight")) {
                lv.in_proj_tv = &weights_.get(ip + ".weight");
                if (lv.in_proj_tv->orig_dtype == 5) {
                    lv.in_proj_is_fp8 = true;
                    lv.in_proj_w_scale = weights_.f32(ip + ".weight_scale");
                }
            }
            if (weights_.has(p + "mixer.in_proj_token_table")) {
                lv.token_table = weights_.f32(p + "mixer.in_proj_token_table");
                lv.has_token_table = true;
            }
            if (weights_.has(p + "mixer.short_filter.weight")) {
                lv.short_filter = weights_.f32(p + "mixer.short_filter.weight");
            } else {
                lv.short_filter = weights_.f32(p + "mixer.short_filter");
            }
            lv.out_proj_w = &weights_.get(p + "mixer.out_proj.weight");
            if (weights_.has(p + "mixer.out_proj.bias")) {
                lv.out_proj_b = weights_.f32(p + "mixer.out_proj.bias");
                lv.has_out_proj_b = true;
            }

            if (lv.kind == evo2::LayerKind::HCL) {
                lv.log_poles = weights_.f32(p + "mixer.log_poles");
                lv.residues = weights_.f32(p + "mixer.residues");
                lv.D = weights_.f32(p + "mixer.D");
                lv.has_D = true;
            } else {
                if (weights_.has(p + "mixer.conv.weight")) {
                    lv.conv_w = weights_.f32(p + "mixer.conv.weight");
                } else {
                    lv.conv_w = weights_.f32(p + "mixer.conv");
                }
                if (weights_.has(p + "mixer.D")) {
                    lv.D = weights_.f32(p + "mixer.D");
                    lv.has_D = true;
                }
            }
        }
    }
    loaded_ = true;
}

std::vector<int32_t> Evo2MetalEngine::tokenize(const std::string& seq, bool prepend_bos) {
    std::vector<int32_t> ids;
    ids.reserve(seq.size() + (prepend_bos ? 1 : 0));
    if (prepend_bos) ids.push_back(0);
    for (unsigned char ch : seq) ids.push_back(static_cast<int32_t>(ch));
    return ids;
}

std::string Evo2MetalEngine::detokenize(const std::vector<int32_t>& tokens) {
    std::string out;
    out.reserve(tokens.size());
    for (int32_t t : tokens) {
        int c = (t < 32 || t > 126) ? 32 : t;
        out.push_back(static_cast<char>(c));
    }
    return out;
}

std::string Evo2MetalEngine::reverse_complement(const std::string& seq) {
    static const char* kFrom = "ACGTMRWSYKVHDBXNUacgtmrwsykvhdbxnu";
    static const char* kTo   = "TGCAKYWSRMBDHVXNAtgcakywsrmbdhvxna";
    char lut[256];
    for (int i = 0; i < 256; ++i) lut[i] = static_cast<char>(i);
    for (int i = 0; kFrom[i] != '\0'; ++i) lut[static_cast<unsigned char>(kFrom[i])] = kTo[i];
    std::string rc(seq.size(), 'N');
    for (size_t i = 0; i < seq.size(); ++i) rc[seq.size() - 1 - i] = lut[static_cast<unsigned char>(seq[i])];
    return rc;
}

// ============================================================================
// Overflow-Safe Linear & Hyena Helpers
// ============================================================================

void Evo2MetalEngine::run_linear_safe(int M, int N, int K,
                                      const MetalSlice& X_f32,
                                      const MetalTensorView& W_tv,
                                      const MetalSlice* bias_f32,
                                      const MetalSlice& Y_f32) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    bool use_f16 = (precision_ == PrecisionMode::Fast && W_tv.slice_f16.valid());
    if (use_f16) {
        MetalArenaScope sc(scratch_);
        MetalSlice X_f16 = scratch_.alloc<uint16_t>(static_cast<size_t>(M) * K);
        MetalSlice row_scales = scratch_.alloc<float>(M);
        struct { uint32_t rows, cols; } rp{static_cast<uint32_t>(M), static_cast<uint32_t>(K)};
        ctx_.dispatch_grid("evo2_row_scale_f32_to_f16", static_cast<uint32_t>(M), 1, 1,
                           256, 1, 1, {{X_f32, 0}, {X_f16, 1}, {row_scales, 2}},
                           &rp, sizeof(rp), 3);
        ctx_.gemm_nt(M, N, K, X_f16, W_tv.slice_f16, Y_f32, 1.0f, 0.0f, true);
        struct { uint32_t rows, cols; int32_t has_bias; } up{
            static_cast<uint32_t>(M), static_cast<uint32_t>(N), bias_f32 ? 1 : 0};
        MetalSlice b_sl = bias_f32 ? *bias_f32 : row_scales;
        ctx_.dispatch_1d("evo2_unscale_bias_f32", static_cast<size_t>(M) * N, 256,
                         {{Y_f32, 0}, {row_scales, 1}, {b_sl, 2}}, &up, sizeof(up), 3);
    } else {
        ctx_.gemm_nt(M, N, K, X_f32, W_tv.slice_f32, Y_f32, 1.0f, 0.0f, false);
        if (bias_f32) {
            ctx_.add_bias_act_inplace(Y_f32, bias_f32, M, N, 0);
        }
    }
}

void Evo2MetalEngine::run_hyena_in_proj(int layer_idx,
                                        const LayerViews& lv,
                                        const MetalSlice& pre_norm_out,
                                        const MetalSlice& d_tokens,
                                        const MetalSlice& z_out,
                                        int L) {
    int H = cfg_.hidden_size;
    int N3 = 3 * H;

    if (lv.has_token_table) {
        struct { uint32_t L, D, V; } ep{
            static_cast<uint32_t>(L), static_cast<uint32_t>(N3), static_cast<uint32_t>(cfg_.vocab_size)};
        ctx_.dispatch_1d("evo2_embed_lookup_f32", static_cast<size_t>(L) * N3, 256,
                         {{d_tokens, 0}, {lv.token_table, 1}, {z_out, 2}}, &ep, sizeof(ep), 3);
        return;
    }

    if (!lv.in_proj_tv) {
        throw std::runtime_error("Evo2MetalEngine: layer " + std::to_string(layer_idx) + " missing in_proj");
    }

    if (!lv.in_proj_is_fp8) {
        run_linear_safe(L, N3, H, pre_norm_out, *lv.in_proj_tv, nullptr, z_out);
        return;
    }

    // FP8 E4M3FN in_proj:
    // - M == 1 (decode): fused simdgroup GEMV directly from 1-byte FP8 weights (zero dequant scratch!)
    // - M > 1 (prefill): dequant into scratch FP16 (--fast) or FP32 (--exact) -> MPS GEMM
    if (L == 1) {
        struct { uint32_t N, K; } gp{static_cast<uint32_t>(N3), static_cast<uint32_t>(H)};
        uint32_t n_groups = (static_cast<uint32_t>(N3) + 3u) / 4u;
        ctx_.dispatch_grid("evo2_fp8_gemv_f32", n_groups, 1, 1, 128, 1, 1,
                           {{pre_norm_out, 0}, {lv.in_proj_tv->slice_raw, 1},
                            {lv.in_proj_w_scale, 2}, {z_out, 3}},
                           &gp, sizeof(gp), 4);
        return;
    }

    MetalArenaScope sc(scratch_);
    size_t w_elems = static_cast<size_t>(N3) * H;
    struct { uint32_t n; } dp{static_cast<uint32_t>(w_elems)};
    if (precision_ == PrecisionMode::Fast) {
        MetalSlice W_f16 = scratch_.alloc<uint16_t>(w_elems);
        ctx_.dispatch_1d("evo2_fp8_dequant_to_f16", w_elems, 256,
                         {{lv.in_proj_tv->slice_raw, 0}, {W_f16, 1}},
                         &dp, sizeof(dp), 2);
        MetalSlice X_f16 = scratch_.alloc<uint16_t>(static_cast<size_t>(L) * H);
        ctx_.cast_f32_to_f16(pre_norm_out, X_f16, static_cast<size_t>(L) * H);
        float w_scale = lv.in_proj_w_scale.ptr<float>()[0];
        ctx_.gemm_nt(L, N3, H, X_f16, W_f16, z_out, w_scale, 0.0f, true);
    } else {
        MetalSlice W_f32 = scratch_.alloc<float>(w_elems);
        ctx_.dispatch_1d("evo2_fp8_dequant_to_f32", w_elems, 256,
                         {{lv.in_proj_tv->slice_raw, 0}, {lv.in_proj_w_scale, 1}, {W_f32, 2}},
                         &dp, sizeof(dp), 3);
        ctx_.gemm_nt(L, N3, H, pre_norm_out, W_f32, z_out, 1.0f, 0.0f, false);
    }
}

void Evo2MetalEngine::run_hyena_li(const LayerViews& lv,
                                   const MetalSlice& u,
                                   const MetalSlice& x2,
                                   const MetalSlice& g_out,
                                   int L) {
    int H = cfg_.hidden_size;
    int S = cfg_.state_size;
    int N_fft = next_pow2_min4(2 * L);
    int log2n = ilog2_exact(N_fft);
    int half_n = N_fft >> 1;

    if (!fft_setup_ || fft_log2n_ < log2n) {
        if (fft_setup_) vDSP_destroy_fftsetup(static_cast<FFTSetup>(fft_setup_));
        fft_setup_ = vDSP_create_fftsetup(static_cast<vDSP_Length>(log2n), kFFTRadix2);
        if (!fft_setup_) throw std::runtime_error("vDSP_create_fftsetup failed");
        fft_log2n_ = log2n;
    }

    MetalArenaScope sc(scratch_);
    MetalSlice u_pad = scratch_.alloc<float>(static_cast<size_t>(H) * N_fft);
    MetalSlice h_pad = scratch_.alloc<float>(static_cast<size_t>(H) * N_fft);

    struct { uint32_t L, H, S, N_fft; } hp{
        static_cast<uint32_t>(L), static_cast<uint32_t>(H),
        static_cast<uint32_t>(S), static_cast<uint32_t>(N_fft)};
    ctx_.dispatch_1d("evo2_hcl_transpose_pad_u_f32", static_cast<size_t>(H) * N_fft, 256,
                     {{u, 0}, {u_pad, 1}}, &hp, sizeof(hp), 2);
    ctx_.dispatch_1d("evo2_hcl_modal_filter_padded_f32", static_cast<size_t>(H) * N_fft, 256,
                     {{lv.residues, 0}, {lv.log_poles, 1}, {h_pad, 2}}, &hp, sizeof(hp), 3);

    // Sync unified shared memory so Apple Accelerate vDSP can run zero-copy FFT across all H channels
    bool was_batch = ctx_.in_batch();
    if (was_batch) ctx_.commit_and_wait();

    float* u_base = u_pad.ptr<float>();
    float* h_base = h_pad.ptr<float>();
    FFTSetup setup = static_cast<FFTSetup>(fft_setup_);
    float inv_scale = 1.0f / (4.0f * static_cast<float>(N_fft));

    // Per-channel vDSP real-to-complex causal convolution parallelized across Apple Silicon cores
    dispatch_apply(static_cast<size_t>(H), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
        float* uc = u_base + c * static_cast<size_t>(N_fft);
        float* hc = h_base + c * static_cast<size_t>(N_fft);

        std::vector<float> ur(half_n), ui(half_n), hr(half_n), hi(half_n);
        DSPSplitComplex U{ur.data(), ui.data()};
        DSPSplitComplex Hf{hr.data(), hi.data()};

        vDSP_ctoz(reinterpret_cast<const DSPComplex*>(uc), 2, &U, 1, static_cast<vDSP_Length>(half_n));
        vDSP_ctoz(reinterpret_cast<const DSPComplex*>(hc), 2, &Hf, 1, static_cast<vDSP_Length>(half_n));

        vDSP_fft_zrip(setup, &U, 1, static_cast<vDSP_Length>(log2n), kFFTDirection_Forward);
        vDSP_fft_zrip(setup, &Hf, 1, static_cast<vDSP_Length>(log2n), kFFTDirection_Forward);

        // Bin 0 packs purely real DC (realp[0]) and Nyquist (imagp[0])
        U.realp[0] *= Hf.realp[0];
        U.imagp[0] *= Hf.imagp[0];
        if (half_n > 1) {
            DSPSplitComplex U1{U.realp + 1, U.imagp + 1};
            DSPSplitComplex H1{Hf.realp + 1, Hf.imagp + 1};
            vDSP_zvmul(&U1, 1, &H1, 1, &U1, 1, static_cast<vDSP_Length>(half_n - 1), 1);
        }

        vDSP_fft_zrip(setup, &U, 1, static_cast<vDSP_Length>(log2n), kFFTDirection_Inverse);
        vDSP_ztoc(&U, 1, reinterpret_cast<DSPComplex*>(uc), 2, static_cast<vDSP_Length>(half_n));
        vDSP_vsmul(uc, 1, &inv_scale, uc, 1, static_cast<vDSP_Length>(L));
    });

    if (was_batch) ctx_.begin_batch();
    ctx_.dispatch_1d("evo2_hcl_epilogue_transpose_f32", static_cast<size_t>(L) * H, 256,
                     {{u_pad, 0}, {u, 1}, {x2, 2}, {lv.D, 3}, {g_out, 4}}, &hp, sizeof(hp), 5);
}

// ============================================================================
// Prefill Forward (+ Optional Layer Captures & Decode State Capture)
// ============================================================================

void Evo2MetalEngine::reserve_forward_scratch(int L) {
    int H = cfg_.hidden_size;
    int D_mlp = cfg_.intermediate_size;
    int V = cfg_.vocab_size;
    int N_fft = next_pow2_min4(2 * L);
    size_t max_w_dequant = static_cast<size_t>(3 * H) * H *
                           (precision_ == PrecisionMode::Fast ? sizeof(uint16_t) : sizeof(float));
    size_t est_bytes =
        static_cast<size_t>(L) * H * sizeof(float) * 20 +
        static_cast<size_t>(L) * D_mlp * sizeof(float) * 4 +
        static_cast<size_t>(H) * N_fft * sizeof(float) * 2 +
        max_w_dequant +
        static_cast<size_t>(L) * V * sizeof(float) * 2 +
        (64ULL << 20);
    scratch_.reserve(est_bytes);
}

void Evo2MetalEngine::run_forward_impl(const std::vector<int32_t>& tokens,
                                       const std::vector<std::string>& capture_layers,
                                       bool return_logits,
                                       const MetalSlice* d_logits_out,
                                       std::unordered_map<std::string, Evo2MetalLayerCapture>& captures,
                                       Evo2MetalDecodeState* save_state,
                                       bool last_token_logits_only) {
    int L = static_cast<int>(tokens.size());
    int H = cfg_.hidden_size;
    int D_mlp = cfg_.intermediate_size;
    int nH = cfg_.num_attention_heads;
    int nKV = cfg_.num_key_value_heads;
    int dh = cfg_.head_dim();
    int V = cfg_.vocab_size;

    if (d_logits_out == nullptr) {
        reserve_forward_scratch(L);
    }

    std::unordered_set<std::string> want(capture_layers.begin(), capture_layers.end());
    auto maybe_capture = [&](const std::string& name, const MetalSlice& sl, int cols) {
        if (!want.count(name)) return;
        bool was_b = ctx_.in_batch();
        if (was_b) ctx_.commit_and_wait();
        Evo2MetalLayerCapture cap;
        cap.name = name;
        cap.rows = L;
        cap.cols = cols;
        cap.data_f32.resize(static_cast<size_t>(L) * cols);
        std::memcpy(cap.data_f32.data(), sl.ptr<float>(), cap.data_f32.size() * sizeof(float));
        captures[name] = std::move(cap);
        if (was_b) ctx_.begin_batch();
    };

    MetalArenaScope top_sc(scratch_);

    MetalSlice d_tokens = scratch_.alloc<int32_t>(L);
    std::memcpy(d_tokens.ptr<int32_t>(), tokens.data(), static_cast<size_t>(L) * sizeof(int32_t));

    MetalSlice x = scratch_.alloc<float>(static_cast<size_t>(L) * H);
    MetalSlice pre = scratch_.alloc<float>(static_cast<size_t>(L) * H);
    MetalSlice m_out = scratch_.alloc<float>(static_cast<size_t>(L) * H);
    MetalSlice post = scratch_.alloc<float>(static_cast<size_t>(L) * H);

    ctx_.begin_batch();

    {
        struct { uint32_t L, D, V; } ep{
            static_cast<uint32_t>(L), static_cast<uint32_t>(H), static_cast<uint32_t>(V)};
        ctx_.dispatch_1d("evo2_embed_lookup_f32", static_cast<size_t>(L) * H, 256,
                         {{d_tokens, 0}, {embed_w_tv_->slice_f32, 1}, {x, 2}}, &ep, sizeof(ep), 3);
        maybe_capture("embedding_layer", x, H);
    }

    float log_rope_theta = static_cast<float>(std::log(cfg_.rope_theta));
    float inv_rope_scale = static_cast<float>(1.0 / cfg_.rope_scaling_factor);

    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        const auto& lv = layers_[i];
        std::string blk = "blocks." + std::to_string(i);

        {
            struct { uint32_t L, H; float eps; int32_t has_res, write_res; } np{
                static_cast<uint32_t>(L), static_cast<uint32_t>(H), cfg_.rms_norm_eps, 0, 0};
            ctx_.dispatch_grid("evo2_rmsnorm_f32", static_cast<uint32_t>(L), 1, 1, 256, 1, 1,
                               {{x, 0}, {x, 1}, {lv.pre_norm_w, 2}, {pre, 3}, {pre, 4}},
                               &np, sizeof(np), 5);
            maybe_capture(blk + ".pre_norm", pre, H);
        }

        if (lv.kind == evo2::LayerKind::Attn) {
            MetalArenaScope mix_sc(scratch_);
            int qkv_dim = (nH + 2 * nKV) * dh;
            MetalSlice qkv = scratch_.alloc<float>(static_cast<size_t>(L) * qkv_dim);
            run_linear_safe(L, qkv_dim, H, pre, *lv.qkv_w, nullptr, qkv);

            MetalSlice Q = scratch_.alloc<float>(static_cast<size_t>(nH) * L * dh);
            MetalSlice K = scratch_.alloc<float>(static_cast<size_t>(nKV) * L * dh);
            MetalSlice V_buf = scratch_.alloc<float>(static_cast<size_t>(nKV) * L * dh);

            struct { uint32_t L, nH, nKV, dh; float log_theta, inv_scale; } rp{
                static_cast<uint32_t>(L), static_cast<uint32_t>(nH),
                static_cast<uint32_t>(nKV), static_cast<uint32_t>(dh),
                log_rope_theta, inv_rope_scale};
            ctx_.dispatch_1d("evo2_split_qkv_neox_rope_f32",
                             static_cast<size_t>(L) * (nH + nKV) * (dh / 2), 256,
                             {{qkv, 0}, {Q, 1}, {K, 2}, {V_buf, 3}}, &rp, sizeof(rp), 4);

            if (save_state != nullptr) {
                MetalSlice k_dst{save_state->k_cache[i].mtl_buf, save_state->k_cache[i].cpu_ptr, 0, save_state->k_cache[i].bytes};
                MetalSlice v_dst{save_state->v_cache[i].mtl_buf, save_state->v_cache[i].cpu_ptr, 0, save_state->v_cache[i].bytes};
                struct { uint32_t nKV, L, max_len, dh; } cp{
                    static_cast<uint32_t>(nKV), static_cast<uint32_t>(L),
                    static_cast<uint32_t>(save_state->max_seq_len), static_cast<uint32_t>(dh)};
                ctx_.dispatch_1d("evo2_copy_kv_prefill_to_cache_f32",
                                 static_cast<size_t>(nKV) * L * dh, 256,
                                 {{K, 0}, {V_buf, 1}, {k_dst, 2}, {v_dst, 3}}, &cp, sizeof(cp), 4);
            }

            MetalSlice attn_ctx = scratch_.alloc<float>(static_cast<size_t>(L) * H);
            struct { uint32_t L, nH, nKV, dh; float scale; } ap{
                static_cast<uint32_t>(L), static_cast<uint32_t>(nH),
                static_cast<uint32_t>(nKV), static_cast<uint32_t>(dh),
                1.0f / std::sqrt(static_cast<float>(dh))};
            ctx_.dispatch_grid("evo2_causal_gqa_attn_f32",
                               static_cast<uint32_t>(L), static_cast<uint32_t>(nH), 1,
                               128, 1, 1,
                               {{Q, 0}, {K, 1}, {V_buf, 2}, {attn_ctx, 3}}, &ap, sizeof(ap), 4);

            run_linear_safe(L, H, H, attn_ctx, *lv.o_w, lv.has_o_b ? &lv.o_b : nullptr, m_out);
            maybe_capture(blk + ".inner_mha_cls", m_out, H);
            maybe_capture(blk + ".inner_mha_cls.out_proj", m_out, H);
        } else {
            MetalArenaScope mix_sc(scratch_);
            MetalSlice z = scratch_.alloc<float>(static_cast<size_t>(L) * 3 * H);
            run_hyena_in_proj(i, lv, pre, d_tokens, z, L);
            maybe_capture(blk + ".projections", z, 3 * H);

            if (save_state != nullptr) {
                MetalSlice ss_dst{save_state->short_state[i].mtl_buf, save_state->short_state[i].cpu_ptr, 0, save_state->short_state[i].bytes};
                struct { uint32_t L, H3; } sp{static_cast<uint32_t>(L), static_cast<uint32_t>(3 * H)};
                ctx_.dispatch_1d("evo2_save_short_state_f32", static_cast<size_t>(3 * H), 256,
                                 {{z, 0}, {ss_dst, 1}}, &sp, sizeof(sp), 2);
            }

            MetalSlice x2 = scratch_.alloc<float>(static_cast<size_t>(L) * H);
            MetalSlice u  = scratch_.alloc<float>(static_cast<size_t>(L) * H);
            struct { uint32_t L, H; int32_t has_D; } hp{
                static_cast<uint32_t>(L), static_cast<uint32_t>(H), lv.has_D ? 1 : 0};
            ctx_.dispatch_1d("evo2_hyena_short_fir_gate_f32", static_cast<size_t>(L) * H, 256,
                             {{z, 0}, {lv.short_filter, 1}, {x2, 2}, {u, 3}}, &hp, sizeof(hp), 4);

            MetalSlice g = scratch_.alloc<float>(static_cast<size_t>(L) * H);
            MetalSlice d_sl = lv.has_D ? lv.D : u;
            if (lv.kind == evo2::LayerKind::HCS) {
                if (save_state != nullptr) {
                    MetalSlice is_dst{save_state->inner_state[i].mtl_buf, save_state->inner_state[i].cpu_ptr, 0, save_state->inner_state[i].bytes};
                    struct { uint32_t L, H, K; int32_t ring; } ip{
                        static_cast<uint32_t>(L), static_cast<uint32_t>(H),
                        static_cast<uint32_t>(cfg_.hcs_filter_length), 0};
                    ctx_.dispatch_1d("evo2_save_inner_fir_state_f32",
                                     static_cast<size_t>(cfg_.hcs_filter_length - 1) * H, 256,
                                     {{u, 0}, {is_dst, 1}}, &ip, sizeof(ip), 2);
                }
                ctx_.dispatch_1d("evo2_hyena_fir_k7_epilogue_f32", static_cast<size_t>(L) * H, 256,
                                 {{u, 0}, {x2, 1}, {lv.conv_w, 2}, {d_sl, 3}, {g, 4}}, &hp, sizeof(hp), 5);
            } else if (lv.kind == evo2::LayerKind::HCM) {
                if (save_state != nullptr) {
                    MetalSlice is_dst{save_state->inner_state[i].mtl_buf, save_state->inner_state[i].cpu_ptr, 0, save_state->inner_state[i].bytes};
                    struct { uint32_t L, H, K; int32_t ring; } ip{
                        static_cast<uint32_t>(L), static_cast<uint32_t>(H),
                        static_cast<uint32_t>(cfg_.hcm_filter_length), 1};
                    ctx_.dispatch_1d("evo2_save_inner_fir_state_f32",
                                     static_cast<size_t>(cfg_.hcm_filter_length - 1) * H, 256,
                                     {{u, 0}, {is_dst, 1}}, &ip, sizeof(ip), 2);
                }
                ctx_.dispatch_1d("evo2_hyena_fir_k128_epilogue_f32", static_cast<size_t>(L) * H, 256,
                                 {{u, 0}, {x2, 1}, {lv.conv_w, 2}, {d_sl, 3}, {g, 4}}, &hp, sizeof(hp), 5);
            } else {
                if (save_state != nullptr) {
                    MetalSlice is_dst{save_state->inner_state[i].mtl_buf, save_state->inner_state[i].cpu_ptr, 0, save_state->inner_state[i].bytes};
                    struct { uint32_t L, H, S; } sp{
                        static_cast<uint32_t>(L), static_cast<uint32_t>(H), static_cast<uint32_t>(cfg_.state_size)};
                    ctx_.dispatch_grid("evo2_hcl_final_state_f32",
                                       static_cast<uint32_t>(H), static_cast<uint32_t>(cfg_.state_size), 1,
                                       256, 1, 1,
                                       {{u, 0}, {lv.log_poles, 1}, {is_dst, 2}}, &sp, sizeof(sp), 3);
                }
                run_hyena_li(lv, u, x2, g, L);
            }
            maybe_capture(blk + ".filter", g, H);

            run_linear_safe(L, H, H, g, *lv.out_proj_w, lv.has_out_proj_b ? &lv.out_proj_b : nullptr, m_out);
            maybe_capture(blk + ".out_filter_dense", m_out, H);
        }

        // Post-norm with fused residual update x = m_out + x
        {
            struct { uint32_t L, H; float eps; int32_t has_res, write_res; } np{
                static_cast<uint32_t>(L), static_cast<uint32_t>(H), cfg_.rms_norm_eps, 1, 1};
            ctx_.dispatch_grid("evo2_rmsnorm_f32", static_cast<uint32_t>(L), 1, 1, 256, 1, 1,
                               {{m_out, 0}, {x, 1}, {lv.post_norm_w, 2}, {post, 3}, {x, 4}},
                               &np, sizeof(np), 5);
            maybe_capture(blk + ".post_norm", post, H);
        }

        // MLP: z1 = l1(post), z2 = l2(post), gate(z1, z2), m_out = l3(z1), x += m_out
        {
            MetalArenaScope mlp_sc(scratch_);
            MetalSlice z1 = scratch_.alloc<float>(static_cast<size_t>(L) * D_mlp);
            MetalSlice z2 = scratch_.alloc<float>(static_cast<size_t>(L) * D_mlp);
            run_linear_safe(L, D_mlp, H, post, *lv.mlp_l1, nullptr, z1);
            run_linear_safe(L, D_mlp, H, post, *lv.mlp_l2, nullptr, z2);
            maybe_capture(blk + ".mlp.l1", z1, D_mlp);
            maybe_capture(blk + ".mlp.l2", z2, D_mlp);

            struct { uint32_t n; int32_t use_gelu; } mp{
                static_cast<uint32_t>(static_cast<size_t>(L) * D_mlp), (i == 0) ? 1 : 0};
            ctx_.dispatch_1d("evo2_mlp_gate_inplace_f32", static_cast<size_t>(L) * D_mlp, 256,
                             {{z1, 0}, {z2, 1}}, &mp, sizeof(mp), 2);

            run_linear_safe(L, H, D_mlp, z1, *lv.mlp_l3, nullptr, m_out);
            maybe_capture(blk + ".mlp", m_out, H);
            maybe_capture(blk + ".mlp.l3", m_out, H);
        }

        {
            struct { uint32_t n; } ap{static_cast<uint32_t>(static_cast<size_t>(L) * H)};
            ctx_.dispatch_1d("evo2_residual_add_inplace_f32", static_cast<size_t>(L) * H, 256,
                             {{x, 0}, {m_out, 1}}, &ap, sizeof(ap), 2);
            maybe_capture(blk, x, H);
        }
    }

    // Final norm
    {
        struct { uint32_t L, H; float eps; int32_t has_res, write_res; } np{
            static_cast<uint32_t>(L), static_cast<uint32_t>(H), cfg_.rms_norm_eps, 0, 0};
        ctx_.dispatch_grid("evo2_rmsnorm_f32", static_cast<uint32_t>(L), 1, 1, 256, 1, 1,
                           {{x, 0}, {x, 1}, {final_norm_w_, 2}, {post, 3}, {post, 4}},
                           &np, sizeof(np), 5);
        maybe_capture("norm", post, H);
    }

    if (return_logits && d_logits_out != nullptr) {
        MetalSlice lm_in = last_token_logits_only
                               ? post.subslice(static_cast<size_t>(L - 1) * H * sizeof(float),
                                               static_cast<size_t>(H) * sizeof(float))
                               : post;
        int lm_rows = last_token_logits_only ? 1 : L;
        run_linear_safe(lm_rows, V, H, lm_in, *lm_head_w_tv_, nullptr, *d_logits_out);
    }

    ctx_.commit_and_wait();
}

// ============================================================================
// Public Prefill APIs (score_tokens, score_sequence, forward)
// ============================================================================

Evo2MetalScoreResult Evo2MetalEngine::score_tokens(const std::vector<int32_t>& tokens,
                                                   bool keep_per_token) {
    if (!loaded_) throw std::runtime_error("Evo2MetalEngine not loaded");
    int L = static_cast<int>(tokens.size());
    if (L < 2) throw std::runtime_error("score_tokens requires at least 2 tokens");
    int V = cfg_.vocab_size;

    auto t0 = std::chrono::steady_clock::now();
    reserve_forward_scratch(L);
    MetalArenaScope sc(scratch_);
    MetalSlice d_logits = scratch_.alloc<float>(static_cast<size_t>(L) * V);
    std::unordered_map<std::string, Evo2MetalLayerCapture> empty_caps;

    run_forward_impl(tokens, {}, true, &d_logits, empty_caps, nullptr, false);

    MetalSlice d_tok = scratch_.alloc<int32_t>(L);
    std::memcpy(d_tok.ptr<int32_t>(), tokens.data(), static_cast<size_t>(L) * sizeof(int32_t));
    MetalSlice d_lp = scratch_.alloc<float>(L - 1);
    MetalSlice d_corr = scratch_.alloc<int32_t>(L - 1);

    ctx_.begin_batch();
    struct { uint32_t L, V; } sp{static_cast<uint32_t>(L), static_cast<uint32_t>(V)};
    ctx_.dispatch_grid("evo2_score_next_token_f32", static_cast<uint32_t>(L - 1), 1, 1, 256, 1, 1,
                       {{d_logits, 0}, {d_tok, 1}, {d_lp, 2}, {d_corr, 3}}, &sp, sizeof(sp), 4);
    ctx_.commit_and_wait();

    const float* h_lp = d_lp.ptr<float>();
    const int32_t* h_corr = d_corr.ptr<int32_t>();
    double sum_lp = 0.0;
    int64_t sum_corr = 0;
    for (int i = 0; i < L - 1; ++i) {
        sum_lp += static_cast<double>(h_lp[i]);
        sum_corr += h_corr[i];
    }

    auto t1 = std::chrono::steady_clock::now();
    Evo2MetalScoreResult r;
    r.num_tokens = L;
    r.num_scored = L - 1;
    r.sum_logprob = sum_lp;
    r.mean_logprob = sum_lp / static_cast<double>(L - 1);
    r.mean_nll = -r.mean_logprob;
    r.accuracy = static_cast<double>(sum_corr) / static_cast<double>(L - 1);
    r.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (keep_per_token) {
        r.token_logprobs.assign(h_lp, h_lp + (L - 1));
    }
    return r;
}

Evo2MetalScoreResult Evo2MetalEngine::score_sequence(const std::string& seq,
                                                     bool prepend_bos,
                                                     bool average_rc,
                                                     bool keep_per_token) {
    auto fwd = score_tokens(tokenize(seq, prepend_bos), keep_per_token);
    if (!average_rc) return fwd;
    auto rc = score_tokens(tokenize(reverse_complement(seq), prepend_bos), false);
    fwd.mean_logprob = 0.5 * (fwd.mean_logprob + rc.mean_logprob);
    fwd.mean_nll = -fwd.mean_logprob;
    fwd.sum_logprob = 0.5 * (fwd.sum_logprob + rc.sum_logprob);
    fwd.accuracy = 0.5 * (fwd.accuracy + rc.accuracy);
    fwd.elapsed_ms += rc.elapsed_ms;
    return fwd;
}

Evo2MetalForwardResult Evo2MetalEngine::forward(const std::vector<int32_t>& tokens,
                                                const std::vector<std::string>& capture_layers,
                                                bool return_logits) {
    if (!loaded_) throw std::runtime_error("Evo2MetalEngine not loaded");
    int L = static_cast<int>(tokens.size());
    int V = cfg_.vocab_size;

    auto t0 = std::chrono::steady_clock::now();
    reserve_forward_scratch(L);
    MetalArenaScope sc(scratch_);
    MetalSlice d_logits = return_logits ? scratch_.alloc<float>(static_cast<size_t>(L) * V) : MetalSlice{};
    Evo2MetalForwardResult res;
    res.L = L;
    res.V = V;

    run_forward_impl(tokens, capture_layers, return_logits,
                     return_logits ? &d_logits : nullptr, res.layers, nullptr, false);

    if (return_logits) {
        res.logits_f32.resize(static_cast<size_t>(L) * V);
        std::memcpy(res.logits_f32.data(), d_logits.ptr<float>(), res.logits_f32.size() * sizeof(float));
    }
    auto t1 = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

// ============================================================================
// Stateful Decode (prefill_to_state, decode_step, generate, check-decode)
// ============================================================================

void Evo2MetalEngine::prefill_to_state(const std::vector<int32_t>& prompt_tokens,
                                       Evo2MetalDecodeState& state,
                                       std::vector<float>& out_last_logits) {
    if (!loaded_) throw std::runtime_error("Evo2MetalEngine not loaded");
    if (prompt_tokens.empty()) throw std::runtime_error("prefill_to_state requires non-empty prompt");
    int L = static_cast<int>(prompt_tokens.size());
    if (L > state.max_seq_len) throw std::runtime_error("Prompt exceeds state.max_seq_len");
    int V = cfg_.vocab_size;

    reserve_forward_scratch(L);
    MetalArenaScope sc(scratch_);
    MetalSlice d_last_logits = scratch_.alloc<float>(V);
    std::unordered_map<std::string, Evo2MetalLayerCapture> empty_caps;

    run_forward_impl(prompt_tokens, {}, true, &d_last_logits, empty_caps, &state, true);

    out_last_logits.resize(V);
    std::memcpy(out_last_logits.data(), d_last_logits.ptr<float>(), static_cast<size_t>(V) * sizeof(float));
    state.cur_pos = L;
}

void Evo2MetalEngine::decode_step(int32_t token_id,
                                  Evo2MetalDecodeState& state,
                                  std::vector<float>& out_logits) {
    if (!loaded_) throw std::runtime_error("Evo2MetalEngine not loaded");
    if (state.cur_pos >= state.max_seq_len) {
        throw std::runtime_error("decode_step exceeded state.max_seq_len");
    }

    int H = cfg_.hidden_size;
    int D_mlp = cfg_.intermediate_size;
    int nH = cfg_.num_attention_heads;
    int nKV = cfg_.num_key_value_heads;
    int dh = cfg_.head_dim();
    int V = cfg_.vocab_size;
    int pos = state.cur_pos;

    size_t need_bytes = (static_cast<size_t>(H) * 20 + static_cast<size_t>(D_mlp) * 4 + V) * sizeof(float) + (8ULL << 20);
    scratch_.reserve(need_bytes);
    MetalArenaScope sc(scratch_);

    MetalSlice d_tok = scratch_.alloc<int32_t>(1);
    d_tok.ptr<int32_t>()[0] = token_id;

    MetalSlice x = scratch_.alloc<float>(H);
    MetalSlice pre = scratch_.alloc<float>(H);
    MetalSlice m_out = scratch_.alloc<float>(H);
    MetalSlice post = scratch_.alloc<float>(H);
    MetalSlice z = scratch_.alloc<float>(3 * H);
    MetalSlice g = scratch_.alloc<float>(H);
    MetalSlice qkv = scratch_.alloc<float>((nH + 2 * nKV) * dh);
    MetalSlice attn_ctx = scratch_.alloc<float>(H);
    MetalSlice z1 = scratch_.alloc<float>(D_mlp);
    MetalSlice z2 = scratch_.alloc<float>(D_mlp);
    MetalSlice d_logits = scratch_.alloc<float>(V);

    float log_rope_theta = static_cast<float>(std::log(cfg_.rope_theta));
    float inv_rope_scale = static_cast<float>(1.0 / cfg_.rope_scaling_factor);

    ctx_.begin_batch();

    {
        struct { uint32_t L, D, V; } ep{1u, static_cast<uint32_t>(H), static_cast<uint32_t>(V)};
        ctx_.dispatch_1d("evo2_embed_lookup_f32", static_cast<size_t>(H), 256,
                         {{d_tok, 0}, {embed_w_tv_->slice_f32, 1}, {x, 2}}, &ep, sizeof(ep), 3);
    }

    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        const auto& lv = layers_[i];

        {
            struct { uint32_t L, H; float eps; int32_t has_res, write_res; } np{
                1u, static_cast<uint32_t>(H), cfg_.rms_norm_eps, 0, 0};
            ctx_.dispatch_grid("evo2_rmsnorm_f32", 1, 1, 1, 256, 1, 1,
                               {{x, 0}, {x, 1}, {lv.pre_norm_w, 2}, {pre, 3}, {pre, 4}},
                               &np, sizeof(np), 5);
        }

        if (lv.kind == evo2::LayerKind::Attn) {
            int qkv_dim = (nH + 2 * nKV) * dh;
            run_linear_safe(1, qkv_dim, H, pre, *lv.qkv_w, nullptr, qkv);

            MetalSlice k_sl{state.k_cache[i].mtl_buf, state.k_cache[i].cpu_ptr, 0, state.k_cache[i].bytes};
            MetalSlice v_sl{state.v_cache[i].mtl_buf, state.v_cache[i].cpu_ptr, 0, state.v_cache[i].bytes};
            struct {
                uint32_t nH, nKV, dh, max_len;
                int32_t pos;
                float log_theta, inv_scale, attn_scale;
            } ap{
                static_cast<uint32_t>(nH), static_cast<uint32_t>(nKV),
                static_cast<uint32_t>(dh), static_cast<uint32_t>(state.max_seq_len),
                pos, log_rope_theta, inv_rope_scale, 1.0f / std::sqrt(static_cast<float>(dh))};
            ctx_.dispatch_grid("evo2_attn_decode_f32", static_cast<uint32_t>(nH), 1, 1,
                               128, 1, 1,
                               {{qkv, 0}, {k_sl, 1}, {v_sl, 2}, {attn_ctx, 3}}, &ap, sizeof(ap), 4);

            run_linear_safe(1, H, H, attn_ctx, *lv.o_w, lv.has_o_b ? &lv.o_b : nullptr, m_out);
        } else {
            run_hyena_in_proj(i, lv, pre, d_tok, z, 1);

            MetalSlice ss_sl{state.short_state[i].mtl_buf, state.short_state[i].cpu_ptr, 0, state.short_state[i].bytes};
            MetalSlice is_sl{state.inner_state[i].mtl_buf, state.inner_state[i].cpu_ptr, 0, state.inner_state[i].bytes};
            int mode = (lv.kind == evo2::LayerKind::HCS) ? 0 : (lv.kind == evo2::LayerKind::HCM ? 1 : 2);
            MetalSlice cw_sl = (mode == 2) ? lv.short_filter : lv.conv_w;
            MetalSlice lp_sl = (mode == 2) ? lv.log_poles : lv.short_filter;
            MetalSlice rs_sl = (mode == 2) ? lv.residues : lv.short_filter;
            MetalSlice d_sl  = lv.has_D ? lv.D : lv.short_filter;

            struct { uint32_t H, S; int32_t mode, has_D, pos; } hp{
                static_cast<uint32_t>(H), static_cast<uint32_t>(cfg_.state_size),
                mode, lv.has_D ? 1 : 0, pos};
            ctx_.dispatch_1d("evo2_hyena_decode_fused_f32", static_cast<size_t>(H), 256,
                             {{z, 0}, {lv.short_filter, 1}, {ss_sl, 2}, {cw_sl, 3},
                              {lp_sl, 4}, {rs_sl, 5}, {is_sl, 6}, {d_sl, 7}, {g, 8}},
                             &hp, sizeof(hp), 9);

            run_linear_safe(1, H, H, g, *lv.out_proj_w, lv.has_out_proj_b ? &lv.out_proj_b : nullptr, m_out);
        }

        {
            struct { uint32_t L, H; float eps; int32_t has_res, write_res; } np{
                1u, static_cast<uint32_t>(H), cfg_.rms_norm_eps, 1, 1};
            ctx_.dispatch_grid("evo2_rmsnorm_f32", 1, 1, 1, 256, 1, 1,
                               {{m_out, 0}, {x, 1}, {lv.post_norm_w, 2}, {post, 3}, {x, 4}},
                               &np, sizeof(np), 5);
        }

        run_linear_safe(1, D_mlp, H, post, *lv.mlp_l1, nullptr, z1);
        run_linear_safe(1, D_mlp, H, post, *lv.mlp_l2, nullptr, z2);
        {
            struct { uint32_t n; int32_t use_gelu; } mp{static_cast<uint32_t>(D_mlp), (i == 0) ? 1 : 0};
            ctx_.dispatch_1d("evo2_mlp_gate_inplace_f32", static_cast<size_t>(D_mlp), 256,
                             {{z1, 0}, {z2, 1}}, &mp, sizeof(mp), 2);
        }
        run_linear_safe(1, H, D_mlp, z1, *lv.mlp_l3, nullptr, m_out);
        {
            struct { uint32_t n; } ap{static_cast<uint32_t>(H)};
            ctx_.dispatch_1d("evo2_residual_add_inplace_f32", static_cast<size_t>(H), 256,
                             {{x, 0}, {m_out, 1}}, &ap, sizeof(ap), 2);
        }
    }

    {
        struct { uint32_t L, H; float eps; int32_t has_res, write_res; } np{
            1u, static_cast<uint32_t>(H), cfg_.rms_norm_eps, 0, 0};
        ctx_.dispatch_grid("evo2_rmsnorm_f32", 1, 1, 1, 256, 1, 1,
                           {{x, 0}, {x, 1}, {final_norm_w_, 2}, {post, 3}, {post, 4}},
                           &np, sizeof(np), 5);
    }
    run_linear_safe(1, V, H, post, *lm_head_w_tv_, nullptr, d_logits);

    ctx_.commit_and_wait();

    out_logits.resize(V);
    std::memcpy(out_logits.data(), d_logits.ptr<float>(), static_cast<size_t>(V) * sizeof(float));
    state.cur_pos = pos + 1;
}

const Evo2MetalPrefixSnapshot* Evo2MetalEngine::find_prefix_match(const std::vector<int32_t>& tokens,
                                                                  bool& exact_match) {
    exact_match = false;
    auto best_it = prefix_cache_.end();
    int best_len = 0;
    for (auto it = prefix_cache_.begin(); it != prefix_cache_.end(); ++it) {
        const auto& snap = *(*it);
        if (snap.prefix_len <= 0 || snap.prefix_len > static_cast<int>(tokens.size())) continue;
        if (std::equal(snap.tokens.begin(), snap.tokens.end(), tokens.begin())) {
            if (snap.prefix_len == static_cast<int>(tokens.size())) {
                prefix_cache_.splice(prefix_cache_.begin(), prefix_cache_, it);
                exact_match = true;
                return prefix_cache_.front().get();
            }
            int suffix_len = static_cast<int>(tokens.size()) - snap.prefix_len;
            if (suffix_len <= 64 && snap.prefix_len > best_len) {
                best_len = snap.prefix_len;
                best_it = it;
            }
        }
    }
    if (best_it != prefix_cache_.end()) {
        prefix_cache_.splice(prefix_cache_.begin(), prefix_cache_, best_it);
        return prefix_cache_.front().get();
    }
    return nullptr;
}

void Evo2MetalEngine::store_prefix_snapshot(const Evo2MetalDecodeState& state,
                                            const std::vector<int32_t>& tokens,
                                            const std::vector<float>& last_logits) {
    if (tokens.empty()) return;
    for (auto it = prefix_cache_.begin(); it != prefix_cache_.end(); ++it) {
        if ((*it)->tokens == tokens) {
            prefix_cache_.splice(prefix_cache_.begin(), prefix_cache_, it);
            return;
        }
    }
    auto snap = std::make_unique<Evo2MetalPrefixSnapshot>();
    snap->capture_from(state, tokens, last_logits, cfg_);
    prefix_cache_.push_front(std::move(snap));
    while (prefix_cache_.size() > kMaxPrefixCacheEntries) prefix_cache_.pop_back();
}

Evo2MetalGenerateResult Evo2MetalEngine::generate(const std::string& prompt,
                                                  const Evo2MetalSampleConfig& sc) {
    if (!loaded_) throw std::runtime_error("Evo2MetalEngine not loaded");
    auto prompt_tokens = tokenize(prompt, false);
    if (prompt_tokens.empty()) throw std::runtime_error("generate requires non-empty prompt");
    if (sc.n_tokens <= 0) return Evo2MetalGenerateResult{};

    int max_len = static_cast<int>(prompt_tokens.size()) + sc.n_tokens;
    cached_decode_state_.allocate(cfg_, max_len);
    Evo2MetalDecodeState& state = cached_decode_state_;

    std::mt19937_64 rng(sc.seed);
    std::vector<float> logits;
    Evo2MetalGenerateResult res;

    auto tp0 = std::chrono::steady_clock::now();
    bool exact_hit = false;
    const auto* snap = find_prefix_match(prompt_tokens, exact_hit);
    if (snap != nullptr) {
        snap->restore_to(state, cfg_);
        logits = snap->last_logits;
        res.prefix_cache_hit = true;
        res.cached_prefix_tokens = snap->prefix_len;
        if (!exact_hit) {
            for (int t = snap->prefix_len; t < static_cast<int>(prompt_tokens.size()); ++t) {
                decode_step(prompt_tokens[t], state, logits);
            }
            store_prefix_snapshot(state, prompt_tokens, logits);
        }
    } else {
        prefill_to_state(prompt_tokens, state, logits);
        store_prefix_snapshot(state, prompt_tokens, logits);
    }
    auto tp1 = std::chrono::steady_clock::now();
    res.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

    auto td0 = std::chrono::steady_clock::now();
    double sum_lp = 0.0;
    res.generated_tokens.reserve(sc.n_tokens);
    for (int step = 0; step < sc.n_tokens; ++step) {
        auto [tok, lp] = sample_from_logits(logits, sc, rng);
        res.generated_tokens.push_back(tok);
        sum_lp += lp;
        if (step + 1 < sc.n_tokens) {
            decode_step(tok, state, logits);
        }
    }
    auto td1 = std::chrono::steady_clock::now();
    res.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    res.decode_tok_per_sec = (res.decode_ms > 0.0) ? (1000.0 * sc.n_tokens / res.decode_ms) : 0.0;
    res.mean_logprob = sum_lp / static_cast<double>(sc.n_tokens);
    res.generated_seq = detokenize(res.generated_tokens);
    return res;
}

Evo2MetalDecodeParityReport Evo2MetalEngine::verify_prefill_vs_decode(const std::vector<int32_t>& tokens,
                                                                      int prefill_len) {
    if (!loaded_) throw std::runtime_error("Evo2MetalEngine not loaded");
    int L = static_cast<int>(tokens.size());
    if (prefill_len < 1 || prefill_len >= L) {
        throw std::invalid_argument("verify_prefill_vs_decode: 1 <= prefill_len < tokens.size() required");
    }
    int V = cfg_.vocab_size;

    auto ref = forward(tokens, {}, true);

    Evo2MetalDecodeState state;
    state.allocate(cfg_, L);
    std::vector<int32_t> prompt(tokens.begin(), tokens.begin() + prefill_len);
    std::vector<float> logits;
    prefill_to_state(prompt, state, logits);

    Evo2MetalDecodeParityReport rep;
    rep.prefill_len = prefill_len;
    rep.decode_steps = L - prefill_len;

    double sum_cos = 0.0;
    for (int t = prefill_len; t < L; ++t) {
        decode_step(tokens[t], state, logits);
        const float* ref_row = ref.logits_f32.data() + static_cast<size_t>(t) * V;
        double dot = 0.0, na = 0.0, nb = 0.0;
        int arg_ref = 0, arg_dec = 0;
        for (int v = 0; v < V; ++v) {
            double a = ref_row[v];
            double b = logits[v];
            double diff = std::abs(a - b);
            if (diff > rep.max_abs_diff) rep.max_abs_diff = diff;
            dot += a * b;
            na += a * a;
            nb += b * b;
            if (ref_row[v] > ref_row[arg_ref]) arg_ref = v;
            if (logits[v] > logits[arg_dec]) arg_dec = v;
        }
        double cos_v = dot / (std::sqrt(na * nb) + 1e-30);
        sum_cos += cos_v;
        if (cos_v < rep.min_cos) rep.min_cos = cos_v;
        if (arg_ref == arg_dec) ++rep.argmax_matches;
    }
    rep.mean_cos = sum_cos / static_cast<double>(rep.decode_steps);
    rep.passed = (rep.min_cos >= 0.9999);
    return rep;
}

}  // namespace metal
}  // namespace vdna
