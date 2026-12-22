#include "evo2_engine.cuh"
#include "evo2_decode_kernels.cuh"
#include "evo2_kernels.cuh"
#include "common/flash_attn_tc.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_set>

namespace vdna {
namespace evo2 {

namespace {

int next_pow2(int n) {
    if (n <= 1) return 1;
    if (n > (1 << 29)) {
        throw std::overflow_error("FFT length exceeds 2^29 limit");
    }
    int p = 1;
    while (p < n) p <<= 1;
    return p;
}

template <typename ActT>
void capture_gpu_tensor(const std::string& key,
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
        for (size_t i = 0; i < n; ++i) {
            cap.data_f32[i] = __bfloat162float(tmp[i]);
        }
    }
    out[key] = std::move(cap);
}

// Sample next token matching evo2_flash / vortex semantics and return (token_id, raw_logprob)
std::pair<int32_t, double> sample_from_logits(const std::vector<float>& logits,
                                              const SampleConfig& sc,
                                              std::mt19937_64& rng) {
    int V = static_cast<int>(logits.size());
    for (int v = 0; v < V; ++v) {
        if (!std::isfinite(logits[v])) {
            throw std::runtime_error("Non-finite logit encountered during sampling at vocab index " +
                                     std::to_string(v));
        }
    }

    // 1. Raw untempered log-softmax (for vortex-parity logprobs_mean)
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
        cands = {65, 67, 71, 84};  // 'A', 'C', 'G', 'T'
    } else {
        cands.resize(V);
        std::iota(cands.begin(), cands.end(), 0);
    }

    // Greedy path: temperature <= 0 or top_k == 1
    if (sc.temperature <= 0.0f || sc.top_k == 1) {
        int best = cands[0];
        float best_val = logits[best];
        for (int v : cands) {
            if (logits[v] > best_val) {
                best_val = logits[v];
                best = v;
            }
        }
        double raw_lp = static_cast<double>(logits[best]) - lse_raw;
        return {best, raw_lp};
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
    double raw_lp = static_cast<double>(logits[chosen]) - lse_raw;
    return {chosen, raw_lp};
}

}  // namespace

// ============================================================================
// Evo2DecodeState
// ============================================================================

void Evo2DecodeState::release() {
    invalidate_graph();
    for (void* p : k_cache) if (p) cudaFree(p);
    for (void* p : v_cache) if (p) cudaFree(p);
    for (void* p : short_state) if (p) cudaFree(p);
    for (float* p : inner_state) if (p) cudaFree(p);
    k_cache.clear();
    v_cache.clear();
    short_state.clear();
    inner_state.clear();

    auto free_ptr = [](auto*& p) {
        if (p) {
            cudaFree(p);
            p = nullptr;
        }
    };
    free_ptr(d_token);
    free_ptr(d_pos);
    free_ptr(d_logits);
    free_ptr(d_x);
    free_ptr(d_pre);
    free_ptr(d_m);
    free_ptr(d_post);
    free_ptr(d_z);
    free_ptr(d_g);
    free_ptr(d_qkv);
    free_ptr(d_attn_ctx);
    free_ptr(d_z1);
    free_ptr(d_z2);

    max_seq_len = 0;
    cur_pos = 0;
}

void Evo2DecodeState::allocate(const Evo2Config& cfg, int max_len, bool bf16) {
    if (max_len <= 0) {
        throw std::invalid_argument("Evo2DecodeState::allocate requires max_len > 0");
    }
    if (max_seq_len >= max_len && is_bf16 == bf16 && d_x != nullptr) {
        cur_pos = 0;
        return;
    }
    release();
    max_seq_len = max_len;
    cur_pos = 0;
    is_bf16 = bf16;

    int H = cfg.hidden_size;
    int D_mlp = cfg.intermediate_size;
    int nH = cfg.num_attention_heads;
    int nKV = cfg.num_key_value_heads;
    int dh = cfg.head_dim();
    int V = cfg.vocab_size;
    size_t elem = bf16 ? sizeof(__nv_bfloat16) : sizeof(float);

    int L_num = cfg.num_hidden_layers;
    k_cache.assign(L_num, nullptr);
    v_cache.assign(L_num, nullptr);
    short_state.assign(L_num, nullptr);
    inner_state.assign(L_num, nullptr);

    for (int i = 0; i < L_num; ++i) {
        if (cfg.layer_kinds[i] == LayerKind::Attn) {
            size_t kv_bytes = static_cast<size_t>(nKV) * max_len * dh * elem;
            CUDA_CHECK(cudaMalloc(&k_cache[i], kv_bytes));
            CUDA_CHECK(cudaMalloc(&v_cache[i], kv_bytes));
        } else {
            CUDA_CHECK(cudaMalloc(&short_state[i], static_cast<size_t>(2) * 3 * H * elem));
            size_t inner_elems = 0;
            if (cfg.layer_kinds[i] == LayerKind::HCS) {
                inner_elems = static_cast<size_t>(cfg.hcs_filter_length - 1) * H;
            } else if (cfg.layer_kinds[i] == LayerKind::HCM) {
                inner_elems = static_cast<size_t>(cfg.hcm_filter_length - 1) * H;
            } else {
                inner_elems = static_cast<size_t>(H) * cfg.state_size;
            }
            CUDA_CHECK(cudaMalloc(&inner_state[i], inner_elems * sizeof(float)));
        }
    }

    CUDA_CHECK(cudaMalloc(&d_token, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pos, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_logits, static_cast<size_t>(V) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(H) * elem));
    CUDA_CHECK(cudaMalloc(&d_pre, static_cast<size_t>(H) * elem));
    CUDA_CHECK(cudaMalloc(&d_m, static_cast<size_t>(H) * elem));
    CUDA_CHECK(cudaMalloc(&d_post, static_cast<size_t>(H) * elem));
    CUDA_CHECK(cudaMalloc(&d_z, static_cast<size_t>(3 * H) * elem));
    CUDA_CHECK(cudaMalloc(&d_g, static_cast<size_t>(H) * elem));
    CUDA_CHECK(cudaMalloc(&d_qkv, static_cast<size_t>(nH + 2 * nKV) * dh * elem));
    CUDA_CHECK(cudaMalloc(&d_attn_ctx, static_cast<size_t>(H) * elem));
    CUDA_CHECK(cudaMalloc(&d_z1, static_cast<size_t>(D_mlp) * elem));
    CUDA_CHECK(cudaMalloc(&d_z2, static_cast<size_t>(D_mlp) * elem));
}

// ============================================================================
// Evo2Engine Lifecycle
// ============================================================================

Evo2Engine::~Evo2Engine() {
    release();
}

void Evo2Engine::destroy_fft_plan() {
    if (fft_valid_) {
        cufftDestroy(fft_r2c_);
        cufftDestroy(fft_c2r_);
        fft_r2c_ = 0;
        fft_c2r_ = 0;
        fft_valid_ = false;
    }
    fft_batch_ = 0;
    fft_n_ = 0;
}

void Evo2Engine::ensure_fft_plan(int H_chunk, int N_fft) {
    if (fft_valid_ && fft_batch_ == H_chunk && fft_n_ == N_fft) {
        return;
    }
    destroy_fft_plan();
    int n_arr[1] = {N_fft};
    int r_stride = 1, r_dist = N_fft;
    int c_stride = 1, c_dist = N_fft / 2 + 1;
    int inembed_r[1] = {N_fft};
    int onembed_c[1] = {N_fft / 2 + 1};

    CUFFT_CHECK(cufftPlanMany(&fft_r2c_, 1, n_arr,
                              inembed_r, r_stride, r_dist,
                              onembed_c, c_stride, c_dist,
                              CUFFT_R2C, H_chunk));
    CUFFT_CHECK(cufftSetStream(fft_r2c_, stream_));

    CUFFT_CHECK(cufftPlanMany(&fft_c2r_, 1, n_arr,
                              onembed_c, c_stride, c_dist,
                              inembed_r, r_stride, r_dist,
                              CUFFT_C2R, H_chunk));
    CUFFT_CHECK(cufftSetStream(fft_c2r_, stream_));

    fft_valid_ = true;
    fft_batch_ = H_chunk;
    fft_n_ = N_fft;
}

void Evo2Engine::release() {
    cached_decode_state_.release();
    destroy_fft_plan();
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

void Evo2Engine::load(const std::string& cudw_path,
                      PrecisionMode precision,
                      Fp8Mode fp8_mode) {
    release();
    precision_ = precision;
    CUDA_CHECK(cudaStreamCreate(&stream_));
    gemm_.init(stream_);
    gemm_.set_exact_math(precision_ == PrecisionMode::Exact);

    weights_.load(cudw_path, stream_);
    cfg_ = Evo2Config::from_json(weights_.meta_json());
    resolve_weight_pointers();

    // 7B family (H == 4096) has no block-0 FP8 fast-accum cancellation and passes strict gate via Dequant.
    bool is_7b_non_sensitive = (cfg_.hidden_size == 4096);
    bool has_l0_table = (!layers_.empty() && layers_[0].token_table != nullptr);
    if (!cfg_.use_fp8_input_projections) {
        resolved_fp8_ = Fp8Mode::Surgery;
    } else if (fp8_mode == Fp8Mode::Auto) {
        if (precision_ == PrecisionMode::Exact) {
            if (has_l0_table) {
                resolved_fp8_ = Fp8Mode::Surgery;
            } else if (is_7b_non_sensitive) {
                resolved_fp8_ = Fp8Mode::Dequant;
            } else {
                resolved_fp8_ = Fp8Mode::Emul;
            }
        } else if (gemm_.has_fp8_tc()) {
            resolved_fp8_ = Fp8Mode::Native;
        } else if (has_l0_table) {
            resolved_fp8_ = Fp8Mode::Surgery;
        } else if (is_7b_non_sensitive) {
            resolved_fp8_ = Fp8Mode::Dequant;
        } else {
            resolved_fp8_ = Fp8Mode::Emul;
        }
    } else {
        if (fp8_mode == Fp8Mode::Native && !gemm_.has_fp8_tc()) {
            throw std::runtime_error("Requested --fp8-mode native on sm_" +
                                     std::to_string(gemm_.sm()) + " (requires sm_89+)");
        }
        if (fp8_mode == Fp8Mode::Surgery && !has_l0_table && cfg_.use_fp8_input_projections) {
            throw std::runtime_error("Requested --fp8-mode surgery, but .cudw has no layer-0 token table");
        }
        resolved_fp8_ = fp8_mode;
    }

    // Fail fast if a checkpoint requires 20B hybrid-channel surgery emulation that is not yet wired
    if (resolved_fp8_ == Fp8Mode::Surgery) {
        for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
            if (layers_[i].emul_n_cols > 0) {
                throw std::runtime_error(
                    "Layer " + std::to_string(i) + " requires hybrid emulated FP8 channels (" +
                    std::to_string(layers_[i].emul_n_cols) +
                    " cols); use --fp8-mode native on sm_89+ or --fp8-mode emul");
            }
        }
    }

    // Pre-reserve enough scratch for largest single-layer FP32 weight dequant (covers 20B/40B Exact capture!)
    size_t H = static_cast<size_t>(cfg_.hidden_size);
    size_t D_mlp = static_cast<size_t>(cfg_.intermediate_size);
    size_t max_w_elems = std::max(3 * H * H, D_mlp * H);
    size_t min_scratch = (precision_ == PrecisionMode::Exact)
                             ? (max_w_elems * sizeof(float) + (64ULL << 20))
                             : std::max<size_t>(128ULL << 20, max_w_elems * sizeof(__nv_bfloat16) + (64ULL << 20));
    scratch_.reserve(min_scratch);
    loaded_ = true;
}

void Evo2Engine::resolve_weight_pointers() {
    embed_w_ = weights_.bf16("model.embed_tokens.weight");
    if (cfg_.tie_word_embeddings || !weights_.has("lm_head.weight")) {
        lm_head_w_ = embed_w_;
    } else {
        lm_head_w_ = weights_.bf16("lm_head.weight");
    }
    final_norm_w_ = weights_.bf16("model.norm.weight");

    layers_.resize(cfg_.num_hidden_layers);
    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        auto& lp = layers_[i];
        lp.kind = cfg_.layer_kinds[i];
        std::string p = "model.layers." + std::to_string(i) + ".";

        lp.pre_norm_w = weights_.bf16(p + "pre_norm.weight");
        lp.post_norm_w = weights_.bf16(p + "post_norm.weight");
        lp.mlp_l1 = weights_.bf16(p + "mlp.l1.weight");
        lp.mlp_l2 = weights_.bf16(p + "mlp.l2.weight");
        lp.mlp_l3 = weights_.bf16(p + "mlp.l3.weight");

        if (lp.kind == LayerKind::Attn) {
            lp.qkv_w = weights_.bf16(p + "mixer.qkv_proj.weight");
            lp.o_w = weights_.bf16(p + "mixer.o_proj.weight");
            if (weights_.has(p + "mixer.o_proj.bias")) {
                lp.o_b = weights_.bf16(p + "mixer.o_proj.bias");
            }
        } else {
            std::string ip = p + "mixer.in_proj";
            if (weights_.has(ip + ".weight")) {
                const auto& tv = weights_.get(ip + ".weight");
                if (tv.dtype == DType::FP8_E4M3) {
                    lp.in_proj_fp8 = tv.fp8();
                    lp.in_proj_w_scale = weights_.f32(ip + ".weight_scale");
                    lp.in_proj_x_scale = weights_.f32(ip + ".input_scale");
                } else {
                    lp.in_proj_bf16 = tv.bf16();
                }
            }
            if (weights_.has(p + "mixer.in_proj_token_table")) {
                lp.token_table = weights_.bf16(p + "mixer.in_proj_token_table");
            }
            if (weights_.has(p + "mixer.in_proj_emul_cols")) {
                lp.emul_cols = weights_.i64(p + "mixer.in_proj_emul_cols");
                lp.emul_w_t = weights_.bf16(p + "mixer.in_proj_emul_weight_t");
                lp.emul_scales = weights_.f32(p + "mixer.in_proj_emul_scales");
                lp.emul_n_cols = static_cast<int>(weights_.get(p + "mixer.in_proj_emul_cols").numel());
            }

            if (weights_.has(p + "mixer.short_filter.weight")) {
                lp.short_filter = weights_.bf16(p + "mixer.short_filter.weight");
            } else {
                lp.short_filter = weights_.bf16(p + "mixer.short_filter");
            }
            lp.out_proj_w = weights_.bf16(p + "mixer.out_proj.weight");
            if (weights_.has(p + "mixer.out_proj.bias")) {
                lp.out_proj_b = weights_.bf16(p + "mixer.out_proj.bias");
            }

            if (lp.kind == LayerKind::HCL) {
                lp.log_poles = weights_.f32(p + "mixer.log_poles");
                lp.residues = weights_.f32(p + "mixer.residues");
                lp.D = weights_.bf16(p + "mixer.D");
            } else {
                if (weights_.has(p + "mixer.conv.weight")) {
                    lp.conv_w = weights_.bf16(p + "mixer.conv.weight");
                } else {
                    lp.conv_w = weights_.bf16(p + "mixer.conv");
                }
                if (weights_.has(p + "mixer.D")) {
                    lp.D = weights_.bf16(p + "mixer.D");
                }
            }
        }
    }
}

std::vector<int32_t> Evo2Engine::tokenize(const std::string& seq, bool prepend_bos) {
    std::vector<int32_t> ids;
    ids.reserve(seq.size() + (prepend_bos ? 1 : 0));
    if (prepend_bos) ids.push_back(0);
    for (unsigned char ch : seq) {
        ids.push_back(static_cast<int32_t>(ch));
    }
    return ids;
}

std::string Evo2Engine::detokenize(const std::vector<int32_t>& tokens) {
    std::string out;
    out.reserve(tokens.size());
    for (int32_t t : tokens) {
        int c = (t < 32) ? 32 : ((t > 126) ? 32 : t);
        out.push_back(static_cast<char>(c));
    }
    return out;
}

std::string Evo2Engine::reverse_complement(const std::string& seq) {
    static const char* kFrom = "ACGTMRWSYKVHDBXNUacgtmrwsykvhdbxnu";
    static const char* kTo   = "TGCAKYWSRMBDHVXNAtgcakywsrmbdhvxna";
    char lut[256];
    for (int i = 0; i < 256; ++i) lut[i] = static_cast<char>(i);
    for (int i = 0; kFrom[i] != '\0'; ++i) {
        lut[static_cast<unsigned char>(kFrom[i])] = kTo[i];
    }
    std::string rc(seq.size(), 'N');
    for (size_t i = 0; i < seq.size(); ++i) {
        rc[seq.size() - 1 - i] = lut[static_cast<unsigned char>(seq[i])];
    }
    return rc;
}

// ============================================================================
// Shared Hyena Projection & LI Prefill Helpers
// ============================================================================

template <typename ActT>
void Evo2Engine::run_hyena_in_proj(int layer_idx,
                                   const LayerPtrs& lp,
                                   const ActT* pre_norm_out,
                                   const int32_t* d_tokens,
                                   ActT* z_out,
                                   int L) {
    int H = cfg_.hidden_size;
    int N3 = 3 * H;

    bool use_table = (lp.token_table != nullptr) &&
                     (resolved_fp8_ == Fp8Mode::Surgery || lp.in_proj_fp8 == nullptr);
    if (use_table) {
        size_t total = static_cast<size_t>(L) * N3;
        embed_lookup_kernel<ActT><<<(total + 255) / 256, 256, 0, stream_>>>(
            d_tokens, lp.token_table, z_out, L, N3, cfg_.vocab_size);
        return;
    }

    if (lp.in_proj_bf16 != nullptr) {
        if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
            gemm_.linear_bf16(pre_norm_out, lp.in_proj_bf16, nullptr, z_out, L, N3, H);
        } else {
            gemm_.linear_f32_from_bf16w(pre_norm_out, lp.in_proj_bf16, nullptr, z_out, L, N3, H, scratch_);
        }
        return;
    }

    if (lp.in_proj_fp8 == nullptr) {
        throw std::runtime_error("Layer " + std::to_string(layer_idx) + " has no in_proj weights");
    }

    if (resolved_fp8_ == Fp8Mode::Native) {
        if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
            gemm_.linear_fp8_static_bf16(pre_norm_out, lp.in_proj_fp8,
                                         lp.in_proj_x_scale, lp.in_proj_w_scale,
                                         z_out, L, N3, H, scratch_);
        } else {
            ArenaScope sc(scratch_);
            __nv_bfloat16* x_bf16 = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(L) * H);
            __nv_bfloat16* z_bf16 = scratch_.alloc<__nv_bfloat16>(static_cast<size_t>(L) * N3);
            launch_cast_f32_to_bf16(pre_norm_out, x_bf16, static_cast<size_t>(L) * H, stream_);
            gemm_.linear_fp8_static_bf16(x_bf16, lp.in_proj_fp8,
                                         lp.in_proj_x_scale, lp.in_proj_w_scale,
                                         z_bf16, L, N3, H, scratch_);
            launch_cast_bf16_to_f32(z_bf16, z_out, static_cast<size_t>(L) * N3, stream_);
        }
    } else if (resolved_fp8_ == Fp8Mode::Emul) {
        if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
            gemm_.linear_fp8_emul_bf16(pre_norm_out, lp.in_proj_fp8,
                                       lp.in_proj_x_scale, lp.in_proj_w_scale,
                                       z_out, L, N3, H, scratch_);
        } else {
            gemm_.linear_fp8_emul_f32(pre_norm_out, lp.in_proj_fp8,
                                      lp.in_proj_x_scale, lp.in_proj_w_scale,
                                      z_out, L, N3, H, scratch_);
        }
    } else {
        if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
            gemm_.linear_fp8_dequant_bf16(pre_norm_out, lp.in_proj_fp8,
                                          lp.in_proj_w_scale, z_out, L, N3, H, scratch_);
        } else {
            gemm_.linear_fp8_dequant_f32(pre_norm_out, lp.in_proj_fp8,
                                         lp.in_proj_w_scale, z_out, L, N3, H, scratch_);
        }
    }
}

template <typename ActT>
void Evo2Engine::run_hyena_li(const LayerPtrs& lp,
                              const ActT* u,
                              const ActT* x2,
                              ActT* g_out,
                              int L) {
    int H = cfg_.hidden_size;
    int S = cfg_.state_size;
    int N_fft = next_pow2(std::max(2, 2 * L));
    int N_bins = N_fft / 2 + 1;

    // Keep fixed H_chunk across all chunks (tail zero-padded by kernels) so cuFFT plan NEVER thrashes!
    constexpr size_t kMaxChunkBytes = 128ULL << 20;
    size_t bytes_per_ch = static_cast<size_t>(N_fft) * sizeof(float);
    int H_chunk = static_cast<int>(std::max<size_t>(1, kMaxChunkBytes / std::max<size_t>(1, bytes_per_ch)));
    H_chunk = std::min(H, H_chunk);

    ArenaScope sc(scratch_);
    float* u_pad = scratch_.alloc<float>(static_cast<size_t>(H_chunk) * N_fft);
    float* h_pad = scratch_.alloc<float>(static_cast<size_t>(H_chunk) * N_fft);
    cufftComplex* U_freq = scratch_.alloc<cufftComplex>(static_cast<size_t>(H_chunk) * N_bins);
    cufftComplex* H_freq = scratch_.alloc<cufftComplex>(static_cast<size_t>(H_chunk) * N_bins);

    ensure_fft_plan(H_chunk, N_fft);
    size_t pad_n = static_cast<size_t>(H_chunk) * N_fft;
    size_t bin_n = static_cast<size_t>(H_chunk) * N_bins;

    for (int c0 = 0; c0 < H; c0 += H_chunk) {
        int cur_ch = std::min(H_chunk, H - c0);

        hcl_transpose_pad_u_kernel<ActT><<<(pad_n + 255) / 256, 256, 0, stream_>>>(
            u, u_pad, L, H, c0, H_chunk, N_fft);
        hcl_modal_filter_padded_kernel<<<(pad_n + 255) / 256, 256, 0, stream_>>>(
            lp.residues, lp.log_poles, h_pad, L, H, S, c0, H_chunk, N_fft);

        CUFFT_CHECK(cufftExecR2C(fft_r2c_, u_pad, U_freq));
        CUFFT_CHECK(cufftExecR2C(fft_r2c_, h_pad, H_freq));

        hcl_complex_mul_scale_kernel<<<(bin_n + 255) / 256, 256, 0, stream_>>>(
            U_freq, H_freq, 1.0f / static_cast<float>(N_fft), bin_n);

        CUFFT_CHECK(cufftExecC2R(fft_c2r_, U_freq, u_pad));

        size_t out_n = static_cast<size_t>(L) * cur_ch;
        hcl_epilogue_transpose_kernel<ActT><<<(out_n + 255) / 256, 256, 0, stream_>>>(
            u_pad, u, x2, lp.D, g_out, L, H, c0, cur_ch, N_fft);
    }
}

// ============================================================================
// Phase 1 Prefill (+ Optional State Capture into Evo2DecodeState)
// ============================================================================

template <typename ActT>
void Evo2Engine::run_forward_impl(const std::vector<int32_t>& tokens,
                                  const std::vector<std::string>& capture_layers,
                                  bool return_logits,
                                  float* d_logits_out,
                                  std::unordered_map<std::string, LayerCapture>& captures,
                                  Evo2DecodeState* save_state,
                                  bool last_token_logits_only) {
    int L = static_cast<int>(tokens.size());
    int H = cfg_.hidden_size;
    int D_mlp = cfg_.intermediate_size;
    int nH = cfg_.num_attention_heads;
    int nKV = cfg_.num_key_value_heads;
    int dh = cfg_.head_dim();
    int V = cfg_.vocab_size;

    std::unordered_set<std::string> want(capture_layers.begin(), capture_layers.end());
    auto maybe_capture = [&](const std::string& name, const ActT* ptr, int cols) {
        if (want.count(name)) {
            capture_gpu_tensor<ActT>(name, ptr, L, cols, stream_, captures);
        }
    };

    ArenaScope top_sc(scratch_);

    int32_t* d_tokens = scratch_.alloc<int32_t>(L);
    CUDA_CHECK(cudaMemcpyAsync(d_tokens, tokens.data(), L * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_));

    ActT* x = scratch_.alloc<ActT>(static_cast<size_t>(L) * H);
    ActT* pre = scratch_.alloc<ActT>(static_cast<size_t>(L) * H);
    ActT* m_out = scratch_.alloc<ActT>(static_cast<size_t>(L) * H);
    ActT* post = scratch_.alloc<ActT>(static_cast<size_t>(L) * H);

    size_t lh = static_cast<size_t>(L) * H;
    embed_lookup_kernel<ActT><<<(lh + 255) / 256, 256, 0, stream_>>>(
        d_tokens, embed_w_, x, L, H, V);
    maybe_capture("embedding_layer", x, H);

    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        const auto& lp = layers_[i];
        std::string blk = "blocks." + std::to_string(i);

        launch_evo2_rms_norm<ActT>(x, nullptr, lp.pre_norm_w, pre, nullptr,
                                   L, H, cfg_.rms_norm_eps, stream_);
        maybe_capture(blk + ".pre_norm", pre, H);

        if (lp.kind == LayerKind::Attn) {
            ArenaScope mix_sc(scratch_);
            int qkv_dim = (nH + 2 * nKV) * dh;
            ActT* qkv = scratch_.alloc<ActT>(static_cast<size_t>(L) * qkv_dim);
            if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
                gemm_.linear_bf16(pre, lp.qkv_w, nullptr, qkv, L, qkv_dim, H);
            } else {
                gemm_.linear_f32_from_bf16w(pre, lp.qkv_w, nullptr, qkv, L, qkv_dim, H, scratch_);
            }

            ActT* Q = scratch_.alloc<ActT>(static_cast<size_t>(nH) * L * dh);
            ActT* K = scratch_.alloc<ActT>(static_cast<size_t>(nKV) * L * dh);
            ActT* V_buf = scratch_.alloc<ActT>(static_cast<size_t>(nKV) * L * dh);
            size_t rope_n = static_cast<size_t>(L) * (nH + nKV) * (dh / 2);
            split_qkv_neox_rope_kernel<ActT><<<(rope_n + 255) / 256, 256, 0, stream_>>>(
                qkv, Q, K, V_buf, L, nH, nKV, dh, cfg_.rope_theta, cfg_.rope_scaling_factor);

            if (save_state != nullptr) {
                size_t kv_n = static_cast<size_t>(nKV) * L * dh;
                copy_kv_prefill_to_cache_kernel<ActT><<<(kv_n + 255) / 256, 256, 0, stream_>>>(
                    K, V_buf,
                    static_cast<ActT*>(save_state->k_cache[i]),
                    static_cast<ActT*>(save_state->v_cache[i]),
                    nKV, L, save_state->max_seq_len, dh);
            }

            ActT* attn_ctx = scratch_.alloc<ActT>(static_cast<size_t>(L) * H);
            if (dh != 64 && dh != 128) {
                throw std::runtime_error("Unsupported attention head_dim=" + std::to_string(dh));
            }
            vdna::ops::FlashAttnParams fa;
            fa.L = L;
            fa.nH = nH;
            fa.nKV = nKV;
            fa.dh = dh;
            fa.scale = 1.0f / std::sqrt(static_cast<float>(dh));
            fa.causal = true;
            fa.bias_mode = vdna::ops::AttnBiasMode::None;
            vdna::ops::launch_flash_attn<ActT>(Q, K, V_buf, attn_ctx, fa, stream_);

            if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
                gemm_.linear_bf16(attn_ctx, lp.o_w, lp.o_b, m_out, L, H, H);
            } else {
                gemm_.linear_f32_from_bf16w(attn_ctx, lp.o_w, lp.o_b, m_out, L, H, H, scratch_);
            }
            maybe_capture(blk + ".inner_mha_cls", m_out, H);
            maybe_capture(blk + ".inner_mha_cls.out_proj", m_out, H);
        } else {
            ArenaScope mix_sc(scratch_);
            ActT* z = scratch_.alloc<ActT>(static_cast<size_t>(L) * 3 * H);
            run_hyena_in_proj<ActT>(i, lp, pre, d_tokens, z, L);
            maybe_capture(blk + ".projections", z, 3 * H);

            if (save_state != nullptr) {
                int H3 = 3 * H;
                save_short_state_kernel<ActT><<<(H3 + 255) / 256, 256, 0, stream_>>>(
                    z, static_cast<ActT*>(save_state->short_state[i]), L, H3);
            }

            ActT* x2 = scratch_.alloc<ActT>(static_cast<size_t>(L) * H);
            ActT* u  = scratch_.alloc<ActT>(static_cast<size_t>(L) * H);
            hyena_short_fir_gate_kernel<ActT><<<(lh + 255) / 256, 256, 0, stream_>>>(
                z, lp.short_filter, x2, u, L, H);

            ActT* g = scratch_.alloc<ActT>(static_cast<size_t>(L) * H);
            if (lp.kind == LayerKind::HCS) {
                if (save_state != nullptr) {
                    size_t sn = static_cast<size_t>(cfg_.hcs_filter_length - 1) * H;
                    save_inner_fir_state_kernel<ActT, false><<<(sn + 255) / 256, 256, 0, stream_>>>(
                        u, save_state->inner_state[i], L, H, cfg_.hcs_filter_length);
                }
                hyena_fir_k7_epilogue_kernel<ActT><<<(lh + 255) / 256, 256, 0, stream_>>>(
                    u, x2, lp.conv_w, lp.D, g, L, H);
            } else if (lp.kind == LayerKind::HCM) {
                if (save_state != nullptr) {
                    size_t sn = static_cast<size_t>(cfg_.hcm_filter_length - 1) * H;
                    save_inner_fir_state_kernel<ActT, true><<<(sn + 255) / 256, 256, 0, stream_>>>(
                        u, save_state->inner_state[i], L, H, cfg_.hcm_filter_length);
                }
                dim3 block(32, 8);
                dim3 grid((H + 31) / 32, (L + 31) / 32);
                hyena_fir_k128_epilogue_kernel<ActT><<<grid, block, 0, stream_>>>(
                    u, x2, lp.conv_w, lp.D, g, L, H);
            } else {
                if (save_state != nullptr) {
                    dim3 grid(H, cfg_.state_size);
                    hcl_final_state_kernel<ActT><<<grid, 256, 0, stream_>>>(
                        u, lp.log_poles, save_state->inner_state[i], L, H, cfg_.state_size);
                }
                run_hyena_li<ActT>(lp, u, x2, g, L);
            }
            maybe_capture(blk + ".filter", g, H);

            if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
                gemm_.linear_bf16(g, lp.out_proj_w, lp.out_proj_b, m_out, L, H, H);
            } else {
                gemm_.linear_f32_from_bf16w(g, lp.out_proj_w, lp.out_proj_b, m_out, L, H, H, scratch_);
            }
            maybe_capture(blk + ".out_filter_dense", m_out, H);
        }

        launch_evo2_rms_norm<ActT>(m_out, x, lp.post_norm_w, post, x,
                                   L, H, cfg_.rms_norm_eps, stream_);
        maybe_capture(blk + ".post_norm", post, H);

        {
            ArenaScope mlp_sc(scratch_);
            ActT* z1 = scratch_.alloc<ActT>(static_cast<size_t>(L) * D_mlp);
            ActT* z2 = scratch_.alloc<ActT>(static_cast<size_t>(L) * D_mlp);
            if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
                gemm_.linear_bf16(post, lp.mlp_l1, nullptr, z1, L, D_mlp, H);
                gemm_.linear_bf16(post, lp.mlp_l2, nullptr, z2, L, D_mlp, H);
            } else {
                gemm_.linear_f32_from_bf16w(post, lp.mlp_l1, nullptr, z1, L, D_mlp, H, scratch_);
                gemm_.linear_f32_from_bf16w(post, lp.mlp_l2, nullptr, z2, L, D_mlp, H, scratch_);
            }
            maybe_capture(blk + ".mlp.l1", z1, D_mlp);
            maybe_capture(blk + ".mlp.l2", z2, D_mlp);

            size_t ld = static_cast<size_t>(L) * D_mlp;
            evo2_mlp_gate_inplace_kernel<ActT><<<(ld + 255) / 256, 256, 0, stream_>>>(
                z1, z2, ld, (i == 0));

            if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
                gemm_.linear_bf16(z1, lp.mlp_l3, nullptr, m_out, L, H, D_mlp);
            } else {
                gemm_.linear_f32_from_bf16w(z1, lp.mlp_l3, nullptr, m_out, L, H, D_mlp, scratch_);
            }
            maybe_capture(blk + ".mlp", m_out, H);
            maybe_capture(blk + ".mlp.l3", m_out, H);
        }

        residual_add_inplace_kernel<ActT><<<(lh + 255) / 256, 256, 0, stream_>>>(x, m_out, lh);
        maybe_capture(blk, x, H);
    }

    launch_evo2_rms_norm<ActT>(x, nullptr, final_norm_w_, post, nullptr,
                               L, H, cfg_.rms_norm_eps, stream_);
    maybe_capture("norm", post, H);

    if (return_logits && d_logits_out != nullptr) {
        const ActT* lm_in = last_token_logits_only ? (post + static_cast<size_t>(L - 1) * H) : post;
        int lm_rows = last_token_logits_only ? 1 : L;
        if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
            gemm_.linear_bf16_f32out(lm_in, lm_head_w_, nullptr, d_logits_out, lm_rows, V, H);
        } else {
            gemm_.linear_f32_from_bf16w(lm_in, lm_head_w_, nullptr, d_logits_out, lm_rows, V, H, scratch_);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// Phase 2 Single-Token Stateful Decode Step (100% CUDA-Graph & GQA Safe!)
// ============================================================================

template <typename ActT>
void Evo2Engine::run_decode_step_kernels(Evo2DecodeState& state) {
    int H = cfg_.hidden_size;
    int D_mlp = cfg_.intermediate_size;
    int nH = cfg_.num_attention_heads;
    int nKV = cfg_.num_key_value_heads;
    int dh = cfg_.head_dim();
    int V = cfg_.vocab_size;

    auto* x = static_cast<ActT*>(state.d_x);
    auto* pre = static_cast<ActT*>(state.d_pre);
    auto* m_out = static_cast<ActT*>(state.d_m);
    auto* post = static_cast<ActT*>(state.d_post);
    auto* z = static_cast<ActT*>(state.d_z);
    auto* g = static_cast<ActT*>(state.d_g);
    auto* qkv = static_cast<ActT*>(state.d_qkv);
    auto* attn_ctx = static_cast<ActT*>(state.d_attn_ctx);
    auto* z1 = static_cast<ActT*>(state.d_z1);
    auto* z2 = static_cast<ActT*>(state.d_z2);

    embed_lookup_kernel<ActT><<<(H + 255) / 256, 256, 0, stream_>>>(
        state.d_token, embed_w_, x, 1, H, V);

    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        const auto& lp = layers_[i];

        launch_evo2_rms_norm<ActT>(x, nullptr, lp.pre_norm_w, pre, nullptr,
                                   1, H, cfg_.rms_norm_eps, stream_);

        if (lp.kind == LayerKind::Attn) {
            int qkv_dim = (nH + 2 * nKV) * dh;
            if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
                gemm_.linear_bf16(pre, lp.qkv_w, nullptr, qkv, 1, qkv_dim, H);
            } else {
                gemm_.linear_f32_from_bf16w(pre, lp.qkv_w, nullptr, qkv, 1, qkv_dim, H, scratch_);
            }

            dim3 block(32, 8);
            float scale = 1.0f / std::sqrt(static_cast<float>(dh));
            attn_decode_d128_kernel<ActT><<<nH, block, 0, stream_>>>(
                qkv,
                static_cast<ActT*>(state.k_cache[i]),
                static_cast<ActT*>(state.v_cache[i]),
                state.d_pos,
                attn_ctx,
                nH, nKV, state.max_seq_len,
                cfg_.rope_theta, cfg_.rope_scaling_factor, scale);

            if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
                gemm_.linear_bf16(attn_ctx, lp.o_w, lp.o_b, m_out, 1, H, H);
            } else {
                gemm_.linear_f32_from_bf16w(attn_ctx, lp.o_w, lp.o_b, m_out, 1, H, H, scratch_);
            }
        } else {
            run_hyena_in_proj<ActT>(i, lp, pre, state.d_token, z, 1);

            int blocks = (H + 255) / 256;
            if (lp.kind == LayerKind::HCS) {
                hyena_decode_fused_kernel<ActT, 0><<<blocks, 256, 0, stream_>>>(
                    z, lp.short_filter, static_cast<ActT*>(state.short_state[i]),
                    lp.conv_w, nullptr, nullptr, state.inner_state[i], lp.D,
                    state.d_pos, g, H, cfg_.state_size);
            } else if (lp.kind == LayerKind::HCM) {
                hyena_decode_fused_kernel<ActT, 1><<<blocks, 256, 0, stream_>>>(
                    z, lp.short_filter, static_cast<ActT*>(state.short_state[i]),
                    lp.conv_w, nullptr, nullptr, state.inner_state[i], lp.D,
                    state.d_pos, g, H, cfg_.state_size);
            } else {
                hyena_decode_fused_kernel<ActT, 2><<<blocks, 256, 0, stream_>>>(
                    z, lp.short_filter, static_cast<ActT*>(state.short_state[i]),
                    nullptr, lp.log_poles, lp.residues, state.inner_state[i], lp.D,
                    state.d_pos, g, H, cfg_.state_size);
            }

            if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
                gemm_.linear_bf16(g, lp.out_proj_w, lp.out_proj_b, m_out, 1, H, H);
            } else {
                gemm_.linear_f32_from_bf16w(g, lp.out_proj_w, lp.out_proj_b, m_out, 1, H, H, scratch_);
            }
        }

        launch_evo2_rms_norm<ActT>(m_out, x, lp.post_norm_w, post, x,
                                   1, H, cfg_.rms_norm_eps, stream_);

        if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
            gemm_.linear_bf16(post, lp.mlp_l1, nullptr, z1, 1, D_mlp, H);
            gemm_.linear_bf16(post, lp.mlp_l2, nullptr, z2, 1, D_mlp, H);
        } else {
            gemm_.linear_f32_from_bf16w(post, lp.mlp_l1, nullptr, z1, 1, D_mlp, H, scratch_);
            gemm_.linear_f32_from_bf16w(post, lp.mlp_l2, nullptr, z2, 1, D_mlp, H, scratch_);
        }
        evo2_mlp_gate_inplace_kernel<ActT><<<(D_mlp + 255) / 256, 256, 0, stream_>>>(
            z1, z2, D_mlp, (i == 0));

        if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
            gemm_.linear_bf16(z1, lp.mlp_l3, nullptr, m_out, 1, H, D_mlp);
        } else {
            gemm_.linear_f32_from_bf16w(z1, lp.mlp_l3, nullptr, m_out, 1, H, D_mlp, scratch_);
        }
        residual_add_inplace_kernel<ActT><<<(H + 255) / 256, 256, 0, stream_>>>(x, m_out, H);
    }

    launch_evo2_rms_norm<ActT>(x, nullptr, final_norm_w_, post, nullptr,
                               1, H, cfg_.rms_norm_eps, stream_);
    if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
        gemm_.linear_bf16_f32out(post, lm_head_w_, nullptr, state.d_logits, 1, V, H);
    } else {
        gemm_.linear_f32_from_bf16w(post, lm_head_w_, nullptr, state.d_logits, 1, V, H, scratch_);
    }
}

void Evo2Engine::prefill_to_state(const std::vector<int32_t>& prompt_tokens,
                                  Evo2DecodeState& state,
                                  std::vector<float>& out_last_logits) {
    if (!loaded_) throw std::runtime_error("Evo2Engine not loaded");
    if (prompt_tokens.empty()) throw std::runtime_error("prefill_to_state requires non-empty prompt");
    int L = static_cast<int>(prompt_tokens.size());
    if (L > state.max_seq_len) {
        throw std::runtime_error("Prompt length exceeds state.max_seq_len");
    }
    int V = cfg_.vocab_size;

    // P1: Only compute LM head on the final token (1 x V instead of L x V!)
    ArenaScope sc(scratch_);
    float* d_last_logits = scratch_.alloc<float>(V);
    std::unordered_map<std::string, LayerCapture> empty_caps;

    if (precision_ == PrecisionMode::Fast) {
        run_forward_impl<__nv_bfloat16>(prompt_tokens, {}, true, d_last_logits, empty_caps, &state, true);
    } else {
        run_forward_impl<float>(prompt_tokens, {}, true, d_last_logits, empty_caps, &state, true);
    }

    out_last_logits.resize(V);
    CUDA_CHECK(cudaMemcpyAsync(out_last_logits.data(), d_last_logits,
                               V * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    state.cur_pos = L;
}

void Evo2Engine::decode_step(int32_t token_id,
                             Evo2DecodeState& state,
                             std::vector<float>& out_logits,
                             bool use_cuda_graph) {
    if (!loaded_) throw std::runtime_error("Evo2Engine not loaded");
    if (state.cur_pos >= state.max_seq_len) {
        throw std::runtime_error("decode_step exceeded state.max_seq_len");
    }
    int V = cfg_.vocab_size;
    int32_t pos = state.cur_pos;

    CUDA_CHECK(cudaMemcpyAsync(state.d_token, &token_id, sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(state.d_pos, &pos, sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_));

    bool allow_graph = use_cuda_graph && (resolved_fp8_ != Fp8Mode::Native);

    if (allow_graph) {
        // C1: Invalidate cached graph if VMM arena epoch changed (e.g. after trim_arena())
        if (state.decode_graph_exec != nullptr &&
            state.graph_scratch_epoch != scratch_.mapping_epoch()) {
            state.invalidate_graph();
        }
        if (state.decode_graph_exec == nullptr) {
            // C2: Pre-reserve enough scratch before capture so VmmArena never grows inside capture
            size_t H = static_cast<size_t>(cfg_.hidden_size);
            size_t D_mlp = static_cast<size_t>(cfg_.intermediate_size);
            size_t need_bytes = (precision_ == PrecisionMode::Exact)
                                    ? (std::max(3 * H * H, D_mlp * H) * sizeof(float) + (64ULL << 20))
                                    : (16ULL << 20);
            scratch_.reserve(need_bytes);
            size_t cap_mapped = scratch_.mapped_bytes();

            cudaGraph_t graph = nullptr;
            {
                StreamCaptureGuard cap(stream_, &scratch_);
                if (precision_ == PrecisionMode::Fast) {
                    run_decode_step_kernels<__nv_bfloat16>(state);
                } else {
                    run_decode_step_kernels<float>(state);
                }
                cap.end(&graph);
            }
            CUDA_CHECK(cudaGraphInstantiate(&state.decode_graph_exec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
            state.graph_scratch_epoch = scratch_.mapping_epoch();
            state.graph_scratch_bytes = cap_mapped;
        }
        scratch_.reserve(state.graph_scratch_bytes);
        CUDA_CHECK(cudaGraphLaunch(state.decode_graph_exec, stream_));
    } else {
        if (precision_ == PrecisionMode::Fast) {
            run_decode_step_kernels<__nv_bfloat16>(state);
        } else {
            run_decode_step_kernels<float>(state);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    out_logits.resize(V);
    CUDA_CHECK(cudaMemcpyAsync(out_logits.data(), state.d_logits,
                               V * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    state.cur_pos = pos + 1;
}

GenerateResult Evo2Engine::generate(const std::string& prompt, const SampleConfig& sc) {
    if (!loaded_) throw std::runtime_error("Evo2Engine not loaded");
    if (sc.n_tokens < 0) {
        throw std::invalid_argument("generate requires n_tokens >= 0");
    }
    auto prompt_tokens = tokenize(prompt, false);
    if (prompt_tokens.empty()) throw std::runtime_error("generate requires non-empty prompt");
    if (sc.n_tokens == 0) {
        return GenerateResult{};
    }
    int max_len = static_cast<int>(prompt_tokens.size()) + sc.n_tokens;

    cached_decode_state_.allocate(cfg_, max_len, precision_ == PrecisionMode::Fast);
    Evo2DecodeState& state = cached_decode_state_;

    std::mt19937_64 rng(sc.seed);
    std::vector<float> logits;

    auto tp0 = std::chrono::steady_clock::now();
    prefill_to_state(prompt_tokens, state, logits);
    auto tp1 = std::chrono::steady_clock::now();

    GenerateResult res;
    res.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    res.generated_tokens.reserve(sc.n_tokens);

    double sum_lp = 0.0;
    auto td0 = std::chrono::steady_clock::now();
    for (int step = 0; step < sc.n_tokens; ++step) {
        auto [tok, lp] = sample_from_logits(logits, sc, rng);
        res.generated_tokens.push_back(tok);
        sum_lp += lp;
        if (step + 1 < sc.n_tokens) {
            decode_step(tok, state, logits, sc.use_cuda_graph);
        }
    }
    auto td1 = std::chrono::steady_clock::now();

    res.generated_seq = detokenize(res.generated_tokens);
    res.mean_logprob = sum_lp / static_cast<double>(sc.n_tokens);
    res.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    res.decode_tok_per_sec = (res.decode_ms > 0.0 && sc.n_tokens > 1)
                                 ? ((sc.n_tokens - 1) / (res.decode_ms * 1e-3))
                                 : 0.0;
    res.graph_used = (state.decode_graph_exec != nullptr);
    return res;
}

DecodeParityReport Evo2Engine::verify_prefill_vs_decode(const std::vector<int32_t>& tokens,
                                                        int prefill_len,
                                                        bool use_cuda_graph) {
    if (!loaded_) throw std::runtime_error("Evo2Engine not loaded");
    int L = static_cast<int>(tokens.size());
    if (prefill_len <= 0 || prefill_len >= L) {
        throw std::runtime_error("prefill_len must be in (0, L)");
    }
    int V = cfg_.vocab_size;

    auto ref = forward(tokens, {}, true);

    Evo2DecodeState state;
    state.allocate(cfg_, L, precision_ == PrecisionMode::Fast);

    std::vector<int32_t> prefix(tokens.begin(), tokens.begin() + prefill_len);
    std::vector<float> step_logits;
    prefill_to_state(prefix, state, step_logits);

    DecodeParityReport rep;
    rep.prefill_len = prefill_len;
    rep.decode_steps = L - prefill_len;
    double sum_cos = 0.0;
    int total_compared = 0;

    auto compare_row = [&](int pos, const std::vector<float>& got, bool count_argmax) {
        const float* expected = ref.logits_f32.data() + static_cast<size_t>(pos) * V;
        double dot = 0.0, ng = 0.0, ne = 0.0;
        int ag = 0, ae = 0;
        for (int v = 0; v < V; ++v) {
            double a = got[v], b = expected[v];
            double d = std::abs(a - b);
            if (d > rep.max_abs_diff) rep.max_abs_diff = d;
            dot += a * b;
            ng += a * a;
            ne += b * b;
            if (got[v] > got[ag]) ag = v;
            if (expected[v] > expected[ae]) ae = v;
        }
        double cos = dot / (std::sqrt(ng) * std::sqrt(ne) + 1e-12);
        sum_cos += cos;
        ++total_compared;
        if (cos < rep.min_cos) rep.min_cos = cos;
        if (count_argmax && ag == ae) ++rep.argmax_matches;
    };

    // Also verify prefill's own last-token logits (prefill_len - 1)
    compare_row(prefill_len - 1, step_logits, false);

    // Compare each decode step position t = prefill_len .. L-1
    for (int t = prefill_len; t < L; ++t) {
        decode_step(tokens[t], state, step_logits, use_cuda_graph);
        compare_row(t, step_logits, true);
    }

    rep.mean_cos = sum_cos / static_cast<double>(total_compared);
    rep.passed = (rep.min_cos > 0.9995);
    return rep;
}

// ============================================================================
// Phase 1 Public APIs
// ============================================================================

ScoreResult Evo2Engine::score_tokens(const std::vector<int32_t>& tokens, bool keep_per_token) {
    if (!loaded_) throw std::runtime_error("Evo2Engine not loaded");
    if (tokens.size() < 2) {
        throw std::runtime_error("score_tokens requires at least 2 tokens");
    }
    int L = static_cast<int>(tokens.size());
    int V = cfg_.vocab_size;

    auto t0 = std::chrono::steady_clock::now();
    ArenaScope sc(scratch_);

    float* d_logits = scratch_.alloc<float>(static_cast<size_t>(L) * V);
    std::unordered_map<std::string, LayerCapture> empty_caps;
    if (precision_ == PrecisionMode::Fast) {
        run_forward_impl<__nv_bfloat16>(tokens, {}, true, d_logits, empty_caps);
    } else {
        run_forward_impl<float>(tokens, {}, true, d_logits, empty_caps);
    }

    int32_t* d_tok = scratch_.alloc<int32_t>(L);
    float* d_lp = scratch_.alloc<float>(L - 1);
    int32_t* d_corr = scratch_.alloc<int32_t>(L - 1);
    CUDA_CHECK(cudaMemcpyAsync(d_tok, tokens.data(), L * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_));

    score_next_token_f32_kernel<<<L - 1, 256, 0, stream_>>>(d_logits, d_tok, d_lp, d_corr, L, V);

    std::vector<float> h_lp(L - 1);
    std::vector<int32_t> h_corr(L - 1);
    CUDA_CHECK(cudaMemcpyAsync(h_lp.data(), d_lp, (L - 1) * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(h_corr.data(), d_corr, (L - 1) * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    auto t1 = std::chrono::steady_clock::now();

    double sum_lp = 0.0;
    int64_t sum_corr = 0;
    for (int i = 0; i < L - 1; ++i) {
        sum_lp += static_cast<double>(h_lp[i]);
        sum_corr += h_corr[i];
    }

    ScoreResult r;
    r.num_tokens = L;
    r.num_scored = L - 1;
    r.sum_logprob = sum_lp;
    r.mean_logprob = sum_lp / static_cast<double>(L - 1);
    r.mean_nll = -r.mean_logprob;
    r.accuracy = static_cast<double>(sum_corr) / static_cast<double>(L - 1);
    r.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (keep_per_token) r.token_logprobs = std::move(h_lp);
    return r;
}

ScoreResult Evo2Engine::score_sequence(const std::string& seq,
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

ForwardResult Evo2Engine::forward(const std::vector<int32_t>& tokens,
                                  const std::vector<std::string>& capture_layers,
                                  bool return_logits) {
    if (!loaded_) throw std::runtime_error("Evo2Engine not loaded");
    if (tokens.empty()) throw std::runtime_error("forward requires non-empty tokens");
    int L = static_cast<int>(tokens.size());
    int V = cfg_.vocab_size;

    auto t0 = std::chrono::steady_clock::now();
    ArenaScope sc(scratch_);

    float* d_logits = return_logits ? scratch_.alloc<float>(static_cast<size_t>(L) * V) : nullptr;
    ForwardResult res;
    res.L = L;
    res.V = V;

    if (precision_ == PrecisionMode::Fast) {
        run_forward_impl<__nv_bfloat16>(tokens, capture_layers, return_logits, d_logits, res.layers);
    } else {
        run_forward_impl<float>(tokens, capture_layers, return_logits, d_logits, res.layers);
    }

    if (return_logits) {
        res.logits_f32.resize(static_cast<size_t>(L) * V);
        CUDA_CHECK(cudaMemcpyAsync(res.logits_f32.data(), d_logits,
                                   static_cast<size_t>(L) * V * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream_));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    auto t1 = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

}  // namespace evo2
}  // namespace vdna
