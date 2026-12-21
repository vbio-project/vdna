#include "evo2_engine.cuh"
#include "evo2_kernels.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <unordered_set>

namespace vdna {
namespace evo2 {

namespace {

int next_pow2(int n) {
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

}  // namespace

Evo2Engine::~Evo2Engine() {
    release();
}

void Evo2Engine::destroy_fft_plan() {
    if (fft_r2c_) {
        cufftDestroy(fft_r2c_);
        fft_r2c_ = 0;
    }
    if (fft_c2r_) {
        cufftDestroy(fft_c2r_);
        fft_c2r_ = 0;
    }
    fft_batch_ = 0;
    fft_n_ = 0;
}

void Evo2Engine::ensure_fft_plan(int H_chunk, int N_fft) {
    if (fft_r2c_ && fft_c2r_ && fft_batch_ == H_chunk && fft_n_ == N_fft) {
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

    fft_batch_ = H_chunk;
    fft_n_ = N_fft;
}

void Evo2Engine::release() {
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

    // Resolve FP8 execution mode
    bool is_7b_like = (cfg_.source_config.find("7b") != std::string::npos);
    bool has_l0_table = (!layers_.empty() && layers_[0].token_table != nullptr);
    if (!cfg_.use_fp8_input_projections) {
        resolved_fp8_ = Fp8Mode::Surgery;
    } else if (fp8_mode == Fp8Mode::Auto) {
        if (precision_ == PrecisionMode::Exact) {
            if (has_l0_table) {
                resolved_fp8_ = Fp8Mode::Surgery;
            } else if (is_7b_like) {
                resolved_fp8_ = Fp8Mode::Dequant;
            } else {
                resolved_fp8_ = Fp8Mode::Emul;
            }
        } else if (gemm_.has_fp8_tc()) {
            resolved_fp8_ = Fp8Mode::Native;
        } else if (has_l0_table) {
            resolved_fp8_ = Fp8Mode::Surgery;
        } else if (is_7b_like) {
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

    // Reserve initial 128 MiB scratch in VMM arena (grows seamlessly up to 16 GiB VA)
    scratch_.reserve(128ULL << 20);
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
            // Hyena input projections (supports native FP8, BF16, and optional embedded surgery table)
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
    if (prepend_bos) ids.push_back(0);  // EOD/BOS = 0
    for (unsigned char ch : seq) {
        ids.push_back(static_cast<int32_t>(ch));
    }
    return ids;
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

template <typename ActT>
void Evo2Engine::run_hyena_in_proj(int layer_idx,
                                   const LayerPtrs& lp,
                                   const ActT* pre_norm_out,
                                   const int32_t* d_tokens,
                                   ActT* z_out,
                                   int L) {
    int H = cfg_.hidden_size;
    int N3 = 3 * H;

    // 1. Surgery / Token-table path for layer 0
    bool use_table = (lp.token_table != nullptr) &&
                     (resolved_fp8_ == Fp8Mode::Surgery || lp.in_proj_fp8 == nullptr);
    if (use_table) {
        size_t total = static_cast<size_t>(L) * N3;
        embed_lookup_kernel<ActT><<<(total + 255) / 256, 256, 0, stream_>>>(
            d_tokens, lp.token_table, z_out, L, N3, cfg_.vocab_size);
        return;
    }

    // 2. Standard BF16 in_proj (non-FP8 checkpoints or pre-materialized surgery checkpoints)
    if (lp.in_proj_bf16 != nullptr) {
        if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
            gemm_.linear_bf16(pre_norm_out, lp.in_proj_bf16, nullptr, z_out, L, N3, H);
        } else {
            gemm_.linear_f32_from_bf16w(pre_norm_out, lp.in_proj_bf16, nullptr, z_out, L, N3, H, scratch_);
        }
        return;
    }

    // 3. FP8 E4M3 weight present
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
        // Surgery mode for layers > 0: dequantize E4M3 weights to BF16/FP32 and GEMM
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

    // Bound per-chunk FFT buffer to ~128 MiB so 1M-context never OOMs
    constexpr size_t kMaxChunkBytes = 128ULL << 20;
    size_t bytes_per_ch = static_cast<size_t>(N_fft) * sizeof(float);
    int H_chunk = static_cast<int>(std::max<size_t>(1, kMaxChunkBytes / std::max<size_t>(1, bytes_per_ch)));
    H_chunk = std::min(H, H_chunk);

    ArenaScope sc(scratch_);
    float* u_pad = scratch_.alloc<float>(static_cast<size_t>(H_chunk) * N_fft);
    float* h_pad = scratch_.alloc<float>(static_cast<size_t>(H_chunk) * N_fft);
    cufftComplex* U_freq = scratch_.alloc<cufftComplex>(static_cast<size_t>(H_chunk) * N_bins);
    cufftComplex* H_freq = scratch_.alloc<cufftComplex>(static_cast<size_t>(H_chunk) * N_bins);

    for (int c0 = 0; c0 < H; c0 += H_chunk) {
        int cur_ch = std::min(H_chunk, H - c0);
        ensure_fft_plan(cur_ch, N_fft);

        size_t pad_n = static_cast<size_t>(cur_ch) * N_fft;
        hcl_transpose_pad_u_kernel<ActT><<<(pad_n + 255) / 256, 256, 0, stream_>>>(
            u, u_pad, L, H, c0, cur_ch, N_fft);
        hcl_modal_filter_padded_kernel<<<(pad_n + 255) / 256, 256, 0, stream_>>>(
            lp.residues, lp.log_poles, h_pad, L, H, S, c0, cur_ch, N_fft);

        CUFFT_CHECK(cufftExecR2C(fft_r2c_, u_pad, U_freq));
        CUFFT_CHECK(cufftExecR2C(fft_r2c_, h_pad, H_freq));

        size_t bin_n = static_cast<size_t>(cur_ch) * N_bins;
        hcl_complex_mul_scale_kernel<<<(bin_n + 255) / 256, 256, 0, stream_>>>(
            U_freq, H_freq, 1.0f / static_cast<float>(N_fft), bin_n);

        CUFFT_CHECK(cufftExecC2R(fft_c2r_, U_freq, u_pad));

        size_t out_n = static_cast<size_t>(L) * cur_ch;
        hcl_epilogue_transpose_kernel<ActT><<<(out_n + 255) / 256, 256, 0, stream_>>>(
            u_pad, u, x2, lp.D, g_out, L, H, c0, cur_ch, N_fft);
    }
}

template <typename ActT>
void Evo2Engine::run_forward_impl(const std::vector<int32_t>& tokens,
                                  const std::vector<std::string>& capture_layers,
                                  bool return_logits,
                                  float* d_logits_out,
                                  std::unordered_map<std::string, LayerCapture>& captures) {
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

    // Upload token IDs
    int32_t* d_tokens = scratch_.alloc<int32_t>(L);
    CUDA_CHECK(cudaMemcpyAsync(d_tokens, tokens.data(), L * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_));

    // Main residual stream & norm buffers
    ActT* x = scratch_.alloc<ActT>(static_cast<size_t>(L) * H);
    ActT* pre = scratch_.alloc<ActT>(static_cast<size_t>(L) * H);
    ActT* m_out = scratch_.alloc<ActT>(static_cast<size_t>(L) * H);
    ActT* post = scratch_.alloc<ActT>(static_cast<size_t>(L) * H);

    // 1. Token embeddings
    size_t lh = static_cast<size_t>(L) * H;
    embed_lookup_kernel<ActT><<<(lh + 255) / 256, 256, 0, stream_>>>(
        d_tokens, embed_w_, x, L, H, V);
    maybe_capture("embedding_layer", x, H);

    // 2. Decoder layers
    for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
        const auto& lp = layers_[i];
        std::string blk = "blocks." + std::to_string(i);

        // Pre-norm
        launch_evo2_rms_norm<ActT>(x, nullptr, lp.pre_norm_w, pre, nullptr,
                                   L, H, cfg_.rms_norm_eps, stream_);
        maybe_capture(blk + ".pre_norm", pre, H);

        // Mixer
        if (lp.kind == LayerKind::Attn) {
            ArenaScope mix_sc(scratch_);
            int qkv_dim = (nH + 2 * nKV) * dh;
            ActT* qkv = scratch_.alloc<ActT>(static_cast<size_t>(L) * qkv_dim);
            if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
                gemm_.linear_bf16(pre, lp.qkv_w, nullptr, qkv, L, qkv_dim, H);
            } else {
                gemm_.linear_f32_from_bf16w(pre, lp.qkv_w, nullptr, qkv, L, qkv_dim, H, scratch_);
            }

            float* Q = scratch_.alloc<float>(static_cast<size_t>(nH) * L * dh);
            float* K = scratch_.alloc<float>(static_cast<size_t>(nKV) * L * dh);
            float* V_buf = scratch_.alloc<float>(static_cast<size_t>(nKV) * L * dh);
            size_t rope_n = static_cast<size_t>(L) * (nH + nKV) * (dh / 2);
            split_qkv_neox_rope_kernel<ActT><<<(rope_n + 255) / 256, 256, 0, stream_>>>(
                qkv, Q, K, V_buf, L, nH, nKV, dh, cfg_.rope_theta, cfg_.rope_scaling_factor);

            ActT* attn_ctx = scratch_.alloc<ActT>(static_cast<size_t>(L) * H);
            if (dh != 128) {
                throw std::runtime_error("Unsupported attention head_dim=" + std::to_string(dh) + " (expected 128)");
            }
            dim3 block(32, 16);
            dim3 grid((L + 15) / 16, nH);
            float scale = 1.0f / std::sqrt(static_cast<float>(dh));
            causal_flash_attn_d128_kernel<ActT><<<grid, block, 0, stream_>>>(
                Q, K, V_buf, attn_ctx, L, nH, nKV, scale);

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

            ActT* x2 = scratch_.alloc<ActT>(static_cast<size_t>(L) * H);
            ActT* u  = scratch_.alloc<ActT>(static_cast<size_t>(L) * H);
            hyena_short_fir_gate_kernel<ActT><<<(lh + 255) / 256, 256, 0, stream_>>>(
                z, lp.short_filter, x2, u, L, H);

            ActT* g = scratch_.alloc<ActT>(static_cast<size_t>(L) * H);
            if (lp.kind == LayerKind::HCS) {
                hyena_fir_k7_epilogue_kernel<ActT><<<(lh + 255) / 256, 256, 0, stream_>>>(
                    u, x2, lp.conv_w, lp.D, g, L, H);
            } else if (lp.kind == LayerKind::HCM) {
                dim3 block(32, 8);
                dim3 grid((H + 31) / 32, (L + 31) / 32);
                hyena_fir_k128_epilogue_kernel<ActT><<<grid, block, 0, stream_>>>(
                    u, x2, lp.conv_w, lp.D, g, L, H);
            } else {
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

        // Fused residual add (x = m_out + x) + post_norm(x) -> post
        launch_evo2_rms_norm<ActT>(m_out, x, lp.post_norm_w, post, x,
                                   L, H, cfg_.rms_norm_eps, stream_);
        maybe_capture(blk + ".post_norm", post, H);

        // MLP: l1, l2, gate (GELU only on layer 0!), l3, residual add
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
            evo2_mlp_gate_kernel<ActT><<<(ld + 255) / 256, 256, 0, stream_>>>(
                z1, z2, z1, ld, (i == 0));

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

    // 3. Final norm
    launch_evo2_rms_norm<ActT>(x, nullptr, final_norm_w_, post, nullptr,
                               L, H, cfg_.rms_norm_eps, stream_);
    maybe_capture("norm", post, H);

    // 4. LM head -> FP32 logits
    if (return_logits && d_logits_out != nullptr) {
        if constexpr (std::is_same<ActT, __nv_bfloat16>::value) {
            gemm_.linear_bf16_f32out(post, lm_head_w_, nullptr, d_logits_out, L, V, H);
        } else {
            gemm_.linear_f32_from_bf16w(post, lm_head_w_, nullptr, d_logits_out, L, V, H, scratch_);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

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
