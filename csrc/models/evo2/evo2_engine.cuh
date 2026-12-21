#pragma once

#include "cuda_utils.cuh"
#include "evo2_config.hpp"
#include "gemm_ops.cuh"
#include "weight_slab.cuh"

#include <cufft.h>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace vdna {
namespace evo2 {

enum class PrecisionMode {
    Fast,   // BF16 activations + native FP8 (or surgery on sm_80)
    Exact,  // Strict IEEE FP32 activations + Hopper FP8 emulator / surgery
};

enum class Fp8Mode {
    Auto,     // Native cuBLASLt FP8 on sm_89+, surgery/dequant on sm_80
    Native,   // Force cuBLASLt FP8 (requires sm_89+)
    Surgery,  // Layer-0 token table (if present) + BF16/FP32 dequantized E4M3 weights
    Dequant,  // Dequantize all E4M3 weights to BF16/FP32 (fast on sm_80 for 7B)
    Emul,     // Software Hopper fast-accum FP8 emulator on all Hyena layers
};

struct ScoreResult {
    double mean_nll = 0.0;
    double mean_logprob = 0.0;
    double sum_logprob = 0.0;
    double accuracy = 0.0;
    double elapsed_ms = 0.0;
    int num_tokens = 0;
    int num_scored = 0;
    std::vector<float> token_logprobs;
};

struct LayerCapture {
    std::string name;
    int rows = 0;
    int cols = 0;
    std::vector<float> data_f32;  // [rows, cols] host FP32
};

struct ForwardResult {
    int L = 0;
    int V = 0;
    double elapsed_ms = 0.0;
    std::vector<float> logits_f32;  // [L, V] if requested
    std::unordered_map<std::string, LayerCapture> layers;
};

class Evo2Engine {
public:
    Evo2Engine() = default;
    ~Evo2Engine();

    Evo2Engine(const Evo2Engine&) = delete;
    Evo2Engine& operator=(const Evo2Engine&) = delete;

    void load(const std::string& cudw_path,
              PrecisionMode precision = PrecisionMode::Fast,
              Fp8Mode fp8_mode = Fp8Mode::Auto);

    void release();

    const Evo2Config& config() const { return cfg_; }
    const WeightSlab& weights() const { return weights_; }
    PrecisionMode precision() const { return precision_; }
    Fp8Mode resolved_fp8_mode() const { return resolved_fp8_; }
    int device_sm() const { return gemm_.sm(); }
    VmmStats arena_stats() const { return scratch_.stats(); }

    // Byte-level CharLevelTokenizer(512)
    static std::vector<int32_t> tokenize(const std::string& seq, bool prepend_bos = false);
    static std::string reverse_complement(const std::string& seq);

    // Phase 1 Prefill APIs
    ScoreResult score_tokens(const std::vector<int32_t>& tokens, bool keep_per_token = false);
    ScoreResult score_sequence(const std::string& seq,
                               bool prepend_bos = false,
                               bool average_rc = false,
                               bool keep_per_token = false);

    ForwardResult forward(const std::vector<int32_t>& tokens,
                          const std::vector<std::string>& capture_layers,
                          bool return_logits = true);

private:
    struct LayerPtrs {
        LayerKind kind = LayerKind::Attn;
        const __nv_bfloat16* pre_norm_w = nullptr;
        const __nv_bfloat16* post_norm_w = nullptr;
        const __nv_bfloat16* mlp_l1 = nullptr;
        const __nv_bfloat16* mlp_l2 = nullptr;
        const __nv_bfloat16* mlp_l3 = nullptr;

        // Attention
        const __nv_bfloat16* qkv_w = nullptr;
        const __nv_bfloat16* o_w = nullptr;
        const __nv_bfloat16* o_b = nullptr;

        // Hyena common
        const __nv_bfloat16* in_proj_bf16 = nullptr;
        const __nv_fp8_e4m3* in_proj_fp8 = nullptr;
        const float* in_proj_w_scale = nullptr;
        const float* in_proj_x_scale = nullptr;
        const __nv_bfloat16* token_table = nullptr;      // [V, 3H] optional surgery
        const __nv_bfloat16* emul_w_t = nullptr;         // optional hybrid surgery
        const float* emul_scales = nullptr;
        const int64_t* emul_cols = nullptr;
        int emul_n_cols = 0;

        const __nv_bfloat16* short_filter = nullptr;     // [3H, 3]
        const __nv_bfloat16* out_proj_w = nullptr;       // [H, H]
        const __nv_bfloat16* out_proj_b = nullptr;       // [H]

        // Hyena FIR (SE / MR)
        const __nv_bfloat16* conv_w = nullptr;           // [H, 7] or [H, 128]
        const __nv_bfloat16* D = nullptr;                // [H] or nullptr

        // Hyena LI (HCL)
        const float* log_poles = nullptr;                // [H, S]
        const float* residues = nullptr;                 // [H, S]
    };

    void resolve_weight_pointers();
    void ensure_fft_plan(int H_chunk, int N_fft);
    void destroy_fft_plan();

    template <typename ActT>
    void run_hyena_in_proj(int layer_idx,
                           const LayerPtrs& lp,
                           const ActT* pre_norm_out,
                           const int32_t* d_tokens,
                           ActT* z_out,
                           int L);

    template <typename ActT>
    void run_hyena_li(const LayerPtrs& lp,
                      const ActT* u,
                      const ActT* x2,
                      ActT* g_out,
                      int L);

    template <typename ActT>
    void run_forward_impl(const std::vector<int32_t>& tokens,
                          const std::vector<std::string>& capture_layers,
                          bool return_logits,
                          float* d_logits_out,
                          std::unordered_map<std::string, LayerCapture>& captures);

    Evo2Config cfg_;
    WeightSlab weights_;
    DeviceArena scratch_;
    GemmContext gemm_;
    cudaStream_t stream_ = nullptr;

    PrecisionMode precision_ = PrecisionMode::Fast;
    Fp8Mode resolved_fp8_ = Fp8Mode::Auto;

    const __nv_bfloat16* embed_w_ = nullptr;
    const __nv_bfloat16* lm_head_w_ = nullptr;
    const __nv_bfloat16* final_norm_w_ = nullptr;
    std::vector<LayerPtrs> layers_;

    // Cached cuFFT plans for Hyena-LI
    cufftHandle fft_r2c_ = 0;
    cufftHandle fft_c2r_ = 0;
    int fft_batch_ = 0;
    int fft_n_ = 0;
    bool loaded_ = false;
};

}  // namespace evo2
}  // namespace vdna
