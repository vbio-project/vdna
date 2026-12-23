#pragma once

#include "metal_ctx.hpp"
#include "models/evo2/evo2_config.hpp"

#include <cstdint>
#include <list>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace vdna {
namespace metal {

struct Evo2MetalScoreResult {
    double mean_nll = 0.0;
    double mean_logprob = 0.0;
    double sum_logprob = 0.0;
    double accuracy = 0.0;
    double elapsed_ms = 0.0;
    int num_tokens = 0;
    int num_scored = 0;
    std::vector<float> token_logprobs;
};

struct Evo2MetalLayerCapture {
    std::string name;
    int rows = 0;
    int cols = 0;
    std::vector<float> data_f32;
};

struct Evo2MetalForwardResult {
    int L = 0;
    int V = 0;
    double elapsed_ms = 0.0;
    std::vector<float> logits_f32;
    std::unordered_map<std::string, Evo2MetalLayerCapture> layers;
};

struct Evo2MetalSampleConfig {
    int n_tokens = 128;
    float temperature = 1.0f;
    int top_k = 4;
    float top_p = 1.0f;
    uint64_t seed = 42;
    bool dna_only = false;
};

struct Evo2MetalGenerateResult {
    std::string generated_seq;
    std::vector<int32_t> generated_tokens;
    double mean_logprob = 0.0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double decode_tok_per_sec = 0.0;
    bool prefix_cache_hit = false;
    int cached_prefix_tokens = 0;
};

struct Evo2MetalDecodeParityReport {
    int prefill_len = 0;
    int decode_steps = 0;
    double max_abs_diff = 0.0;
    double mean_cos = 0.0;
    double min_cos = 1.0;
    int argmax_matches = 0;
    bool passed = false;
};

struct Evo2MetalDecodeState {
    int max_seq_len = 0;
    int cur_pos = 0;

    std::vector<MetalBuffer> k_cache;      // [nKV, max_seq_len, dh] FP32
    std::vector<MetalBuffer> v_cache;      // [nKV, max_seq_len, dh] FP32
    std::vector<MetalBuffer> short_state;  // [2, 3H] FP32
    std::vector<MetalBuffer> inner_state;  // [inner_stride] FP32

    void allocate(const evo2::Evo2Config& cfg, int max_len);
    void release();
};

struct Evo2MetalPrefixSnapshot {
    std::vector<int32_t> tokens;
    int prefix_len = 0;
    std::vector<float> last_logits;
    std::vector<std::vector<float>> k_cache;
    std::vector<std::vector<float>> v_cache;
    std::vector<std::vector<float>> short_state;
    std::vector<std::vector<float>> inner_state;

    void capture_from(const Evo2MetalDecodeState& state,
                      const std::vector<int32_t>& toks,
                      const std::vector<float>& logits,
                      const evo2::Evo2Config& cfg);
    void restore_to(Evo2MetalDecodeState& state,
                    const evo2::Evo2Config& cfg) const;
};

class Evo2MetalEngine {
public:
    Evo2MetalEngine() = default;
    ~Evo2MetalEngine();

    Evo2MetalEngine(const Evo2MetalEngine&) = delete;
    Evo2MetalEngine& operator=(const Evo2MetalEngine&) = delete;

    void load(const std::string& cudw_path, PrecisionMode precision = PrecisionMode::Fast);
    void release();

    const evo2::Evo2Config& config() const { return cfg_; }
    const MetalWeightSlab& weights() const { return weights_; }
    PrecisionMode precision() const { return precision_; }
    std::string device_name() const { return ctx_.device_name(); }
    MetalMemStats arena_stats() const { return scratch_.stats(); }
    size_t trim_arena(size_t keep_bytes = 0) { return scratch_.trim_physical(keep_bytes); }
    void clear_prefix_cache() { prefix_cache_.clear(); }
    size_t prefix_cache_size() const { return prefix_cache_.size(); }

    static std::vector<int32_t> tokenize(const std::string& seq, bool prepend_bos = false);
    static std::string detokenize(const std::vector<int32_t>& tokens);
    static std::string reverse_complement(const std::string& seq);

    Evo2MetalScoreResult score_tokens(const std::vector<int32_t>& tokens, bool keep_per_token = false);
    Evo2MetalScoreResult score_sequence(const std::string& seq,
                                        bool prepend_bos = false,
                                        bool average_rc = false,
                                        bool keep_per_token = false);

    Evo2MetalForwardResult forward(const std::vector<int32_t>& tokens,
                                   const std::vector<std::string>& capture_layers,
                                   bool return_logits = true);

    void prefill_to_state(const std::vector<int32_t>& prompt_tokens,
                          Evo2MetalDecodeState& state,
                          std::vector<float>& out_last_logits);

    void decode_step(int32_t token_id,
                     Evo2MetalDecodeState& state,
                     std::vector<float>& out_logits);

    Evo2MetalGenerateResult generate(const std::string& prompt, const Evo2MetalSampleConfig& sc);

    Evo2MetalDecodeParityReport verify_prefill_vs_decode(const std::vector<int32_t>& tokens,
                                                         int prefill_len);

private:
    struct LayerViews {
        evo2::LayerKind kind = evo2::LayerKind::Attn;
        MetalSlice pre_norm_w;
        MetalSlice post_norm_w;
        const MetalTensorView* mlp_l1 = nullptr;
        const MetalTensorView* mlp_l2 = nullptr;
        const MetalTensorView* mlp_l3 = nullptr;

        // Attn
        const MetalTensorView* qkv_w = nullptr;
        const MetalTensorView* o_w = nullptr;
        MetalSlice o_b;
        bool has_o_b = false;

        // Hyena
        const MetalTensorView* in_proj_tv = nullptr;  // raw FP8 or float/f16
        bool in_proj_is_fp8 = false;
        MetalSlice in_proj_w_scale;
        MetalSlice token_table;
        bool has_token_table = false;

        MetalSlice short_filter;
        const MetalTensorView* out_proj_w = nullptr;
        MetalSlice out_proj_b;
        bool has_out_proj_b = false;

        MetalSlice conv_w;
        MetalSlice D;
        bool has_D = false;
        MetalSlice log_poles;
        MetalSlice residues;
    };

    void run_linear_safe(int M, int N, int K,
                         const MetalSlice& X_f32,
                         const MetalTensorView& W_tv,
                         const MetalSlice* bias_f32,
                         const MetalSlice& Y_f32);

    void run_hyena_in_proj(int layer_idx,
                           const LayerViews& lv,
                           const MetalSlice& pre_norm_out,
                           const MetalSlice& d_tokens,
                           const MetalSlice& z_out,
                           int L);

    void run_hyena_li(const LayerViews& lv,
                      const MetalSlice& u,
                      const MetalSlice& x2,
                      const MetalSlice& g_out,
                      int L);

    void reserve_forward_scratch(int L);

    void run_forward_impl(const std::vector<int32_t>& tokens,
                          const std::vector<std::string>& capture_layers,
                          bool return_logits,
                          const MetalSlice* d_logits_out,
                          std::unordered_map<std::string, Evo2MetalLayerCapture>& captures,
                          Evo2MetalDecodeState* save_state,
                          bool last_token_logits_only);

    const Evo2MetalPrefixSnapshot* find_prefix_match(const std::vector<int32_t>& tokens,
                                                     bool& exact_match);
    void store_prefix_snapshot(const Evo2MetalDecodeState& state,
                               const std::vector<int32_t>& tokens,
                               const std::vector<float>& last_logits);

    MetalContext ctx_;
    MetalWeightSlab weights_;
    MetalArena scratch_;
    evo2::Evo2Config cfg_;
    PrecisionMode precision_ = PrecisionMode::Fast;
    bool loaded_ = false;

    const MetalTensorView* embed_w_tv_ = nullptr;
    const MetalTensorView* lm_head_w_tv_ = nullptr;
    MetalSlice final_norm_w_;
    std::vector<LayerViews> layers_;

    Evo2MetalDecodeState cached_decode_state_;
    std::list<std::unique_ptr<Evo2MetalPrefixSnapshot>> prefix_cache_;
    static constexpr size_t kMaxPrefixCacheEntries = 16;

    // Cached Accelerate vDSP FFT setup
    void* fft_setup_ = nullptr;
    int fft_log2n_ = 0;
};

}  // namespace metal
}  // namespace vdna
