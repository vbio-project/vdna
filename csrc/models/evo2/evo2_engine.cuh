#pragma once

#include "cuda_utils.cuh"
#include "evo2_config.hpp"
#include "gemm_ops.cuh"
#include "weight_slab.cuh"

#include <cufft.h>

#include <cstdint>
#include <list>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace vdna {
namespace evo2 {

enum class PrecisionMode {
    Fast,   // BF16 activations + native FP8 (or surgery/dequant on sm_80)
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

struct SampleConfig {
    int n_tokens = 128;
    float temperature = 1.0f;  // 0.0 -> greedy
    int top_k = 4;             // 1 -> greedy; <= 0 -> full vocab
    float top_p = 1.0f;        // <= 0 or >= 1 -> disabled
    uint64_t seed = 42;
    bool dna_only = false;     // restrict sampling to A/C/G/T
    bool use_cuda_graph = true;
};

struct GenerateResult {
    std::string generated_seq;
    std::vector<int32_t> generated_tokens;
    double mean_logprob = 0.0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double decode_tok_per_sec = 0.0;
    bool graph_used = false;
    bool prefix_cache_hit = false;
    int cached_prefix_tokens = 0;
};

struct BatchGenerateResult {
    std::vector<GenerateResult> items;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double aggregate_tok_per_sec = 0.0;
    bool graph_used = false;
    int prefix_cache_hits = 0;
};

struct DecodeParityReport {
    int prefill_len = 0;
    int decode_steps = 0;
    double max_abs_diff = 0.0;
    double mean_cos = 0.0;
    double min_cos = 1.0;
    int argmax_matches = 0;
    bool passed = false;
};

// Persistent stateful KV + Hyena cache + CUDA Graph buffers for autoregressive decode (B >= 1).
struct Evo2DecodeState {
    int batch_size = 1;
    int max_seq_len = 0;
    int cur_pos = 0;
    int layer_begin = 0;
    int layer_end = 0;
    std::vector<int32_t> cur_positions;  // [batch_size]
    bool is_bf16 = true;

    // Attention KV caches: one pair per layer (nullptr for Hyena layers)
    std::vector<void*> k_cache;  // [B, nKV, max_seq_len, dh] (BF16 or FP32)
    std::vector<void*> v_cache;  // [B, nKV, max_seq_len, dh]

    // Hyena states: one per layer (nullptr for Attn layers)
    std::vector<void*> short_state;   // [B, 2, 3H] (BF16 or FP32)
    std::vector<float*> inner_state;  // [B, inner_stride] (all FP32)

    // Fixed-address step buffers (for 100% CUDA Graph capture at any B >= 1!)
    int32_t* d_token = nullptr;  // [B]
    int32_t* d_pos = nullptr;    // [B]
    float* d_logits = nullptr;   // [B, V]
    void* d_x = nullptr;         // [B, H]
    void* d_pre = nullptr;       // [B, H]
    void* d_m = nullptr;         // [B, H]
    void* d_post = nullptr;      // [B, H]
    void* d_z = nullptr;         // [B, 3H]
    void* d_g = nullptr;         // [B, H]
    void* d_qkv = nullptr;       // [B, (nH + 2*nKV) * dh]
    void* d_attn_ctx = nullptr;  // [B, H]
    void* d_z1 = nullptr;        // [B, D_mlp]
    void* d_z2 = nullptr;        // [B, D_mlp]

    // Captured decode graph (valid while pointers, B, max_seq_len, and VMM epoch unchanged)
    cudaGraphExec_t decode_graph_exec = nullptr;
    uint64_t graph_scratch_epoch = 0;
    size_t graph_scratch_bytes = 0;

    Evo2DecodeState() = default;
    ~Evo2DecodeState() { release(); }
    Evo2DecodeState(const Evo2DecodeState&) = delete;
    Evo2DecodeState& operator=(const Evo2DecodeState&) = delete;

    void invalidate_graph() {
        if (decode_graph_exec) {
            cudaGraphExecDestroy(decode_graph_exec);
            decode_graph_exec = nullptr;
        }
        graph_scratch_epoch = 0;
        graph_scratch_bytes = 0;
    }

    void allocate(const Evo2Config& cfg, int max_len, bool bf16, int batch = 1,
                  int l_begin = 0, int l_end = -1);
    void release();
};

// Compact GPU snapshot of a prefilled prompt prefix (KV + Hyena states + last logits)
struct Evo2PrefixSnapshot {
    std::vector<int32_t> tokens;
    int prefix_len = 0;
    bool is_bf16 = true;
    std::vector<float> last_logits;
    std::vector<void*> k_cache;       // [nKV, prefix_len, dh]
    std::vector<void*> v_cache;       // [nKV, prefix_len, dh]
    std::vector<void*> short_state;   // [2, 3H]
    std::vector<float*> inner_state;  // [inner_stride]

    Evo2PrefixSnapshot() = default;
    ~Evo2PrefixSnapshot() { release(); }
    Evo2PrefixSnapshot(const Evo2PrefixSnapshot&) = delete;
    Evo2PrefixSnapshot& operator=(const Evo2PrefixSnapshot&) = delete;

    void capture_from(const Evo2DecodeState& state,
                      const std::vector<int32_t>& toks,
                      const std::vector<float>& logits,
                      const Evo2Config& cfg,
                      cudaStream_t stream);
    void restore_to_slot(Evo2DecodeState& state,
                         int batch_slot,
                         const Evo2Config& cfg,
                         cudaStream_t stream) const;
    void release();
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

    // Multi-GPU pipeline stage loader: binds to `device_id` and streams ONLY layers [layer_begin, layer_end).
    void load_stage(const std::string& cudw_path,
                    int device_id,
                    int layer_begin,
                    int layer_end,
                    bool has_embed,
                    bool has_head,
                    PrecisionMode precision = PrecisionMode::Fast,
                    Fp8Mode fp8_mode = Fp8Mode::Auto);

    void release();

    const Evo2Config& config() const { return cfg_; }
    const WeightSlab& weights() const { return weights_; }
    PrecisionMode precision() const { return precision_; }
    Fp8Mode resolved_fp8_mode() const { return resolved_fp8_; }
    int device_id() const { return device_id_; }
    int device_sm() const { return gemm_.sm(); }
    int layer_begin() const { return layer_begin_; }
    int layer_end() const { return layer_end_; }
    bool has_embed() const { return has_embed_; }
    bool has_head() const { return has_head_; }
    cudaStream_t stream() const { return stream_; }
    DeviceArena& arena() { return scratch_; }
    VmmStats arena_stats() const { return scratch_.stats(); }
    size_t trim_arena(size_t keep_bytes = 0) {
        if (loaded_) CUDA_CHECK(cudaSetDevice(device_id_));
        // Invalidate any captured decode graphs that may reference trimmed VMM scratch pages
        cached_decode_state_.invalidate_graph();
        cached_batch_state_.invalidate_graph();
        return scratch_.trim_physical(keep_bytes);
    }
    void clear_prefix_cache() { prefix_cache_.clear(); }
    size_t prefix_cache_size() const { return prefix_cache_.size(); }

    // Byte-level CharLevelTokenizer(512)
    static std::vector<int32_t> tokenize(const std::string& seq, bool prepend_bos = false);
    static std::string detokenize(const std::vector<int32_t>& tokens);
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

    // Phase 2 Stateful Decode APIs
    // Prefills prompt into `state` and writes last-token logits [V] into `out_last_logits`.
    void prefill_to_state(const std::vector<int32_t>& prompt_tokens,
                          Evo2DecodeState& state,
                          std::vector<float>& out_last_logits);

    // Runs 1 autoregressive decode step for `token_id` at `state.cur_pos`, advances `cur_pos`,
    // and writes next-token logits [V] into `out_logits`. Uses CUDA Graph when enabled.
    void decode_step(int32_t token_id,
                     Evo2DecodeState& state,
                     std::vector<float>& out_logits,
                     bool use_cuda_graph = true);

    void decode_step_batch(const std::vector<int32_t>& token_ids,
                           Evo2DecodeState& state,
                           std::vector<float>& out_logits,
                           bool use_cuda_graph = true);

    GenerateResult generate(const std::string& prompt, const SampleConfig& sc);

    BatchGenerateResult generate_batch(const std::vector<std::string>& prompts,
                                       const SampleConfig& sc);

    // Exact consistency self-test: compares single-pass prefill logits on `tokens`
    // against prefill(tokens[0..split-1]) + step-by-step decode(tokens[split..L-1]).
    DecodeParityReport verify_prefill_vs_decode(const std::vector<int32_t>& tokens,
                                                int prefill_len,
                                                bool use_cuda_graph = true);

    // Stage-level APIs used by Evo2PipelineEngine for native multi-GPU layer sharding
    void run_stage_prefill(const std::vector<int32_t>& tokens,
                           const void* d_x_in,
                           void* d_x_out,
                           float* d_logits_out,
                           const std::vector<std::string>& capture_layers,
                           std::unordered_map<std::string, LayerCapture>& captures,
                           Evo2DecodeState* save_state,
                           bool return_logits,
                           bool last_token_logits_only);

    void run_stage_decode_step(const std::vector<int32_t>& token_ids,
                               Evo2DecodeState& state,
                               std::vector<float>* out_logits,
                               bool use_cuda_graph);

    ScoreResult score_from_logits_device(const std::vector<int32_t>& tokens,
                                         const float* d_logits,
                                         bool keep_per_token = false);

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
                          std::unordered_map<std::string, LayerCapture>& captures,
                          Evo2DecodeState* save_state = nullptr,
                          bool last_token_logits_only = false,
                          const ActT* d_x_in = nullptr,
                          ActT* d_x_out = nullptr);

    template <typename ActT>
    void run_decode_step_kernels(Evo2DecodeState& state);

    Evo2Config cfg_;
    WeightSlab weights_;
    DeviceArena scratch_;
    GemmContext gemm_;
    cudaStream_t stream_ = nullptr;

    int device_id_ = 0;
    int layer_begin_ = 0;
    int layer_end_ = 0;
    bool has_embed_ = true;
    bool has_head_ = true;

    PrecisionMode precision_ = PrecisionMode::Fast;
    Fp8Mode resolved_fp8_ = Fp8Mode::Auto;

    const __nv_bfloat16* embed_w_ = nullptr;
    const __nv_bfloat16* lm_head_w_ = nullptr;
    const __nv_bfloat16* final_norm_w_ = nullptr;
    std::vector<LayerPtrs> layers_;

    // Cached cuFFT plans for Hyena-LI
    cufftHandle fft_r2c_ = 0;
    cufftHandle fft_c2r_ = 0;
    bool fft_valid_ = false;
    int fft_batch_ = 0;
    int fft_n_ = 0;
    const Evo2PrefixSnapshot* find_prefix_match(const std::vector<int32_t>& tokens,
                                                bool& exact_match);
    void store_prefix_snapshot(const Evo2DecodeState& state,
                               const std::vector<int32_t>& tokens,
                               const std::vector<float>& last_logits);

    static constexpr size_t kMaxPrefixCacheEntries = 8;

    Evo2DecodeState cached_decode_state_;
    Evo2DecodeState cached_batch_state_;
    std::list<std::unique_ptr<Evo2PrefixSnapshot>> prefix_cache_;
    bool loaded_ = false;
};

}  // namespace evo2
}  // namespace vdna
