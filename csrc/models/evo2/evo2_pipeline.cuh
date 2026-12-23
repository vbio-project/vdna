#pragma once

#include "evo2_engine.cuh"

#include <memory>
#include <string>
#include <vector>

namespace vdna {
namespace evo2 {

// Native multi-GPU pipeline-parallel coordinator for Evo 2 (StripedHyena2).
// Shards the N layers evenly across G CUDA GPUs using WeightSlab::load_filtered
// (so evo2_40b fits on 2x 48 GB L40S, and evo2_20b gets 30+ GB headroom per GPU).
// Passes residual streams [L, H] / [B, H] between GPUs via P2P cudaMemcpyPeerAsync
// with zero NCCL dependency and per-stage CUDA Graph capture during decode.
class Evo2PipelineEngine {
public:
    Evo2PipelineEngine() = default;
    ~Evo2PipelineEngine();

    Evo2PipelineEngine(const Evo2PipelineEngine&) = delete;
    Evo2PipelineEngine& operator=(const Evo2PipelineEngine&) = delete;

    void load(const std::string& cudw_path,
              const std::vector<int>& device_ids,
              PrecisionMode precision = PrecisionMode::Fast,
              Fp8Mode fp8_mode = Fp8Mode::Auto);

    void release();

    const Evo2Config& config() const { return cfg_; }
    int num_stages() const { return static_cast<int>(stages_.size()); }
    const std::vector<int>& device_ids() const { return device_ids_; }
    PrecisionMode precision() const { return precision_; }
    Fp8Mode resolved_fp8_mode() const { return stages_.empty() ? Fp8Mode::Auto : stages_[0]->resolved_fp8_mode(); }
    int device_sm() const { return stages_.empty() ? 0 : stages_[0]->device_sm(); }

    size_t total_weights_bytes() const;
    size_t total_peak_arena_bytes() const;
    size_t total_mapped_arena_bytes() const;
    bool all_vmm_active() const;
    size_t trim_all(size_t keep_bytes = 0);

    ScoreResult score_tokens(const std::vector<int32_t>& tokens, bool keep_per_token = false);
    ScoreResult score_sequence(const std::string& seq,
                               bool prepend_bos = false,
                               bool average_rc = false,
                               bool keep_per_token = false);

    ForwardResult forward(const std::vector<int32_t>& tokens,
                          const std::vector<std::string>& capture_layers,
                          bool return_logits = true);

    GenerateResult generate(const std::string& prompt, const SampleConfig& sc);

    DecodeParityReport verify_prefill_vs_decode(const std::vector<int32_t>& tokens,
                                                int prefill_len,
                                                bool use_cuda_graph = true);

private:
    void prefill_pipeline(const std::vector<int32_t>& tokens,
                          const std::vector<std::string>& capture_layers,
                          bool return_logits,
                          bool last_token_logits_only,
                          std::vector<std::unique_ptr<Evo2DecodeState>>* save_states,
                          std::vector<float>* out_logits_host,
                          ScoreResult* out_score,
                          bool keep_per_token,
                          std::unordered_map<std::string, LayerCapture>& captures);

    void decode_step_pipeline(int32_t token_id,
                              std::vector<std::unique_ptr<Evo2DecodeState>>& states,
                              std::vector<float>& out_logits,
                              bool use_cuda_graph);

    Evo2Config cfg_;
    PrecisionMode precision_ = PrecisionMode::Fast;
    std::vector<int> device_ids_;
    std::vector<std::unique_ptr<Evo2Engine>> stages_;
    std::vector<std::unique_ptr<Evo2DecodeState>> cached_states_;
    bool loaded_ = false;
};

}  // namespace evo2
}  // namespace vdna
