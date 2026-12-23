#pragma once

#include "dnabert2/dnabert2_metal.hpp"
#include "metal_ctx.hpp"
#include "models/borzoi/borzoi_config.hpp"

#include <string>
#include <unordered_map>
#include <vector>

namespace vdna {
namespace metal {

struct BorzoiPredictResult {
    int seq_len_bp = 0;
    int trunk_bins = 0;
    int unet_bins = 0;
    int target_bins = 0;
    int emb_dim = 0;
    int human_tracks = 0;
    int mouse_tracks = 0;
    double elapsed_ms = 0.0;
    std::vector<float> embeddings_f32;
    std::vector<float> human_f32;
    std::vector<float> mouse_f32;
    std::vector<float> mean_embedding;
    std::unordered_map<std::string, LayerCapture> layers;
};

class BorzoiMetalEngine {
public:
    BorzoiMetalEngine() = default;
    ~BorzoiMetalEngine() { release(); }

    BorzoiMetalEngine(const BorzoiMetalEngine&) = delete;
    BorzoiMetalEngine& operator=(const BorzoiMetalEngine&) = delete;

    void load(const std::string& cudw_path, PrecisionMode precision = PrecisionMode::Fast);
    void release();

    const vdna::borzoi::BorzoiConfig& config() const { return cfg_; }
    const MetalWeightSlab& weights() const { return weights_; }
    std::string device_name() const { return ctx_.device_name(); }
    MetalMemStats arena_stats() const { return scratch_.stats(); }
    size_t trim_arena(size_t keep_bytes = 0) { return scratch_.trim_physical(keep_bytes); }

    BorzoiPredictResult predict(const std::string& seq,
                                const std::string& head = "human",
                                int target_length_override = -1,
                                const std::vector<std::string>& capture_layers = {},
                                bool return_embeddings = false);

private:
    vdna::borzoi::BorzoiConfig cfg_;
    MetalContext ctx_;
    MetalWeightSlab weights_;
    MetalArena scratch_;
    PrecisionMode precision_ = PrecisionMode::Fast;
    bool loaded_ = false;
};

}  // namespace metal
}  // namespace vdna
