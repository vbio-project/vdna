#pragma once

#include "metal_ctx.hpp"
#include "models/dnabert2/dnabert2_config.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace vdna {
namespace metal {

struct LayerCapture {
    std::string name;
    int rows = 0;
    int cols = 0;
    std::vector<float> data_f32;
};

struct DnaBert2EmbedResult {
    int L = 0;
    int H = 0;
    int V = 0;
    double elapsed_ms = 0.0;
    std::vector<int32_t> token_ids;
    std::vector<float> last_hidden_f32;
    std::vector<float> mean_embedding;
    std::vector<float> cls_embedding;
    std::vector<float> mlm_logits_f32;
    std::unordered_map<std::string, LayerCapture> layers;
};

class DnaBert2MetalEngine {
public:
    DnaBert2MetalEngine() = default;
    ~DnaBert2MetalEngine() { release(); }

    DnaBert2MetalEngine(const DnaBert2MetalEngine&) = delete;
    DnaBert2MetalEngine& operator=(const DnaBert2MetalEngine&) = delete;

    void load(const std::string& cudw_path, PrecisionMode precision = PrecisionMode::Fast);
    void release();

    const vdna::dnabert2::DnaBert2Config& config() const { return cfg_; }
    const MetalWeightSlab& weights() const { return weights_; }
    std::string device_name() const { return ctx_.device_name(); }
    MetalMemStats arena_stats() const { return scratch_.stats(); }
    size_t trim_arena(size_t keep_bytes = 0) { return scratch_.trim_physical(keep_bytes); }

    DnaBert2EmbedResult embed_sequence(const std::string& seq,
                                       const std::vector<std::string>& capture_layers = {},
                                       bool return_mlm_logits = false);

private:
    vdna::dnabert2::DnaBert2Config cfg_;
    MetalContext ctx_;
    MetalWeightSlab weights_;
    MetalArena scratch_;
    MetalBuffer alibi_slopes_;
    PrecisionMode precision_ = PrecisionMode::Fast;
    bool has_tok_type_ = false;
    bool has_mlm_head_ = false;
    bool loaded_ = false;
};

}  // namespace metal
}  // namespace vdna
