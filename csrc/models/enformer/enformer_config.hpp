#pragma once

#include "serve_ipc.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace vdna {
namespace enformer {

struct EnformerConfig {
    std::string model_type = "enformer";
    std::string source_name = "EleutherAI/enformer-official-rough";
    int dim = 1536;
    int depth = 11;
    int heads = 8;
    int attn_dim_key = 64;
    int dim_divisible_by = 128;
    int num_downsamples = 7;  // stem (2x) + 6 conv_tower blocks (64x) = 128x total
    int target_length = 896;
    int human_tracks = 5313;
    int mouse_tracks = 1643;
    float layer_norm_eps = 1e-5f;
    float batch_norm_eps = 1e-5f;
    std::vector<int> conv_channels;  // length == num_downsamples: [768, 768, 896, 1024, 1152, 1280, 1536]

    int half_dim() const { return dim / 2; }
    int twice_dim() const { return dim * 2; }
    int dim_value() const { return dim / heads; }
    int num_rel_pos_features() const { return dim / heads; }
    int num_conv_tower_blocks() const { return num_downsamples - 1; }
    int total_downsample() const { return 1 << num_downsamples; }

    static std::vector<int> compute_conv_channels(int dim, int num_downsamples, int div_by) {
        int half = dim / 2;
        int num = num_downsamples - 1;
        std::vector<int> filters;
        filters.reserve(static_cast<size_t>(num_downsamples));
        filters.push_back(half);
        double base = std::exp(std::log(static_cast<double>(dim) / static_cast<double>(half)) /
                               static_cast<double>(num - 1));
        for (int i = 0; i < num; ++i) {
            double val = static_cast<double>(half) * std::pow(base, static_cast<double>(i));
            int rounded = static_cast<int>(std::llround(val / static_cast<double>(div_by))) * div_by;
            filters.push_back(rounded);
        }
        return filters;
    }

    static EnformerConfig from_json(const std::string& json_str) {
        auto j = serve::parse_json(json_str);
        if (!j.is_object()) {
            throw std::runtime_error("EnformerConfig: metadata JSON is not an object");
        }
        EnformerConfig cfg;
        cfg.model_type = j.get_string("model_type", "enformer");
        cfg.source_name = j.get_string("_name_or_path", cfg.source_name);
        cfg.dim = j.get_int("dim", 1536);
        cfg.depth = j.get_int("depth", 11);
        cfg.heads = j.get_int("heads", 8);
        cfg.attn_dim_key = j.get_int("attn_dim_key", 64);
        cfg.dim_divisible_by = j.get_int("dim_divisible_by", 128);
        cfg.num_downsamples = j.get_int("num_downsamples", 7);
        cfg.target_length = j.get_int("target_length", 896);
        cfg.layer_norm_eps = static_cast<float>(j.get_double("layer_norm_eps", 1e-5));
        cfg.batch_norm_eps = static_cast<float>(j.get_double("batch_norm_eps", 1e-5));

        auto it_heads = j.obj.find("output_heads");
        if (it_heads != j.obj.end() && it_heads->second.is_object()) {
            cfg.human_tracks = it_heads->second.get_int("human", 5313);
            cfg.mouse_tracks = it_heads->second.get_int("mouse", 1643);
        }

        auto it_cc = j.obj.find("conv_channels");
        if (it_cc != j.obj.end() && it_cc->second.is_array() && !it_cc->second.arr.empty()) {
            for (const auto& v : it_cc->second.arr) {
                cfg.conv_channels.push_back(static_cast<int>(v.num));
            }
        } else {
            cfg.conv_channels = compute_conv_channels(cfg.dim, cfg.num_downsamples, cfg.dim_divisible_by);
        }

        if (static_cast<int>(cfg.conv_channels.size()) != cfg.num_downsamples) {
            throw std::runtime_error("EnformerConfig: conv_channels length must equal num_downsamples");
        }
        return cfg;
    }
};

}  // namespace enformer
}  // namespace vdna
