#pragma once

#include "serve_ipc.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace vdna {
namespace borzoi {

struct BorzoiConfig {
    std::string model_type = "borzoi";
    std::string source_name = "johahi/borzoi-replicate-0";
    int dim = 1536;
    int depth = 8;
    int heads = 8;
    int attn_dim_key = 64;
    int attn_dim_value = 192;
    int num_rel_pos_features = 32;
    int seq_len_train = 4096;
    int stem_channels = 512;
    std::vector<int> res_tower_channels = {512, 608, 736, 896, 1056, 1280};
    int final_channels = 1920;
    int bins_to_return = 6144;
    bool return_center_bins_only = true;
    int human_tracks = 7611;
    int mouse_tracks = 0;
    float layer_norm_eps = 1e-3f;
    float batch_norm_eps = 1e-3f;

    int total_downsample() const { return 128; }  // 7 x MaxPool1d(2) into Transformer
    int output_downsample() const { return 32; }  // U-Net upsamples 4x back to 32 bp bins

    static BorzoiConfig from_json(const std::string& json_str) {
        auto j = serve::parse_json(json_str);
        if (!j.is_object()) {
            throw std::runtime_error("BorzoiConfig: metadata JSON is not an object");
        }
        BorzoiConfig cfg;
        cfg.model_type = j.get_string("model_type", "borzoi");
        cfg.source_name = j.get_string("_name_or_path", cfg.source_name);
        cfg.dim = j.get_int("dim", 1536);
        cfg.depth = j.get_int("depth", 8);
        cfg.heads = j.get_int("heads", 8);
        cfg.attn_dim_key = j.get_int("attn_dim_key", 64);
        cfg.attn_dim_value = j.get_int("attn_dim_value", 192);
        cfg.num_rel_pos_features = j.get_int("num_rel_pos_features", 32);
        cfg.seq_len_train = j.get_int("seq_len_train", 4096);
        cfg.stem_channels = j.get_int("stem_channels", 512);
        cfg.final_channels = j.get_int("final_channels", 1920);
        cfg.bins_to_return = j.get_int("bins_to_return", 6144);
        cfg.return_center_bins_only = j.get_bool("return_center_bins_only", true);
        cfg.human_tracks = j.get_int("human_tracks", 7611);
        cfg.mouse_tracks = j.get_int("mouse_tracks", 0);
        cfg.layer_norm_eps = static_cast<float>(j.get_double("layer_norm_eps", 1e-3));
        cfg.batch_norm_eps = static_cast<float>(j.get_double("batch_norm_eps", 1e-3));

        auto it_rc = j.obj.find("res_tower_channels");
        if (it_rc != j.obj.end() && it_rc->second.is_array() && !it_rc->second.arr.empty()) {
            cfg.res_tower_channels.clear();
            for (const auto& v : it_rc->second.arr) {
                cfg.res_tower_channels.push_back(static_cast<int>(v.num));
            }
        }
        if (cfg.res_tower_channels.size() != 6) {
            throw std::runtime_error("BorzoiConfig: res_tower_channels must have 6 entries");
        }
        return cfg;
    }
};

}  // namespace borzoi
}  // namespace vdna
