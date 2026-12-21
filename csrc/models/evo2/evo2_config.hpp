#pragma once

#include "serve_ipc.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace vdna {
namespace evo2 {

enum class LayerKind : uint8_t {
    Attn = 0,
    HCS = 1,  // Hyena-SE (K=7, no D)
    HCM = 2,  // Hyena-MR (K=128, with D)
    HCL = 3,  // Hyena-LI (S=16 modal IIR, with D)
};

inline const char* layer_kind_name(LayerKind k) {
    switch (k) {
        case LayerKind::Attn: return "attn";
        case LayerKind::HCS: return "hcs";
        case LayerKind::HCM: return "hcm";
        case LayerKind::HCL: return "hcl";
    }
    return "unknown";
}

struct Evo2Config {
    std::string model_type = "striped_hyena2";
    std::string source_checkpoint;
    std::string source_config;

    int vocab_size = 512;
    int hidden_size = 1920;
    int num_hidden_layers = 25;
    int num_attention_heads = 15;
    int num_key_value_heads = 15;
    int intermediate_size = 5120;

    int short_filter_length = 3;
    int hcs_filter_length = 7;
    int hcm_filter_length = 128;
    int state_size = 16;

    float rms_norm_eps = 1e-6f;
    double rope_theta = 10000.0;
    double rope_scaling_factor = 1.0;
    int max_position_embeddings = 8192;
    bool tie_word_embeddings = true;
    bool use_fp8_input_projections = false;

    std::vector<LayerKind> layer_kinds;
    std::vector<int> token_table_layers;
    std::vector<int> fp8_emulated_layers;
    std::unordered_map<int, int> fp8_emulated_channels;  // layer_idx -> n_cols

    int head_dim() const { return hidden_size / num_attention_heads; }
    int max_context_len() const {
        return static_cast<int>(max_position_embeddings * rope_scaling_factor);
    }

    bool has_token_table(int layer_idx) const {
        return std::find(token_table_layers.begin(), token_table_layers.end(), layer_idx) !=
               token_table_layers.end();
    }

    bool is_fp8_emulated_layer(int layer_idx) const {
        return std::find(fp8_emulated_layers.begin(), fp8_emulated_layers.end(), layer_idx) !=
               fp8_emulated_layers.end();
    }

    int hybrid_emul_channels(int layer_idx) const {
        auto it = fp8_emulated_channels.find(layer_idx);
        return (it != fp8_emulated_channels.end()) ? it->second : 0;
    }

    static Evo2Config from_json(const std::string& json_str) {
        if (json_str.empty()) {
            throw std::runtime_error("Evo2Config: empty metadata JSON in .cudw file");
        }
        auto j = serve::parse_json(json_str);
        if (!j.is_object()) {
            throw std::runtime_error("Evo2Config: metadata JSON must be an object");
        }
        Evo2Config c;
        c.model_type = j.get_string("model_type", "striped_hyena2");
        if (c.model_type != "striped_hyena2") {
            throw std::runtime_error("Unsupported model_type: " + c.model_type);
        }
        c.source_checkpoint = j.get_string("_source_checkpoint", "");
        c.source_config = j.get_string("_source_config", "");
        c.vocab_size = j.get_int("vocab_size", 512);
        c.hidden_size = j.get_int("hidden_size", 1920);
        c.num_hidden_layers = j.get_int("num_hidden_layers", 25);
        c.num_attention_heads = j.get_int("num_attention_heads", 15);
        c.num_key_value_heads = j.get_int("num_key_value_heads", c.num_attention_heads);
        c.intermediate_size = j.get_int("intermediate_size", 5120);
        c.short_filter_length = j.get_int("short_filter_length", 3);
        c.hcs_filter_length = j.get_int("hcs_filter_length", 7);
        c.hcm_filter_length = j.get_int("hcm_filter_length", 128);
        c.state_size = j.get_int("state_size", 16);
        c.rms_norm_eps = static_cast<float>(j.get_double("rms_norm_eps", 1e-6));
        c.rope_theta = j.get_double("rope_theta", 10000.0);
        c.max_position_embeddings = j.get_int("max_position_embeddings", 8192);
        c.tie_word_embeddings = j.get_bool("tie_word_embeddings", true);
        c.use_fp8_input_projections = j.get_bool("use_fp8_input_projections", false);

        if (j.has("rope_scaling") && j.at("rope_scaling").is_object()) {
            c.rope_scaling_factor = j.at("rope_scaling").get_double("factor", 1.0);
        }

        if (c.hidden_size <= 0 || c.num_hidden_layers <= 0 || c.vocab_size <= 0) {
            throw std::runtime_error("Evo2Config: hidden_size, num_hidden_layers, and vocab_size must be positive");
        }
        if (c.num_attention_heads <= 0 || c.num_key_value_heads <= 0 ||
            c.hidden_size % c.num_attention_heads != 0 ||
            c.num_attention_heads % c.num_key_value_heads != 0) {
            throw std::runtime_error("Evo2Config: invalid attention head configuration");
        }
        if (c.rope_scaling_factor <= 0.0) {
            throw std::runtime_error("Evo2Config: rope_scaling_factor must be > 0");
        }
        if (c.short_filter_length != 3 || c.hcs_filter_length != 7 || c.hcm_filter_length != 128) {
            throw std::runtime_error("Evo2Config: unsupported filter lengths (expected short=3, hcs=7, hcm=128)");
        }

        c.layer_kinds.assign(c.num_hidden_layers, LayerKind::Attn);
        std::vector<bool> assigned(c.num_hidden_layers, false);
        auto assign_list = [&](const char* key, LayerKind kind) {
            if (!j.has(key) || !j.at(key).is_array()) return;
            for (const auto& item : j.at(key).arr) {
                if (!item.is_number()) {
                    throw std::runtime_error(std::string("Non-numeric layer index in ") + key);
                }
                int idx = static_cast<int>(item.num);
                if (idx < 0 || idx >= c.num_hidden_layers) {
                    throw std::runtime_error(std::string("Out-of-range layer index in ") + key);
                }
                c.layer_kinds[idx] = kind;
                assigned[idx] = true;
            }
        };
        assign_list("attn_layer_idxs", LayerKind::Attn);
        assign_list("hcs_layer_idxs", LayerKind::HCS);
        assign_list("hcm_layer_idxs", LayerKind::HCM);
        assign_list("hcl_layer_idxs", LayerKind::HCL);
        for (int i = 0; i < c.num_hidden_layers; ++i) {
            if (!assigned[i]) {
                throw std::runtime_error("Layer " + std::to_string(i) + " missing from layer index lists");
            }
        }

        if (j.has("hyena_token_table_layers") && j.at("hyena_token_table_layers").is_array()) {
            for (const auto& item : j.at("hyena_token_table_layers").arr) {
                if (!item.is_number()) throw std::runtime_error("Non-numeric entry in hyena_token_table_layers");
                c.token_table_layers.push_back(static_cast<int>(item.num));
            }
        }
        if (j.has("hyena_fp8_emulated_layers") && j.at("hyena_fp8_emulated_layers").is_array()) {
            for (const auto& item : j.at("hyena_fp8_emulated_layers").arr) {
                if (!item.is_number()) throw std::runtime_error("Non-numeric entry in hyena_fp8_emulated_layers");
                c.fp8_emulated_layers.push_back(static_cast<int>(item.num));
            }
        }
        if (j.has("hyena_fp8_emulated_channels") && j.at("hyena_fp8_emulated_channels").is_object()) {
            for (const auto& kv : j.at("hyena_fp8_emulated_channels").obj) {
                if (!kv.second.is_number()) throw std::runtime_error("Non-numeric entry in hyena_fp8_emulated_channels");
                c.fp8_emulated_channels[std::stoi(kv.first)] = static_cast<int>(kv.second.num);
            }
        }
        return c;
    }
};

}  // namespace evo2
}  // namespace vdna
