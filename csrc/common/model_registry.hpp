#pragma once

#include "serve_ipc.hpp"

#include <stdexcept>
#include <string>

namespace vdna {

// Top-level model families supported (or scaffolded) by the unified `vdna` runtime.
// Dispatched automatically from the `model_type` field embedded in `.cudw` v2 JSON metadata.
enum class ModelFamily : uint8_t {
    Unknown = 0,
    StripedHyena2 = 1,  // Evo 2 (1B, 7B, 20B, 40B) — implemented & verified
    DnaBert2 = 2,       // DNABERT-2 (BPE + ALiBi + GEGLU bidirectional encoder) — implemented & verified
    Enformer = 3,       // Enformer (196 kb Conv1D + AttnPool + RelPos Transformer) — implemented & verified
    Borzoi = 4,         // Borzoi (524 kb U-Net Conv1D + RelPos Transformer) — implemented
};

inline const char* model_family_name(ModelFamily f) {
    switch (f) {
        case ModelFamily::StripedHyena2: return "striped_hyena2";
        case ModelFamily::DnaBert2: return "dnabert2";
        case ModelFamily::Enformer: return "enformer";
        case ModelFamily::Borzoi: return "borzoi";
        case ModelFamily::Unknown: break;
    }
    return "unknown";
}

inline ModelFamily parse_model_family(const std::string& model_type) {
    if (model_type == "striped_hyena2" || model_type == "evo2") {
        return ModelFamily::StripedHyena2;
    }
    if (model_type == "dnabert2" || model_type == "bert_alibi") {
        return ModelFamily::DnaBert2;
    }
    if (model_type == "enformer") {
        return ModelFamily::Enformer;
    }
    if (model_type == "borzoi") {
        return ModelFamily::Borzoi;
    }
    return ModelFamily::Unknown;
}

inline ModelFamily detect_model_family(const std::string& meta_json) {
    if (meta_json.empty()) return ModelFamily::Unknown;
    auto j = serve::parse_json(meta_json);
    if (!j.is_object()) return ModelFamily::Unknown;
    return parse_model_family(j.get_string("model_type", ""));
}

}  // namespace vdna
