#pragma once

#include "borzoi_config.hpp"
#include "cuda_utils.cuh"
#include "gemm_ops.cuh"
#include "weight_slab.cuh"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace vdna {
namespace borzoi {

enum class PrecisionMode {
    Fast,   // BF16 Tensor Core sliced Conv1D + BF16 TC RelPos Attention (FP32 logit accum & softmax)
    Exact,  // Strict IEEE FP32 throughout
};

struct LayerCapture {
    std::string name;
    int rows = 0;
    int cols = 0;
    std::vector<float> data_f32;
};

struct PredictResult {
    int seq_len_bp = 0;
    int trunk_bins = 0;     // L_bp / 128 (4096 for 524,288 bp)
    int unet_bins = 0;      // L_bp / 32  (16384 for 524,288 bp)
    int target_bins = 0;    // cropped length (6144 for 524,288 bp)
    int emb_dim = 0;        // 1920
    int human_tracks = 0;   // 7611
    int mouse_tracks = 0;   // 0 or 2608
    double elapsed_ms = 0.0;
    std::vector<float> embeddings_f32;   // [target_bins, emb_dim] if requested
    std::vector<float> human_f32;        // [target_bins, human_tracks] if human head requested
    std::vector<float> mouse_f32;        // [target_bins, mouse_tracks] if mouse head requested
    std::vector<float> mean_embedding;   // [emb_dim]
    std::unordered_map<std::string, LayerCapture> layers;
};

class BorzoiEngine {
public:
    BorzoiEngine() = default;
    ~BorzoiEngine();

    BorzoiEngine(const BorzoiEngine&) = delete;
    BorzoiEngine& operator=(const BorzoiEngine&) = delete;

    void load(const std::string& cudw_path, PrecisionMode precision = PrecisionMode::Fast);
    void release();

    const BorzoiConfig& config() const { return cfg_; }
    const WeightSlab& weights() const { return weights_; }
    PrecisionMode precision() const { return precision_; }
    int device_sm() const { return gemm_.sm(); }
    VmmStats arena_stats() const { return scratch_.stats(); }
    size_t trim_arena(size_t keep_bytes = 0) { return scratch_.trim_physical(keep_bytes); }

    PredictResult predict(const std::string& seq,
                          const std::string& head = "human",
                          int target_length_override = -1,
                          const std::vector<std::string>& capture_layers = {},
                          bool return_embeddings = false);

private:
    struct ConvBlockPtrs {
        int c_in = 0;
        int c_out = 0;
        const float* bn_scale = nullptr;       // [c_in] FP32
        const float* bn_shift = nullptr;       // [c_in] FP32
        const __nv_bfloat16* conv_w = nullptr; // [K, c_out, c_in] or [c_out, c_in]
        const __nv_bfloat16* conv_b = nullptr; // [c_out]
    };

    struct SeparablePtrs {
        const __nv_bfloat16* dw_w = nullptr;   // [D, 3] (depthwise K=3, no bias)
        const __nv_bfloat16* pw_w = nullptr;   // [D, D]
        const __nv_bfloat16* pw_b = nullptr;   // [D]
    };

    struct TransformerLayerPtrs {
        const __nv_bfloat16* attn_ln_w = nullptr;   // [D]
        const __nv_bfloat16* attn_ln_b = nullptr;   // [D]
        const __nv_bfloat16* to_q_w = nullptr;      // [H*d_qk, D]
        const __nv_bfloat16* to_k_w = nullptr;      // [H*d_qk, D]
        const __nv_bfloat16* to_v_w = nullptr;      // [H*d_v, D]
        const __nv_bfloat16* to_out_w = nullptr;    // [D, H*d_v]
        const __nv_bfloat16* to_out_b = nullptr;    // [D]
        const __nv_bfloat16* to_rel_k_w = nullptr;  // [H*d_qk, 32]
        const float* rel_content_bias = nullptr;    // [H, d_qk] FP32
        const float* rel_pos_bias = nullptr;        // [H, d_qk] FP32

        const __nv_bfloat16* mlp_ln_w = nullptr;    // [D]
        const __nv_bfloat16* mlp_ln_b = nullptr;    // [D]
        const __nv_bfloat16* mlp_fc1_w = nullptr;   // [2D, D]
        const __nv_bfloat16* mlp_fc1_b = nullptr;   // [2D]
        const __nv_bfloat16* mlp_fc2_w = nullptr;   // [D, 2D]
        const __nv_bfloat16* mlp_fc2_b = nullptr;   // [D]
    };

    void resolve_weight_pointers();

    template <typename ActT>
    void run_forward_impl(const std::string& seq,
                          const std::string& head,
                          int target_length_override,
                          const std::vector<std::string>& capture_layers,
                          bool return_embeddings,
                          PredictResult& res);

    BorzoiConfig cfg_;
    WeightSlab weights_;
    DeviceArena scratch_;
    GemmContext gemm_;
    cudaStream_t stream_ = nullptr;
    PrecisionMode precision_ = PrecisionMode::Fast;

    // Stem: conv_dna (4 -> 512, K=15) + MaxPool(2)
    const __nv_bfloat16* conv_dna_w_ = nullptr;  // [512, 64]
    const __nv_bfloat16* conv_dna_b_ = nullptr;  // [512]

    // Encoder: res_tower (5 blocks) + unet1 (1 block)
    std::vector<ConvBlockPtrs> res_tower_;
    ConvBlockPtrs unet1_;

    // Transformer (8 layers)
    std::vector<TransformerLayerPtrs> transformer_;

    // U-Net decoder
    ConvBlockPtrs horiz0_;      // 1280 -> 1536, K=1
    ConvBlockPtrs horiz1_;      // 1536 -> 1536, K=1
    ConvBlockPtrs upsamp1_;     // 1536 -> 1536, K=1
    ConvBlockPtrs upsamp0_;     // 1536 -> 1536, K=1
    SeparablePtrs sep1_;        // DW K=3 + PW K=1
    SeparablePtrs sep0_;        // DW K=3 + PW K=1

    // Final conv + heads
    ConvBlockPtrs final_joined_;  // 1536 -> 1920, K=1
    const __nv_bfloat16* human_w_ = nullptr;  // [7611, 1920]
    const __nv_bfloat16* human_b_ = nullptr;  // [7611]
    const __nv_bfloat16* mouse_w_ = nullptr;  // [2608, 1920] (optional)
    const __nv_bfloat16* mouse_b_ = nullptr;

    bool loaded_ = false;
};

}  // namespace borzoi
}  // namespace vdna
