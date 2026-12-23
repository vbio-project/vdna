#pragma once

#include "cuda_utils.cuh"
#include "enformer_config.hpp"
#include "gemm_ops.cuh"
#include "weight_slab.cuh"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace vdna {
namespace enformer {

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
    int trunk_bins = 0;       // L_bp / 128
    int target_bins = 0;      // cropped length (e.g. 896 for 196,608 bp)
    int emb_dim = 0;          // 2 * dim = 3072
    int human_tracks = 0;     // 5313
    int mouse_tracks = 0;     // 1643
    double elapsed_ms = 0.0;
    std::vector<float> embeddings_f32;   // [target_bins, emb_dim] (if requested or always small)
    std::vector<float> human_f32;        // [target_bins, human_tracks] if human head requested
    std::vector<float> mouse_f32;        // [target_bins, mouse_tracks] if mouse head requested
    std::vector<float> mean_embedding;   // [emb_dim] pooled across target_bins
    std::unordered_map<std::string, LayerCapture> layers;
};

class EnformerEngine {
public:
    EnformerEngine() = default;
    ~EnformerEngine();

    EnformerEngine(const EnformerEngine&) = delete;
    EnformerEngine& operator=(const EnformerEngine&) = delete;

    void load(const std::string& cudw_path, PrecisionMode precision = PrecisionMode::Fast);
    void release();

    const EnformerConfig& config() const { return cfg_; }
    const WeightSlab& weights() const { return weights_; }
    PrecisionMode precision() const { return precision_; }
    int device_sm() const { return gemm_.sm(); }
    VmmStats arena_stats() const { return scratch_.stats(); }
    size_t trim_arena(size_t keep_bytes = 0) { return scratch_.trim_physical(keep_bytes); }

    // Run Enformer forward pass on a DNA string (ACGTN, arbitrary length >= 128).
    // head: "human", "mouse", "both", or "none" (embeddings only).
    // target_length_override: -1 uses config.target_length if trunk_bins >= target_length else trunk_bins.
    PredictResult predict(const std::string& seq,
                          const std::string& head = "human",
                          int target_length_override = -1,
                          const std::vector<std::string>& capture_layers = {},
                          bool return_embeddings = false);

private:
    struct ConvBlockPtrs {
        const float* bn_scale = nullptr;      // [C_in] FP32
        const float* bn_shift = nullptr;      // [C_in] FP32
        const __nv_bfloat16* conv_w = nullptr; // [K, C_out, C_in] or [C_out, C_in]
        const __nv_bfloat16* conv_b = nullptr; // [C_out]
    };

    struct ConvTowerBlockPtrs {
        int c_in = 0;
        int c_out = 0;
        ConvBlockPtrs conv5;                  // [5, C_out, C_in]
        ConvBlockPtrs res_conv1;              // [C_out, C_out]
        const __nv_bfloat16* pool_w = nullptr; // [C_out, C_out]
    };

    struct TransformerLayerPtrs {
        const __nv_bfloat16* attn_ln_w = nullptr;   // [D]
        const __nv_bfloat16* attn_ln_b = nullptr;   // [D]
        const __nv_bfloat16* to_q_w = nullptr;      // [H*d_qk, D]
        const __nv_bfloat16* to_k_w = nullptr;      // [H*d_qk, D]
        const __nv_bfloat16* to_v_w = nullptr;      // [H*d_v, D]
        const __nv_bfloat16* to_out_w = nullptr;    // [D, H*d_v]
        const __nv_bfloat16* to_out_b = nullptr;    // [D]
        const __nv_bfloat16* to_rel_k_w = nullptr;  // [H*d_qk, R]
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

    EnformerConfig cfg_;
    WeightSlab weights_;
    DeviceArena scratch_;
    GemmContext gemm_;
    cudaStream_t stream_ = nullptr;
    PrecisionMode precision_ = PrecisionMode::Fast;

    // Stem
    const __nv_bfloat16* stem_conv15_w_ = nullptr;  // [half_dim, 64]
    const __nv_bfloat16* stem_conv15_b_ = nullptr;  // [half_dim]
    ConvBlockPtrs stem_res_conv1_;
    const __nv_bfloat16* stem_pool_w_ = nullptr;    // [half_dim, half_dim]

    // ConvTower (6 blocks)
    std::vector<ConvTowerBlockPtrs> conv_tower_;

    // Transformer (11 layers)
    std::vector<TransformerLayerPtrs> transformer_;

    // Final pointwise + heads
    ConvBlockPtrs final_pw_;
    const __nv_bfloat16* human_w_ = nullptr;        // [5313, 3072]
    const __nv_bfloat16* human_b_ = nullptr;        // [5313]
    const __nv_bfloat16* mouse_w_ = nullptr;        // [1643, 3072]
    const __nv_bfloat16* mouse_b_ = nullptr;        // [1643]

    // Optional embedded TF gamma table for exact L_bins=1536 parity
    const float* d_tf_gammas_ = nullptr;            // [3071, 32] FP32 or nullptr
    int tf_gammas_rows_ = 0;

    bool loaded_ = false;
};

}  // namespace enformer
}  // namespace vdna
