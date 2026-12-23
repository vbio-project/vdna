#pragma once

#include "cuda_utils.cuh"
#include "dnabert2_config.hpp"
#include "gemm_ops.cuh"
#include "weight_slab.cuh"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace vdna {
namespace dnabert2 {

enum class PrecisionMode {
    Fast,   // BF16 Tensor Core GEMMs & BF16 TC ALiBi FlashAttention-2
    Exact,  // Strict IEEE FP32 GEMMs & FP32 online ALiBi FlashAttention
};

struct LayerCapture {
    std::string name;
    int rows = 0;
    int cols = 0;
    std::vector<float> data_f32;
};

struct EmbedResult {
    int L = 0;
    int H = 0;
    int V = 0;
    double elapsed_ms = 0.0;
    std::vector<int32_t> token_ids;
    std::vector<float> last_hidden_f32;   // [L, H]
    std::vector<float> mean_embedding;    // [H]
    std::vector<float> cls_embedding;     // [H]
    std::vector<float> mlm_logits_f32;    // [L, V] if requested
    std::unordered_map<std::string, LayerCapture> layers;
};

class DnaBert2Engine {
public:
    DnaBert2Engine() = default;
    ~DnaBert2Engine();

    DnaBert2Engine(const DnaBert2Engine&) = delete;
    DnaBert2Engine& operator=(const DnaBert2Engine&) = delete;

    void load(const std::string& cudw_path, PrecisionMode precision = PrecisionMode::Fast);
    void release();

    const DnaBert2Config& config() const { return cfg_; }
    const WeightSlab& weights() const { return weights_; }
    PrecisionMode precision() const { return precision_; }
    int device_sm() const { return gemm_.sm(); }
    VmmStats arena_stats() const { return scratch_.stats(); }
    size_t trim_arena(size_t keep_bytes = 0) { return scratch_.trim_physical(keep_bytes); }

    std::vector<int32_t> tokenize(const std::string& seq, bool add_special_tokens = true) const {
        return cfg_.encode(seq, add_special_tokens);
    }

    EmbedResult forward_tokens(const std::vector<int32_t>& tokens,
                               const std::vector<std::string>& capture_layers = {},
                               bool return_mlm_logits = false);

    EmbedResult embed_sequence(const std::string& seq,
                               const std::vector<std::string>& capture_layers = {},
                               bool return_mlm_logits = false) {
        return forward_tokens(tokenize(seq, true), capture_layers, return_mlm_logits);
    }

private:
    struct LayerPtrs {
        const __nv_bfloat16* wqkv_w = nullptr;      // [3H, H]
        const __nv_bfloat16* wqkv_b = nullptr;      // [3H]
        const __nv_bfloat16* attn_out_w = nullptr;  // [H, H]
        const __nv_bfloat16* attn_out_b = nullptr;  // [H]
        const __nv_bfloat16* attn_ln_w = nullptr;   // [H]
        const __nv_bfloat16* attn_ln_b = nullptr;   // [H]

        const __nv_bfloat16* mlp_gate_w = nullptr;  // [2*D_mlp, H] (no bias)
        const __nv_bfloat16* mlp_wo_w = nullptr;    // [H, D_mlp]
        const __nv_bfloat16* mlp_wo_b = nullptr;    // [H]
        const __nv_bfloat16* mlp_ln_w = nullptr;    // [H]
        const __nv_bfloat16* mlp_ln_b = nullptr;    // [H]
    };

    void resolve_weight_pointers();

    template <typename ActT>
    void run_forward_impl(const std::vector<int32_t>& tokens,
                          const std::vector<std::string>& capture_layers,
                          bool return_mlm_logits,
                          EmbedResult& res);

    DnaBert2Config cfg_;
    WeightSlab weights_;
    DeviceArena scratch_;
    GemmContext gemm_;
    cudaStream_t stream_ = nullptr;
    PrecisionMode precision_ = PrecisionMode::Fast;

    const __nv_bfloat16* word_emb_w_ = nullptr;       // [V, H]
    const __nv_bfloat16* tok_type_emb_w_ = nullptr;   // [2, H]
    const __nv_bfloat16* emb_ln_w_ = nullptr;         // [H]
    const __nv_bfloat16* emb_ln_b_ = nullptr;         // [H]
    std::vector<LayerPtrs> layers_;

    // Optional MLM prediction head
    bool has_mlm_head_ = false;
    const __nv_bfloat16* mlm_dense_w_ = nullptr;      // [H, H]
    const __nv_bfloat16* mlm_dense_b_ = nullptr;      // [H]
    const __nv_bfloat16* mlm_ln_w_ = nullptr;         // [H]
    const __nv_bfloat16* mlm_ln_b_ = nullptr;         // [H]
    const __nv_bfloat16* mlm_dec_w_ = nullptr;        // [V, H]
    const __nv_bfloat16* mlm_dec_b_ = nullptr;        // [V]

    float* d_alibi_slopes_ = nullptr;                 // [nH] FP32
    bool loaded_ = false;
};

}  // namespace dnabert2
}  // namespace vdna
