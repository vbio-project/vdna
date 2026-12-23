#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace vdna {
namespace metal {

enum class PrecisionMode {
    Fast = 0,   // FP16 MPSMatrixMultiplication -> FP32 accumulation + FP32 norms/softmax
    Exact = 1,  // Strict IEEE FP32 MPSMatrixMultiplication + MTLMathModeSafe
};

struct MetalMemStats {
    bool vmm_active = false;
    size_t physical_mapped_bytes = 0;
    size_t peak_used_bytes = 0;
    size_t used_bytes = 0;
};

struct MetalBuffer {
    void* mtl_buf = nullptr;   // Retained id<MTLBuffer>
    void* cpu_ptr = nullptr;   // [mtl_buf contents]
    size_t bytes = 0;

    MetalBuffer() = default;
    ~MetalBuffer();
    MetalBuffer(const MetalBuffer&) = delete;
    MetalBuffer& operator=(const MetalBuffer&) = delete;
    MetalBuffer(MetalBuffer&& other) noexcept;
    MetalBuffer& operator=(MetalBuffer&& other) noexcept;

    void allocate(size_t nbytes);
    void release();
    bool valid() const { return mtl_buf != nullptr; }

    template <typename T>
    T* data() { return reinterpret_cast<T*>(cpu_ptr); }
    template <typename T>
    const T* data() const { return reinterpret_cast<const T*>(cpu_ptr); }
};

struct MetalSlice {
    void* mtl_buf = nullptr;
    void* cpu_ptr = nullptr;
    size_t offset = 0;
    size_t bytes = 0;

    bool valid() const { return mtl_buf != nullptr; }

    MetalSlice subslice(size_t byte_off, size_t nbytes) const {
        return MetalSlice{
            mtl_buf,
            cpu_ptr ? reinterpret_cast<uint8_t*>(cpu_ptr) + byte_off : nullptr,
            offset + byte_off,
            nbytes,
        };
    }

    template <typename T>
    T* ptr() const { return reinterpret_cast<T*>(cpu_ptr); }
};

class MetalArena {
public:
    static constexpr size_t kAlign = 256;

    MetalArena() = default;
    ~MetalArena() { release(); }

    MetalArena(const MetalArena&) = delete;
    MetalArena& operator=(const MetalArena&) = delete;

    void reserve(size_t min_bytes);
    void reset() { used_ = 0; }
    size_t used() const { return used_; }
    void set_used(size_t u) { used_ = u; }

    MetalSlice alloc_bytes(size_t nbytes);

    template <typename T>
    MetalSlice alloc(size_t count) {
        size_t nbytes = (count == 0 ? 1 : count) * sizeof(T);
        return alloc_bytes(nbytes);
    }

    size_t trim_physical(size_t keep_bytes = 0);
    void release();
    MetalMemStats stats() const;

private:
    MetalBuffer buf_;
    size_t used_ = 0;
    size_t peak_used_ = 0;
};

struct MetalArenaScope {
    MetalArena& arena;
    size_t saved;
    explicit MetalArenaScope(MetalArena& a) : arena(a), saved(a.used()) {}
    ~MetalArenaScope() { arena.set_used(saved); }
    MetalArenaScope(const MetalArenaScope&) = delete;
    MetalArenaScope& operator=(const MetalArenaScope&) = delete;
};

// CUDW v2 self-describing multi-dtype binary weight loader into unified Metal shared memory.
// Automatically upcasts BF16 weights -> FP32 (for --exact / norms / biases) and builds an
// optional FP16 shadow slab (for --fast MPSMatrixMultiplication on Apple Silicon GPUs).
struct MetalTensorView {
    std::string name;
    std::vector<int64_t> shape;
    uint32_t orig_dtype = 0;  // 0=f32, 1=bf16, 2=f16, 3=i32, 4=i64, 5=fp8_e4m3
    uint64_t file_offset = 0;
    uint64_t file_nbytes = 0;
    MetalSlice slice_f32;     // Always valid for float/bf16 tensors
    MetalSlice slice_f16;     // Valid when f16 shadow built (2D+ weight matrices)
    MetalSlice slice_raw;     // Original bytes (for i32/i64/fp8 tensors)

    int64_t numel() const {
        int64_t n = 1;
        for (auto s : shape) n *= s;
        return n;
    }
};

class MetalWeightSlab {
public:
    MetalWeightSlab() = default;
    ~MetalWeightSlab() { release(); }

    MetalWeightSlab(const MetalWeightSlab&) = delete;
    MetalWeightSlab& operator=(const MetalWeightSlab&) = delete;

    void inspect_header(const std::string& path);
    void load(const std::string& path, bool build_f16_weights = true,
              bool f16_only_for_large_2d = false);
    void release();

    uint32_t version() const { return version_; }
    const std::string& meta_json() const { return meta_json_; }
    size_t num_tensors() const { return tensors_.size(); }
    uint64_t total_bytes() const { return slab_bytes_; }

    bool has(const std::string& name) const;
    const MetalTensorView& get(const std::string& name) const;

    MetalSlice f32(const std::string& name) const { return get(name).slice_f32; }
    MetalSlice f16(const std::string& name) const { return get(name).slice_f16; }

private:
    MetalBuffer f32_buf_;
    MetalBuffer f16_buf_;
    MetalBuffer raw_buf_;
    uint32_t version_ = 0;
    uint64_t slab_bytes_ = 0;
    std::string meta_json_;
    std::unordered_map<std::string, MetalTensorView> tensors_;
    std::vector<std::string> tensor_order_;
};

class MetalContext {
public:
    MetalContext();
    ~MetalContext();

    MetalContext(const MetalContext&) = delete;
    MetalContext& operator=(const MetalContext&) = delete;

    void register_source(const std::string& tag, const char* msl_source, bool exact_math);

    void begin_batch();
    void commit_and_wait();
    bool in_batch() const;

    void fill_zero(const MetalSlice& dst, size_t nbytes);
    void copy(const MetalSlice& dst, const MetalSlice& src, size_t nbytes);

    struct Binding {
        MetalSlice slice;
        uint32_t index;
    };

    void dispatch_1d(const std::string& kernel_name,
                     size_t total_threads,
                     uint32_t tg_size,
                     const std::vector<Binding>& buffers,
                     const void* params = nullptr,
                     size_t params_bytes = 0,
                     uint32_t params_index = 0);

    void dispatch_grid(const std::string& kernel_name,
                       uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                       uint32_t tg_x, uint32_t tg_y, uint32_t tg_z,
                       const std::vector<Binding>& buffers,
                       const void* params = nullptr,
                       size_t params_bytes = 0,
                       uint32_t params_index = 0);

    // Row-major GEMM: C[M, N] = alpha * A[M, K] @ B[N, K]^T + beta * C[M, N]
    // When use_f16=true, A and B are FP16 and C is FP32 (mixed-precision accumulation).
    void gemm_nt(int M, int N, int K,
                 const MetalSlice& A, const MetalSlice& B, const MetalSlice& C,
                 float alpha = 1.0f, float beta = 0.0f, bool use_f16 = false);

    // Row-major GEMM: C[M, N] = alpha * op(A) @ op(B) + beta * C
    void gemm(bool transA, bool transB, int M, int N, int K,
              const MetalSlice& A, const MetalSlice& B, const MetalSlice& C,
              float alpha = 1.0f, float beta = 0.0f, bool use_f16 = false);

    // Strided batched row-major GEMM -> FP32 output
    void gemm_batched(int batch, bool transA, bool transB, int M, int N, int K,
                      const MetalSlice& A, size_t strideA_elems,
                      const MetalSlice& B, size_t strideB_elems,
                      const MetalSlice& C, size_t strideC_elems,
                      float alpha = 1.0f, float beta = 0.0f, bool use_f16 = false);

    void cast_f32_to_f16(const MetalSlice& src_f32, const MetalSlice& dst_f16, size_t n);

    void add_bias_act_inplace(const MetalSlice& x, const MetalSlice* bias,
                              int rows, int cols, int act_mode);

    void layernorm(const MetalSlice& x, const MetalSlice* residual,
                   const MetalSlice& weight, const MetalSlice* bias,
                   const MetalSlice& out_norm, const MetalSlice* out_res,
                   int rows, int cols, float eps);

    void mean_pool_rows(const MetalSlice& x, const MetalSlice& out, int rows, int cols);

    // Convenience: Y[M, N] = X[M, K] @ W[N, K]^T + beta * Y (+ optional bias & act)
    void linear(int M, int N, int K,
                const MetalSlice& X_f32,
                const MetalTensorView& W_tv,
                const MetalSlice* bias_f32,
                const MetalSlice& Y_f32,
                PrecisionMode mode,
                MetalArena& scratch,
                int act_mode = 0,
                float beta = 0.0f);

    std::string device_name() const;
    double recommended_max_vram_mb() const;
    double current_allocated_mb() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// Free helper for `vdna devices` without constructing a full engine
struct MetalDeviceInfo {
    std::string name;
    double recommended_max_mb = 0.0;
    double current_alloc_mb = 0.0;
    bool has_unified_memory = true;
};
MetalDeviceInfo query_metal_device();

}  // namespace metal
}  // namespace vdna
