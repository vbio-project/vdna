#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "metal_ctx.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace vdna {
namespace metal {

extern const char* COMMON_OPS_MSL;

namespace {

id<MTLDevice> shared_device() {
    static id<MTLDevice> dev = nil;
    if (!dev) {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            throw std::runtime_error("No Metal GPU device available on this system");
        }
    }
    return dev;
}

inline size_t align256(size_t n) { return (n + 255ULL) & ~255ULL; }

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_f16_bits(float v) {
    if (v > 65504.0f) v = 65504.0f;
    if (v < -65504.0f) v = -65504.0f;
    __fp16 h = static_cast<__fp16>(v);
    uint16_t bits;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

inline float f16_bits_to_f32(uint16_t bits) {
    __fp16 h;
    std::memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
}

void parse_cudw_header(std::ifstream& f,
                       const std::string& path,
                       uint32_t& out_version,
                       std::string& out_meta,
                       std::vector<MetalTensorView>& out_entries,
                       uint64_t& out_data_offset,
                       uint64_t& out_max_end) {
    f.seekg(0, std::ios::beg);
    char magic[4] = {};
    f.read(magic, 4);
    if (!f || std::memcmp(magic, "CUDW", 4) != 0) {
        throw std::runtime_error("Invalid CUDW magic in: " + path);
    }
    uint32_t version = 0, num_tensors = 0, meta_bytes = 0;
    f.read(reinterpret_cast<char*>(&version), 4);
    f.read(reinterpret_cast<char*>(&num_tensors), 4);
    f.read(reinterpret_cast<char*>(&meta_bytes), 4);
    if (!f || (version != 1 && version != 2)) {
        throw std::runtime_error("Unsupported CUDW version in: " + path);
    }
    out_version = version;
    out_meta.clear();
    if (version == 2 && meta_bytes > 0) {
        out_meta.resize(meta_bytes);
        f.read(&out_meta[0], static_cast<std::streamsize>(meta_bytes));
    }

    out_entries.clear();
    out_entries.reserve(num_tensors);
    out_max_end = 0;
    for (uint32_t i = 0; i < num_tensors; ++i) {
        MetalTensorView tv;
        uint32_t name_len = 0;
        f.read(reinterpret_cast<char*>(&name_len), 4);
        tv.name.resize(name_len);
        f.read(&tv.name[0], static_cast<std::streamsize>(name_len));
        uint32_t ndim = 0;
        f.read(reinterpret_cast<char*>(&ndim), 4);
        tv.shape.resize(ndim);
        for (uint32_t d = 0; d < ndim; ++d) {
            f.read(reinterpret_cast<char*>(&tv.shape[d]), 8);
        }
        f.read(reinterpret_cast<char*>(&tv.orig_dtype), 4);
        f.read(reinterpret_cast<char*>(&tv.file_offset), 8);
        f.read(reinterpret_cast<char*>(&tv.file_nbytes), 8);
        if (!f) throw std::runtime_error("Truncated CUDW header in: " + path);
        uint64_t end = tv.file_offset + tv.file_nbytes;
        if (end > out_max_end) out_max_end = end;
        out_entries.push_back(std::move(tv));
    }
    f.read(reinterpret_cast<char*>(&out_data_offset), 8);
    if (!f) throw std::runtime_error("Truncated CUDW data_offset in: " + path);
}

}  // namespace

// ============================================================================
// MetalBuffer
// ============================================================================

MetalBuffer::~MetalBuffer() { release(); }

MetalBuffer::MetalBuffer(MetalBuffer&& other) noexcept
    : mtl_buf(other.mtl_buf), cpu_ptr(other.cpu_ptr), bytes(other.bytes) {
    other.mtl_buf = nullptr;
    other.cpu_ptr = nullptr;
    other.bytes = 0;
}

MetalBuffer& MetalBuffer::operator=(MetalBuffer&& other) noexcept {
    if (this != &other) {
        release();
        mtl_buf = other.mtl_buf;
        cpu_ptr = other.cpu_ptr;
        bytes = other.bytes;
        other.mtl_buf = nullptr;
        other.cpu_ptr = nullptr;
        other.bytes = 0;
    }
    return *this;
}

void MetalBuffer::allocate(size_t nbytes) {
    release();
    size_t sz = std::max<size_t>(align256(nbytes), 256ULL);
    @autoreleasepool {
        id<MTLBuffer> buf = [shared_device() newBufferWithLength:sz options:MTLResourceStorageModeShared];
        if (!buf) {
            throw std::runtime_error("Metal newBufferWithLength failed for " + std::to_string(sz) + " bytes");
        }
        mtl_buf = (__bridge_retained void*)buf;
        cpu_ptr = [buf contents];
        bytes = sz;
    }
}

void MetalBuffer::release() {
    if (mtl_buf) {
        @autoreleasepool {
            id<MTLBuffer> buf = (__bridge_transfer id<MTLBuffer>)mtl_buf;
            (void)buf;
        }
        mtl_buf = nullptr;
        cpu_ptr = nullptr;
        bytes = 0;
    }
}

// ============================================================================
// MetalArena
// ============================================================================

void MetalArena::reserve(size_t min_bytes) {
    size_t want = align256(min_bytes);
    if (buf_.bytes >= want) return;
    size_t grow = std::max(want, buf_.bytes * 2);
    MetalBuffer next;
    next.allocate(grow);
    if (used_ > 0 && buf_.valid()) {
        std::memcpy(next.cpu_ptr, buf_.cpu_ptr, used_);
    }
    buf_ = std::move(next);
}

MetalSlice MetalArena::alloc_bytes(size_t nbytes) {
    size_t off = align256(used_);
    size_t end = off + align256(std::max<size_t>(nbytes, 16ULL));
    if (end > buf_.bytes) {
        reserve(end);
    }
    used_ = end;
    if (used_ > peak_used_) peak_used_ = used_;
    return MetalSlice{
        buf_.mtl_buf,
        reinterpret_cast<uint8_t*>(buf_.cpu_ptr) + off,
        off,
        nbytes,
    };
}

size_t MetalArena::trim_physical(size_t keep_bytes) {
    size_t before = buf_.bytes;
    used_ = 0;
    if (keep_bytes == 0) {
        buf_.release();
        return before;
    }
    size_t want = align256(keep_bytes);
    if (want < before) {
        buf_.allocate(want);
        return before - buf_.bytes;
    }
    return 0;
}

void MetalArena::release() {
    buf_.release();
    used_ = 0;
    peak_used_ = 0;
}

MetalMemStats MetalArena::stats() const {
    MetalMemStats st;
    st.vmm_active = true;
    st.physical_mapped_bytes = buf_.bytes;
    st.peak_used_bytes = peak_used_;
    st.used_bytes = used_;
    return st;
}

// ============================================================================
// MetalWeightSlab (CUDW v2 -> Unified Shared Metal Memory)
// ============================================================================

void MetalWeightSlab::release() {
    f32_buf_.release();
    f16_buf_.release();
    raw_buf_.release();
    version_ = 0;
    slab_bytes_ = 0;
    meta_json_.clear();
    tensors_.clear();
    tensor_order_.clear();
}

void MetalWeightSlab::inspect_header(const std::string& path) {
    release();
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open CUDW file: " + path);
    std::vector<MetalTensorView> entries;
    uint64_t data_offset = 0, max_end = 0;
    parse_cudw_header(f, path, version_, meta_json_, entries, data_offset, max_end);
    slab_bytes_ = max_end;
    for (auto& e : entries) {
        tensor_order_.push_back(e.name);
        tensors_[e.name] = std::move(e);
    }
}

void MetalWeightSlab::load(const std::string& path, bool build_f16_weights,
                           bool f16_only_for_large_2d) {
    release();
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open CUDW file: " + path);
    std::vector<MetalTensorView> entries;
    uint64_t data_offset = 0, max_end = 0;
    parse_cudw_header(f, path, version_, meta_json_, entries, data_offset, max_end);

    // Compute exact slab sizes:
    // - Float/BF16/F16 tensors get FP32 storage (for Exact / norms / biases / small tables) AND
    //   when build_f16_weights=true & ndim>=2, FP16 storage for fast MPS GEMMs.
    // - When f16_only_for_large_2d=true (e.g. Evo 2 --fast on 18 GB Macs), large 2D linear weights
    //   skip the redundant FP32 copy (2 bytes/weight instead of 6 bytes/weight!).
    // - I32/I64/FP8 tensors get raw storage (1 byte/weight for FP8!).
    size_t f32_total = 0;
    size_t f16_total = 0;
    size_t raw_total = 0;
    struct Layout {
        size_t f32_off = 0, f32_sz = 0;
        size_t f16_off = 0, f16_sz = 0;
        size_t raw_off = 0, raw_sz = 0;
        bool is_float = false;
        bool has_f32 = false;
        bool has_f16 = false;
    };
    std::vector<Layout> layouts(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        auto& ly = layouts[i];
        if (e.orig_dtype == 0 || e.orig_dtype == 1 || e.orig_dtype == 2) {
            ly.is_float = true;
            bool skip_f32 = f16_only_for_large_2d && build_f16_weights &&
                            e.shape.size() == 2 && e.shape[0] >= 1024 && e.shape[1] >= 1024;
            if (!skip_f32) {
                ly.has_f32 = true;
                ly.f32_off = align256(f32_total);
                ly.f32_sz = static_cast<size_t>(e.numel()) * sizeof(float);
                f32_total = ly.f32_off + ly.f32_sz;
            }
            if (build_f16_weights && e.shape.size() >= 2) {
                ly.has_f16 = true;
                ly.f16_off = align256(f16_total);
                ly.f16_sz = static_cast<size_t>(e.numel()) * sizeof(uint16_t);
                f16_total = ly.f16_off + ly.f16_sz;
            }
        } else {
            ly.raw_off = align256(raw_total);
            ly.raw_sz = static_cast<size_t>(e.file_nbytes);
            raw_total = ly.raw_off + ly.raw_sz;
        }
    }

    if (f32_total > 0) f32_buf_.allocate(f32_total);
    if (f16_total > 0) f16_buf_.allocate(f16_total);
    if (raw_total > 0) raw_buf_.allocate(raw_total);

    std::vector<uint8_t> tmp;
    for (size_t i = 0; i < entries.size(); ++i) {
        auto& e = entries[i];
        const auto& ly = layouts[i];
        f.seekg(static_cast<std::streamoff>(data_offset + e.file_offset), std::ios::beg);
        if (ly.is_float) {
            float* dst_f32 = ly.has_f32
                ? reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(f32_buf_.cpu_ptr) + ly.f32_off)
                : nullptr;
            uint16_t* dst_f16 = ly.has_f16
                ? reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(f16_buf_.cpu_ptr) + ly.f16_off)
                : nullptr;
            size_t n = static_cast<size_t>(e.numel());
            if (e.orig_dtype == 0) {
                if (dst_f32) {
                    f.read(reinterpret_cast<char*>(dst_f32), static_cast<std::streamsize>(ly.f32_sz));
                    if (dst_f16) {
                        for (size_t k = 0; k < n; ++k) dst_f16[k] = f32_to_f16_bits(dst_f32[k]);
                    }
                } else {
                    tmp.resize(static_cast<size_t>(e.file_nbytes));
                    f.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(e.file_nbytes));
                    const float* src = reinterpret_cast<const float*>(tmp.data());
                    for (size_t k = 0; k < n; ++k) dst_f16[k] = f32_to_f16_bits(src[k]);
                }
            } else if (e.orig_dtype == 1) {
                tmp.resize(static_cast<size_t>(e.file_nbytes));
                f.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(e.file_nbytes));
                const uint16_t* src = reinterpret_cast<const uint16_t*>(tmp.data());
                for (size_t k = 0; k < n; ++k) {
                    float v = bf16_bits_to_f32(src[k]);
                    if (dst_f32) dst_f32[k] = v;
                    if (dst_f16) dst_f16[k] = f32_to_f16_bits(v);
                }
            } else {
                tmp.resize(static_cast<size_t>(e.file_nbytes));
                f.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(e.file_nbytes));
                const uint16_t* src = reinterpret_cast<const uint16_t*>(tmp.data());
                for (size_t k = 0; k < n; ++k) {
                    if (dst_f32) dst_f32[k] = f16_bits_to_f32(src[k]);
                    if (dst_f16) dst_f16[k] = src[k];
                }
            }
            if (!f) throw std::runtime_error("Truncated tensor payload '" + e.name + "' in " + path);
            if (ly.has_f32) {
                e.slice_f32 = MetalSlice{f32_buf_.mtl_buf, dst_f32, ly.f32_off, ly.f32_sz};
            }
            if (ly.has_f16) {
                e.slice_f16 = MetalSlice{f16_buf_.mtl_buf, dst_f16, ly.f16_off, ly.f16_sz};
            }
        } else {
            uint8_t* dst = reinterpret_cast<uint8_t*>(raw_buf_.cpu_ptr) + ly.raw_off;
            f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(ly.raw_sz));
            if (!f) throw std::runtime_error("Truncated raw tensor payload '" + e.name + "' in " + path);
            e.slice_raw = MetalSlice{raw_buf_.mtl_buf, dst, ly.raw_off, ly.raw_sz};
        }
        tensor_order_.push_back(e.name);
        tensors_[e.name] = std::move(e);
    }
    slab_bytes_ = f32_buf_.bytes + f16_buf_.bytes + raw_buf_.bytes;
}

bool MetalWeightSlab::has(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

const MetalTensorView& MetalWeightSlab::get(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::runtime_error("Missing tensor in MetalWeightSlab: " + name);
    }
    return it->second;
}

// ============================================================================
// MetalContext
// ============================================================================

struct MetalContext::Impl {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLCommandBuffer> batch_cmd = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;

    id<MTLCommandBuffer> active_cmd(bool& created_temp) {
        if (batch_cmd) {
            created_temp = false;
            return batch_cmd;
        }
        created_temp = true;
        return [queue commandBuffer];
    }

    void end_compute_encoder() {
        if (enc) {
            [enc endEncoding];
            enc = nil;
        }
    }

    id<MTLComputeCommandEncoder> ensure_compute_encoder(id<MTLCommandBuffer> cmd) {
        if (batch_cmd) {
            if (!enc) enc = [batch_cmd computeCommandEncoder];
            return enc;
        }
        return [cmd computeCommandEncoder];
    }

    id<MTLComputePipelineState> get_pipeline(const std::string& name) {
        auto it = pipelines.find(name);
        if (it == pipelines.end()) {
            throw std::runtime_error("Unknown Metal kernel: " + name);
        }
        return it->second;
    }
};

MetalContext::MetalContext() : impl_(new Impl()) {
    @autoreleasepool {
        impl_->dev = shared_device();
        impl_->queue = [impl_->dev newCommandQueue];
        if (!impl_->queue) {
            throw std::runtime_error("Failed to create Metal command queue");
        }
    }
}

MetalContext::~MetalContext() {
    if (impl_) {
        @autoreleasepool {
            if (impl_->batch_cmd) {
                impl_->end_compute_encoder();
                [impl_->batch_cmd commit];
                [impl_->batch_cmd waitUntilCompleted];
                impl_->batch_cmd = nil;
            }
            impl_->pipelines.clear();
            impl_->queue = nil;
            impl_->dev = nil;
        }
        delete impl_;
        impl_ = nullptr;
    }
}

void MetalContext::register_source(const std::string& tag, const char* msl_source, bool exact_math) {
    @autoreleasepool {
        NSString* src = [NSString stringWithUTF8String:msl_source];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = exact_math ? MTLMathModeSafe : MTLMathModeFast;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = !exact_math;
#pragma clang diagnostic pop
        }
        NSError* err = nil;
        id<MTLLibrary> lib = [impl_->dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown compile error";
            throw std::runtime_error("Metal shader compile failed [" + tag + "]: " + msg);
        }
        for (NSString* fn_name in [lib functionNames]) {
            id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
            NSError* perr = nil;
            id<MTLComputePipelineState> pso = [impl_->dev newComputePipelineStateWithFunction:fn error:&perr];
            if (!pso) {
                std::string msg = perr ? [[perr localizedDescription] UTF8String] : "unknown PSO error";
                throw std::runtime_error("Metal PSO failed for " + std::string([fn_name UTF8String]) + ": " + msg);
            }
            impl_->pipelines[std::string([fn_name UTF8String])] = pso;
        }
    }
}

void MetalContext::begin_batch() {
    if (impl_->batch_cmd) return;
    @autoreleasepool {
        impl_->batch_cmd = [impl_->queue commandBuffer];
        impl_->enc = nil;
    }
}

void MetalContext::commit_and_wait() {
    if (!impl_->batch_cmd) return;
    @autoreleasepool {
        impl_->end_compute_encoder();
        id<MTLCommandBuffer> cmd = impl_->batch_cmd;
        impl_->batch_cmd = nil;
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] == MTLCommandBufferStatusError) {
            NSError* err = [cmd error];
            std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown GPU error";
            throw std::runtime_error("Metal command buffer failed: " + msg);
        }
    }
}

bool MetalContext::in_batch() const { return impl_->batch_cmd != nil; }

void MetalContext::fill_zero(const MetalSlice& dst, size_t nbytes) {
    if (nbytes == 0) return;
    @autoreleasepool {
        impl_->end_compute_encoder();
        bool temp = false;
        id<MTLCommandBuffer> cmd = impl_->active_cmd(temp);
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        [blit fillBuffer:(__bridge id<MTLBuffer>)dst.mtl_buf range:NSMakeRange(dst.offset, nbytes) value:0];
        [blit endEncoding];
        if (temp) {
            [cmd commit];
            [cmd waitUntilCompleted];
        }
    }
}

void MetalContext::copy(const MetalSlice& dst, const MetalSlice& src, size_t nbytes) {
    if (nbytes == 0) return;
    @autoreleasepool {
        impl_->end_compute_encoder();
        bool temp = false;
        id<MTLCommandBuffer> cmd = impl_->active_cmd(temp);
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        [blit copyFromBuffer:(__bridge id<MTLBuffer>)src.mtl_buf
                sourceOffset:src.offset
                    toBuffer:(__bridge id<MTLBuffer>)dst.mtl_buf
           destinationOffset:dst.offset
                        size:nbytes];
        [blit endEncoding];
        if (temp) {
            [cmd commit];
            [cmd waitUntilCompleted];
        }
    }
}

void MetalContext::dispatch_1d(const std::string& kernel_name,
                               size_t total_threads,
                               uint32_t tg_size,
                               const std::vector<Binding>& buffers,
                               const void* params,
                               size_t params_bytes,
                               uint32_t params_index) {
    if (total_threads == 0) return;
    @autoreleasepool {
        id<MTLComputePipelineState> pso = impl_->get_pipeline(kernel_name);
        bool temp = false;
        id<MTLCommandBuffer> cmd = impl_->active_cmd(temp);
        id<MTLComputeCommandEncoder> e = impl_->ensure_compute_encoder(cmd);
        [e setComputePipelineState:pso];
        for (const auto& b : buffers) {
            [e setBuffer:(__bridge id<MTLBuffer>)b.slice.mtl_buf offset:b.slice.offset atIndex:b.index];
        }
        if (params && params_bytes > 0) {
            [e setBytes:params length:params_bytes atIndex:params_index];
        }
        NSUInteger tgs = std::min<NSUInteger>(tg_size, [pso maxTotalThreadsPerThreadgroup]);
        [e dispatchThreads:MTLSizeMake(total_threads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
        if (temp) {
            [e endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
    }
}

void MetalContext::dispatch_grid(const std::string& kernel_name,
                                 uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                                 uint32_t tg_x, uint32_t tg_y, uint32_t tg_z,
                                 const std::vector<Binding>& buffers,
                                 const void* params,
                                 size_t params_bytes,
                                 uint32_t params_index) {
    if (grid_x == 0 || grid_y == 0 || grid_z == 0) return;
    @autoreleasepool {
        id<MTLComputePipelineState> pso = impl_->get_pipeline(kernel_name);
        bool temp = false;
        id<MTLCommandBuffer> cmd = impl_->active_cmd(temp);
        id<MTLComputeCommandEncoder> e = impl_->ensure_compute_encoder(cmd);
        [e setComputePipelineState:pso];
        for (const auto& b : buffers) {
            [e setBuffer:(__bridge id<MTLBuffer>)b.slice.mtl_buf offset:b.slice.offset atIndex:b.index];
        }
        if (params && params_bytes > 0) {
            [e setBytes:params length:params_bytes atIndex:params_index];
        }
        [e dispatchThreadgroups:MTLSizeMake(grid_x, grid_y, grid_z)
            threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, tg_z)];
        if (temp) {
            [e endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
    }
}

void MetalContext::gemm(bool transA, bool transB, int M, int N, int K,
                        const MetalSlice& A, const MetalSlice& B, const MetalSlice& C,
                        float alpha, float beta, bool use_f16) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    @autoreleasepool {
        impl_->end_compute_encoder();
        bool temp = false;
        id<MTLCommandBuffer> cmd = impl_->active_cmd(temp);

        MPSDataType in_dt = use_f16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
        size_t in_elem = use_f16 ? 2 : 4;
        int a_rows = transA ? K : M;
        int a_cols = transA ? M : K;
        int b_rows = transB ? N : K;
        int b_cols = transB ? K : N;

        MPSMatrixDescriptor* dA = [MPSMatrixDescriptor matrixDescriptorWithRows:a_rows
                                                                        columns:a_cols
                                                                       rowBytes:a_cols * in_elem
                                                                       dataType:in_dt];
        MPSMatrixDescriptor* dB = [MPSMatrixDescriptor matrixDescriptorWithRows:b_rows
                                                                        columns:b_cols
                                                                       rowBytes:b_cols * in_elem
                                                                       dataType:in_dt];
        MPSMatrixDescriptor* dC = [MPSMatrixDescriptor matrixDescriptorWithRows:M
                                                                        columns:N
                                                                       rowBytes:N * 4
                                                                       dataType:MPSDataTypeFloat32];
        MPSMatrix* mA = [[MPSMatrix alloc] initWithBuffer:(__bridge id<MTLBuffer>)A.mtl_buf offset:A.offset descriptor:dA];
        MPSMatrix* mB = [[MPSMatrix alloc] initWithBuffer:(__bridge id<MTLBuffer>)B.mtl_buf offset:B.offset descriptor:dB];
        MPSMatrix* mC = [[MPSMatrix alloc] initWithBuffer:(__bridge id<MTLBuffer>)C.mtl_buf offset:C.offset descriptor:dC];

        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc] initWithDevice:impl_->dev
                                                                        transposeLeft:transA
                                                                       transposeRight:transB
                                                                           resultRows:M
                                                                        resultColumns:N
                                                                      interiorColumns:K
                                                                                alpha:alpha
                                                                                 beta:beta];
        [mm encodeToCommandBuffer:cmd leftMatrix:mA rightMatrix:mB resultMatrix:mC];
        if (temp) {
            [cmd commit];
            [cmd waitUntilCompleted];
        }
    }
}

void MetalContext::gemm_nt(int M, int N, int K,
                           const MetalSlice& A, const MetalSlice& B, const MetalSlice& C,
                           float alpha, float beta, bool use_f16) {
    gemm(false, true, M, N, K, A, B, C, alpha, beta, use_f16);
}

void MetalContext::gemm_batched(int batch, bool transA, bool transB, int M, int N, int K,
                                const MetalSlice& A, size_t strideA_elems,
                                const MetalSlice& B, size_t strideB_elems,
                                const MetalSlice& C, size_t strideC_elems,
                                float alpha, float beta, bool use_f16) {
    if (batch <= 0 || M <= 0 || N <= 0 || K <= 0) return;
    size_t in_elem = use_f16 ? 2 : 4;
    for (int b = 0; b < batch; ++b) {
        MetalSlice a_b = A.subslice(static_cast<size_t>(b) * strideA_elems * in_elem, strideA_elems * in_elem);
        MetalSlice b_b = B.subslice(static_cast<size_t>(b) * strideB_elems * in_elem, strideB_elems * in_elem);
        MetalSlice c_b = C.subslice(static_cast<size_t>(b) * strideC_elems * 4, strideC_elems * 4);
        gemm(transA, transB, M, N, K, a_b, b_b, c_b, alpha, beta, use_f16);
    }
}

void MetalContext::cast_f32_to_f16(const MetalSlice& src_f32, const MetalSlice& dst_f16, size_t n) {
    struct { uint32_t n; } p{static_cast<uint32_t>(n)};
    dispatch_1d("cast_f32_to_f16", n, 256, {{src_f32, 0}, {dst_f16, 1}}, &p, sizeof(p), 2);
}

void MetalContext::add_bias_act_inplace(const MetalSlice& x, const MetalSlice* bias,
                                        int rows, int cols, int act_mode) {
    if (!bias && act_mode == 0) return;
    struct {
        uint32_t rows, cols;
        int32_t act_mode, has_bias;
    } p{static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), act_mode, bias ? 1 : 0};
    MetalSlice b_sl = bias ? *bias : x;
    dispatch_1d("add_bias_act_inplace_f32", static_cast<size_t>(rows) * cols, 256,
                {{x, 0}, {b_sl, 1}}, &p, sizeof(p), 2);
}

void MetalContext::layernorm(const MetalSlice& x, const MetalSlice* residual,
                             const MetalSlice& weight, const MetalSlice* bias,
                             const MetalSlice& out_norm, const MetalSlice* out_res,
                             int rows, int cols, float eps) {
    struct {
        uint32_t rows, cols;
        float eps;
        int32_t has_residual, write_res, has_bias;
    } p{static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), eps,
        residual ? 1 : 0, (residual && out_res) ? 1 : 0, bias ? 1 : 0};
    MetalSlice r_sl = residual ? *residual : x;
    MetalSlice b_sl = bias ? *bias : weight;
    MetalSlice or_sl = out_res ? *out_res : out_norm;
    dispatch_grid("layernorm_f32", static_cast<uint32_t>(rows), 1, 1, 256, 1, 1,
                  {{x, 0}, {r_sl, 1}, {weight, 2}, {b_sl, 3}, {out_norm, 4}, {or_sl, 5}},
                  &p, sizeof(p), 6);
}

void MetalContext::mean_pool_rows(const MetalSlice& x, const MetalSlice& out, int rows, int cols) {
    struct { uint32_t rows, cols; } p{static_cast<uint32_t>(rows), static_cast<uint32_t>(cols)};
    dispatch_1d("mean_pool_rows_f32", static_cast<size_t>(cols), 256, {{x, 0}, {out, 1}}, &p, sizeof(p), 2);
}

void MetalContext::linear(int M, int N, int K,
                          const MetalSlice& X_f32,
                          const MetalTensorView& W_tv,
                          const MetalSlice* bias_f32,
                          const MetalSlice& Y_f32,
                          PrecisionMode mode,
                          MetalArena& scratch,
                          int act_mode,
                          float beta) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    bool use_f16 = (mode == PrecisionMode::Fast && W_tv.slice_f16.valid());
    if (use_f16) {
        MetalArenaScope sc(scratch);
        MetalSlice X_f16 = scratch.alloc<uint16_t>(static_cast<size_t>(M) * K);
        cast_f32_to_f16(X_f32, X_f16, static_cast<size_t>(M) * K);
        gemm_nt(M, N, K, X_f16, W_tv.slice_f16, Y_f32, 1.0f, beta, true);
    } else {
        gemm_nt(M, N, K, X_f32, W_tv.slice_f32, Y_f32, 1.0f, beta, false);
    }
    if (bias_f32 || act_mode != 0) {
        add_bias_act_inplace(Y_f32, bias_f32, M, N, act_mode);
    }
}

std::string MetalContext::device_name() const {
    @autoreleasepool {
        return std::string([[impl_->dev name] UTF8String]);
    }
}

double MetalContext::recommended_max_vram_mb() const {
    return static_cast<double>([impl_->dev recommendedMaxWorkingSetSize]) / (1024.0 * 1024.0);
}

double MetalContext::current_allocated_mb() const {
    return static_cast<double>([impl_->dev currentAllocatedSize]) / (1024.0 * 1024.0);
}

MetalDeviceInfo query_metal_device() {
    MetalDeviceInfo info;
    @autoreleasepool {
        id<MTLDevice> dev = shared_device();
        info.name = std::string([[dev name] UTF8String]);
        info.recommended_max_mb = static_cast<double>([dev recommendedMaxWorkingSetSize]) / (1024.0 * 1024.0);
        info.current_alloc_mb = static_cast<double>([dev currentAllocatedSize]) / (1024.0 * 1024.0);
        info.has_unified_memory = [dev hasUnifiedMemory];
    }
    return info;
}

}  // namespace metal
}  // namespace vdna
