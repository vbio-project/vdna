#pragma once

#include "cuda_utils.cuh"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace vdna {

// Self-describing multi-dtype binary weight slab ("CUDW" v2, also reads v1):
//   [4B magic "CUDW"][u32 version (1 or 2)][u32 num_tensors][u32 meta_json_bytes (v2) or reserved (v1)]
//   If version == 2 and meta_json_bytes > 0:
//     [meta_json_bytes UTF-8 JSON config]
//   Repeat num_tensors times:
//     [u32 name_len][name bytes][u32 ndim][i64 shape[ndim]][u32 dtype][u64 offset_bytes][u64 nbytes]
//     dtype: 0=f32, 1=bf16, 2=f16, 3=i32, 4=i64, 5=fp8_e4m3
//   [u64 data_offset]
//   [raw 256B-aligned data slab]

enum class DType : uint32_t {
    F32 = 0,
    BF16 = 1,
    F16 = 2,
    I32 = 3,
    I64 = 4,
    FP8_E4M3 = 5,
};

inline const char* dtype_name(DType dt) {
    switch (dt) {
        case DType::F32: return "f32";
        case DType::BF16: return "bf16";
        case DType::F16: return "f16";
        case DType::I32: return "i32";
        case DType::I64: return "i64";
        case DType::FP8_E4M3: return "fp8_e4m3";
    }
    return "unknown";
}

struct TensorView {
    std::string name;
    std::vector<int64_t> shape;
    DType dtype = DType::F32;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    void* d_ptr = nullptr;

    int64_t numel() const {
        int64_t n = 1;
        for (auto s : shape) n *= s;
        return n;
    }

    const float* f32() const {
        if (dtype != DType::F32) {
            throw std::runtime_error("Tensor '" + name + "' is " + dtype_name(dtype) + ", expected f32");
        }
        return reinterpret_cast<const float*>(d_ptr);
    }

    const __nv_bfloat16* bf16() const {
        if (dtype != DType::BF16) {
            throw std::runtime_error("Tensor '" + name + "' is " + dtype_name(dtype) + ", expected bf16");
        }
        return reinterpret_cast<const __nv_bfloat16*>(d_ptr);
    }

    const __nv_fp8_e4m3* fp8() const {
        if (dtype != DType::FP8_E4M3) {
            throw std::runtime_error("Tensor '" + name + "' is " + dtype_name(dtype) + ", expected fp8_e4m3");
        }
        return reinterpret_cast<const __nv_fp8_e4m3*>(d_ptr);
    }

    const int32_t* i32() const {
        if (dtype != DType::I32) {
            throw std::runtime_error("Tensor '" + name + "' is " + dtype_name(dtype) + ", expected i32");
        }
        return reinterpret_cast<const int32_t*>(d_ptr);
    }

    const int64_t* i64() const {
        if (dtype != DType::I64) {
            throw std::runtime_error("Tensor '" + name + "' is " + dtype_name(dtype) + ", expected i64");
        }
        return reinterpret_cast<const int64_t*>(d_ptr);
    }
};

class WeightSlab {
public:
    WeightSlab() = default;
    ~WeightSlab() { release(); }

    WeightSlab(const WeightSlab&) = delete;
    WeightSlab& operator=(const WeightSlab&) = delete;

    void release() {
        if (d_slab_) {
            cudaFree(d_slab_);
            d_slab_ = nullptr;
        }
        slab_bytes_ = 0;
        version_ = 0;
        meta_json_.clear();
        tensors_.clear();
        tensor_order_.clear();
    }

    // Parse header and metadata without allocating GPU memory (useful for `vdna info`).
    void inspect_header(const std::string& path) {
        release();
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("Failed to open weight pack: " + path);
        uint64_t data_offset = 0;
        uint64_t max_end = 0;
        std::vector<TensorView> entries;
        parse_header_stream(f, path, entries, data_offset, max_end);
        slab_bytes_ = max_end;
        for (auto& e : entries) {
            tensor_order_.push_back(e.name);
            tensors_[e.name] = std::move(e);
        }
    }

    // Stream weights from disk into a single contiguous GPU slab (64 MiB host staging buffer).
    void load(const std::string& path, cudaStream_t stream = nullptr) {
        release();
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("Failed to open weight pack: " + path);
        uint64_t data_offset = 0;
        uint64_t max_end = 0;
        std::vector<TensorView> entries;
        parse_header_stream(f, path, entries, data_offset, max_end);

        slab_bytes_ = max_end;
        CUDA_CHECK(cudaMalloc(&d_slab_, slab_bytes_));

        f.seekg(static_cast<std::streamoff>(data_offset), std::ios::beg);
        constexpr size_t kChunkBytes = 64ULL << 20;  // 64 MiB streaming staging buffer
        size_t buf_sz = std::min<size_t>(kChunkBytes, static_cast<size_t>(slab_bytes_));
        void* h_stage = nullptr;
        bool pinned = (cudaMallocHost(&h_stage, buf_sz) == cudaSuccess);
        std::vector<uint8_t> fallback_buf;
        if (!pinned) {
            cudaGetLastError();  // clear sticky error from failed pinned alloc
            fallback_buf.resize(buf_sz);
            h_stage = fallback_buf.data();
        }

        uint64_t copied = 0;
        auto* d_base = static_cast<uint8_t*>(d_slab_);
        while (copied < slab_bytes_) {
            size_t to_read = std::min<size_t>(buf_sz, static_cast<size_t>(slab_bytes_ - copied));
            f.read(reinterpret_cast<char*>(h_stage), static_cast<std::streamsize>(to_read));
            if (!f) {
                if (pinned) cudaFreeHost(h_stage);
                release();
                throw std::runtime_error("Truncated weight pack data in: " + path);
            }
            if (stream) {
                CUDA_CHECK(cudaMemcpyAsync(d_base + copied, h_stage, to_read, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
            } else {
                CUDA_CHECK(cudaMemcpy(d_base + copied, h_stage, to_read, cudaMemcpyHostToDevice));
            }
            copied += to_read;
        }
        if (pinned) cudaFreeHost(h_stage);

        for (auto& e : entries) {
            e.d_ptr = d_base + e.offset;
            tensor_order_.push_back(e.name);
            tensors_[e.name] = std::move(e);
        }
    }

    // Load only tensors matching `keep(name)` into a compact contiguous GPU slab
    // (used by multi-GPU pipeline parallelism so each GPU only allocates its own layer shard).
    void load_filtered(const std::string& path,
                       const std::function<bool(const std::string&)>& keep,
                       cudaStream_t stream = nullptr) {
        release();
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("Failed to open weight pack: " + path);
        uint64_t data_offset = 0;
        uint64_t max_end = 0;
        std::vector<TensorView> all_entries;
        parse_header_stream(f, path, all_entries, data_offset, max_end);

        struct ShardItem {
            TensorView tv;
            uint64_t file_offset = 0;
            uint64_t local_offset = 0;
        };
        std::vector<ShardItem> kept;
        uint64_t cur_off = 0;
        for (auto& e : all_entries) {
            if (!keep(e.name)) continue;
            uint64_t aligned = (cur_off + 255ULL) & ~255ULL;
            ShardItem item;
            item.file_offset = e.offset;
            item.local_offset = aligned;
            item.tv = std::move(e);
            item.tv.offset = aligned;
            cur_off = aligned + item.tv.nbytes;
            kept.push_back(std::move(item));
        }

        slab_bytes_ = cur_off;
        if (slab_bytes_ == 0) return;
        CUDA_CHECK(cudaMalloc(&d_slab_, slab_bytes_));

        constexpr size_t kChunkBytes = 64ULL << 20;
        size_t max_t = 0;
        for (const auto& item : kept) {
            max_t = std::max<size_t>(max_t, static_cast<size_t>(item.tv.nbytes));
        }
        size_t buf_sz = std::min<size_t>(kChunkBytes, std::max<size_t>(max_t, 1ULL << 20));
        void* h_stage = nullptr;
        bool pinned = (cudaMallocHost(&h_stage, buf_sz) == cudaSuccess);
        std::vector<uint8_t> fallback_buf;
        if (!pinned) {
            cudaGetLastError();
            fallback_buf.resize(buf_sz);
            h_stage = fallback_buf.data();
        }

        auto* d_base = static_cast<uint8_t*>(d_slab_);
        for (auto& item : kept) {
            f.seekg(static_cast<std::streamoff>(data_offset + item.file_offset), std::ios::beg);
            uint64_t rem = item.tv.nbytes;
            uint64_t pos = 0;
            while (rem > 0) {
                size_t to_read = std::min<size_t>(buf_sz, static_cast<size_t>(rem));
                f.read(reinterpret_cast<char*>(h_stage), static_cast<std::streamsize>(to_read));
                if (!f) {
                    if (pinned) cudaFreeHost(h_stage);
                    release();
                    throw std::runtime_error("Truncated weight pack data in: " + path);
                }
                if (stream) {
                    CUDA_CHECK(cudaMemcpyAsync(d_base + item.local_offset + pos, h_stage, to_read,
                                               cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                } else {
                    CUDA_CHECK(cudaMemcpy(d_base + item.local_offset + pos, h_stage, to_read,
                                          cudaMemcpyHostToDevice));
                }
                pos += to_read;
                rem -= to_read;
            }
            item.tv.d_ptr = d_base + item.local_offset;
            tensor_order_.push_back(item.tv.name);
            tensors_[item.tv.name] = std::move(item.tv);
        }
        if (pinned) cudaFreeHost(h_stage);
    }

    bool has(const std::string& name) const {
        return tensors_.find(name) != tensors_.end();
    }

    const TensorView& get(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) {
            throw std::runtime_error("Missing tensor in weight slab: " + name);
        }
        return it->second;
    }

    const float* f32(const std::string& name) const { return get(name).f32(); }
    const __nv_bfloat16* bf16(const std::string& name) const { return get(name).bf16(); }
    const __nv_fp8_e4m3* fp8(const std::string& name) const { return get(name).fp8(); }
    const int64_t* i64(const std::string& name) const { return get(name).i64(); }

    const std::string& meta_json() const { return meta_json_; }
    uint32_t version() const { return version_; }
    uint64_t total_bytes() const { return slab_bytes_; }
    size_t num_tensors() const { return tensors_.size(); }
    const std::vector<std::string>& tensor_names() const { return tensor_order_; }

private:
    void parse_header_stream(std::ifstream& f,
                             const std::string& path,
                             std::vector<TensorView>& entries,
                             uint64_t& data_offset,
                             uint64_t& max_end) {
        std::streamoff file_size_off = f.tellg();
        if (file_size_off < 24) {
            throw std::runtime_error("Weight pack too small or unreadable: " + path);
        }
        uint64_t file_size = static_cast<uint64_t>(file_size_off);
        f.seekg(0, std::ios::beg);

        char magic[4];
        f.read(magic, 4);
        if (!f || std::string(magic, 4) != "CUDW") {
            throw std::runtime_error("Invalid weight pack magic in: " + path);
        }
        uint32_t version = 0, num_tensors = 0, meta_len = 0;
        f.read(reinterpret_cast<char*>(&version), 4);
        f.read(reinterpret_cast<char*>(&num_tensors), 4);
        f.read(reinterpret_cast<char*>(&meta_len), 4);
        if (!f || (version != 1 && version != 2) || num_tensors > 1000000u) {
            throw std::runtime_error("Unsupported or invalid CUDW header in: " + path);
        }
        version_ = version;
        if (version == 2 && meta_len > 0) {
            if (meta_len > (16u << 20)) {
                throw std::runtime_error("CUDW metadata JSON exceeds 16 MiB limit in: " + path);
            }
            meta_json_.resize(meta_len);
            f.read(meta_json_.data(), meta_len);
            if (!f) throw std::runtime_error("Truncated CUDW metadata in: " + path);
        }

        entries.resize(num_tensors);
        max_end = 0;
        for (uint32_t i = 0; i < num_tensors; ++i) {
            uint32_t name_len = 0;
            f.read(reinterpret_cast<char*>(&name_len), 4);
            if (!f || name_len > 4096u) {
                throw std::runtime_error("Invalid tensor name length in: " + path);
            }
            entries[i].name.resize(name_len);
            f.read(entries[i].name.data(), name_len);
            uint32_t ndim = 0;
            f.read(reinterpret_cast<char*>(&ndim), 4);
            if (!f || ndim > 16u) {
                throw std::runtime_error("Invalid tensor ndim in: " + path);
            }
            entries[i].shape.resize(ndim);
            if (ndim > 0) {
                f.read(reinterpret_cast<char*>(entries[i].shape.data()),
                       static_cast<std::streamsize>(static_cast<size_t>(ndim) * sizeof(int64_t)));
            }
            uint32_t raw_dtype = 0;
            f.read(reinterpret_cast<char*>(&raw_dtype), 4);
            if (!f || raw_dtype > static_cast<uint32_t>(DType::FP8_E4M3)) {
                throw std::runtime_error("Unsupported tensor dtype in: " + path);
            }
            entries[i].dtype = static_cast<DType>(raw_dtype);
            f.read(reinterpret_cast<char*>(&entries[i].offset), 8);
            f.read(reinterpret_cast<char*>(&entries[i].nbytes), 8);
            if (!f || entries[i].offset > file_size ||
                entries[i].nbytes > file_size - entries[i].offset) {
                throw std::runtime_error("Tensor offset/size out of bounds in: " + path);
            }
            uint64_t end = entries[i].offset + entries[i].nbytes;
            if (end > max_end) max_end = end;
        }

        data_offset = 0;
        f.read(reinterpret_cast<char*>(&data_offset), 8);
        if (!f || max_end == 0 || data_offset > file_size || max_end > file_size - data_offset) {
            throw std::runtime_error("Invalid weight pack data slab bounds in: " + path);
        }
    }

    void* d_slab_ = nullptr;
    uint64_t slab_bytes_ = 0;
    uint32_t version_ = 0;
    std::string meta_json_;
    std::vector<std::string> tensor_order_;
    std::unordered_map<std::string, TensorView> tensors_;
};

}  // namespace vdna
