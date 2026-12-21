#pragma once

#include "vmm_arena.cuh"

#include <cublas_v2.h>
#include <cublasLt.h>
#include <cufft.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace vdna {

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            throw std::runtime_error(std::string("CUDA error at ") +           \
                                     __FILE__ + ":" + std::to_string(__LINE__) + \
                                     ": " + cudaGetErrorString(err__));        \
        }                                                                      \
    } while (0)

#define CUBLAS_CHECK(call)                                                     \
    do {                                                                       \
        cublasStatus_t st__ = (call);                                          \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                   \
            throw std::runtime_error(std::string("cuBLAS error at ") +         \
                                     __FILE__ + ":" + std::to_string(__LINE__) + \
                                     ": code " + std::to_string(static_cast<int>(st__))); \
        }                                                                      \
    } while (0)

#define CUFFT_CHECK(call)                                                      \
    do {                                                                       \
        cufftResult st__ = (call);                                             \
        if (st__ != CUFFT_SUCCESS) {                                           \
            throw std::runtime_error(std::string("cuFFT error at ") +          \
                                     __FILE__ + ":" + std::to_string(__LINE__) + \
                                     ": code " + std::to_string(static_cast<int>(st__))); \
        }                                                                      \
    } while (0)

using DeviceArena = VmmArena;

struct ArenaScope {
    DeviceArena& arena;
    size_t saved;
    explicit ArenaScope(DeviceArena& a) : arena(a), saved(a.used()) {}
    ~ArenaScope() noexcept {
        if (saved <= arena.capacity()) {
            arena.set_used(saved);
        }
    }
    ArenaScope(const ArenaScope&) = delete;
    ArenaScope& operator=(const ArenaScope&) = delete;
    ArenaScope(ArenaScope&&) = delete;
    ArenaScope& operator=(ArenaScope&&) = delete;
};

struct StreamCaptureGuard {
    cudaStream_t stream;
    VmmArena* arena = nullptr;
    bool active = false;
    explicit StreamCaptureGuard(cudaStream_t s, VmmArena* a = nullptr) : stream(s), arena(a) {
        if (arena) arena->set_capturing(true);
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        active = true;
    }
    StreamCaptureGuard(const StreamCaptureGuard&) = delete;
    StreamCaptureGuard& operator=(const StreamCaptureGuard&) = delete;
    void end(cudaGraph_t* out_graph) {
        if (active) {
            active = false;
            cudaError_t err = cudaStreamEndCapture(stream, out_graph);
            if (arena) arena->set_capturing(false);
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("cudaStreamEndCapture failed: ") +
                                         cudaGetErrorString(err));
            }
        }
    }
    ~StreamCaptureGuard() noexcept {
        if (active) {
            cudaGraph_t discarded = nullptr;
            cudaStreamEndCapture(stream, &discarded);
            if (discarded) cudaGraphDestroy(discarded);
            if (arena) arena->set_capturing(false);
        }
    }
};

inline int get_device_sm(int device = -1) {
    if (device < 0) CUDA_CHECK(cudaGetDevice(&device));
    int major = 0, minor = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
    return major * 10 + minor;
}

inline std::string get_device_name(int device = -1) {
    if (device < 0) CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    return std::string(prop.name);
}

}  // namespace vdna
