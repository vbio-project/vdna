#pragma once
// Shared Ampere/Ada/Hopper/Blackwell (sm_80+) Tensor Core PTX primitives for vdna.
// Adapted from sokrypton/colabfold-cuda (af3/src/flash.cuh) & vbio-project/vprot:
//
//   "THE BEER-WARE LICENSE" (Revision 42):
//   Sergey Ovchinnikov <https://github.com/sokrypton> wrote this. As long as you
//   retain this notice you can do whatever you want with this stuff. If we meet
//   some day, and you think this stuff is worth it, you can buy me a beer in
//   return.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace vdna {
namespace ptx {

constexpr float kLog2E = 1.4426950408889634f;

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
    __half2 v = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
}

// mma.sync m16n8k16 BF16 operands, FP32 accumulate (sm_80+)
__device__ __forceinline__ void mma16816_f32_bf16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
    __trap();
#endif
}

// mma.sync m16n8k16 FP16 operands, FP32 accumulate (sm_80+)
__device__ __forceinline__ void mma16816_f32_f16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
    __trap();
#endif
}

// Async 16-byte global -> shared copy with zero-fill predication (sm_80+)
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool valid) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
#else
    *reinterpret_cast<uint4*>(dst) = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}

__device__ __forceinline__ void cp_commit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_wait() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void ldsm2(uint32_t* r, const void* p) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(a) : "memory");
}

__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}

__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}

// Conflict-free XOR swizzle for 16-, 32-, or 64-element (32B/64B/128B) bf16/f16 shared rows.
template <int NC>
__device__ __forceinline__ int stage_swizzle(int row, int col) {
    static_assert(NC == 16 || NC == 32 || NC == 64, "NC must be 16, 32, or 64");
    if constexpr (NC == 16) return row * 16 + (col ^ (((row >> 2) & 1) << 3));
    else if constexpr (NC == 32) return row * 32 + (col ^ (((row >> 1) & 3) << 3));
    else return row * 64 + (col ^ ((row & 7) << 3));
}

#if !defined(__CUDA_ARCH__)
#define VDNA_SM_SMEM 0
#elif __CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 870
#define VDNA_SM_SMEM (164 << 10)
#elif __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 1030
#define VDNA_SM_SMEM (228 << 10)
#else
#define VDNA_SM_SMEM (100 << 10)
#endif

constexpr int fit_blocks(int want, size_t smem) {
    const int seated =
        VDNA_SM_SMEM ? static_cast<int>(static_cast<size_t>(VDNA_SM_SMEM) / (smem + 1024)) : want;
    return seated < 1 ? 1 : (seated < want ? seated : want);
}

}  // namespace ptx
}  // namespace vdna
