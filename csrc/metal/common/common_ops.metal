#include <metal_stdlib>
using namespace metal;

inline float gelu_exact_f32(float x) {
    // Abramowitz & Stegun 7.1.26 erf approximation (max err < 1.5e-7) since MSL lacks erf()
    float t = x * 0.70710678118654752440f;
    float s = (t >= 0.0f) ? 1.0f : -1.0f;
    float a = fabs(t);
    float u = 1.0f / (1.0f + 0.3275911f * a);
    float poly = u * (0.254829592f + u * (-0.284496736f + u * (1.421413741f + u * (-1.453152027f + u * 1.061405429f))));
    float e = s * (1.0f - poly * exp(-a * a));
    return 0.5f * x * (1.0f + e);
}

inline float gelu_tanh_f32(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanh(inner));
}

inline float quick_gelu_f32(float x) {
    return x / (1.0f + exp(-1.702f * x));
}

inline float softplus_f32(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

struct CastParams {
    uint n;
};

kernel void cast_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant CastParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid >= p.n) return;
    float v = clamp(src[tid], -65504.0f, 65504.0f);
    dst[tid] = half(v);
}

struct BiasActParams {
    uint rows;
    uint cols;
    int act_mode;  // 0=none, 1=relu, 2=gelu_exact, 3=gelu_tanh, 4=quick_gelu, 5=softplus
    int has_bias;
};

kernel void add_bias_act_inplace_f32(
    device float* x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant BiasActParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    uint total = p.rows * p.cols;
    if (tid >= total) return;
    float v = x[tid];
    if (p.has_bias) v += bias[tid % p.cols];
    if (p.act_mode == 1) v = max(v, 0.0f);
    else if (p.act_mode == 2) v = gelu_exact_f32(v);
    else if (p.act_mode == 3) v = gelu_tanh_f32(v);
    else if (p.act_mode == 4) v = quick_gelu_f32(v);
    else if (p.act_mode == 5) v = softplus_f32(v);
    x[tid] = v;
}

struct LayerNormParams {
    uint rows;
    uint cols;
    float eps;
    int has_residual;
    int write_res;
    int has_bias;
};

// One threadgroup (256 threads) per row
kernel void layernorm_f32(
    device const float* x [[buffer(0)]],
    device const float* residual [[buffer(1)]],
    device const float* weight [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out_norm [[buffer(4)]],
    device float* out_res [[buffer(5)]],
    constant LayerNormParams& p [[buffer(6)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    if (gid >= p.rows) return;
    uint base = gid * p.cols;

    threadgroup float smem[256];

    float sum = 0.0f;
    for (uint i = lid; i < p.cols; i += tg_size) {
        float v = x[base + i];
        if (p.has_residual) {
            v += residual[base + i];
            if (p.write_res) out_res[base + i] = v;
        }
        sum += v;
    }
    smem[lid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (lid < s) smem[lid] += smem[lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = smem[0] / float(p.cols);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float var = 0.0f;
    for (uint i = lid; i < p.cols; i += tg_size) {
        float v = (p.has_residual && p.write_res) ? out_res[base + i]
                  : (p.has_residual ? (x[base + i] + residual[base + i]) : x[base + i]);
        float d = v - mean;
        var += d * d;
    }
    smem[lid] = var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (lid < s) smem[lid] += smem[lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_std = rsqrt(smem[0] / float(p.cols) + p.eps);

    for (uint i = lid; i < p.cols; i += tg_size) {
        float v = (p.has_residual && p.write_res) ? out_res[base + i]
                  : (p.has_residual ? (x[base + i] + residual[base + i]) : x[base + i]);
        float n = (v - mean) * inv_std;
        float b = p.has_bias ? bias[i] : 0.0f;
        out_norm[base + i] = n * weight[i] + b;
    }
}

struct MeanPoolParams {
    uint rows;
    uint cols;
};

kernel void mean_pool_rows_f32(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant MeanPoolParams& p [[buffer(2)]],
    uint c [[thread_position_in_grid]]) {
    if (c >= p.cols) return;
    float sum = 0.0f;
    for (uint r = 0; r < p.rows; ++r) {
        sum += x[r * p.cols + c];
    }
    out[c] = sum / float(p.rows);
}
