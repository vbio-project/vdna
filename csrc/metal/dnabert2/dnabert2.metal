#include <metal_stdlib>
using namespace metal;

inline float db2_gelu_exact_f32(float x) {
    float t = x * 0.70710678118654752440f;
    float s = (t >= 0.0f) ? 1.0f : -1.0f;
    float a = fabs(t);
    float u = 1.0f / (1.0f + 0.3275911f * a);
    float poly = u * (0.254829592f + u * (-0.284496736f + u * (1.421413741f + u * (-1.453152027f + u * 1.061405429f))));
    float e = s * (1.0f - poly * exp(-a * a));
    return 0.5f * x * (1.0f + e);
}

struct EmbParams {
    uint L;
    uint H;
    uint V;
    int has_tok_type;
};

kernel void db2_word_emb_lookup(
    device const int* token_ids [[buffer(0)]],
    device const float* word_emb [[buffer(1)]],
    device const float* tok_type_emb [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant EmbParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
    uint total = p.L * p.H;
    if (tid >= total) return;
    uint t = tid / p.H;
    uint c = tid % p.H;
    int id = token_ids[t];
    if (id < 0 || uint(id) >= p.V) id = 0;
    float v = word_emb[uint(id) * p.H + c];
    if (p.has_tok_type) v += tok_type_emb[c];
    out[tid] = v;
}

struct SplitQkvParams {
    uint L;
    uint nH;
    uint dh;
};

kernel void db2_split_qkv(
    device const float* qkv [[buffer(0)]],
    device float* Q [[buffer(1)]],
    device float* K [[buffer(2)]],
    device float* V [[buffer(3)]],
    constant SplitQkvParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
    uint H = p.nH * p.dh;
    uint total = p.L * H;
    if (tid >= total) return;
    uint t = tid / H;
    uint rem = tid % H;
    uint h = rem / p.dh;
    uint d = rem % p.dh;
    uint dst = (h * p.L + t) * p.dh + d;
    uint src = t * (3 * H);
    Q[dst] = qkv[src + rem];
    K[dst] = qkv[src + H + rem];
    V[dst] = qkv[src + 2 * H + rem];
}

struct AlibiSoftmaxParams {
    uint nH;
    uint L;
    float scale;
};

// One threadgroup (256 threads) per (h, i) row: scores[nH, L, L] -> softmax(scores * scale - slope[h] * |i - j|)
kernel void db2_alibi_softmax_inplace(
    device float* scores [[buffer(0)]],
    device const float* slopes [[buffer(1)]],
    constant AlibiSoftmaxParams& p [[buffer(2)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    if (gid >= p.nH * p.L) return;
    uint h = gid / p.L;
    int i = int(gid % p.L);
    float slope = slopes[h];
    device float* row = scores + gid * p.L;

    threadgroup float smem[256];

    float max_v = -1e30f;
    for (uint j = lid; j < p.L; j += tg_size) {
        float bias = -slope * float(abs(i - int(j)));
        float v = row[j] * p.scale + bias;
        row[j] = v;
        max_v = max(max_v, v);
    }
    smem[lid] = max_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (lid < s) smem[lid] = max(smem[lid], smem[lid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float row_max = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sum_e = 0.0f;
    for (uint j = lid; j < p.L; j += tg_size) {
        float e = exp(row[j] - row_max);
        row[j] = e;
        sum_e += e;
    }
    smem[lid] = sum_e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (lid < s) smem[lid] += smem[lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_sum = 1.0f / smem[0];
    for (uint j = lid; j < p.L; j += tg_size) {
        row[j] *= inv_sum;
    }
}

struct TransposeParams {
    uint N;
    uint H;
    uint D;
};

kernel void db2_hnd_to_nhd(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant TransposeParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    uint total = p.N * p.H * p.D;
    if (tid >= total) return;
    uint d = tid % p.D;
    uint tmp = tid / p.D;
    uint n = tmp % p.N;
    uint h = tmp / p.N;
    dst[(n * p.H + h) * p.D + d] = src[tid];
}

struct GegluParams {
    uint L;
    uint D;
};

kernel void db2_geglu_split(
    device const float* gated_both [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant GegluParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    uint total = p.L * p.D;
    if (tid >= total) return;
    uint t = tid / p.D;
    uint c = tid % p.D;
    uint base = t * (2 * p.D);
    out[tid] = db2_gelu_exact_f32(gated_both[base + c]) * gated_both[base + p.D + c];
}
