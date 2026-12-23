#include <metal_stdlib>
using namespace metal;

inline float enf_quick_gelu(float x) {
    return x / (1.0f + exp(-1.702f * x));
}

inline float enf_gelu_tanh(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    return 0.5f * x * (1.0f + tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
}

struct StemParams {
    uint L_bp;
};

kernel void dna_stem_im2col_k15_f32(
    device const uchar* seq [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant StemParams& p [[buffer(2)]],
    uint t [[thread_position_in_grid]]) {
    if (t >= p.L_bp) return;
    device float* row = out + uint64_t(t) * 64;
    for (int k = 0; k < 15; ++k) {
        int src = int(t) + k - 7;
        float a = 0.0f, c = 0.0f, g = 0.0f, tt = 0.0f;
        if (src >= 0 && uint(src) < p.L_bp) {
            uchar ch = seq[src];
            if (ch == 'A' || ch == 'a') a = 1.0f;
            else if (ch == 'C' || ch == 'c') c = 1.0f;
            else if (ch == 'G' || ch == 'g') g = 1.0f;
            else if (ch == 'T' || ch == 't') tt = 1.0f;
            else if (ch == '.') { a = 0.25f; c = 0.25f; g = 0.25f; tt = 0.25f; }
        }
        row[k * 4 + 0] = a;
        row[k * 4 + 1] = c;
        row[k * 4 + 2] = g;
        row[k * 4 + 3] = tt;
    }
    row[60] = 0.0f; row[61] = 0.0f; row[62] = 0.0f; row[63] = 0.0f;
}

struct BnActPadParams {
    uint L;
    uint C;
    uint pad;
    int act_type;  // 0=quick_gelu (Enformer), 1=gelu_tanh (Borzoi)
};

kernel void bn_act_padded_f32(
    device const float* x [[buffer(0)]],
    device const float* bn_scale [[buffer(1)]],
    device const float* bn_shift [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant BnActPadParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
    uint L_tot = p.L + 2 * p.pad;
    uint total = L_tot * p.C;
    if (tid >= total) return;
    uint row = tid / p.C;
    uint c = tid % p.C;
    int src = int(row) - int(p.pad);
    if (src < 0 || uint(src) >= p.L) {
        out[tid] = 0.0f;
        return;
    }
    float u = x[uint64_t(src) * p.C + c] * bn_scale[c] + bn_shift[c];
    out[tid] = (p.act_type == 0) ? enf_quick_gelu(u) : enf_gelu_tanh(u);
}

struct AttnPoolParams {
    uint L_in;
    uint L_out;
    uint C;
};

kernel void attnpool1d_2x_f32(
    device const float* x [[buffer(0)]],
    device const float* logits [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant AttnPoolParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    uint total = p.L_out * p.C;
    if (tid >= total) return;
    uint t = tid / p.C;
    uint c = tid % p.C;
    uint p0 = 2 * t;
    uint p1 = p0 + 1;
    uint64_t i0 = uint64_t(p0) * p.C + c;
    if (p1 >= p.L_in) {
        y[tid] = x[i0];
        return;
    }
    uint64_t i1 = uint64_t(p1) * p.C + c;
    float l0 = logits[i0], l1 = logits[i1];
    float m = max(l0, l1);
    float e0 = exp(l0 - m), e1 = exp(l1 - m);
    y[tid] = (e0 * x[i0] + e1 * x[i1]) / (e0 + e1);
}

struct MaxPoolParams {
    uint L_out;
    uint C;
};

kernel void maxpool1d_2x_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant MaxPoolParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    uint total = p.L_out * p.C;
    if (tid >= total) return;
    uint t = tid / p.C;
    uint c = tid % p.C;
    y[tid] = max(x[uint64_t(2 * t) * p.C + c], x[uint64_t(2 * t + 1) * p.C + c]);
}

struct UpsampleSkipParams {
    uint L_out;
    uint C;
};

kernel void unet_upsample2x_skip_add_f32(
    device const float* x_low [[buffer(0)]],
    device const float* skip [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant UpsampleSkipParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    uint total = p.L_out * p.C;
    if (tid >= total) return;
    uint t = tid / p.C;
    uint c = tid % p.C;
    y[tid] = x_low[uint64_t(t >> 1) * p.C + c] + skip[tid];
}

struct DwConv3Params {
    uint L;
    uint C;
};

kernel void depthwise_conv1d_k3_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant DwConv3Params& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    uint total = p.L * p.C;
    if (tid >= total) return;
    uint t = tid / p.C;
    uint c = tid % p.C;
    device const float* wc = weight + c * 3;
    float acc = wc[1] * x[tid];
    if (t > 0) acc += wc[0] * x[tid - p.C];
    if (t + 1 < p.L) acc += wc[2] * x[tid + p.C];
    y[tid] = acc;
}

struct RelPosQParams {
    uint L;
    uint H;
    uint d_qk;
    float scale;
};

kernel void prep_relpos_q_f32(
    device const float* Q [[buffer(0)]],
    device const float* r_content [[buffer(1)]],
    device const float* r_pos [[buffer(2)]],
    device float* Q_c [[buffer(3)]],
    device float* Q_p [[buffer(4)]],
    constant RelPosQParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
    uint total = p.L * p.H * p.d_qk;
    if (tid >= total) return;
    uint d = tid % p.d_qk;
    uint tmp = tid / p.d_qk;
    uint h = tmp % p.H;
    uint i = tmp / p.H;
    float qv = Q[tid] * p.scale;
    uint bidx = h * p.d_qk + d;
    uint64_t dst = (uint64_t(h) * p.L + i) * p.d_qk + d;
    Q_c[dst] = qv + r_content[bidx];
    Q_p[dst] = qv + r_pos[bidx];
}

struct TrParams {
    uint N;
    uint H;
    uint D;
};

kernel void transpose_nhd_to_hnd_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant TrParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    uint total = p.N * p.H * p.D;
    if (tid >= total) return;
    uint d = tid % p.D;
    uint tmp = tid / p.D;
    uint h = tmp % p.H;
    uint n = tmp / p.H;
    dst[(uint64_t(h) * p.N + n) * p.D + d] = src[tid];
}

kernel void transpose_hnd_to_nhd_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant TrParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    uint total = p.N * p.H * p.D;
    if (tid >= total) return;
    uint d = tid % p.D;
    uint tmp = tid / p.D;
    uint n = tmp % p.N;
    uint h = tmp / p.N;
    dst[(uint64_t(n) * p.H + h) * p.D + d] = src[tid];
}

struct RelShiftParams {
    uint H;
    uint L;
};

kernel void fused_relshift_softmax_f32(
    device const float* content_logits [[buffer(0)]],
    device const float* rel_logits_raw [[buffer(1)]],
    device float* attn_out [[buffer(2)]],
    constant RelShiftParams& p [[buffer(3)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]) {
    if (gid >= p.H * p.L) return;
    uint i = gid % p.L;
    uint rel_stride = 2 * p.L - 1;
    uint rel_base = (p.L - 1) - i;

    device const float* c_row = content_logits + uint64_t(gid) * p.L;
    device const float* r_row = rel_logits_raw + uint64_t(gid) * rel_stride;
    device float* a_row = attn_out + uint64_t(gid) * p.L;

    threadgroup float smem[256];

    float max_v = -1e30f;
    for (uint j = lid; j < p.L; j += tg_size) {
        max_v = max(max_v, c_row[j] + r_row[rel_base + j]);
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
        sum_e += exp((c_row[j] + r_row[rel_base + j]) - row_max);
    }
    smem[lid] = sum_e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (lid < s) smem[lid] += smem[lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_sum = 1.0f / smem[0];
    for (uint j = lid; j < p.L; j += tg_size) {
        a_row[j] = exp((c_row[j] + r_row[rel_base + j]) - row_max) * inv_sum;
    }
}
