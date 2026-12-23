#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Helpers: exact FP32 erf (Abramowitz & Stegun 7.1.26, max err < 1.5e-7) &
//          OCP FP8 E4M3FN decode
// ============================================================================

inline float erf_approx_f32(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = ((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f;
    float y = 1.0f - poly * t * exp(-ax * ax);
    return sign * y;
}

inline float gelu_exact_f32(float x) {
    return 0.5f * x * (1.0f + erf_approx_f32(x * 0.70710678118654752440f));
}

inline float decode_fp8_e4m3fn(uchar b) {
    uint sign = (b >> 7) & 1u;
    uint exp_bits = (b >> 3) & 0xFu;
    uint mant = b & 0x7u;
    float val;
    if (exp_bits == 0u) {
        // Subnormal: mant * 2^-9
        val = float(mant) * 0.001953125f;
    } else if (exp_bits == 15u && mant == 7u) {
        val = NAN;
    } else {
        // Normal: (1 + mant / 8) * 2^(exp_bits - 7)
        val = ldexp(1.0f + float(mant) * 0.125f, int(exp_bits) - 7);
    }
    return sign ? -val : val;
}

// ============================================================================
// 1. Embedding & Token-Table Lookup
// ============================================================================

struct EmbedParams {
    uint L;
    uint D;
    uint V;
};

kernel void evo2_embed_lookup_f32(
    device const int* token_ids [[buffer(0)]],
    device const float* table   [[buffer(1)]],
    device float* out           [[buffer(2)]],
    constant EmbedParams& p     [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint total = p.L * p.D;
    if (gid >= total) return;
    uint t = gid / p.D;
    uint d = gid % p.D;
    int tok = token_ids[t];
    if (tok < 0 || uint(tok) >= p.V) tok = 0;
    out[gid] = table[ulong(tok) * p.D + d];
}

// ============================================================================
// 2. Overflow-Free Max-Scaled Evo2RMSNorm (+ Optional Fused Residual Add)
//    y = weight * (s / (||s||_2 * H^-0.5 + eps))
//    Uses max-scaling so residuals up to 1e38 NEVER overflow FP32 sum-of-squares!
// ============================================================================

struct RmsNormParams {
    uint L;
    uint H;
    float eps;
    int has_residual;
    int write_res;
};

kernel void evo2_rmsnorm_f32(
    device const float* x        [[buffer(0)]],
    device const float* residual [[buffer(1)]],
    device const float* weight   [[buffer(2)]],
    device float* out_norm       [[buffer(3)]],
    device float* out_res        [[buffer(4)]],
    constant RmsNormParams& p    [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]]) {
    if (row >= p.L) return;
    ulong base = ulong(row) * p.H;

    // Pass 1: fused residual add + max absolute value
    float local_max = 0.0f;
    for (uint i = tid; i < p.H; i += tgs) {
        float v = x[base + i];
        if (p.has_residual != 0) {
            v += residual[base + i];
            if (p.write_res != 0) out_res[base + i] = v;
        }
        local_max = fmax(local_max, fabs(v));
    }

    threadgroup float smem[256];
    smem[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tgs >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] = fmax(smem[tid], smem[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float row_max = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: sum of squares of (v / row_max), strictly bounded in [0, H]
    float local_sq = 0.0f;
    if (row_max > 0.0f) {
        float inv_m = 1.0f / row_max;
        for (uint i = tid; i < p.H; i += tgs) {
            float v = (p.has_residual != 0 && p.write_res != 0)
                          ? out_res[base + i]
                          : (p.has_residual != 0 ? (x[base + i] + residual[base + i]) : x[base + i]);
            float s = v * inv_m;
            local_sq += s * s;
        }
    }

    smem[tid] = local_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tgs >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Compute scaled normalization:
    //   v / (row_max * sqrt(sum_sq / H) + eps) = (v / row_max) / (sqrt(sum_sq / H) + eps / row_max)
    // Keeping (v / row_max) O(1) avoids precision loss or overflow even at 1e19+!
    float inv_m = (row_max > 0.0f) ? (1.0f / row_max) : 0.0f;
    float scaled_denom = (row_max > 0.0f)
                             ? (sqrt(smem[0] / float(p.H)) + p.eps * inv_m)
                             : 1.0f;
    float inv_scaled_denom = 1.0f / scaled_denom;

    for (uint i = tid; i < p.H; i += tgs) {
        float v = (p.has_residual != 0 && p.write_res != 0)
                      ? out_res[base + i]
                      : (p.has_residual != 0 ? (x[base + i] + residual[base + i]) : x[base + i]);
        float norm_v = (row_max > 0.0f) ? ((v * inv_m) * inv_scaled_denom) : 0.0f;
        out_norm[base + i] = norm_v * weight[i];
    }
}

// ============================================================================
// 3. Overflow-Safe Row-Scaled FP32 -> FP16 Cast + Unscale/Bias Epilogue
//    Ensures MPS FP16 GEMMs NEVER overflow even on Evo 2 spike activations!
// ============================================================================

struct RowScaleParams {
    uint rows;
    uint cols;
};

kernel void evo2_row_scale_f32_to_f16(
    device const float* src    [[buffer(0)]],
    device half* dst_f16       [[buffer(1)]],
    device float* row_scales   [[buffer(2)]],
    constant RowScaleParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]]) {
    if (row >= p.rows) return;
    ulong base = ulong(row) * p.cols;
    float local_max = 0.0f;
    for (uint i = tid; i < p.cols; i += tgs) {
        local_max = fmax(local_max, fabs(src[base + i]));
    }
    threadgroup float smem[256];
    smem[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tgs >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] = fmax(smem[tid], smem[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float m = smem[0];
    float sc = (m > 32768.0f) ? (m / 32768.0f) : 1.0f;
    if (tid == 0) row_scales[row] = sc;
    float inv_sc = 1.0f / sc;
    for (uint i = tid; i < p.cols; i += tgs) {
        dst_f16[base + i] = half(src[base + i] * inv_sc);
    }
}

struct UnscaleBiasParams {
    uint rows;
    uint cols;
    int has_bias;
};

kernel void evo2_unscale_bias_f32(
    device float* y              [[buffer(0)]],
    device const float* scales   [[buffer(1)]],
    device const float* bias     [[buffer(2)]],
    constant UnscaleBiasParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint total = p.rows * p.cols;
    if (gid >= total) return;
    uint r = gid / p.cols;
    uint c = gid % p.cols;
    float v = y[gid] * scales[r];
    if (p.has_bias != 0) v += bias[c];
    y[gid] = v;
}

// ============================================================================
// 4. MLP Gate (Layer 0: exact GELU * z2; Layer 1+: z1 * z2) & Residual Add
// ============================================================================

struct MlpGateParams {
    uint n;
    int use_gelu;
};

kernel void evo2_mlp_gate_inplace_f32(
    device float* z1         [[buffer(0)]],
    device const float* z2   [[buffer(1)]],
    constant MlpGateParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n) return;
    float a = z1[gid];
    if (p.use_gelu != 0) a = gelu_exact_f32(a);
    z1[gid] = a * z2[gid];
}

struct AddParams {
    uint n;
};

kernel void evo2_residual_add_inplace_f32(
    device float* x          [[buffer(0)]],
    device const float* d    [[buffer(1)]],
    constant AddParams& p    [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < p.n) x[gid] += d[gid];
}

// ============================================================================
// 5. FP8 E4M3FN Dequant (Prefill) & Fused M=1 FP8 GEMV (Decode)
// ============================================================================

struct Fp8DequantParams {
    uint n;
};

kernel void evo2_fp8_dequant_to_f16(
    device const uchar* src      [[buffer(0)]],
    device half* dst             [[buffer(1)]],
    constant Fp8DequantParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n) return;
    // Every OCP E4M3FN value is 100% exactly representable in FP16 (no underflow from w_scale!)
    dst[gid] = half(decode_fp8_e4m3fn(src[gid]));
}

kernel void evo2_fp8_dequant_to_f32(
    device const uchar* src      [[buffer(0)]],
    device const float* w_scale  [[buffer(1)]],
    device float* dst            [[buffer(2)]],
    constant Fp8DequantParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n) return;
    dst[gid] = decode_fp8_e4m3fn(src[gid]) * w_scale[0];
}

struct Fp8GemvParams {
    uint N;
    uint K;
};

// One threadgroup (128 threads = 4 simdgroups) computes 4 output rows
kernel void evo2_fp8_gemv_f32(
    device const float* x       [[buffer(0)]],
    device const uchar* W_fp8   [[buffer(1)]],
    device const float* w_scale [[buffer(2)]],
    device float* y             [[buffer(3)]],
    constant Fp8GemvParams& p   [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    uint n = tg_id * 4u + simd_id;
    if (n >= p.N) return;
    ulong row_off = ulong(n) * p.K;
    float acc = 0.0f;
    for (uint k = lane; k < p.K; k += 32u) {
        acc += decode_fp8_e4m3fn(W_fp8[row_off + k]) * x[k];
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        y[n] = acc * w_scale[0];
    }
}

// ============================================================================
// 6. Hyena Short FIR (K=3) + SE (K=7) + MR (K=128) + LI Helpers
// ============================================================================

struct HyenaParams {
    uint L;
    uint H;
    int has_D;
};

kernel void evo2_hyena_short_fir_gate_f32(
    device const float* z       [[buffer(0)]],
    device const float* short_w [[buffer(1)]],
    device float* x2_out        [[buffer(2)]],
    device float* u_out         [[buffer(3)]],
    constant HyenaParams& p     [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    uint total = p.L * p.H;
    if (gid >= total) return;
    uint t = gid / p.H;
    uint c = gid % p.H;
    uint stride = 3u * p.H;

    auto tap3 = [&](uint ch) -> float {
        ulong wb = ulong(ch) * 3u;
        float acc = 0.0f;
        if (t >= 2u) acc += z[ulong(t - 2u) * stride + ch] * short_w[wb];
        if (t >= 1u) acc += z[ulong(t - 1u) * stride + ch] * short_w[wb + 1u];
        acc += z[ulong(t) * stride + ch] * short_w[wb + 2u];
        return acc;
    };

    float x2 = tap3(3u * c);
    float x1 = tap3(3u * c + 1u);
    float v  = tap3(3u * c + 2u);
    x2_out[gid] = x2;
    u_out[gid]  = x1 * v;
}

kernel void evo2_hyena_fir_k7_epilogue_f32(
    device const float* u    [[buffer(0)]],
    device const float* x2   [[buffer(1)]],
    device const float* w    [[buffer(2)]],
    device const float* D    [[buffer(3)]],
    device float* out        [[buffer(4)]],
    constant HyenaParams& p  [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    uint total = p.L * p.H;
    if (gid >= total) return;
    int t = int(gid / p.H);
    uint c = gid % p.H;
    ulong wb = ulong(c) * 7u;
    float acc = 0.0f;
    for (int k = 0; k < 7; ++k) {
        int src = t - (6 - k);
        if (src >= 0) acc += u[ulong(src) * p.H + c] * w[wb + uint(k)];
    }
    if (p.has_D != 0) acc += D[c] * u[gid];
    out[gid] = acc * x2[gid];
}

kernel void evo2_hyena_fir_k128_epilogue_f32(
    device const float* u    [[buffer(0)]],
    device const float* x2   [[buffer(1)]],
    device const float* w    [[buffer(2)]],
    device const float* D    [[buffer(3)]],
    device float* out        [[buffer(4)]],
    constant HyenaParams& p  [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    uint total = p.L * p.H;
    if (gid >= total) return;
    int t = int(gid / p.H);
    uint c = gid % p.H;
    ulong wb = ulong(c) * 128u;
    int k_start = max(0, 127 - t);
    float acc = 0.0f;
    for (int k = k_start; k < 128; ++k) {
        int src = t - (127 - k);
        acc += u[ulong(src) * p.H + c] * w[wb + uint(k)];
    }
    if (p.has_D != 0) acc += D[c] * u[gid];
    out[gid] = acc * x2[gid];
}

struct HclParams {
    uint L;
    uint H;
    uint S;
    uint N_fft;
};

kernel void evo2_hcl_transpose_pad_u_f32(
    device const float* u  [[buffer(0)]],
    device float* u_pad    [[buffer(1)]],
    constant HclParams& p  [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint total = p.H * p.N_fft;
    if (gid >= total) return;
    uint c = gid / p.N_fft;
    uint t = gid % p.N_fft;
    u_pad[gid] = (t < p.L) ? u[ulong(t) * p.H + c] : 0.0f;
}

kernel void evo2_hcl_modal_filter_padded_f32(
    device const float* residues  [[buffer(0)]],
    device const float* log_poles [[buffer(1)]],
    device float* h_pad           [[buffer(2)]],
    constant HclParams& p         [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint total = p.H * p.N_fft;
    if (gid >= total) return;
    uint c = gid / p.N_fft;
    uint t = gid % p.N_fft;
    if (t >= p.L) {
        h_pad[gid] = 0.0f;
        return;
    }
    ulong base = ulong(c) * p.S;
    float tf = float(t);
    float acc = 0.0f;
    for (uint s = 0; s < p.S; ++s) {
        acc += residues[base + s] * exp(log_poles[base + s] * tf);
    }
    h_pad[gid] = acc;
}

kernel void evo2_hcl_epilogue_transpose_f32(
    device const float* y_pad [[buffer(0)]],
    device const float* u     [[buffer(1)]],
    device const float* x2    [[buffer(2)]],
    device const float* D     [[buffer(3)]],
    device float* out         [[buffer(4)]],
    constant HclParams& p     [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    uint total = p.L * p.H;
    if (gid >= total) return;
    uint t = gid / p.H;
    uint c = gid % p.H;
    float y = y_pad[ulong(c) * p.N_fft + t];
    float y_plus_d = y + D[c] * u[gid];
    out[gid] = y_plus_d * x2[gid];
}

// ============================================================================
// 7. Split QKV + NeoX RoPE & Online-Softmax Causal GQA Attention (Prefill)
// ============================================================================

struct RopeParams {
    uint L;
    uint nH;
    uint nKV;
    uint dh;
    float log_rope_theta;
    float inv_rope_scale;
};

kernel void evo2_split_qkv_neox_rope_f32(
    device const float* qkv [[buffer(0)]],
    device float* Q         [[buffer(1)]],
    device float* K         [[buffer(2)]],
    device float* V         [[buffer(3)]],
    constant RopeParams& p  [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    uint half_d = p.dh >> 1;
    uint total = p.L * (p.nH + p.nKV) * half_d;
    if (gid >= total) return;
    uint j = gid % half_d;
    uint rem = gid / half_d;
    uint hg = rem % (p.nH + p.nKV);
    uint t = rem / (p.nH + p.nKV);

    uint qkv_stride = (p.nH + 2u * p.nKV) * p.dh;
    ulong row_off = ulong(t) * qkv_stride;

    float inv_freq = exp(-2.0f * float(j) / float(p.dh) * p.log_rope_theta);
    float angle = (float(t) * p.inv_rope_scale) * inv_freq;
    float c = cos(angle);
    float s = sin(angle);

    if (hg < p.nH) {
        uint h = hg;
        uint off = h * p.dh;
        float x0 = qkv[row_off + off + j];
        float x1 = qkv[row_off + off + j + half_d];
        ulong q_off = (ulong(h) * p.L + t) * p.dh;
        Q[q_off + j]          = x0 * c - x1 * s;
        Q[q_off + j + half_d] = x0 * s + x1 * c;
    } else {
        uint h = hg - p.nH;
        uint k_off = (p.nH + h) * p.dh;
        float x0 = qkv[row_off + k_off + j];
        float x1 = qkv[row_off + k_off + j + half_d];
        ulong dst_off = (ulong(h) * p.L + t) * p.dh;
        K[dst_off + j]          = x0 * c - x1 * s;
        K[dst_off + j + half_d] = x0 * s + x1 * c;

        uint v_off = (p.nH + p.nKV + h) * p.dh;
        V[dst_off + j]          = qkv[row_off + v_off + j];
        V[dst_off + j + half_d] = qkv[row_off + v_off + j + half_d];
    }
}

struct CausalAttnParams {
    uint L;
    uint nH;
    uint nKV;
    uint dh;
    float scale;
};

// Grid: (L, nH, 1), threadgroup: (128, 1, 1) where tid covers d in [0, dh)
kernel void evo2_causal_gqa_attn_f32(
    device const float* Q    [[buffer(0)]],
    device const float* K    [[buffer(1)]],
    device const float* V    [[buffer(2)]],
    device float* out        [[buffer(3)]],
    constant CausalAttnParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgs_v [[threads_per_threadgroup]]) {
    uint tgs = tgs_v.x;
    uint qi = tg.x;
    uint h = tg.y;
    if (qi >= p.L || h >= p.nH) return;
    uint group_size = p.nH / p.nKV;
    uint kv_h = h / group_size;

    ulong q_base = (ulong(h) * p.L + qi) * p.dh;
    ulong kv_head_base = ulong(kv_h) * p.L * p.dh;

    float q_val = (tid < p.dh) ? Q[q_base + tid] : 0.0f;
    float m_run = -INFINITY;
    float l_run = 0.0f;
    float o_val = 0.0f;

    threadgroup float smem[128];

    for (uint kj = 0; kj <= qi; ++kj) {
        ulong k_base = kv_head_base + ulong(kj) * p.dh;
        float prod = (tid < p.dh) ? (q_val * K[k_base + tid]) : 0.0f;
        smem[tid] = prod;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tgs >> 1; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float score = smem[0] * p.scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float m_new = fmax(m_run, score);
        float alpha = (m_run == -INFINITY) ? 0.0f : exp(m_run - m_new);
        float w = exp(score - m_new);
        l_run = l_run * alpha + w;
        if (tid < p.dh) {
            o_val = o_val * alpha + w * V[k_base + tid];
        }
        m_run = m_new;
    }

    if (tid < p.dh) {
        uint H = p.nH * p.dh;
        out[ulong(qi) * H + h * p.dh + tid] = o_val / l_run;
    }
}

// ============================================================================
// 8. Scoring Kernel (Exact FP32 Log-Softmax NLL + Argmax Accuracy)
// ============================================================================

struct ScoreParams {
    uint L;
    uint V;
};

kernel void evo2_score_next_token_f32(
    device const float* logits   [[buffer(0)]],
    device const int* token_ids  [[buffer(1)]],
    device float* out_logprobs   [[buffer(2)]],
    device int* out_correct      [[buffer(3)]],
    constant ScoreParams& p      [[buffer(4)]],
    uint pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]]) {
    if (pos + 1u >= p.L) return;
    ulong row_off = ulong(pos) * p.V;

    float local_max = -INFINITY;
    int local_arg = 0;
    for (uint v = tid; v < p.V; v += tgs) {
        float val = logits[row_off + v];
        if (val > local_max) {
            local_max = val;
            local_arg = int(v);
        }
    }
    threadgroup float smax[256];
    threadgroup int sarg[256];
    smax[tid] = local_max;
    sarg[tid] = local_arg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tgs >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            if (smax[tid + s] > smax[tid] || (smax[tid + s] == smax[tid] && sarg[tid + s] < sarg[tid])) {
                smax[tid] = smax[tid + s];
                sarg[tid] = sarg[tid + s];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float row_max = smax[0];
    int best_v = sarg[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    for (uint v = tid; v < p.V; v += tgs) {
        local_sum += exp(logits[row_off + v] - row_max);
    }
    smax[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tgs >> 1; s > 0; s >>= 1) {
        if (tid < s) smax[tid] += smax[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        int tgt = token_ids[pos + 1u];
        float lse = row_max + log(smax[0]);
        out_logprobs[pos] = logits[row_off + uint(tgt)] - lse;
        out_correct[pos] = (best_v == tgt) ? 1 : 0;
    }
}

// ============================================================================
// 9. Stateful Decode State-Capture & Single-Token Decode Kernels
// ============================================================================

struct SaveShortParams {
    uint L;
    uint H3;
};

kernel void evo2_save_short_state_f32(
    device const float* z       [[buffer(0)]],
    device float* state         [[buffer(1)]],
    constant SaveShortParams& p [[buffer(2)]],
    uint c [[thread_position_in_grid]]) {
    if (c >= p.H3) return;
    state[c]        = (p.L >= 2u) ? z[ulong(p.L - 2u) * p.H3 + c] : 0.0f;
    state[p.H3 + c] = (p.L >= 1u) ? z[ulong(p.L - 1u) * p.H3 + c] : 0.0f;
}

struct SaveInnerFirParams {
    uint L;
    uint H;
    uint K;
    int ring;
};

kernel void evo2_save_inner_fir_state_f32(
    device const float* u          [[buffer(0)]],
    device float* state            [[buffer(1)]],
    constant SaveInnerFirParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint Km1 = p.K - 1u;
    uint total = Km1 * p.H;
    if (gid >= total) return;
    int k = int(gid / p.H);
    uint c = gid % p.H;
    int src_t = int(p.L) - int(Km1) + k;
    int slot = k;
    if (p.ring != 0) {
        slot = src_t % int(Km1);
        if (slot < 0) slot += int(Km1);
    }
    state[ulong(slot) * p.H + c] = (src_t >= 0 && uint(src_t) < p.L) ? u[ulong(src_t) * p.H + c] : 0.0f;
}

struct SaveHclStateParams {
    uint L;
    uint H;
    uint S;
};

kernel void evo2_hcl_final_state_f32(
    device const float* u          [[buffer(0)]],
    device const float* log_poles  [[buffer(1)]],
    device float* state_out        [[buffer(2)]],
    constant SaveHclStateParams& p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgs_v [[threads_per_threadgroup]]) {
    uint tgs = tgs_v.x;
    uint c = tg.x;
    uint s = tg.y;
    if (c >= p.H || s >= p.S) return;
    float lp = log_poles[ulong(c) * p.S + s];
    float acc = 0.0f;
    for (uint lag = tid; lag < p.L; lag += tgs) {
        float ex = lp * float(lag);
        if (lp < 0.0f && ex < -104.0f) break;
        uint t = p.L - 1u - lag;
        acc += u[ulong(t) * p.H + c] * exp(ex);
    }
    threadgroup float smem[256];
    smem[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = tgs >> 1; st > 0; st >>= 1) {
        if (tid < st) smem[tid] += smem[tid + st];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) state_out[ulong(c) * p.S + s] = smem[0];
}

struct CopyKvParams {
    uint nKV;
    uint L;
    uint max_len;
    uint dh;
};

kernel void evo2_copy_kv_prefill_to_cache_f32(
    device const float* K_src [[buffer(0)]],
    device const float* V_src [[buffer(1)]],
    device float* K_cache     [[buffer(2)]],
    device float* V_cache     [[buffer(3)]],
    constant CopyKvParams& p  [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    uint total = p.nKV * p.L * p.dh;
    if (gid >= total) return;
    uint d = gid % p.dh;
    uint rem = gid / p.dh;
    uint t = rem % p.L;
    uint h = rem / p.L;
    ulong dst_idx = (ulong(h) * p.max_len + t) * p.dh + d;
    K_cache[dst_idx] = K_src[gid];
    V_cache[dst_idx] = V_src[gid];
}

struct HyenaDecodeParams {
    uint H;
    uint S;
    int mode;    // 0=SE (K=7), 1=MR (K=128 ring), 2=LI (S=16)
    int has_D;
    int pos;
};

kernel void evo2_hyena_decode_fused_f32(
    device const float* z          [[buffer(0)]],
    device const float* short_w    [[buffer(1)]],
    device float* short_state      [[buffer(2)]],
    device const float* conv_w     [[buffer(3)]],
    device const float* log_poles  [[buffer(4)]],
    device const float* residues   [[buffer(5)]],
    device float* inner_state      [[buffer(6)]],
    device const float* D          [[buffer(7)]],
    device float* g_out            [[buffer(8)]],
    constant HyenaDecodeParams& p  [[buffer(9)]],
    uint c [[thread_position_in_grid]]) {
    if (c >= p.H) return;
    uint H3 = 3u * p.H;

    auto step_short = [&](uint ch) -> float {
        float c0 = short_state[ch];
        float c1 = short_state[H3 + ch];
        float xn = z[ch];
        ulong wb = ulong(ch) * 3u;
        float out = c0 * short_w[wb] + c1 * short_w[wb + 1u] + xn * short_w[wb + 2u];
        short_state[ch] = c1;
        short_state[H3 + ch] = xn;
        return out;
    };

    float x2 = step_short(3u * c);
    float x1 = step_short(3u * c + 1u);
    float v  = step_short(3u * c + 2u);
    float u  = x1 * v;

    float y = 0.0f;
    if (p.mode == 0) {
        // SE K=7
        ulong wb = ulong(c) * 7u;
        float acc = inner_state[c] * conv_w[wb];
        for (uint k = 1u; k < 6u; ++k) {
            float cur = inner_state[ulong(k) * p.H + c];
            acc += cur * conv_w[wb + k];
            inner_state[ulong(k - 1u) * p.H + c] = cur;
        }
        inner_state[5ul * p.H + c] = u;
        acc += u * conv_w[wb + 6u];
        y = acc;
    } else if (p.mode == 1) {
        // MR K=128 zero-shift ring buffer
        uint KM1 = 127u;
        uint head = uint(p.pos) % KM1;
        ulong wb = ulong(c) * 128u;
        float acc = 0.0f;
        uint slot = head;
        for (uint k = 0u; k < KM1; ++k) {
            acc += inner_state[ulong(slot) * p.H + c] * conv_w[wb + k];
            ++slot;
            if (slot == KM1) slot = 0u;
        }
        acc += u * conv_w[wb + 127u];
        inner_state[ulong(head) * p.H + c] = u;
        y = acc;
    } else {
        // LI S=16 diagonal LTI SSM
        ulong base = ulong(c) * p.S;
        float acc = 0.0f;
        for (uint s = 0u; s < p.S; ++s) {
            float st = inner_state[base + s] * exp(log_poles[base + s]) + u;
            inner_state[base + s] = st;
            acc += residues[base + s] * st;
        }
        y = acc;
    }

    if (p.has_D != 0) y += D[c] * u;
    g_out[c] = y * x2;
}

struct AttnDecodeParams {
    uint nH;
    uint nKV;
    uint dh;
    uint max_len;
    int pos;
    float log_rope_theta;
    float inv_rope_scale;
    float attn_scale;
};

// Grid: (nH, 1, 1), threadgroup: (128, 1, 1) — supports dh=64 and dh=128, GQA-safe!
kernel void evo2_attn_decode_f32(
    device const float* qkv       [[buffer(0)]],
    device float* K_cache         [[buffer(1)]],
    device float* V_cache         [[buffer(2)]],
    device float* out             [[buffer(3)]],
    constant AttnDecodeParams& p  [[buffer(4)]],
    uint h [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]]) {
    if (h >= p.nH) return;
    uint group_size = p.nH / p.nKV;
    uint kv_h = h / group_size;
    uint half_d = p.dh >> 1;

    threadgroup float sQ[128];
    threadgroup float sK_cur[128];
    threadgroup float sV_cur[128];
    threadgroup float smem[128];

    if (tid < half_d) {
        uint j = tid;
        float inv_freq = exp(-2.0f * float(j) / float(p.dh) * p.log_rope_theta);
        float angle = (float(p.pos) * p.inv_rope_scale) * inv_freq;
        float c = cos(angle);
        float s = sin(angle);

        uint q_off = h * p.dh;
        float q0 = qkv[q_off + j];
        float q1 = qkv[q_off + j + half_d];
        sQ[j]          = q0 * c - q1 * s;
        sQ[j + half_d] = q0 * s + q1 * c;

        uint k_off = (p.nH + kv_h) * p.dh;
        float k0 = qkv[k_off + j];
        float k1 = qkv[k_off + j + half_d];
        float rk0 = k0 * c - k1 * s;
        float rk1 = k0 * s + k1 * c;
        sK_cur[j]          = rk0;
        sK_cur[j + half_d] = rk1;

        uint v_off = (p.nH + p.nKV + kv_h) * p.dh;
        float rv0 = qkv[v_off + j];
        float rv1 = qkv[v_off + j + half_d];
        sV_cur[j]          = rv0;
        sV_cur[j + half_d] = rv1;

        if (h % group_size == 0u) {
            ulong kv_dst = (ulong(kv_h) * p.max_len + uint(p.pos)) * p.dh;
            K_cache[kv_dst + j]          = rk0;
            K_cache[kv_dst + j + half_d] = rk1;
            V_cache[kv_dst + j]          = rv0;
            V_cache[kv_dst + j + half_d] = rv1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_val = (tid < p.dh) ? sQ[tid] : 0.0f;
    float m_run = -INFINITY;
    float l_run = 0.0f;
    float o_val = 0.0f;
    ulong kv_head_base = ulong(kv_h) * p.max_len * p.dh;

    for (uint kj = 0; kj <= uint(p.pos); ++kj) {
        float k_val = 0.0f;
        float v_val = 0.0f;
        if (tid < p.dh) {
            if (kj == uint(p.pos)) {
                k_val = sK_cur[tid];
                v_val = sV_cur[tid];
            } else {
                ulong k_base = kv_head_base + ulong(kj) * p.dh;
                k_val = K_cache[k_base + tid];
                v_val = V_cache[k_base + tid];
            }
        }
        smem[tid] = q_val * k_val;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = tgs >> 1; st > 0; st >>= 1) {
            if (tid < st) smem[tid] += smem[tid + st];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float score = smem[0] * p.attn_scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float m_new = fmax(m_run, score);
        float alpha = (m_run == -INFINITY) ? 0.0f : exp(m_run - m_new);
        float w = exp(score - m_new);
        l_run = l_run * alpha + w;
        if (tid < p.dh) o_val = o_val * alpha + w * v_val;
        m_run = m_new;
    }

    if (tid < p.dh) {
        out[ulong(h) * p.dh + tid] = o_val / l_run;
    }
}
