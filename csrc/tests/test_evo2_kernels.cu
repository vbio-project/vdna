#include "common/cuda_utils.cuh"
#include "common/flash_attn_tc.cuh"
#include "common/gemm_ops.cuh"
#include "models/evo2/evo2_decode_kernels.cuh"
#include "models/evo2/evo2_kernels.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace vdna;
using namespace vdna::evo2;

namespace {

int g_failed = 0;

void check_close(const char* name,
                 const std::vector<float>& got,
                 const std::vector<double>& ref,
                 double atol,
                 double rtol = 1e-4) {
    double max_abs = 0.0;
    double max_rel = 0.0;
    size_t worst_idx = 0;
    size_t fail_count = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            std::printf("[FAIL] %s: non-finite value at idx %zu (got=%f, ref=%g)\n",
                        name, i, got[i], ref[i]);
            ++g_failed;
            return;
        }
        double a = std::abs(static_cast<double>(got[i]) - ref[i]);
        double r = a / std::max(1e-12, std::abs(ref[i]));
        if (a > atol + rtol * std::abs(ref[i])) ++fail_count;
        if (a > max_abs) {
            max_abs = a;
            worst_idx = i;
        }
        if (r > max_rel) max_rel = r;
    }
    bool ok = (fail_count == 0);
    std::printf("[%s] %-36s max_abs=%.3e  max_rel=%.3e  bad=%zu/%zu (worst: got=%.6g ref=%.6g)\n",
                ok ? "PASS" : "FAIL", name, max_abs, max_rel, fail_count, got.size(),
                got[worst_idx], ref[worst_idx]);
    if (!ok) ++g_failed;
}

std::vector<__nv_bfloat16> to_bf16_vec(const std::vector<float>& v) {
    std::vector<__nv_bfloat16> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = __float2bfloat16_rn(v[i]);
    return out;
}

// ----------------------------------------------------------------------------
// Test 1: Evo2RMSNorm (+ fused residual add + 1e16 residual magnitude stress!)
// ----------------------------------------------------------------------------
void test_rms_norm(cudaStream_t stream) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    const int L = 17, H = 1920;
    const float eps = 1e-6f;
    std::vector<float> h_x(L * H), h_r(L * H), h_w(H);
    for (auto& v : h_x) v = dist(rng);
    for (auto& v : h_r) v = dist(rng);
    for (auto& v : h_w) v = dist(rng);
    // Inject extreme 1e19 & 1e25 residual scales (genuinely overflows FP32 sum_sq > 3.4e38!)
    for (int i = 0; i < H; ++i) {
        h_x[5 * H + i] *= 1e19f;
        h_r[5 * H + i] *= 1e19f;
        h_x[9 * H + i] *= 1e25f;
        h_r[9 * H + i] *= 1e25f;
    }

    auto h_w_bf16 = to_bf16_vec(h_w);
    std::vector<double> ref_y(L * H), ref_s(L * H);
    for (int t = 0; t < L; ++t) {
        double ss = 0.0;
        for (int c = 0; c < H; ++c) {
            double s = static_cast<double>(h_x[t * H + c]) + static_cast<double>(h_r[t * H + c]);
            ref_s[t * H + c] = s;
            ss += s * s;
        }
        double denom = std::sqrt(ss) / std::sqrt(static_cast<double>(H)) + static_cast<double>(eps);
        for (int c = 0; c < H; ++c) {
            double wf = __bfloat162float(h_w_bf16[c]);
            ref_y[t * H + c] = wf * (ref_s[t * H + c] / denom);
        }
    }

    float *d_x, *d_r, *d_y, *d_s;
    __nv_bfloat16* d_w;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_r, h_r.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, h_x.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_s, h_x.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w_bf16.size() * sizeof(__nv_bfloat16)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_r, h_r.data(), h_r.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w_bf16.data(), h_w_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    launch_evo2_rms_norm<float>(d_x, d_r, d_w, d_y, d_s, L, H, eps, stream);
    std::vector<float> got_y(L * H), got_s(L * H);
    CUDA_CHECK(cudaMemcpyAsync(got_y.data(), d_y, got_y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(got_s.data(), d_s, got_s.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    check_close("Evo2RMSNorm (FP32 + 1e25 stress)", got_y, ref_y, 1e-5, 1e-5);
    check_close("Evo2RMSNorm fused residual", got_s, ref_s, 1e-5, 1e-6);

    cudaFree(d_x); cudaFree(d_r); cudaFree(d_y); cudaFree(d_s); cudaFree(d_w);
}

// ----------------------------------------------------------------------------
// Test 1b: Evo2MLP Gate (Layer 0 exact GELU + Layer > 0 Bilinear)
// ----------------------------------------------------------------------------
void test_mlp_gate(cudaStream_t stream) {
    std::mt19937 rng(43);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    const size_t N = 4096;
    std::vector<float> h_z1(N), h_z2(N);
    for (auto& v : h_z1) v = dist(rng);
    for (auto& v : h_z2) v = dist(rng);

    std::vector<double> ref_gelu(N), ref_bilin(N);
    for (size_t i = 0; i < N; ++i) {
        double g = 0.5 * h_z1[i] * (1.0 + std::erf(h_z1[i] * 0.70710678118654752440));
        ref_gelu[i] = g * h_z2[i];
        ref_bilin[i] = static_cast<double>(h_z1[i]) * h_z2[i];
    }

    float *d_z1, *d_z2;
    CUDA_CHECK(cudaMalloc(&d_z1, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_z2, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_z2, h_z2.data(), N * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_z1, h_z1.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    evo2_mlp_gate_inplace_kernel<float><<<(N + 255) / 256, 256, 0, stream>>>(d_z1, d_z2, N, true);
    std::vector<float> got_gelu(N);
    CUDA_CHECK(cudaMemcpyAsync(got_gelu.data(), d_z1, N * sizeof(float), cudaMemcpyDeviceToHost, stream));

    CUDA_CHECK(cudaMemcpy(d_z1, h_z1.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    evo2_mlp_gate_inplace_kernel<float><<<(N + 255) / 256, 256, 0, stream>>>(d_z1, d_z2, N, false);
    std::vector<float> got_bilin(N);
    CUDA_CHECK(cudaMemcpyAsync(got_bilin.data(), d_z1, N * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    check_close("Evo2MLP Layer-0 Exact GELU Gate", got_gelu, ref_gelu, 1e-5);
    check_close("Evo2MLP Layer>0 Bilinear Gate", got_bilin, ref_bilin, 1e-5);
    cudaFree(d_z1); cudaFree(d_z2);
}

// ----------------------------------------------------------------------------
// Test 2: HyenaShortFIR (K=3) + De-interleave + u = x1*v
// ----------------------------------------------------------------------------
void test_short_fir(cudaStream_t stream) {
    std::mt19937 rng(101);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    const int L = 65, H = 192;
    std::vector<float> h_z(L * 3 * H), h_w(3 * H * 3);
    for (auto& v : h_z) v = dist(rng);
    for (auto& v : h_w) v = dist(rng);
    auto h_w_bf16 = to_bf16_vec(h_w);

    std::vector<double> ref_x2(L * H), ref_u(L * H);
    for (int t = 0; t < L; ++t) {
        for (int c = 0; c < H; ++c) {
            auto tap = [&](int ch) {
                double acc = 0.0;
                for (int k = 0; k < 3; ++k) {
                    int src = t - (2 - k);
                    if (src >= 0) {
                        acc += static_cast<double>(h_z[src * 3 * H + ch]) *
                               static_cast<double>(__bfloat162float(h_w_bf16[ch * 3 + k]));
                    }
                }
                return acc;
            };
            double x2 = tap(3 * c);
            double x1 = tap(3 * c + 1);
            double v  = tap(3 * c + 2);
            ref_x2[t * H + c] = x2;
            ref_u[t * H + c]  = x1 * v;
        }
    }

    float *d_z, *d_x2, *d_u;
    __nv_bfloat16* d_w;
    CUDA_CHECK(cudaMalloc(&d_z, h_z.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x2, L * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_u, L * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w_bf16.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_z, h_z.data(), h_z.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w_bf16.data(), h_w_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    size_t lh = L * H;
    hyena_short_fir_gate_kernel<float><<<(lh + 255) / 256, 256, 0, stream>>>(d_z, d_w, d_x2, d_u, L, H);
    std::vector<float> got_x2(lh), got_u(lh);
    CUDA_CHECK(cudaMemcpyAsync(got_x2.data(), d_x2, lh * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(got_u.data(), d_u, lh * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    check_close("HyenaShortFIR K=3 (x2)", got_x2, ref_x2, 1e-5);
    check_close("HyenaShortFIR K=3 (u=x1*v)", got_u, ref_u, 1e-5);

    cudaFree(d_z); cudaFree(d_x2); cudaFree(d_u); cudaFree(d_w);
}

// ----------------------------------------------------------------------------
// Test 3: HyenaInnerFIR SE (K=7) & MR (K=128) + D skip + *x2
// ----------------------------------------------------------------------------
void test_inner_fir(cudaStream_t stream, int K, bool use_D) {
    std::mt19937 rng(200 + K);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    const int L = 275, H = 160;
    std::vector<float> h_u(L * H), h_x2(L * H), h_w(H * K), h_D(H);
    for (auto& v : h_u) v = dist(rng);
    for (auto& v : h_x2) v = dist(rng);
    for (auto& v : h_w) v = dist(rng);
    for (auto& v : h_D) v = dist(rng);
    auto h_w_bf16 = to_bf16_vec(h_w);
    auto h_D_bf16 = to_bf16_vec(h_D);

    std::vector<double> ref(L * H);
    for (int t = 0; t < L; ++t) {
        for (int c = 0; c < H; ++c) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                int src = t - (K - 1 - k);
                if (src >= 0) {
                    acc += static_cast<double>(h_u[src * H + c]) *
                           static_cast<double>(__bfloat162float(h_w_bf16[c * K + k]));
                }
            }
            if (use_D) acc += static_cast<double>(__bfloat162float(h_D_bf16[c])) * h_u[t * H + c];
            ref[t * H + c] = acc * h_x2[t * H + c];
        }
    }

    float *d_u, *d_x2, *d_out;
    __nv_bfloat16 *d_w, *d_D = nullptr;
    CUDA_CHECK(cudaMalloc(&d_u, h_u.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x2, h_x2.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, h_u.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w_bf16.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_u, h_u.data(), h_u.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x2, h_x2.data(), h_x2.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w_bf16.data(), h_w_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    if (use_D) {
        CUDA_CHECK(cudaMalloc(&d_D, h_D_bf16.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(d_D, h_D_bf16.data(), h_D_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    }

    if (K == 7) {
        size_t lh = L * H;
        hyena_fir_k7_epilogue_kernel<float><<<(lh + 255) / 256, 256, 0, stream>>>(
            d_u, d_x2, d_w, d_D, d_out, L, H);
    } else {
        dim3 block(32, 8);
        dim3 grid((H + 31) / 32, (L + 31) / 32);
        hyena_fir_k128_epilogue_kernel<float><<<grid, block, 0, stream>>>(
            d_u, d_x2, d_w, d_D, d_out, L, H);
    }
    std::vector<float> got(L * H);
    CUDA_CHECK(cudaMemcpyAsync(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    char label[64];
    std::snprintf(label, sizeof(label), "HyenaInnerFIR K=%d (D=%d)", K, use_D ? 1 : 0);
    check_close(label, got, ref, 1e-4);

    cudaFree(d_u); cudaFree(d_x2); cudaFree(d_out); cudaFree(d_w);
    if (d_D) cudaFree(d_D);
}

// ----------------------------------------------------------------------------
// Test 4: Hyena-LI Modal Filter + cuFFT Causal Convolution + D*u + *x2
// ----------------------------------------------------------------------------
void test_hyena_li(cudaStream_t stream) {
    std::mt19937 rng(303);
    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> pdist(-0.3f, -0.01f);

    const int L = 137, H = 64, S = 16;
    int N_fft = 512;  // next_pow2(2 * 137) = 512
    int N_bins = N_fft / 2 + 1;

    std::vector<float> h_u(L * H), h_x2(L * H), h_res(H * S), h_lp(H * S), h_D(H);
    for (auto& v : h_u) v = udist(rng);
    for (auto& v : h_x2) v = udist(rng);
    for (auto& v : h_res) v = udist(rng) * 0.2f;
    for (auto& v : h_lp) v = pdist(rng);
    for (auto& v : h_D) v = udist(rng);
    auto h_D_bf16 = to_bf16_vec(h_D);

    // Direct O(L^2) FP64 reference
    std::vector<double> h_filt(H * L, 0.0);
    for (int c = 0; c < H; ++c) {
        for (int t = 0; t < L; ++t) {
            double acc = 0.0;
            for (int s = 0; s < S; ++s) {
                acc += static_cast<double>(h_res[c * S + s]) *
                       std::exp(static_cast<double>(h_lp[c * S + s]) * t);
            }
            h_filt[c * L + t] = acc;
        }
    }
    std::vector<double> ref(L * H, 0.0);
    for (int c = 0; c < H; ++c) {
        double d_val = __bfloat162float(h_D_bf16[c]);
        for (int t = 0; t < L; ++t) {
            double conv = 0.0;
            for (int tau = 0; tau <= t; ++tau) {
                conv += static_cast<double>(h_u[tau * H + c]) * h_filt[c * L + (t - tau)];
            }
            ref[t * H + c] = (conv + d_val * h_u[t * H + c]) * h_x2[t * H + c];
        }
    }

    float *d_u, *d_x2, *d_res, *d_lp, *d_out, *d_upad, *d_hpad;
    cufftComplex *d_U, *d_H;
    __nv_bfloat16* d_D;
    CUDA_CHECK(cudaMalloc(&d_u, h_u.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x2, h_x2.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_res, h_res.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_lp, h_lp.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, h_u.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_upad, H * N_fft * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hpad, H * N_fft * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_U, H * N_bins * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMalloc(&d_H, H * N_bins * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMalloc(&d_D, h_D_bf16.size() * sizeof(__nv_bfloat16)));

    CUDA_CHECK(cudaMemcpy(d_u, h_u.data(), h_u.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x2, h_x2.data(), h_x2.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_res, h_res.data(), h_res.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_lp, h_lp.data(), h_lp.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_D, h_D_bf16.data(), h_D_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    cufftHandle r2c, c2r;
    int n_arr[1] = {N_fft};
    int inembed[1] = {N_fft}, onembed[1] = {N_bins};
    CUFFT_CHECK(cufftPlanMany(&r2c, 1, n_arr, inembed, 1, N_fft, onembed, 1, N_bins, CUFFT_R2C, H));
    CUFFT_CHECK(cufftPlanMany(&c2r, 1, n_arr, onembed, 1, N_bins, inembed, 1, N_fft, CUFFT_C2R, H));
    CUFFT_CHECK(cufftSetStream(r2c, stream));
    CUFFT_CHECK(cufftSetStream(c2r, stream));

    size_t pad_n = static_cast<size_t>(H) * N_fft;
    hcl_transpose_pad_u_kernel<float><<<(pad_n + 255) / 256, 256, 0, stream>>>(d_u, d_upad, L, H, 0, H, N_fft);
    hcl_modal_filter_padded_kernel<<<(pad_n + 255) / 256, 256, 0, stream>>>(d_res, d_lp, d_hpad, L, H, S, 0, H, N_fft);
    CUFFT_CHECK(cufftExecR2C(r2c, d_upad, d_U));
    CUFFT_CHECK(cufftExecR2C(r2c, d_hpad, d_H));
    size_t bin_n = static_cast<size_t>(H) * N_bins;
    hcl_complex_mul_scale_kernel<<<(bin_n + 255) / 256, 256, 0, stream>>>(d_U, d_H, 1.0f / N_fft, bin_n);
    CUFFT_CHECK(cufftExecC2R(c2r, d_U, d_upad));
    size_t out_n = static_cast<size_t>(L) * H;
    hcl_epilogue_transpose_kernel<float><<<(out_n + 255) / 256, 256, 0, stream>>>(d_upad, d_u, d_x2, d_D, d_out, L, H, 0, H, N_fft);

    std::vector<float> got(out_n);
    CUDA_CHECK(cudaMemcpyAsync(got.data(), d_out, out_n * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    check_close("Hyena-LI Modal+cuFFT (L=137, S=16)", got, ref, 1e-4);

    cufftDestroy(r2c); cufftDestroy(c2r);
    cudaFree(d_u); cudaFree(d_x2); cudaFree(d_res); cudaFree(d_lp); cudaFree(d_out);
    cudaFree(d_upad); cudaFree(d_hpad); cudaFree(d_U); cudaFree(d_H); cudaFree(d_D);
}

// ----------------------------------------------------------------------------
// Test 5: NeoX RoPE (scaled) + Causal FlashAttention (dh=128)
// ----------------------------------------------------------------------------
void test_rope_flash_attn(cudaStream_t stream) {
    std::mt19937 rng(404);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    const int L = 73, nH = 4, nKV = 4, dh = 128;
    const double theta = 10000.0, rope_scale = 128.0;
    const int H = nH * dh;
    std::vector<float> h_qkv(L * 3 * H);
    for (auto& v : h_qkv) v = dist(rng);

    // FP64 CPU reference
    std::vector<double> Q(nH * L * dh), K(nKV * L * dh), V(nKV * L * dh);
    for (int t = 0; t < L; ++t) {
        for (int h = 0; h < nH; ++h) {
            for (int j = 0; j < dh / 2; ++j) {
                double inv_f = std::pow(theta, -2.0 * j / dh);
                double ang = (static_cast<double>(t) / rope_scale) * inv_f;
                double c = std::cos(ang), s = std::sin(ang);
                double q0 = h_qkv[t * 3 * H + h * dh + j];
                double q1 = h_qkv[t * 3 * H + h * dh + j + dh / 2];
                Q[(h * L + t) * dh + j] = q0 * c - q1 * s;
                Q[(h * L + t) * dh + j + dh / 2] = q0 * s + q1 * c;

                double k0 = h_qkv[t * 3 * H + H + h * dh + j];
                double k1 = h_qkv[t * 3 * H + H + h * dh + j + dh / 2];
                K[(h * L + t) * dh + j] = k0 * c - k1 * s;
                K[(h * L + t) * dh + j + dh / 2] = k0 * s + k1 * c;

                V[(h * L + t) * dh + j] = h_qkv[t * 3 * H + 2 * H + h * dh + j];
                V[(h * L + t) * dh + j + dh / 2] = h_qkv[t * 3 * H + 2 * H + h * dh + j + dh / 2];
            }
        }
    }

    double scale = 1.0 / std::sqrt(static_cast<double>(dh));
    std::vector<double> ref(L * H, 0.0);
    for (int h = 0; h < nH; ++h) {
        for (int qi = 0; qi < L; ++qi) {
            std::vector<double> scores(qi + 1);
            double mx = -1e300;
            for (int kj = 0; kj <= qi; ++kj) {
                double dot = 0.0;
                for (int d = 0; d < dh; ++d) {
                    dot += Q[(h * L + qi) * dh + d] * K[(h * L + kj) * dh + d];
                }
                scores[kj] = dot * scale;
                if (scores[kj] > mx) mx = scores[kj];
            }
            double sum = 0.0;
            for (int kj = 0; kj <= qi; ++kj) {
                scores[kj] = std::exp(scores[kj] - mx);
                sum += scores[kj];
            }
            for (int d = 0; d < dh; ++d) {
                double acc = 0.0;
                for (int kj = 0; kj <= qi; ++kj) {
                    acc += (scores[kj] / sum) * V[(h * L + kj) * dh + d];
                }
                ref[qi * H + h * dh + d] = acc;
            }
        }
    }

    float *d_qkv, *d_Q, *d_K, *d_V, *d_out;
    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Q, Q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_K, K.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_V, V.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, L * H * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), cudaMemcpyHostToDevice));

    size_t rope_n = static_cast<size_t>(L) * (nH + nKV) * (dh / 2);
    split_qkv_neox_rope_kernel<float><<<(rope_n + 255) / 256, 256, 0, stream>>>(
        d_qkv, d_Q, d_K, d_V, L, nH, nKV, dh, theta, rope_scale);
    dim3 block(32, 16);
    dim3 grid((L + 15) / 16, nH);
    causal_flash_attn_d128_kernel<float><<<grid, block, 0, stream>>>(
        d_Q, d_K, d_V, d_out, L, nH, nKV, static_cast<float>(scale));

    std::vector<float> got(L * H);
    CUDA_CHECK(cudaMemcpyAsync(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    check_close("NeoX RoPE + Causal FlashAttn d128", got, ref, 1e-5);

    cudaFree(d_qkv); cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_out);
}

// ----------------------------------------------------------------------------
// Test 5b: BF16 Tensor Core FlashAttention-2 (Causal DH=128 MHA/GQA + ALiBi DH=64)
// ----------------------------------------------------------------------------
void test_flash_attn_tc_bf16(cudaStream_t stream) {
    auto run_case = [&](const char* label, int L, int nH, int nKV, int dh,
                        bool causal, vdna::ops::AttnBiasMode bias_mode, uint32_t seed) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
        const int H = nH * dh;
        std::vector<float> h_q(nH * L * dh), h_k(nKV * L * dh), h_v(nKV * L * dh);
        for (auto& v : h_q) v = dist(rng);
        for (auto& v : h_k) v = dist(rng);
        for (auto& v : h_v) v = dist(rng);
        auto b_q = to_bf16_vec(h_q);
        auto b_k = to_bf16_vec(h_k);
        auto b_v = to_bf16_vec(h_v);

        std::vector<float> h_slopes(nH, 0.0f);
        if (bias_mode == vdna::ops::AttnBiasMode::ALiBi) {
            for (int h = 0; h < nH; ++h) {
                h_slopes[h] = std::pow(2.0f, -8.0f * (h + 1) / static_cast<float>(nH));
            }
        }

        // FP64 reference computed from the exact BF16-quantized Q/K/V inputs
        const double scale = 1.0 / std::sqrt(static_cast<double>(dh));
        std::vector<double> ref(L * H, 0.0);
        for (int h = 0; h < nH; ++h) {
            int kv_h = (nKV == nH) ? h : (h / (nH / nKV));
            for (int qi = 0; qi < L; ++qi) {
                int j_end = causal ? (qi + 1) : L;
                std::vector<double> scores(j_end);
                double mx = -1e300;
                for (int kj = 0; kj < j_end; ++kj) {
                    double dot = 0.0;
                    for (int d = 0; d < dh; ++d) {
                        double qv = __bfloat162float(b_q[(h * L + qi) * dh + d]);
                        double kv = __bfloat162float(b_k[(kv_h * L + kj) * dh + d]);
                        dot += qv * kv;
                    }
                    double s = dot * scale;
                    if (bias_mode == vdna::ops::AttnBiasMode::ALiBi) {
                        s -= static_cast<double>(h_slopes[h]) * std::abs(qi - kj);
                    }
                    scores[kj] = s;
                    if (s > mx) mx = s;
                }
                double sum = 0.0;
                for (int kj = 0; kj < j_end; ++kj) {
                    scores[kj] = std::exp(scores[kj] - mx);
                    sum += scores[kj];
                }
                for (int d = 0; d < dh; ++d) {
                    double acc = 0.0;
                    for (int kj = 0; kj < j_end; ++kj) {
                        double vv = __bfloat162float(b_v[(kv_h * L + kj) * dh + d]);
                        acc += (scores[kj] / sum) * vv;
                    }
                    ref[qi * H + h * dh + d] = acc;
                }
            }
        }

        __nv_bfloat16 *d_q, *d_k, *d_v, *d_out;
        float* d_slopes = nullptr;
        CUDA_CHECK(cudaMalloc(&d_q, b_q.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_k, b_k.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_v, b_v.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(L) * H * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(d_q, b_q.data(), b_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k, b_k.data(), b_k.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v, b_v.data(), b_v.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        if (bias_mode == vdna::ops::AttnBiasMode::ALiBi) {
            CUDA_CHECK(cudaMalloc(&d_slopes, nH * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_slopes, h_slopes.data(), nH * sizeof(float), cudaMemcpyHostToDevice));
        }

        vdna::ops::FlashAttnParams fa;
        fa.L = L;
        fa.nH = nH;
        fa.nKV = nKV;
        fa.dh = dh;
        fa.scale = static_cast<float>(scale);
        fa.causal = causal;
        fa.bias_mode = bias_mode;
        fa.alibi_slopes = d_slopes;
        vdna::ops::launch_flash_attn<__nv_bfloat16>(d_q, d_k, d_v, d_out, fa, stream);

        std::vector<__nv_bfloat16> got_b(static_cast<size_t>(L) * H);
        CUDA_CHECK(cudaMemcpyAsync(got_b.data(), d_out, got_b.size() * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> got(got_b.size());
        for (size_t i = 0; i < got.size(); ++i) got[i] = __bfloat162float(got_b[i]);

        check_close(label, got, ref, 1.5e-2, 2.5e-2);

        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_out);
        if (d_slopes) cudaFree(d_slopes);
    };

    run_case("FlashAttn2 TC BF16 Causal d128 L=1",       1,   4, 4, 128, true,  vdna::ops::AttnBiasMode::None,  410);
    run_case("FlashAttn2 TC BF16 Causal d128 L=17",      17,  4, 4, 128, true,  vdna::ops::AttnBiasMode::None,  411);
    run_case("FlashAttn2 TC BF16 Causal d128 L=73 MHA",  73,  4, 4, 128, true,  vdna::ops::AttnBiasMode::None,  412);
    run_case("FlashAttn2 TC BF16 Causal d128 L=257 GQA", 257, 8, 2, 128, true,  vdna::ops::AttnBiasMode::None,  413);
    run_case("FlashAttn2 TC BF16 ALiBi d64 L=131",       131, 6, 6,  64, false, vdna::ops::AttnBiasMode::ALiBi, 414);
}

// ----------------------------------------------------------------------------
// Test 6: Hopper Fast-Accum FP8 Emulator (+ native cuBLASLt FP8 on sm_89+)
// ----------------------------------------------------------------------------
void test_fp8_hopper_and_cublaslt(cudaStream_t stream) {
    std::mt19937 rng(505);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    const int M = 19, N = 64, K = 128;  // M not multiple of 16 -> tests cuBLASLt padding too!
    const float sx = 0.025f, sw = 0.015f;
    std::vector<float> h_x(M * K), h_w(N * K);
    for (auto& v : h_x) v = dist(rng);
    for (auto& v : h_w) v = dist(rng);

    auto h_x_bf16 = to_bf16_vec(h_x);
    std::vector<__nv_fp8_e4m3> h_wq(N * K), h_xq(M * K);
    for (int i = 0; i < N * K; ++i) {
        float v = std::fmin(std::fmax(h_w[i] / sw, -448.0f), 448.0f);
        h_wq[i] = __nv_fp8_e4m3(v);
    }
    for (int i = 0; i < M * K; ++i) {
        float v = std::fmin(std::fmax(__bfloat162float(h_x_bf16[i]) / sx, -448.0f), 448.0f);
        h_xq[i] = __nv_fp8_e4m3(v);
    }

    // CPU exact Hopper 13-bit fast-accum reference
    auto pow2_floor = [](float x) -> float {
        if (x == 0.0f) return 0.0f;
        int e = 0;
        std::frexp(std::fabs(x), &e);
        return std::ldexp(1.0f, e - 1);
    };
    auto trunc_to = [](float x, float ulp) -> float {
        return std::trunc(x / ulp) * ulp;
    };
    std::vector<double> ref_emul(M * N, 0.0);
    std::vector<double> ref_fp32(M * N, 0.0);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            double exact_acc = 0.0;
            for (int k0 = 0; k0 < K; k0 += 32) {
                float mx = pow2_floor(acc);
                for (int kk = 0; kk < 32; ++kk) {
                    float a = static_cast<float>(h_xq[m * K + k0 + kk]);
                    float b = static_cast<float>(h_wq[n * K + k0 + kk]);
                    exact_acc += static_cast<double>(a) * static_cast<double>(b);
                    mx = std::max(mx, pow2_floor(a) * pow2_floor(b));
                }
                if (mx > 0.0f) {
                    float ulp = mx * std::ldexp(1.0f, -13);
                    float s = trunc_to(acc, ulp);
                    for (int kk = 0; kk < 32; ++kk) {
                        float a = static_cast<float>(h_xq[m * K + k0 + kk]);
                        float b = static_cast<float>(h_wq[n * K + k0 + kk]);
                        s += trunc_to(a * b, ulp);
                    }
                    float u2 = pow2_floor(s) * std::ldexp(1.0f, -13);
                    acc = (u2 == 0.0f) ? 0.0f : trunc_to(s, u2);
                }
            }
            ref_emul[m * N + n] = static_cast<double>(acc) * sx * sw;
            ref_fp32[m * N + n] = exact_acc * sx * sw;
        }
    }

    GemmContext gemm;
    gemm.init(stream);
    DeviceArena scratch;
    scratch.reserve(16ULL << 20);

    __nv_bfloat16* d_x;
    __nv_fp8_e4m3* d_wq;
    float *d_sx, *d_sw, *d_y_f32;
    __nv_bfloat16* d_y_bf16;
    CUDA_CHECK(cudaMalloc(&d_x, h_x_bf16.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_wq, h_wq.size() * sizeof(__nv_fp8_e4m3)));
    CUDA_CHECK(cudaMalloc(&d_sx, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sw, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y_f32, M * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y_bf16, M * N * sizeof(__nv_bfloat16)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wq, h_wq.data(), h_wq.size() * sizeof(__nv_fp8_e4m3), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sx, &sx, sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sw, &sw, sizeof(float), cudaMemcpyHostToDevice));

    // Emulated Hopper fast-accum kernel (bit-exact!)
    std::vector<float> h_x_from_bf16(M * K);
    for (int i = 0; i < M * K; ++i) h_x_from_bf16[i] = __bfloat162float(h_x_bf16[i]);
    float* d_xf;
    CUDA_CHECK(cudaMalloc(&d_xf, M * K * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_xf, h_x_from_bf16.data(), M * K * sizeof(float), cudaMemcpyHostToDevice));
    gemm.linear_fp8_emul_f32(d_xf, d_wq, d_sx, d_sw, d_y_f32, M, N, K, scratch);
    std::vector<float> got_emul(M * N);
    CUDA_CHECK(cudaMemcpyAsync(got_emul.data(), d_y_f32, M * N * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    check_close("Hopper Fast-Accum FP8 Emulator", got_emul, ref_emul, 1e-6, 1e-6);

    if (gemm.has_fp8_tc()) {
        gemm.linear_fp8_static_bf16(d_x, d_wq, d_sx, d_sw, d_y_bf16, M, N, K, scratch);
        std::vector<__nv_bfloat16> got_b(M * N);
        CUDA_CHECK(cudaMemcpyAsync(got_b.data(), d_y_bf16, M * N * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> got_lt(M * N);
        for (int i = 0; i < M * N; ++i) got_lt[i] = __bfloat162float(got_b[i]);
        check_close("cuBLASLt Static FP8 E4M3 (M=19 pad)", got_lt, ref_fp32, 2e-2, 2e-2);
    } else {
        std::printf("[SKIP] cuBLASLt Static FP8 E4M3 (sm_%d < 89)\n", gemm.sm());
    }

    cudaFree(d_x); cudaFree(d_xf); cudaFree(d_wq); cudaFree(d_sx); cudaFree(d_sw);
    cudaFree(d_y_f32); cudaFree(d_y_bf16);

    // Hybrid-channel surgery overwrite (evo2_20b layer 23: in_proj_emul_cols)
    {
        const int N_full = 96, N_sub = 19;
        std::vector<int64_t> h_cols(N_sub);
        for (int c = 0; c < N_sub; ++c) h_cols[c] = (c * 5) % N_full;
        std::vector<__nv_bfloat16> h_w_emul_t(K * N_sub);
        for (int k = 0; k < K; ++k) {
            for (int c = 0; c < N_sub; ++c) {
                int src_col = static_cast<int>(h_cols[c]) % N;
                float v = static_cast<float>(h_wq[src_col * K + k]);
                h_w_emul_t[k * N_sub + c] = __float2bfloat16_rn(v);
            }
        }
        float h_scales[2] = {sx, sw};
        std::vector<float> h_y_init(M * N_full, -3.25f);
        std::vector<double> ref_hyb(M * N_full, -3.25);
        for (int m = 0; m < M; ++m) {
            for (int c = 0; c < N_sub; ++c) {
                int src_col = static_cast<int>(h_cols[c]) % N;
                ref_hyb[m * N_full + h_cols[c]] = ref_emul[m * N + src_col];
            }
        }

        float *d_hx, *d_hs, *d_hy;
        __nv_bfloat16* d_hwt;
        int64_t* d_hc;
        CUDA_CHECK(cudaMalloc(&d_hx, M * K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_hs, 2 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_hy, M * N_full * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_hwt, K * N_sub * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_hc, N_sub * sizeof(int64_t)));
        CUDA_CHECK(cudaMemcpy(d_hx, h_x_from_bf16.data(), M * K * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_hs, h_scales, 2 * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_hy, h_y_init.data(), M * N_full * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_hwt, h_w_emul_t.data(), K * N_sub * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_hc, h_cols.data(), N_sub * sizeof(int64_t), cudaMemcpyHostToDevice));

        gemm.linear_fp8_hybrid_cols<float>(d_hx, d_hwt, d_hs, d_hc, d_hy, M, N_full, N_sub, K);
        std::vector<float> got_hyb(M * N_full);
        CUDA_CHECK(cudaMemcpyAsync(got_hyb.data(), d_hy, M * N_full * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        check_close("20B Hybrid-Channel FP8 Surgery", got_hyb, ref_hyb, 1e-6, 1e-6);

        cudaFree(d_hx); cudaFree(d_hs); cudaFree(d_hy); cudaFree(d_hwt); cudaFree(d_hc);
    }
}

// ----------------------------------------------------------------------------
// Test 7: Log-Softmax & Next-Token Scoring Kernel
// ----------------------------------------------------------------------------
void test_score_logits(cudaStream_t stream) {
    std::mt19937 rng(606);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
    const int L = 64, V = 512;
    std::vector<float> h_logits(L * V);
    std::vector<int32_t> h_tok(L);
    for (auto& v : h_logits) v = dist(rng);
    for (int i = 0; i < L; ++i) h_tok[i] = i * 7 % V;

    std::vector<double> ref_lp(L - 1);
    int ref_corr = 0;
    for (int t = 0; t < L - 1; ++t) {
        double mx = -1e300;
        int arg = 0;
        for (int v = 0; v < V; ++v) {
            if (h_logits[t * V + v] > mx) {
                mx = h_logits[t * V + v];
                arg = v;
            }
        }
        double sum = 0.0;
        for (int v = 0; v < V; ++v) sum += std::exp(h_logits[t * V + v] - mx);
        ref_lp[t] = h_logits[t * V + h_tok[t + 1]] - (mx + std::log(sum));
        if (arg == h_tok[t + 1]) ++ref_corr;
    }

    float *d_logits, *d_lp;
    int32_t *d_tok, *d_corr;
    CUDA_CHECK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tok, L * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_lp, (L - 1) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_corr, (L - 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tok, h_tok.data(), L * sizeof(int32_t), cudaMemcpyHostToDevice));

    score_next_token_f32_kernel<<<L - 1, 256, 0, stream>>>(d_logits, d_tok, d_lp, d_corr, L, V);
    std::vector<float> got_lp(L - 1);
    std::vector<int32_t> got_corr(L - 1);
    CUDA_CHECK(cudaMemcpyAsync(got_lp.data(), d_lp, (L - 1) * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(got_corr.data(), d_corr, (L - 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    check_close("ScoreNextToken LogSoftmax (V=512)", got_lp, ref_lp, 1e-5);
    int sum_corr = 0;
    for (int c : got_corr) sum_corr += c;
    if (sum_corr != ref_corr) {
        std::printf("[FAIL] ScoreNextToken argmax count got=%d ref=%d\n", sum_corr, ref_corr);
        ++g_failed;
    } else {
        std::printf("[PASS] %-36s argmax_matches=%d/%d\n", "ScoreNextToken Argmax", sum_corr, L - 1);
    }

    cudaFree(d_logits); cudaFree(d_tok); cudaFree(d_lp); cudaFree(d_corr);
}

// ----------------------------------------------------------------------------
// Test 8: VmmArena non-relocating growth + physical trim
// ----------------------------------------------------------------------------
void test_vmm_arena() {
    VmmArena arena;
    arena.reserve(4ULL << 20);
    const void* base0 = arena.base();
    uint64_t ep0 = arena.mapping_epoch();
    arena.reserve(64ULL << 20);
    const void* base1 = arena.base();
    uint64_t ep1 = arena.mapping_epoch();
    size_t reclaimed = arena.trim_physical(0);
    bool ok = !arena.vmm_active() || (base0 == base1 && ep0 == ep1 && reclaimed >= (64ULL << 20));
    std::printf("[%s] %-36s vmm=%s base_stable=%d reclaimed=%.1f MiB\n",
                ok ? "PASS" : "FAIL", "VmmArena Grow & Trim",
                arena.vmm_active() ? "on" : "fallback",
                base0 == base1 ? 1 : 0, reclaimed / (1024.0 * 1024.0));
    if (!ok) ++g_failed;
}

// ----------------------------------------------------------------------------
// Test 9: Phase 2 Fused Hyena Decode (SE/MR/LI) + Prefill State Equivalence
// ----------------------------------------------------------------------------
void test_hyena_decode_equivalence(cudaStream_t stream) {
    std::mt19937 rng(707);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> pdist(-0.2f, -0.01f);

    const int L = 150, L_pre = 135, H = 64, S = 16;
    std::vector<float> h_z(L * 3 * H), h_sw(3 * H * 3), h_w7(H * 7), h_w128(H * 128);
    std::vector<float> h_D(H), h_lp(H * S), h_res(H * S);
    for (auto& v : h_z) v = dist(rng);
    for (auto& v : h_sw) v = dist(rng);
    for (auto& v : h_w7) v = dist(rng);
    for (auto& v : h_w128) v = dist(rng);
    for (auto& v : h_D) v = dist(rng);
    for (auto& v : h_lp) v = pdist(rng);
    for (auto& v : h_res) v = dist(rng) * 0.2f;

    auto d_sw_h = to_bf16_vec(h_sw);
    auto d_w7_h = to_bf16_vec(h_w7);
    auto d_w128_h = to_bf16_vec(h_w128);
    auto d_D_h = to_bf16_vec(h_D);

    // Run full prefill over L for SE, MR, LI, then compare against prefill(L_pre) + decode(L_pre..L-1)
    float *d_z, *d_x2, *d_u, *d_g_se, *d_g_mr, *d_lp, *d_res;
    __nv_bfloat16 *d_sw, *d_w7, *d_w128, *d_D;
    CUDA_CHECK(cudaMalloc(&d_z, h_z.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x2, L * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_u, L * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_g_se, L * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_g_mr, L * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_lp, h_lp.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_res, h_res.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sw, d_sw_h.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_w7, d_w7_h.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_w128, d_w128_h.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_D, d_D_h.size() * sizeof(__nv_bfloat16)));

    CUDA_CHECK(cudaMemcpy(d_z, h_z.data(), h_z.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_lp, h_lp.data(), h_lp.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_res, h_res.data(), h_res.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sw, d_sw_h.data(), d_sw_h.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w7, d_w7_h.data(), d_w7_h.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w128, d_w128_h.data(), d_w128_h.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_D, d_D_h.data(), d_D_h.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    size_t lh = L * H;
    hyena_short_fir_gate_kernel<float><<<(lh + 255) / 256, 256, 0, stream>>>(d_z, d_sw, d_x2, d_u, L, H);
    hyena_fir_k7_epilogue_kernel<float><<<(lh + 255) / 256, 256, 0, stream>>>(d_u, d_x2, d_w7, nullptr, d_g_se, L, H);
    dim3 b128(32, 8), g128((H + 31) / 32, (L + 31) / 32);
    hyena_fir_k128_epilogue_kernel<float><<<g128, b128, 0, stream>>>(d_u, d_x2, d_w128, d_D, d_g_mr, L, H);

    std::vector<float> ref_se_f(lh), ref_mr_f(lh), h_u_full(lh), h_x2_full(lh);
    CUDA_CHECK(cudaMemcpyAsync(ref_se_f.data(), d_g_se, lh * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(ref_mr_f.data(), d_g_mr, lh * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_u_full.data(), d_u, lh * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_x2_full.data(), d_x2, lh * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Direct FP64 reference for LI steps [L_pre..L-1]
    int n_dec = L - L_pre;
    std::vector<double> ref_se(n_dec * H), ref_mr(n_dec * H), ref_li(n_dec * H);
    for (int t = L_pre; t < L; ++t) {
        for (int c = 0; c < H; ++c) {
            ref_se[(t - L_pre) * H + c] = ref_se_f[t * H + c];
            ref_mr[(t - L_pre) * H + c] = ref_mr_f[t * H + c];
            double conv = 0.0;
            for (int tau = 0; tau <= t; ++tau) {
                double ht = 0.0;
                for (int s = 0; s < S; ++s) {
                    ht += static_cast<double>(h_res[c * S + s]) *
                          std::exp(static_cast<double>(h_lp[c * S + s]) * (t - tau));
                }
                conv += static_cast<double>(h_u_full[tau * H + c]) * ht;
            }
            double y = conv + static_cast<double>(__bfloat162float(d_D_h[c])) * h_u_full[t * H + c];
            ref_li[(t - L_pre) * H + c] = y * h_x2_full[t * H + c];
        }
    }

    // Save prefill states at L_pre and run fused decode kernels for t = L_pre..L-1
    float *st_sh_se, *st_sh_mr, *st_sh_li, *st_se, *st_mr, *st_li, *d_out_step;
    int32_t* d_pos;
    CUDA_CHECK(cudaMalloc(&st_sh_se, 2 * 3 * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&st_sh_mr, 2 * 3 * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&st_sh_li, 2 * 3 * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&st_se, 6 * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&st_mr, 127 * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&st_li, H * S * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_step, H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pos, sizeof(int32_t)));

    save_short_state_kernel<float><<<(3 * H + 255) / 256, 256, 0, stream>>>(d_z, st_sh_se, L_pre, 3 * H);
    save_short_state_kernel<float><<<(3 * H + 255) / 256, 256, 0, stream>>>(d_z, st_sh_mr, L_pre, 3 * H);
    save_short_state_kernel<float><<<(3 * H + 255) / 256, 256, 0, stream>>>(d_z, st_sh_li, L_pre, 3 * H);
    save_inner_fir_state_kernel<float, false><<<(6 * H + 255) / 256, 256, 0, stream>>>(d_u, st_se, L_pre, H, 7);
    save_inner_fir_state_kernel<float, true><<<(127 * H + 255) / 256, 256, 0, stream>>>(d_u, st_mr, L_pre, H, 128);
    hcl_final_state_kernel<float><<<dim3(H, S), 256, 0, stream>>>(d_u, d_lp, st_li, L_pre, H, S);

    std::vector<float> got_se(n_dec * H), got_mr(n_dec * H), got_li(n_dec * H);
    for (int t = L_pre; t < L; ++t) {
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &t, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        const float* zt = d_z + static_cast<size_t>(t) * 3 * H;
        hyena_decode_fused_kernel<float, 0><<<(H + 255) / 256, 256, 0, stream>>>(
            zt, d_sw, st_sh_se, d_w7, nullptr, nullptr, st_se, nullptr, d_pos, d_out_step, H, S);
        CUDA_CHECK(cudaMemcpyAsync(got_se.data() + (t - L_pre) * H, d_out_step, H * sizeof(float), cudaMemcpyDeviceToHost, stream));

        hyena_decode_fused_kernel<float, 1><<<(H + 255) / 256, 256, 0, stream>>>(
            zt, d_sw, st_sh_mr, d_w128, nullptr, nullptr, st_mr, d_D, d_pos, d_out_step, H, S);
        CUDA_CHECK(cudaMemcpyAsync(got_mr.data() + (t - L_pre) * H, d_out_step, H * sizeof(float), cudaMemcpyDeviceToHost, stream));

        hyena_decode_fused_kernel<float, 2><<<(H + 255) / 256, 256, 0, stream>>>(
            zt, d_sw, st_sh_li, nullptr, d_lp, d_res, st_li, d_D, d_pos, d_out_step, H, S);
        CUDA_CHECK(cudaMemcpyAsync(got_li.data() + (t - L_pre) * H, d_out_step, H * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    check_close("HyenaDecode Fused SE (K=7)", got_se, ref_se, 1e-5);
    check_close("HyenaDecode Fused MR (K=128 Ring)", got_mr, ref_mr, 1e-4);
    check_close("HyenaDecode Fused LI (S=16)", got_li, ref_li, 1e-4);

    cudaFree(d_z); cudaFree(d_x2); cudaFree(d_u); cudaFree(d_g_se); cudaFree(d_g_mr);
    cudaFree(d_lp); cudaFree(d_res); cudaFree(d_sw); cudaFree(d_w7); cudaFree(d_w128); cudaFree(d_D);
    cudaFree(st_sh_se); cudaFree(st_sh_mr); cudaFree(st_sh_li);
    cudaFree(st_se); cudaFree(st_mr); cudaFree(st_li); cudaFree(d_out_step); cudaFree(d_pos);
}

// ----------------------------------------------------------------------------
// Test 10: Phase 2 Fused Attention Decode (Split-K 8-warp) vs Prefill FlashAttn
// ----------------------------------------------------------------------------
void test_attn_decode_equivalence(cudaStream_t stream) {
    std::mt19937 rng(808);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    const int L = 80, L_pre = 64, nH = 4, dh = 128, H = nH * dh;
    const double theta = 10000.0, rope_scale = 128.0;
    const float scale = 1.0f / std::sqrt(static_cast<float>(dh));

    std::vector<float> h_qkv(L * 3 * H);
    for (auto& v : h_qkv) v = dist(rng);

    float *d_qkv, *d_Q, *d_K, *d_V, *d_out_ref, *d_kc, *d_vc, *d_out_step;
    int32_t* d_pos;
    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Q, nH * L * dh * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_K, nH * L * dh * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_V, nH * L * dh * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_ref, L * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kc, nH * L * dh * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vc, nH * L * dh * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_step, H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pos, sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Full prefill reference
    size_t rn = static_cast<size_t>(L) * (2 * nH) * (dh / 2);
    split_qkv_neox_rope_kernel<float><<<(rn + 255) / 256, 256, 0, stream>>>(
        d_qkv, d_Q, d_K, d_V, L, nH, nH, dh, theta, rope_scale);
    causal_flash_attn_d128_kernel<float><<<dim3((L + 15) / 16, nH), dim3(32, 16), 0, stream>>>(
        d_Q, d_K, d_V, d_out_ref, L, nH, nH, scale);
    std::vector<float> ref_all(L * H);
    CUDA_CHECK(cudaMemcpyAsync(ref_all.data(), d_out_ref, L * H * sizeof(float), cudaMemcpyDeviceToHost, stream));

    // Prefill L_pre into KV cache, then decode L_pre..L-1
    size_t rn_pre = static_cast<size_t>(L_pre) * (2 * nH) * (dh / 2);
    split_qkv_neox_rope_kernel<float><<<(rn_pre + 255) / 256, 256, 0, stream>>>(
        d_qkv, d_Q, d_K, d_V, L_pre, nH, nH, dh, theta, rope_scale);
    size_t kv_n = static_cast<size_t>(nH) * L_pre * dh;
    copy_kv_prefill_to_cache_kernel<float><<<(kv_n + 255) / 256, 256, 0, stream>>>(
        d_K, d_V, d_kc, d_vc, nH, L_pre, L, dh);

    int n_dec = L - L_pre;
    std::vector<float> got(n_dec * H);
    for (int t = L_pre; t < L; ++t) {
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &t, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        attn_decode_d128_kernel<float><<<nH, dim3(32, 8), 0, stream>>>(
            d_qkv + static_cast<size_t>(t) * 3 * H, d_kc, d_vc, d_pos, d_out_step,
            nH, nH, L, theta, rope_scale, scale);
        CUDA_CHECK(cudaMemcpyAsync(got.data() + (t - L_pre) * H, d_out_step, H * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<double> ref(n_dec * H);
    for (int i = 0; i < n_dec * H; ++i) ref[i] = ref_all[L_pre * H + i];
    check_close("AttnDecode 8-Warp Split-K d128", got, ref, 1e-5);

    cudaFree(d_qkv); cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_out_ref);
    cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_out_step); cudaFree(d_pos);
}

// ----------------------------------------------------------------------------
// Test 11: Fused M=1 FP8-Weight GEMV
// ----------------------------------------------------------------------------
void test_gemv_fp8(cudaStream_t stream) {
    std::mt19937 rng(909);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const int N = 192, K = 512;
    const float sw = 0.0125f;
    std::vector<float> h_x(K);
    std::vector<__nv_fp8_e4m3> h_w(N * K);
    for (auto& v : h_x) v = dist(rng);
    for (auto& v : h_w) v = __nv_fp8_e4m3(dist(rng) * 100.0f);

    std::vector<double> ref(N, 0.0);
    for (int n = 0; n < N; ++n) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) acc += static_cast<double>(static_cast<float>(h_w[n * K + k])) * h_x[k];
        ref[n] = acc * sw;
    }

    float *d_x, *d_y, *d_sw;
    __nv_fp8_e4m3* d_w;
    CUDA_CHECK(cudaMalloc(&d_x, K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sw, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w, N * K * sizeof(__nv_fp8_e4m3)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sw, &sw, sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), N * K * sizeof(__nv_fp8_e4m3), cudaMemcpyHostToDevice));

    gemv_fp8_dequant_kernel<float><<<(N + 7) / 8, 256, 0, stream>>>(d_x, d_w, d_sw, d_y, N, K);
    std::vector<float> got(N);
    CUDA_CHECK(cudaMemcpyAsync(got.data(), d_y, N * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    check_close("Fused M=1 FP8-Weight GEMV", got, ref, 1e-4);

    // Static W8A8 FP8 GEMV (both 16B-aligned K=512 and unaligned K=133)
    const float sx = 0.025f;
    auto run_w8a8 = [&](const char* label, int Nt, int Kt) {
        std::vector<float> hx(Kt);
        std::vector<__nv_fp8_e4m3> hw(Nt * Kt);
        for (auto& v : hx) v = dist(rng);
        for (auto& v : hw) v = __nv_fp8_e4m3(dist(rng) * 100.0f);
        auto hxb = to_bf16_vec(hx);

        std::vector<double> ref_f(Nt, 0.0), ref_b(Nt, 0.0);
        for (int n = 0; n < Nt; ++n) {
            double af = 0.0, ab = 0.0;
            for (int k = 0; k < Kt; ++k) {
                float wv = static_cast<float>(hw[n * Kt + k]);
                float qf = static_cast<float>(__nv_fp8_e4m3(std::fmin(std::fmax(hx[k] / sx, -448.0f), 448.0f)));
                float qb = static_cast<float>(__nv_fp8_e4m3(std::fmin(std::fmax(__bfloat162float(hxb[k]) / sx, -448.0f), 448.0f)));
                af += static_cast<double>(wv) * qf;
                ab += static_cast<double>(wv) * qb;
            }
            ref_f[n] = af * (sx * sw);
            ref_b[n] = ab * (sx * sw);
        }

        float *tx, *ty, *tsx;
        __nv_bfloat16 *txb, *tyb;
        __nv_fp8_e4m3* tw;
        CUDA_CHECK(cudaMalloc(&tx, Kt * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&ty, Nt * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&tsx, sizeof(float)));
        CUDA_CHECK(cudaMalloc(&txb, Kt * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&tyb, Nt * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&tw, Nt * Kt * sizeof(__nv_fp8_e4m3)));
        CUDA_CHECK(cudaMemcpy(tx, hx.data(), Kt * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(txb, hxb.data(), Kt * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(tsx, &sx, sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(tw, hw.data(), Nt * Kt * sizeof(__nv_fp8_e4m3), cudaMemcpyHostToDevice));

        gemv_fp8_static_w8a8_kernel<float><<<(Nt + 7) / 8, 256, 0, stream>>>(tx, tw, tsx, d_sw, ty, Nt, Kt);
        gemv_fp8_static_w8a8_kernel<__nv_bfloat16><<<(Nt + 7) / 8, 256, 0, stream>>>(txb, tw, tsx, d_sw, tyb, Nt, Kt);

        std::vector<float> gf(Nt);
        std::vector<__nv_bfloat16> gb_raw(Nt);
        CUDA_CHECK(cudaMemcpyAsync(gf.data(), ty, Nt * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(gb_raw.data(), tyb, Nt * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> gb(Nt);
        for (int i = 0; i < Nt; ++i) gb[i] = __bfloat162float(gb_raw[i]);

        check_close((std::string(label) + " FP32").c_str(), gf, ref_f, 1e-4);
        check_close((std::string(label) + " BF16").c_str(), gb, ref_b, 2e-2, 2e-2);

        cudaFree(tx); cudaFree(ty); cudaFree(tsx); cudaFree(txb); cudaFree(tyb); cudaFree(tw);
    };
    run_w8a8("Fused M=1 W8A8 FP8 GEMV K=512", 192, 512);
    run_w8a8("Fused M=1 W8A8 FP8 GEMV K=133", 64, 133);

    cudaFree(d_x); cudaFree(d_y); cudaFree(d_sw); cudaFree(d_w);
}

// ----------------------------------------------------------------------------
// Test 12: Batched B > 1 Decode Equivalence (Hyena SE/MR/LI + Attn Split-K)
// Verifies heterogeneous d_pos[b] matches single-sequence decode bit-for-bit!
// ----------------------------------------------------------------------------
void test_batch_decode_equivalence(cudaStream_t stream) {
    std::mt19937 rng(1212);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    const int B = 4, H = 64, S = 16, nH = 4, nKV = 2, dh = 128, max_len = 64;
    const int H3 = 3 * H;
    const int32_t h_pos[B] = {3, 17, 42, 9};

    // 1. Batched Hyena-MR (ring buffer) vs single-sequence Hyena-MR
    const int K = 128, KM1 = 127;
    std::vector<float> h_z(B * H3), h_ss(B * 2 * H3), h_is(B * KM1 * H);
    std::vector<float> h_sw(H3 * 3), h_cw(H * K), h_D(H);
    for (auto& v : h_z) v = dist(rng);
    for (auto& v : h_ss) v = dist(rng);
    for (auto& v : h_is) v = dist(rng);
    for (auto& v : h_sw) v = dist(rng);
    for (auto& v : h_cw) v = dist(rng);
    for (auto& v : h_D) v = dist(rng);
    auto b_sw = to_bf16_vec(h_sw);
    auto b_cw = to_bf16_vec(h_cw);
    auto b_D = to_bf16_vec(h_D);

    float *d_zb, *d_ssb, *d_isb, *d_gb;
    float *d_zs, *d_sss, *d_iss, *d_gs;
    __nv_bfloat16 *d_sw, *d_cw, *d_D;
    int32_t *d_posb, *d_poss;
    CUDA_CHECK(cudaMalloc(&d_zb, h_z.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ssb, h_ss.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_isb, h_is.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gb, B * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_zs, H3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sss, 2 * H3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_iss, KM1 * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gs, H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sw, b_sw.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_cw, b_cw.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_D, b_D.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_posb, B * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_poss, sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_zb, h_z.data(), h_z.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ssb, h_ss.data(), h_ss.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_isb, h_is.data(), h_is.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sw, b_sw.data(), b_sw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, b_cw.data(), b_cw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_D, b_D.data(), b_D.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_posb, h_pos, B * sizeof(int32_t), cudaMemcpyHostToDevice));

    hyena_decode_fused_batch_kernel<float, 1><<<dim3((H + 255) / 256, B), 256, 0, stream>>>(
        d_zb, d_sw, d_ssb, d_cw, nullptr, nullptr, d_isb, d_D, d_posb, d_gb, B, H, S, static_cast<size_t>(KM1) * H);

    std::vector<float> got_hb(B * H);
    std::vector<double> ref_hb(B * H);
    CUDA_CHECK(cudaMemcpyAsync(got_hb.data(), d_gb, B * H * sizeof(float), cudaMemcpyDeviceToHost, stream));
    for (int b = 0; b < B; ++b) {
        CUDA_CHECK(cudaMemcpy(d_zs, h_z.data() + b * H3, H3 * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sss, h_ss.data() + b * 2 * H3, 2 * H3 * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_iss, h_is.data() + b * KM1 * H, KM1 * H * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_poss, &h_pos[b], sizeof(int32_t), cudaMemcpyHostToDevice));
        hyena_decode_fused_kernel<float, 1><<<(H + 255) / 256, 256, 0, stream>>>(
            d_zs, d_sw, d_sss, d_cw, nullptr, nullptr, d_iss, d_D, d_poss, d_gs, H, S);
        std::vector<float> tmp(H);
        CUDA_CHECK(cudaMemcpyAsync(tmp.data(), d_gs, H * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int c = 0; c < H; ++c) ref_hb[b * H + c] = tmp[c];
    }
    check_close("Batched B=4 Hyena-MR Ring Decode", got_hb, ref_hb, 1e-7, 1e-7);

    cudaFree(d_zb); cudaFree(d_ssb); cudaFree(d_isb); cudaFree(d_gb);
    cudaFree(d_zs); cudaFree(d_sss); cudaFree(d_iss); cudaFree(d_gs);
    cudaFree(d_sw); cudaFree(d_cw); cudaFree(d_D);

    // 2. Batched Attention Split-K Decode (GQA nH=4, nKV=2, heterogeneous pos) vs single-seq
    int qkv_dim = (nH + 2 * nKV) * dh;
    size_t kv_slot = static_cast<size_t>(nKV) * max_len * dh;
    std::vector<float> h_qkv(B * qkv_dim), h_kc(B * kv_slot), h_vc(B * kv_slot);
    for (auto& v : h_qkv) v = dist(rng);
    for (auto& v : h_kc) v = dist(rng);
    for (auto& v : h_vc) v = dist(rng);

    float *d_qkvb, *d_kcb, *d_vcb, *d_ob;
    float *d_qkvs, *d_kcs, *d_vcs, *d_os;
    CUDA_CHECK(cudaMalloc(&d_qkvb, h_qkv.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kcb, h_kc.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vcb, h_vc.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ob, B * nH * dh * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qkvs, qkv_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kcs, kv_slot * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vcs, kv_slot * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_os, nH * dh * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_qkvb, h_qkv.data(), h_qkv.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kcb, h_kc.data(), h_kc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vcb, h_vc.data(), h_vc.size() * sizeof(float), cudaMemcpyHostToDevice));

    float scale = 1.0f / std::sqrt(static_cast<float>(dh));
    attn_decode_d128_batch_kernel<float><<<dim3(nH, B), dim3(32, 8), 0, stream>>>(
        d_qkvb, d_kcb, d_vcb, d_posb, d_ob, B, nH, nKV, max_len, 10000.0, 1.0, scale);

    std::vector<float> got_ab(B * nH * dh);
    std::vector<double> ref_ab(B * nH * dh);
    CUDA_CHECK(cudaMemcpyAsync(got_ab.data(), d_ob, got_ab.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    for (int b = 0; b < B; ++b) {
        CUDA_CHECK(cudaMemcpy(d_qkvs, h_qkv.data() + b * qkv_dim, qkv_dim * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kcs, h_kc.data() + b * kv_slot, kv_slot * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vcs, h_vc.data() + b * kv_slot, kv_slot * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_poss, &h_pos[b], sizeof(int32_t), cudaMemcpyHostToDevice));
        attn_decode_d128_kernel<float><<<nH, dim3(32, 8), 0, stream>>>(
            d_qkvs, d_kcs, d_vcs, d_poss, d_os, nH, nKV, max_len, 10000.0, 1.0, scale);
        std::vector<float> tmp(nH * dh);
        CUDA_CHECK(cudaMemcpyAsync(tmp.data(), d_os, tmp.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int i = 0; i < nH * dh; ++i) ref_ab[b * nH * dh + i] = tmp[i];
    }
    check_close("Batched B=4 Attn Split-K GQA Decode", got_ab, ref_ab, 1e-7, 1e-7);

    cudaFree(d_qkvb); cudaFree(d_kcb); cudaFree(d_vcb); cudaFree(d_ob);
    cudaFree(d_qkvs); cudaFree(d_kcs); cudaFree(d_vcs); cudaFree(d_os);
    cudaFree(d_posb); cudaFree(d_poss);
}

}  // namespace

int main() {
    std::printf("=== vdna Kernel Unit Tests | %s (sm_%d) ===\n",
                get_device_name().c_str(), get_device_sm());
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    test_rms_norm(stream);
    test_mlp_gate(stream);
    test_short_fir(stream);
    test_inner_fir(stream, 7, false);
    test_inner_fir(stream, 128, true);
    test_hyena_li(stream);
    test_rope_flash_attn(stream);
    test_flash_attn_tc_bf16(stream);
    test_fp8_hopper_and_cublaslt(stream);
    test_score_logits(stream);
    test_vmm_arena();
    test_hyena_decode_equivalence(stream);
    test_attn_decode_equivalence(stream);
    test_gemv_fp8(stream);
    test_batch_decode_equivalence(stream);

    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("\nResult: %s (%d failures)\n", g_failed == 0 ? "ALL PASSED" : "FAILED", g_failed);
    return g_failed == 0 ? 0 : 1;
}
