#include "common/cuda_utils.cuh"
#include "common/gemm_ops.cuh"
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
                 double max_abs_tol,
                 double max_rel_tol = 1e-4) {
    double max_abs = 0.0;
    double max_rel = 0.0;
    size_t worst_idx = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            std::printf("[FAIL] %s: non-finite value at idx %zu (got=%f, ref=%g)\n",
                        name, i, got[i], ref[i]);
            ++g_failed;
            return;
        }
        double a = std::abs(static_cast<double>(got[i]) - ref[i]);
        double r = a / std::max(1e-12, std::abs(ref[i]));
        if (a > max_abs) {
            max_abs = a;
            worst_idx = i;
        }
        if (r > max_rel) max_rel = r;
    }
    bool ok = (max_abs <= max_abs_tol) || (max_rel <= max_rel_tol);
    std::printf("[%s] %-36s max_abs=%.3e  max_rel=%.3e (worst idx=%zu: got=%.6g ref=%.6g)\n",
                ok ? "PASS" : "FAIL", name, max_abs, max_rel,
                worst_idx, got[worst_idx], ref[worst_idx]);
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
    // Inject extreme 1e16 residual scale on row 5 (Evo 2 stress test!)
    for (int i = 0; i < H; ++i) {
        h_x[5 * H + i] *= 1e16f;
        h_r[5 * H + i] *= 1e16f;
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

    check_close("Evo2RMSNorm (FP32 + 1e16 stress)", got_y, ref_y, 1e-5, 1e-5);
    check_close("Evo2RMSNorm fused residual", got_s, ref_s, 1e-5, 1e-6);

    cudaFree(d_x); cudaFree(d_r); cudaFree(d_y); cudaFree(d_s); cudaFree(d_w);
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

}  // namespace

int main() {
    std::printf("=== vdna Kernel Unit Tests | %s (sm_%d) ===\n",
                get_device_name().c_str(), get_device_sm());
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    test_rms_norm(stream);
    test_short_fir(stream);
    test_inner_fir(stream, 7, false);
    test_inner_fir(stream, 128, true);
    test_hyena_li(stream);
    test_rope_flash_attn(stream);
    test_fp8_hopper_and_cublaslt(stream);
    test_score_logits(stream);
    test_vmm_arena();

    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("\nResult: %s (%d failures)\n", g_failed == 0 ? "ALL PASSED" : "FAILED", g_failed);
    return g_failed == 0 ? 0 : 1;
}
