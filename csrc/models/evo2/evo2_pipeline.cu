#include "evo2_pipeline.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>

namespace vdna {
namespace evo2 {

namespace {

std::pair<int32_t, double> sample_from_logits_pp(const std::vector<float>& logits,
                                                 const SampleConfig& sc,
                                                 std::mt19937_64& rng) {
    int V = static_cast<int>(logits.size());
    double max_raw = -1e300;
    for (int v = 0; v < V; ++v) {
        if (!std::isfinite(logits[v])) {
            throw std::runtime_error("Non-finite logit encountered during pipeline sampling");
        }
        if (logits[v] > max_raw) max_raw = logits[v];
    }
    double sum_exp_raw = 0.0;
    for (int v = 0; v < V; ++v) sum_exp_raw += std::exp(static_cast<double>(logits[v]) - max_raw);
    double lse_raw = max_raw + std::log(sum_exp_raw);

    std::vector<int> cands;
    if (sc.dna_only) {
        cands = {65, 67, 71, 84};
    } else {
        cands.resize(V);
        std::iota(cands.begin(), cands.end(), 0);
    }

    if (sc.temperature <= 0.0f || sc.top_k == 1) {
        int best = cands[0];
        float best_val = logits[best];
        for (int v : cands) {
            if (logits[v] > best_val) {
                best_val = logits[v];
                best = v;
            }
        }
        return {best, static_cast<double>(logits[best]) - lse_raw};
    }

    std::sort(cands.begin(), cands.end(), [&](int a, int b) { return logits[a] > logits[b]; });
    if (sc.top_k > 0 && sc.top_k < static_cast<int>(cands.size())) cands.resize(sc.top_k);

    double inv_t = 1.0 / static_cast<double>(sc.temperature);
    double max_c = static_cast<double>(logits[cands[0]]) * inv_t;
    std::vector<double> probs(cands.size());
    double sum_p = 0.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        probs[i] = std::exp(static_cast<double>(logits[cands[i]]) * inv_t - max_c);
        sum_p += probs[i];
    }
    for (double& p : probs) p /= sum_p;

    if (sc.top_p > 0.0f && sc.top_p < 1.0f) {
        double cum = 0.0;
        size_t keep = 1;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            keep = i + 1;
            if (cum >= static_cast<double>(sc.top_p)) break;
        }
        cands.resize(keep);
        probs.resize(keep);
        double renorm = 0.0;
        for (double p : probs) renorm += p;
        for (double& p : probs) p /= renorm;
    }

    std::uniform_real_distribution<double> u01(0.0, 1.0);
    double u = u01(rng);
    double acc = 0.0;
    int chosen = cands.back();
    for (size_t i = 0; i < probs.size(); ++i) {
        acc += probs[i];
        if (u <= acc) {
            chosen = cands[i];
            break;
        }
    }
    return {chosen, static_cast<double>(logits[chosen]) - lse_raw};
}

}  // namespace

Evo2PipelineEngine::~Evo2PipelineEngine() { release(); }

void Evo2PipelineEngine::release() {
    for (size_t g = 0; g < cached_states_.size(); ++g) {
        if (g < device_ids_.size()) cudaSetDevice(device_ids_[g]);
        if (cached_states_[g]) cached_states_[g]->release();
    }
    cached_states_.clear();
    stages_.clear();
    device_ids_.clear();
    loaded_ = false;
}

void Evo2PipelineEngine::load(const std::string& cudw_path,
                              const std::vector<int>& device_ids,
                              PrecisionMode precision,
                              Fp8Mode fp8_mode) {
    release();
    if (device_ids.empty()) {
        throw std::invalid_argument("Evo2PipelineEngine::load requires at least one CUDA device");
    }
    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    for (int d : device_ids) {
        if (d < 0 || d >= dev_count) {
            throw std::invalid_argument("Invalid CUDA device id " + std::to_string(d) +
                                        " (visible count=" + std::to_string(dev_count) + ")");
        }
    }

    WeightSlab probe;
    probe.inspect_header(cudw_path);
    cfg_ = Evo2Config::from_json(probe.meta_json());
    precision_ = precision;
    device_ids_ = device_ids;

    int G = static_cast<int>(device_ids_.size());
    int N = cfg_.num_hidden_layers;
    if (G > N) G = N;
    device_ids_.resize(G);

    // Enable P2P between adjacent pipeline stages where hardware supports it
    for (int g = 0; g + 1 < G; ++g) {
        int can_access = 0;
        if (cudaDeviceCanAccessPeer(&can_access, device_ids_[g], device_ids_[g + 1]) == cudaSuccess &&
            can_access) {
            cudaSetDevice(device_ids_[g]);
            cudaError_t e = cudaDeviceEnablePeerAccess(device_ids_[g + 1], 0);
            if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        }
        if (cudaDeviceCanAccessPeer(&can_access, device_ids_[g + 1], device_ids_[g]) == cudaSuccess &&
            can_access) {
            cudaSetDevice(device_ids_[g + 1]);
            cudaError_t e = cudaDeviceEnablePeerAccess(device_ids_[g], 0);
            if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        }
    }

    stages_.resize(G);
    for (int g = 0; g < G; ++g) {
        int l_beg = (N * g) / G;
        int l_end = (N * (g + 1)) / G;
        stages_[g] = std::make_unique<Evo2Engine>();
        stages_[g]->load_stage(cudw_path, device_ids_[g], l_beg, l_end,
                               (g == 0), (g == G - 1), precision, fp8_mode);
    }
    loaded_ = true;
}

size_t Evo2PipelineEngine::total_weights_bytes() const {
    size_t tot = 0;
    for (const auto& st : stages_) tot += st->weights().total_bytes();
    return tot;
}

size_t Evo2PipelineEngine::total_peak_arena_bytes() const {
    size_t tot = 0;
    for (const auto& st : stages_) tot += st->arena_stats().peak_used_bytes;
    return tot;
}

size_t Evo2PipelineEngine::total_mapped_arena_bytes() const {
    size_t tot = 0;
    for (const auto& st : stages_) tot += st->arena_stats().physical_mapped_bytes;
    return tot;
}

bool Evo2PipelineEngine::all_vmm_active() const {
    if (stages_.empty()) return false;
    for (const auto& st : stages_) {
        if (!st->arena_stats().vmm_active) return false;
    }
    return true;
}

size_t Evo2PipelineEngine::trim_all(size_t keep_bytes) {
    size_t reclaimed = 0;
    for (size_t g = 0; g < stages_.size(); ++g) {
        CUDA_CHECK(cudaSetDevice(device_ids_[g]));
        if (g < cached_states_.size() && cached_states_[g]) cached_states_[g]->invalidate_graph();
        reclaimed += stages_[g]->trim_arena(keep_bytes);
    }
    return reclaimed;
}

void Evo2PipelineEngine::prefill_pipeline(const std::vector<int32_t>& tokens,
                                          const std::vector<std::string>& capture_layers,
                                          bool return_logits,
                                          bool last_token_logits_only,
                                          std::vector<std::unique_ptr<Evo2DecodeState>>* save_states,
                                          std::vector<float>* out_logits_host,
                                          ScoreResult* out_score,
                                          bool keep_per_token,
                                          std::unordered_map<std::string, LayerCapture>& captures) {
    int G = static_cast<int>(stages_.size());
    int L = static_cast<int>(tokens.size());
    int H = cfg_.hidden_size;
    int V = cfg_.vocab_size;
    size_t elem = (precision_ == PrecisionMode::Fast) ? sizeof(__nv_bfloat16) : sizeof(float);
    size_t x_bytes = static_cast<size_t>(L) * H * elem;

    // Allocate one small staging activation buffer per hop
    void* prev_x = nullptr;
    int prev_dev = -1;

    for (int g = 0; g < G; ++g) {
        auto& st = *stages_[g];
        int dev = device_ids_[g];
        CUDA_CHECK(cudaSetDevice(dev));
        ArenaScope sc(st.arena());

        void* cur_in = nullptr;
        if (g > 0) {
            cur_in = st.arena().alloc<uint8_t>(x_bytes);
            CUDA_CHECK(cudaMemcpyPeerAsync(cur_in, dev, prev_x, prev_dev, x_bytes, st.stream()));
            CUDA_CHECK(cudaStreamSynchronize(st.stream()));
            // Free previous stage's hop buffer now that transfer finished
            CUDA_CHECK(cudaSetDevice(prev_dev));
            CUDA_CHECK(cudaFree(prev_x));
            prev_x = nullptr;
            CUDA_CHECK(cudaSetDevice(dev));
        }

        void* cur_out = nullptr;
        if (g + 1 < G) {
            CUDA_CHECK(cudaMalloc(&cur_out, x_bytes));
        }

        float* d_logits = nullptr;
        if (g == G - 1 && return_logits) {
            int lm_rows = last_token_logits_only ? 1 : L;
            d_logits = st.arena().alloc<float>(static_cast<size_t>(lm_rows) * V);
        }

        Evo2DecodeState* ss = (save_states != nullptr) ? (*save_states)[g].get() : nullptr;
        st.run_stage_prefill(tokens, cur_in, cur_out, d_logits, capture_layers, captures,
                             ss, (g == G - 1) && return_logits, last_token_logits_only);
        CUDA_CHECK(cudaStreamSynchronize(st.stream()));

        if (g == G - 1) {
            if (out_score != nullptr && d_logits != nullptr) {
                *out_score = st.score_from_logits_device(tokens, d_logits, keep_per_token);
            }
            if (out_logits_host != nullptr && d_logits != nullptr) {
                int lm_rows = last_token_logits_only ? 1 : L;
                out_logits_host->resize(static_cast<size_t>(lm_rows) * V);
                CUDA_CHECK(cudaMemcpyAsync(out_logits_host->data(), d_logits,
                                           static_cast<size_t>(lm_rows) * V * sizeof(float),
                                           cudaMemcpyDeviceToHost, st.stream()));
                CUDA_CHECK(cudaStreamSynchronize(st.stream()));
            }
        }

        prev_x = cur_out;
        prev_dev = dev;
    }
    if (prev_x) {
        cudaSetDevice(prev_dev);
        cudaFree(prev_x);
    }
}

ScoreResult Evo2PipelineEngine::score_tokens(const std::vector<int32_t>& tokens, bool keep_per_token) {
    if (!loaded_) throw std::runtime_error("Evo2PipelineEngine not loaded");
    if (tokens.size() < 2) throw std::runtime_error("score_tokens requires at least 2 tokens");
    auto t0 = std::chrono::steady_clock::now();
    ScoreResult r;
    std::unordered_map<std::string, LayerCapture> empty_caps;
    prefill_pipeline(tokens, {}, true, false, nullptr, nullptr, &r, keep_per_token, empty_caps);
    auto t1 = std::chrono::steady_clock::now();
    r.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return r;
}

ScoreResult Evo2PipelineEngine::score_sequence(const std::string& seq,
                                               bool prepend_bos,
                                               bool average_rc,
                                               bool keep_per_token) {
    auto fwd = score_tokens(Evo2Engine::tokenize(seq, prepend_bos), keep_per_token);
    if (!average_rc) return fwd;
    auto rc = score_tokens(Evo2Engine::tokenize(Evo2Engine::reverse_complement(seq), prepend_bos), false);
    fwd.mean_logprob = 0.5 * (fwd.mean_logprob + rc.mean_logprob);
    fwd.mean_nll = -fwd.mean_logprob;
    fwd.sum_logprob = 0.5 * (fwd.sum_logprob + rc.sum_logprob);
    fwd.accuracy = 0.5 * (fwd.accuracy + rc.accuracy);
    fwd.elapsed_ms += rc.elapsed_ms;
    return fwd;
}

ForwardResult Evo2PipelineEngine::forward(const std::vector<int32_t>& tokens,
                                          const std::vector<std::string>& capture_layers,
                                          bool return_logits) {
    if (!loaded_) throw std::runtime_error("Evo2PipelineEngine not loaded");
    if (tokens.empty()) throw std::runtime_error("forward requires non-empty tokens");
    auto t0 = std::chrono::steady_clock::now();
    ForwardResult res;
    res.L = static_cast<int>(tokens.size());
    res.V = cfg_.vocab_size;
    prefill_pipeline(tokens, capture_layers, return_logits, false, nullptr,
                     return_logits ? &res.logits_f32 : nullptr, nullptr, false, res.layers);
    auto t1 = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

void Evo2PipelineEngine::decode_step_pipeline(int32_t token_id,
                                              std::vector<std::unique_ptr<Evo2DecodeState>>& states,
                                              std::vector<float>& out_logits,
                                              bool use_cuda_graph) {
    int G = static_cast<int>(stages_.size());
    size_t elem = (precision_ == PrecisionMode::Fast) ? sizeof(__nv_bfloat16) : sizeof(float);
    size_t x_bytes = static_cast<size_t>(cfg_.hidden_size) * elem;
    std::vector<int32_t> toks = {token_id};

    for (int g = 0; g < G; ++g) {
        if (g > 0) {
            CUDA_CHECK(cudaSetDevice(device_ids_[g]));
            CUDA_CHECK(cudaMemcpyPeerAsync(states[g]->d_x, device_ids_[g],
                                           states[g - 1]->d_x, device_ids_[g - 1],
                                           x_bytes, stages_[g]->stream()));
        }
        stages_[g]->run_stage_decode_step(toks, *states[g],
                                          (g == G - 1) ? &out_logits : nullptr,
                                          use_cuda_graph);
    }
}

GenerateResult Evo2PipelineEngine::generate(const std::string& prompt, const SampleConfig& sc) {
    if (!loaded_) throw std::runtime_error("Evo2PipelineEngine not loaded");
    auto prompt_tokens = Evo2Engine::tokenize(prompt, false);
    if (prompt_tokens.empty()) throw std::runtime_error("generate requires non-empty prompt");
    if (sc.n_tokens <= 0) return GenerateResult{};

    int G = static_cast<int>(stages_.size());
    int max_len = static_cast<int>(prompt_tokens.size()) + sc.n_tokens;
    bool bf16 = (precision_ == PrecisionMode::Fast);

    if (static_cast<int>(cached_states_.size()) != G) {
        for (size_t g = 0; g < cached_states_.size(); ++g) {
            if (g < device_ids_.size()) cudaSetDevice(device_ids_[g]);
            if (cached_states_[g]) cached_states_[g]->release();
        }
        cached_states_.clear();
        cached_states_.reserve(G);
        for (int g = 0; g < G; ++g) cached_states_.push_back(std::make_unique<Evo2DecodeState>());
    }
    for (int g = 0; g < G; ++g) {
        CUDA_CHECK(cudaSetDevice(device_ids_[g]));
        cached_states_[g]->allocate(cfg_, max_len, bf16, 1,
                                    stages_[g]->layer_begin(), stages_[g]->layer_end());
    }

    std::mt19937_64 rng(sc.seed);
    std::vector<float> logits;
    std::unordered_map<std::string, LayerCapture> empty_caps;

    GenerateResult res;
    auto tp0 = std::chrono::steady_clock::now();
    prefill_pipeline(prompt_tokens, {}, true, true, &cached_states_, &logits, nullptr, false, empty_caps);
    auto tp1 = std::chrono::steady_clock::now();
    res.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    res.generated_tokens.reserve(sc.n_tokens);

    double sum_lp = 0.0;
    auto td0 = std::chrono::steady_clock::now();
    for (int step = 0; step < sc.n_tokens; ++step) {
        auto [tok, lp] = sample_from_logits_pp(logits, sc, rng);
        res.generated_tokens.push_back(tok);
        sum_lp += lp;
        if (step + 1 < sc.n_tokens) {
            decode_step_pipeline(tok, cached_states_, logits, sc.use_cuda_graph);
        }
    }
    auto td1 = std::chrono::steady_clock::now();

    res.generated_seq = Evo2Engine::detokenize(res.generated_tokens);
    res.mean_logprob = sum_lp / static_cast<double>(sc.n_tokens);
    res.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    res.decode_tok_per_sec = (res.decode_ms > 0.0) ? (sc.n_tokens / (res.decode_ms * 1e-3)) : 0.0;
    res.graph_used = sc.use_cuda_graph;
    return res;
}

DecodeParityReport Evo2PipelineEngine::verify_prefill_vs_decode(const std::vector<int32_t>& tokens,
                                                                int prefill_len,
                                                                bool use_cuda_graph) {
    if (!loaded_) throw std::runtime_error("Evo2PipelineEngine not loaded");
    int L = static_cast<int>(tokens.size());
    if (prefill_len < 1 || prefill_len >= L) {
        throw std::invalid_argument("verify_prefill_vs_decode: invalid prefill_len");
    }
    int steps = L - prefill_len;
    int V = cfg_.vocab_size;

    auto ref = forward(tokens, {}, true);

    int G = static_cast<int>(stages_.size());
    bool bf16 = (precision_ == PrecisionMode::Fast);
    std::vector<std::unique_ptr<Evo2DecodeState>> states;
    states.reserve(G);
    for (int g = 0; g < G; ++g) {
        CUDA_CHECK(cudaSetDevice(device_ids_[g]));
        auto st = std::make_unique<Evo2DecodeState>();
        st->allocate(cfg_, L + 8, bf16, 1,
                     stages_[g]->layer_begin(), stages_[g]->layer_end());
        states.push_back(std::move(st));
    }

    std::vector<int32_t> prefix(tokens.begin(), tokens.begin() + prefill_len);
    std::vector<float> cur_logits;
    std::unordered_map<std::string, LayerCapture> empty_caps;
    prefill_pipeline(prefix, {}, true, true, &states, &cur_logits, nullptr, false, empty_caps);

    DecodeParityReport rep;
    rep.prefill_len = prefill_len;
    rep.decode_steps = steps;
    double sum_cos = 0.0;

    for (int s = 0; s < steps; ++s) {
        decode_step_pipeline(tokens[prefill_len + s], states, cur_logits, use_cuda_graph);
        int pos = prefill_len + s;
        const float* r = ref.logits_f32.data() + static_cast<size_t>(pos) * V;
        double dot = 0.0, nr = 0.0, nd = 0.0;
        int arg_r = 0, arg_d = 0;
        for (int v = 0; v < V; ++v) {
            double rv = r[v], dv = cur_logits[v];
            dot += rv * dv;
            nr += rv * rv;
            nd += dv * dv;
            double ad = std::abs(rv - dv);
            if (ad > rep.max_abs_diff) rep.max_abs_diff = ad;
            if (r[v] > r[arg_r]) arg_r = v;
            if (cur_logits[v] > cur_logits[arg_d]) arg_d = v;
        }
        double cos = dot / (std::sqrt(nr) * std::sqrt(nd) + 1e-12);
        sum_cos += cos;
        if (cos < rep.min_cos) rep.min_cos = cos;
        if (arg_r == arg_d) ++rep.argmax_matches;
    }
    rep.mean_cos = sum_cos / static_cast<double>(steps);
    rep.passed = (rep.min_cos >= 0.9999 && rep.argmax_matches == steps);

    for (int g = 0; g < G; ++g) {
        cudaSetDevice(device_ids_[g]);
        states[g]->release();
    }
    return rep;
}

}  // namespace evo2
}  // namespace vdna
