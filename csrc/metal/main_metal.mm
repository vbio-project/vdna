#include "borzoi/borzoi_metal.hpp"
#include "common/model_registry.hpp"
#include "common/serve_ipc.hpp"
#include "dnabert2/dnabert2_metal.hpp"
#include "enformer/enformer_metal.hpp"
#include "evo2/evo2_metal.hpp"
#include "metal_ctx.hpp"
#include "models/evo2/evo2_config.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

void print_usage() {
    std::fprintf(stderr,
                 "vdna (Apple Silicon Metal) - Native Genomic Foundation Model Engine\n\n"
                 "Usage:\n"
                 "  vdna devices      [--json]\n"
                 "  vdna info         --weights <model.cudw>\n"
                 "  vdna score        --weights <evo2.cudw> [--seq <DNA> | --prompts-csv <csv> | --fasta <fa>]\n"
                 "                    [--expected-loss <f>] [--tol <f>] [--bos] [--rc] [--fast | --exact]\n"
                 "  vdna generate     --weights <evo2.cudw> --prompt <DNA> [--n-tokens <N>] [--temp <f>]\n"
                 "                    [--top-k <K>] [--top-p <P>] [--seed <S>] [--dna-only] [--fast | --exact]\n"
                 "  vdna check-decode --weights <evo2.cudw> [--seq <DNA>] [--prefill-len <N>] [--fast | --exact]\n"
                 "  vdna embed        --weights <model.cudw> [--seq <DNA> | --fasta <fa>] [--layer <name>...]\n"
                 "                    [--out-dir <dir>] [--logits] [--head human|mouse|both|none] [--target-length <N>]\n"
                 "                    [--fast | --exact]\n"
                 "  vdna predict      --weights <model.cudw> [--seq <DNA> | --fasta <fa>] [--head human|mouse|both|none]\n"
                 "                    [--target-length <N>] [--layer <name>...] [--out-dir <dir>] [--fast | --exact]\n"
                 "  vdna serve        --weights <model.cudw> [--fast | --exact]\n");
}

std::vector<std::string> read_prompts_csv(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open prompts CSV: " + path);
    std::vector<std::string> seqs;
    std::string line;
    bool first = true;
    while (std::getline(f, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line.empty()) continue;
        if (first && (line == "seq" || line == "sequence" || line == "prompt" || line == "seqs")) {
            first = false;
            continue;
        }
        first = false;
        size_t comma = line.find(',');
        std::string s = (comma != std::string::npos) ? line.substr(0, comma) : line;
        if (s.size() >= 2 && s.front() == '"' && s.back() == '"') s = s.substr(1, s.size() - 2);
        if (!s.empty()) seqs.push_back(std::move(s));
    }
    return seqs;
}

std::vector<std::pair<std::string, std::string>> read_fasta(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open FASTA: " + path);
    std::vector<std::pair<std::string, std::string>> records;
    std::string line, cur_name, cur_seq;
    while (std::getline(f, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line.empty()) continue;
        if (line[0] == '>') {
            if (!cur_seq.empty()) {
                records.emplace_back(cur_name, cur_seq);
                cur_seq.clear();
            }
            cur_name = line.substr(1);
        } else {
            cur_seq += line;
        }
    }
    if (!cur_seq.empty()) records.emplace_back(cur_name.empty() ? "seq0" : cur_name, cur_seq);
    return records;
}

void write_f32_bin(const std::string& path, const std::vector<float>& data) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot write output file: " + path);
    f.write(reinterpret_cast<const char*>(data.data()),
            static_cast<std::streamsize>(data.size() * sizeof(float)));
}

int run_evo2_serve_metal(vdna::metal::Evo2MetalEngine& engine) {
    using namespace vdna::serve;
    auto st = engine.arena_stats();
    std::ostringstream extra;
    extra << "\"backend\":\"metal\",\"device\":" << json_escape(engine.device_name())
          << ",\"model_type\":\"striped_hyena2\""
          << ",\"weights_mb\":" << fmt_double(engine.weights().total_bytes() / (1024.0 * 1024.0), 2);
    emit_ready_banner(engine.config().source_config, st.vmm_active,
                      st.physical_mapped_bytes / (1024.0 * 1024.0), extra.str());
    std::string line;
    bool overflow = false;
    while (read_json_line(std::cin, line, overflow)) {
        if (overflow) { emit_error_reply("", "Request exceeds 64 MiB limit"); continue; }
        if (line.empty()) continue;
        std::string req_id;
        try {
            auto req = parse_json(line);
            req_id = req.get_id_string("id");
            std::string op = req.get_string("op", "");
            if (op == "quit" || op == "shutdown") {
                emit_json_line("{\"id\":" + json_escape(req_id) + ",\"ok\":true,\"event\":\"shutdown\"}");
                return 0;
            } else if (op == "ping") {
                emit_json_line("{\"id\":" + json_escape(req_id) + ",\"ok\":true,\"pong\":true}");
            } else if (op == "stats") {
                auto a = engine.arena_stats();
                auto dev = vdna::metal::query_metal_device();
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"backend\":\"metal\",\"model_type\":\"striped_hyena2\""
                    << ",\"vmm_active\":true"
                    << ",\"vmm_mapped_mb\":" << fmt_double(a.physical_mapped_bytes / (1024.0 * 1024.0), 2)
                    << ",\"vmm_peak_mb\":" << fmt_double(a.peak_used_bytes / (1024.0 * 1024.0), 2)
                    << ",\"vram_used_mb\":" << fmt_double(dev.current_alloc_mb, 2)
                    << ",\"vram_free_mb\":" << fmt_double(std::max(0.0, dev.recommended_max_mb - dev.current_alloc_mb), 2)
                    << ",\"prefix_cache_entries\":" << engine.prefix_cache_size()
                    << "}";
                emit_json_line(oss.str());
            } else if (op == "trim") {
                int64_t keep_mb = req.get_int64("keep_mb", 0);
                size_t rec = engine.trim_arena(static_cast<size_t>(std::max<int64_t>(0, keep_mb)) << 20);
                emit_json_line("{\"id\":" + json_escape(req_id) + ",\"ok\":true,\"reclaimed_mb\":" +
                               fmt_double(rec / (1024.0 * 1024.0), 2) + "}");
            } else if (op == "score") {
                std::string seq = req.get_string("seq");
                bool bos = req.get_bool("bos", false);
                bool rc = req.get_bool("rc", false);
                bool per_tok = req.get_bool("per_token", false);
                auto r = engine.score_sequence(seq, bos, rc, per_tok);
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"num_tokens\":" << r.num_tokens
                    << ",\"num_scored\":" << r.num_scored
                    << ",\"mean_nll\":" << fmt_double(r.mean_nll, 8)
                    << ",\"mean_logprob\":" << fmt_double(r.mean_logprob, 8)
                    << ",\"sum_logprob\":" << fmt_double(r.sum_logprob, 6)
                    << ",\"accuracy\":" << fmt_double(r.accuracy, 6)
                    << ",\"elapsed_ms\":" << fmt_double(r.elapsed_ms, 3);
                if (per_tok) {
                    oss << ",\"token_logprobs\":[";
                    for (size_t i = 0; i < r.token_logprobs.size(); ++i) {
                        if (i > 0) oss << ",";
                        oss << fmt_double(r.token_logprobs[i], 6);
                    }
                    oss << "]";
                }
                oss << "}";
                emit_json_line(oss.str());
            } else if (op == "generate") {
                std::string prompt = req.get_string("prompt");
                vdna::metal::Evo2MetalSampleConfig sc;
                sc.n_tokens = req.get_int("n_tokens", 128);
                sc.temperature = static_cast<float>(req.get_double("temperature", 1.0));
                sc.top_k = req.get_int("top_k", 4);
                sc.top_p = static_cast<float>(req.get_double("top_p", 1.0));
                sc.seed = static_cast<uint64_t>(req.get_int64("seed", 42));
                sc.dna_only = req.get_bool("dna_only", false);
                auto r = engine.generate(prompt, sc);
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"generated_seq\":" << json_escape(r.generated_seq)
                    << ",\"mean_logprob\":" << fmt_double(r.mean_logprob, 6)
                    << ",\"prefill_ms\":" << fmt_double(r.prefill_ms, 3)
                    << ",\"decode_ms\":" << fmt_double(r.decode_ms, 3)
                    << ",\"decode_tok_per_sec\":" << fmt_double(r.decode_tok_per_sec, 2)
                    << ",\"prefix_cache_hit\":" << (r.prefix_cache_hit ? "true" : "false")
                    << ",\"cached_prefix_tokens\":" << r.cached_prefix_tokens
                    << "}";
                emit_json_line(oss.str());
            } else {
                emit_error_reply(req_id, "Unknown op for evo2: " + op);
            }
        } catch (const std::exception& e) {
            emit_error_reply(req_id, e.what());
        }
    }
    return 0;
}

int run_dnabert2_serve_metal(vdna::metal::DnaBert2MetalEngine& engine) {
    using namespace vdna::serve;
    auto st = engine.arena_stats();
    std::ostringstream extra;
    extra << "\"backend\":\"metal\",\"device\":" << json_escape(engine.device_name())
          << ",\"model_type\":\"dnabert2\""
          << ",\"weights_mb\":" << fmt_double(engine.weights().total_bytes() / (1024.0 * 1024.0), 2);
    emit_ready_banner(engine.config().source_name, st.vmm_active,
                      st.physical_mapped_bytes / (1024.0 * 1024.0), extra.str());
    std::string line;
    bool overflow = false;
    while (read_json_line(std::cin, line, overflow)) {
        if (overflow) { emit_error_reply("", "Request exceeds 64 MiB limit"); continue; }
        if (line.empty()) continue;
        std::string req_id;
        try {
            auto req = parse_json(line);
            req_id = req.get_id_string("id");
            std::string op = req.get_string("op", "");
            if (op == "quit" || op == "shutdown") {
                emit_json_line("{\"id\":" + json_escape(req_id) + ",\"ok\":true,\"event\":\"shutdown\"}");
                return 0;
            } else if (op == "ping") {
                emit_json_line("{\"id\":" + json_escape(req_id) + ",\"ok\":true,\"pong\":true}");
            } else if (op == "stats") {
                auto a = engine.arena_stats();
                auto dev = vdna::metal::query_metal_device();
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"backend\":\"metal\",\"model_type\":\"dnabert2\""
                    << ",\"vmm_active\":true"
                    << ",\"vmm_mapped_mb\":" << fmt_double(a.physical_mapped_bytes / (1024.0 * 1024.0), 2)
                    << ",\"vmm_peak_mb\":" << fmt_double(a.peak_used_bytes / (1024.0 * 1024.0), 2)
                    << ",\"vram_used_mb\":" << fmt_double(dev.current_alloc_mb, 2)
                    << ",\"vram_free_mb\":" << fmt_double(std::max(0.0, dev.recommended_max_mb - dev.current_alloc_mb), 2)
                    << "}";
                emit_json_line(oss.str());
            } else if (op == "trim") {
                int64_t keep_mb = req.get_int64("keep_mb", 0);
                size_t rec = engine.trim_arena(static_cast<size_t>(std::max<int64_t>(0, keep_mb)) << 20);
                emit_json_line("{\"id\":" + json_escape(req_id) + ",\"ok\":true,\"reclaimed_mb\":" +
                               fmt_double(rec / (1024.0 * 1024.0), 2) + "}");
            } else if (op == "embed") {
                std::string seq = req.get_string("seq");
                std::string pooling = req.get_string("pooling", "mean");
                auto r = engine.embed_sequence(seq, {}, false);
                const auto& vec = (pooling == "cls") ? r.cls_embedding : r.mean_embedding;
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"num_tokens\":" << r.L << ",\"hidden_size\":" << r.H
                    << ",\"pooling\":" << json_escape(pooling)
                    << ",\"elapsed_ms\":" << fmt_double(r.elapsed_ms, 3) << ",\"embedding\":[";
                for (size_t i = 0; i < vec.size(); ++i) {
                    if (i > 0) oss << ",";
                    oss << fmt_double(vec[i], 6);
                }
                oss << "]}";
                emit_json_line(oss.str());
            } else {
                emit_error_reply(req_id, "Unknown op for dnabert2: " + op);
            }
        } catch (const std::exception& e) {
            emit_error_reply(req_id, e.what());
        }
    }
    return 0;
}

template <typename EngineT>
int run_track_serve_metal(EngineT& engine, const char* family_name) {
    using namespace vdna::serve;
    auto st = engine.arena_stats();
    std::ostringstream extra;
    extra << "\"backend\":\"metal\",\"device\":" << json_escape(engine.device_name())
          << ",\"model_type\":" << json_escape(family_name)
          << ",\"weights_mb\":" << fmt_double(engine.weights().total_bytes() / (1024.0 * 1024.0), 2);
    emit_ready_banner(engine.config().source_name, st.vmm_active,
                      st.physical_mapped_bytes / (1024.0 * 1024.0), extra.str());
    std::string line;
    bool overflow = false;
    while (read_json_line(std::cin, line, overflow)) {
        if (overflow) { emit_error_reply("", "Request exceeds 64 MiB limit"); continue; }
        if (line.empty()) continue;
        std::string req_id;
        try {
            auto req = parse_json(line);
            req_id = req.get_id_string("id");
            std::string op = req.get_string("op", "");
            if (op == "quit" || op == "shutdown") {
                emit_json_line("{\"id\":" + json_escape(req_id) + ",\"ok\":true,\"event\":\"shutdown\"}");
                return 0;
            } else if (op == "ping") {
                emit_json_line("{\"id\":" + json_escape(req_id) + ",\"ok\":true,\"pong\":true}");
            } else if (op == "stats") {
                auto a = engine.arena_stats();
                auto dev = vdna::metal::query_metal_device();
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"backend\":\"metal\",\"model_type\":" << json_escape(family_name)
                    << ",\"vmm_active\":true"
                    << ",\"vmm_mapped_mb\":" << fmt_double(a.physical_mapped_bytes / (1024.0 * 1024.0), 2)
                    << ",\"vmm_peak_mb\":" << fmt_double(a.peak_used_bytes / (1024.0 * 1024.0), 2)
                    << ",\"vram_used_mb\":" << fmt_double(dev.current_alloc_mb, 2)
                    << ",\"vram_free_mb\":" << fmt_double(std::max(0.0, dev.recommended_max_mb - dev.current_alloc_mb), 2)
                    << "}";
                emit_json_line(oss.str());
            } else if (op == "trim") {
                int64_t keep_mb = req.get_int64("keep_mb", 0);
                size_t rec = engine.trim_arena(static_cast<size_t>(std::max<int64_t>(0, keep_mb)) << 20);
                emit_json_line("{\"id\":" + json_escape(req_id) + ",\"ok\":true,\"reclaimed_mb\":" +
                               fmt_double(rec / (1024.0 * 1024.0), 2) + "}");
            } else if (op == "embed") {
                std::string seq = req.get_string("seq");
                int target_len = req.get_int("target_length", -1);
                auto r = engine.predict(seq, "none", target_len, {}, false);
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"seq_len_bp\":" << r.seq_len_bp
                    << ",\"target_bins\":" << r.target_bins
                    << ",\"hidden_size\":" << r.emb_dim
                    << ",\"elapsed_ms\":" << fmt_double(r.elapsed_ms, 3) << ",\"embedding\":[";
                for (size_t i = 0; i < r.mean_embedding.size(); ++i) {
                    if (i > 0) oss << ",";
                    oss << fmt_double(r.mean_embedding[i], 6);
                }
                oss << "]}";
                emit_json_line(oss.str());
            } else if (op == "predict") {
                std::string seq = req.get_string("seq");
                std::string head = req.get_string("head", "human");
                int target_len = req.get_int("target_length", -1);
                std::vector<int> tracks;
                auto it_tr = req.obj.find("tracks");
                if (it_tr != req.obj.end() && it_tr->second.is_array()) {
                    for (const auto& tv : it_tr->second.arr) tracks.push_back(static_cast<int>(tv.num));
                }
                auto r = engine.predict(seq, head, target_len, {}, false);
                const auto& data = (head == "mouse") ? r.mouse_f32 : r.human_f32;
                int n_tracks = (head == "mouse") ? r.mouse_tracks : r.human_tracks;
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"head\":" << json_escape(head)
                    << ",\"seq_len_bp\":" << r.seq_len_bp
                    << ",\"target_bins\":" << r.target_bins
                    << ",\"num_tracks\":" << n_tracks
                    << ",\"elapsed_ms\":" << fmt_double(r.elapsed_ms, 3);
                if (!tracks.empty() && !data.empty()) {
                    oss << ",\"tracks\":[";
                    for (size_t ti = 0; ti < tracks.size(); ++ti) {
                        if (ti > 0) oss << ",";
                        oss << tracks[ti];
                    }
                    oss << "],\"predictions\":[";
                    for (int b = 0; b < r.target_bins; ++b) {
                        if (b > 0) oss << ",";
                        oss << "[";
                        for (size_t ti = 0; ti < tracks.size(); ++ti) {
                            if (ti > 0) oss << ",";
                            int tr = tracks[ti];
                            if (tr < 0 || tr >= n_tracks) throw std::runtime_error("Track out of range");
                            oss << fmt_double(data[static_cast<size_t>(b) * n_tracks + tr], 6);
                        }
                        oss << "]";
                    }
                    oss << "]";
                }
                oss << "}";
                emit_json_line(oss.str());
            } else {
                emit_error_reply(req_id, std::string("Unknown op for ") + family_name + ": " + op);
            }
        } catch (const std::exception& e) {
            emit_error_reply(req_id, e.what());
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { print_usage(); return 1; }
    std::string cmd = argv[1];
    std::string weights_path, seq, prompt, fasta_path, prompts_csv, out_dir, head = "human";
    std::vector<std::string> layers;
    bool want_logits = false, want_json = false, prepend_bos = false, avg_rc = false, dna_only = false;
    int target_length = -1, n_tokens = 128, top_k = 4, prefill_len = 64;
    float temperature = 1.0f, top_p = 1.0f;
    uint64_t seed = 42;
    double expected_loss = -1.0, loss_tol = 0.01;
    vdna::metal::PrecisionMode precision = vdna::metal::PrecisionMode::Fast;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + flag);
            return argv[++i];
        };
        if (a == "--weights" || a == "-w") weights_path = need("--weights");
        else if (a == "--seq") seq = need("--seq");
        else if (a == "--prompt") prompt = need("--prompt");
        else if (a == "--fasta") fasta_path = need("--fasta");
        else if (a == "--prompts-csv") prompts_csv = need("--prompts-csv");
        else if (a == "--layer") layers.push_back(need("--layer"));
        else if (a == "--out-dir") out_dir = need("--out-dir");
        else if (a == "--head") head = need("--head");
        else if (a == "--target-length") target_length = std::stoi(need("--target-length"));
        else if (a == "--n-tokens") n_tokens = std::stoi(need("--n-tokens"));
        else if (a == "--temp" || a == "--temperature") temperature = std::stof(need("--temp"));
        else if (a == "--top-k") top_k = std::stoi(need("--top-k"));
        else if (a == "--top-p") top_p = std::stof(need("--top-p"));
        else if (a == "--seed") seed = std::stoull(need("--seed"));
        else if (a == "--prefill-len") prefill_len = std::stoi(need("--prefill-len"));
        else if (a == "--expected-loss") expected_loss = std::stod(need("--expected-loss"));
        else if (a == "--tol") loss_tol = std::stod(need("--tol"));
        else if (a == "--bos") prepend_bos = true;
        else if (a == "--rc") avg_rc = true;
        else if (a == "--dna-only") dna_only = true;
        else if (a == "--logits") want_logits = true;
        else if (a == "--json") want_json = true;
        else if (a == "--fast") precision = vdna::metal::PrecisionMode::Fast;
        else if (a == "--exact") precision = vdna::metal::PrecisionMode::Exact;
        else if (a == "--fp8-mode") (void)need("--fp8-mode");
        else if (a == "--no-graph") {}
        else if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else { std::fprintf(stderr, "Unknown argument: %s\n", a.c_str()); return 1; }
    }

    try {
        if (cmd == "devices") {
            auto info = vdna::metal::query_metal_device();
            if (want_json) {
                std::printf("{\"count\":1,\"backend\":\"metal\",\"devices\":[{\"id\":0,\"name\":%s,\"recommended_max_mb\":%.1f,\"allocated_mb\":%.1f,\"unified_memory\":%s}]}\n",
                            vdna::serve::json_escape(info.name).c_str(),
                            info.recommended_max_mb, info.current_alloc_mb,
                            info.has_unified_memory ? "true" : "false");
            } else {
                std::printf("Visible Metal GPUs: 1\n");
                std::printf("  [0] %s (Metal, unified=%s) | %.1f MiB recommended working set\n",
                            info.name.c_str(), info.has_unified_memory ? "yes" : "no",
                            info.recommended_max_mb);
            }
            return 0;
        }

        if (cmd == "info") {
            if (weights_path.empty()) throw std::runtime_error("--weights is required");
            vdna::metal::MetalWeightSlab slab;
            slab.inspect_header(weights_path);
            auto fam = vdna::detect_model_family(slab.meta_json());
            std::printf("CUDW v%u: %s\n", slab.version(), weights_path.c_str());
            if (fam == vdna::ModelFamily::DnaBert2) {
                auto cfg = vdna::dnabert2::DnaBert2Config::from_json(slab.meta_json());
                std::printf("  model_type      : %s\n", cfg.model_type.c_str());
                std::printf("  source_name     : %s\n", cfg.source_name.c_str());
                std::printf("  tensors         : %zu\n", slab.num_tensors());
                std::printf("  slab_size_mb    : %.2f MiB\n", slab.total_bytes() / (1024.0 * 1024.0));
                std::printf("  hidden_size     : %d\n", cfg.hidden_size);
                std::printf("  num_layers      : %d (heads=%d, head_dim=%d, mlp=%d)\n",
                            cfg.num_hidden_layers, cfg.num_attention_heads, cfg.head_dim(), cfg.intermediate_size);
                std::printf("  vocab_size      : %d (bpe_merges=%zu)\n", cfg.vocab_size, cfg.merge_ranks.size());
            } else if (fam == vdna::ModelFamily::Enformer) {
                auto cfg = vdna::enformer::EnformerConfig::from_json(slab.meta_json());
                std::printf("  model_type      : %s\n", cfg.model_type.c_str());
                std::printf("  source_name     : %s\n", cfg.source_name.c_str());
                std::printf("  tensors         : %zu\n", slab.num_tensors());
                std::printf("  slab_size_mb    : %.2f MiB\n", slab.total_bytes() / (1024.0 * 1024.0));
                std::printf("  dim             : %d (depth=%d, heads=%d, d_qk=%d, d_v=%d)\n",
                            cfg.dim, cfg.depth, cfg.heads, cfg.attn_dim_key, cfg.dim_value());
                std::printf("  downsamples     : %d (%dx, target_length=%d)\n",
                            cfg.num_downsamples, cfg.total_downsample(), cfg.target_length);
                std::printf("  output_heads    : human=%d, mouse=%d (tf_gammas=%s)\n",
                            cfg.human_tracks, cfg.mouse_tracks,
                            slab.has("rel_pos.tf_gammas") ? "embedded" : "analytic");
            } else if (fam == vdna::ModelFamily::Borzoi) {
                auto cfg = vdna::borzoi::BorzoiConfig::from_json(slab.meta_json());
                std::printf("  model_type      : %s\n", cfg.model_type.c_str());
                std::printf("  source_name     : %s\n", cfg.source_name.c_str());
                std::printf("  tensors         : %zu\n", slab.num_tensors());
                std::printf("  slab_size_mb    : %.2f MiB\n", slab.total_bytes() / (1024.0 * 1024.0));
                std::printf("  dim             : %d (depth=%d, heads=%d, d_qk=%d, d_v=%d, rel_pos=%d)\n",
                            cfg.dim, cfg.depth, cfg.heads, cfg.attn_dim_key, cfg.attn_dim_value, cfg.num_rel_pos_features);
                std::printf("  unet_resolution : 32 bp (bins_to_return=%d, final_dim=%d)\n",
                            cfg.bins_to_return, cfg.final_channels);
                std::printf("  output_heads    : human=%d, mouse=%d\n", cfg.human_tracks, cfg.mouse_tracks);
            } else {
                auto cfg = vdna::evo2::Evo2Config::from_json(slab.meta_json());
                std::printf("  model_type      : %s\n", cfg.model_type.c_str());
                std::printf("  source_config   : %s\n", cfg.source_config.c_str());
                std::printf("  tensors         : %zu\n", slab.num_tensors());
                std::printf("  slab_size_mb    : %.2f MiB\n", slab.total_bytes() / (1024.0 * 1024.0));
                std::printf("  hidden_size     : %d\n", cfg.hidden_size);
                std::printf("  num_layers      : %d (heads=%d, head_dim=%d, mlp=%d)\n",
                            cfg.num_hidden_layers, cfg.num_attention_heads, cfg.head_dim(), cfg.intermediate_size);
                std::printf("  max_context_len : %d (base=%d, rope_theta=%.0f, scale=%.1f)\n",
                            cfg.max_context_len(), cfg.max_position_embeddings, cfg.rope_theta, cfg.rope_scaling_factor);
                std::printf("  fp8_in_proj     : %s (layer0_table=%s)\n",
                            cfg.use_fp8_input_projections ? "true" : "false",
                            slab.has("model.layers.0.mixer.in_proj_token_table") ? "embedded" : "none");
            }
            return 0;
        }

        if (cmd == "score") {
            if (weights_path.empty()) throw std::runtime_error("score requires --weights");
            vdna::metal::Evo2MetalEngine engine;
            engine.load(weights_path, precision);
            std::vector<std::string> seqs;
            if (!seq.empty()) seqs.push_back(seq);
            if (!prompts_csv.empty()) {
                auto csv_seqs = read_prompts_csv(prompts_csv);
                seqs.insert(seqs.end(), csv_seqs.begin(), csv_seqs.end());
            }
            if (!fasta_path.empty()) {
                for (const auto& rec : read_fasta(fasta_path)) seqs.push_back(rec.second);
            }
            if (seqs.empty()) throw std::runtime_error("score requires --seq, --prompts-csv, or --fasta");

            double sum_nll = 0.0, sum_acc = 0.0, total_ms = 0.0;
            int64_t total_tok = 0;
            for (size_t i = 0; i < seqs.size(); ++i) {
                auto r = engine.score_sequence(seqs[i], prepend_bos, avg_rc, false);
                sum_nll += r.mean_nll;
                sum_acc += r.accuracy;
                total_ms += r.elapsed_ms;
                total_tok += r.num_tokens;
                std::printf("[%zu/%zu] len=%d nll=%.6f acc=%.2f%% time=%.2f ms\n",
                            i + 1, seqs.size(), r.num_tokens, r.mean_nll,
                            100.0 * r.accuracy, r.elapsed_ms);
            }
            double mean_nll = sum_nll / static_cast<double>(seqs.size());
            double mean_acc = sum_acc / static_cast<double>(seqs.size());
            double tok_s = (total_ms > 0.0) ? (1000.0 * total_tok / total_ms) : 0.0;
            std::printf("vdna score [evo2/metal] | %s | mode=%s | seqs=%zu | mean_nll=%.7f | acc=%.3f%% | %.1f tok/s | %.2f ms\n",
                        engine.device_name().c_str(),
                        precision == vdna::metal::PrecisionMode::Fast ? "fast" : "exact",
                        seqs.size(), mean_nll, 100.0 * mean_acc, tok_s, total_ms);
            if (expected_loss >= 0.0) {
                double diff = std::abs(mean_nll - expected_loss);
                bool ok = (diff <= loss_tol);
                std::printf("GATE: expected=%.7f actual=%.7f delta=%.6e tol=%.4f -> %s\n",
                            expected_loss, mean_nll, diff, loss_tol, ok ? "PASS" : "FAIL");
                return ok ? 0 : 2;
            }
            return 0;
        }

        if (cmd == "generate") {
            if (weights_path.empty()) throw std::runtime_error("generate requires --weights");
            if (prompt.empty()) prompt = seq;
            if (prompt.empty()) throw std::runtime_error("generate requires --prompt or --seq");
            vdna::metal::Evo2MetalEngine engine;
            engine.load(weights_path, precision);
            vdna::metal::Evo2MetalSampleConfig sc;
            sc.n_tokens = n_tokens;
            sc.temperature = temperature;
            sc.top_k = top_k;
            sc.top_p = top_p;
            sc.seed = seed;
            sc.dna_only = dna_only;
            auto r = engine.generate(prompt, sc);
            std::printf("vdna generate [evo2/metal] | %s | mode=%s | prompt=%zu -> +%d tok | prefill=%.2f ms | decode=%.2f ms (%.1f tok/s) | mean_lp=%.4f\n",
                        engine.device_name().c_str(),
                        precision == vdna::metal::PrecisionMode::Fast ? "fast" : "exact",
                        prompt.size(), n_tokens, r.prefill_ms, r.decode_ms,
                        r.decode_tok_per_sec, r.mean_logprob);
            std::printf("GENERATED: %s\n", r.generated_seq.c_str());
            return 0;
        }

        if (cmd == "check-decode") {
            if (weights_path.empty()) throw std::runtime_error("check-decode requires --weights");
            if (seq.empty()) {
                seq = "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"
                      "TGCATGCATGCATGCATGCATGCATGCATGCA";
            }
            vdna::metal::Evo2MetalEngine engine;
            engine.load(weights_path, precision);
            auto toks = vdna::metal::Evo2MetalEngine::tokenize(seq, false);
            int pl = std::min(prefill_len, static_cast<int>(toks.size()) - 1);
            auto rep = engine.verify_prefill_vs_decode(toks, pl);
            std::printf("vdna check-decode [evo2/metal] | %s | mode=%s | prefill=%d decode=%d | max_abs=%.3e mean_cos=%.6f min_cos=%.6f argmax=%d/%d -> %s\n",
                        engine.device_name().c_str(),
                        precision == vdna::metal::PrecisionMode::Fast ? "fast" : "exact",
                        rep.prefill_len, rep.decode_steps, rep.max_abs_diff,
                        rep.mean_cos, rep.min_cos, rep.argmax_matches, rep.decode_steps,
                        rep.passed ? "PASS" : "FAIL");
            return rep.passed ? 0 : 2;
        }

        if (cmd == "embed" || cmd == "predict") {
            if (weights_path.empty()) throw std::runtime_error(cmd + " requires --weights");
            if (seq.empty() && !fasta_path.empty()) {
                auto recs = read_fasta(fasta_path);
                if (recs.empty()) throw std::runtime_error("Empty FASTA: " + fasta_path);
                seq = recs[0].second;
            }
            if (seq.empty()) throw std::runtime_error(cmd + " requires --seq or --fasta");

            vdna::metal::MetalWeightSlab probe;
            probe.inspect_header(weights_path);
            auto fam = vdna::detect_model_family(probe.meta_json());
            if (fam == vdna::ModelFamily::DnaBert2) {
                vdna::metal::DnaBert2MetalEngine engine;
                engine.load(weights_path, precision);
                auto res = engine.embed_sequence(seq, layers, want_logits);
                std::printf("vdna embed [dnabert2/metal] | %s | mode=%s | bp=%zu -> L=%d tok | Time=%.2f ms\n",
                            engine.device_name().c_str(),
                            precision == vdna::metal::PrecisionMode::Fast ? "fast" : "exact",
                            seq.size(), res.L, res.elapsed_ms);
                for (const auto& name : layers) {
                    const auto& cap = res.layers.at(name);
                    double l2 = 0.0;
                    for (float v : cap.data_f32) l2 += static_cast<double>(v) * v;
                    std::printf("  %s: shape=(%d, %d) norm=%.6e\n", name.c_str(), cap.rows, cap.cols, std::sqrt(l2));
                    if (!out_dir.empty()) write_f32_bin(out_dir + "/" + name + ".f32", cap.data_f32);
                }
                if (!out_dir.empty()) {
                    if (want_logits) write_f32_bin(out_dir + "/logits.f32", res.mlm_logits_f32);
                    write_f32_bin(out_dir + "/mean_embedding.f32", res.mean_embedding);
                    write_f32_bin(out_dir + "/cls_embedding.f32", res.cls_embedding);
                }
                return 0;
            }
            if (fam == vdna::ModelFamily::Enformer) {
                vdna::metal::EnformerMetalEngine engine;
                engine.load(weights_path, precision);
                auto res = engine.predict(seq, head, target_length, layers, !out_dir.empty());
                std::printf("vdna %s [enformer/metal] | %s | mode=%s | bp=%d -> bins=%d -> crop=%d | Time=%.2f ms | Peak=%.1f MiB\n",
                            cmd.c_str(), engine.device_name().c_str(),
                            precision == vdna::metal::PrecisionMode::Fast ? "fast" : "exact",
                            res.seq_len_bp, res.trunk_bins, res.target_bins, res.elapsed_ms,
                            engine.arena_stats().peak_used_bytes / (1024.0 * 1024.0));
                for (const auto& name : layers) {
                    const auto& cap = res.layers.at(name);
                    double l2 = 0.0;
                    for (float v : cap.data_f32) l2 += static_cast<double>(v) * v;
                    std::printf("  %s: shape=(%d, %d) norm=%.6e\n", name.c_str(), cap.rows, cap.cols, std::sqrt(l2));
                    if (!out_dir.empty()) write_f32_bin(out_dir + "/" + name + ".f32", cap.data_f32);
                }
                if (!out_dir.empty()) {
                    if (!res.embeddings_f32.empty()) write_f32_bin(out_dir + "/embeddings.f32", res.embeddings_f32);
                    write_f32_bin(out_dir + "/mean_embedding.f32", res.mean_embedding);
                    if (!res.human_f32.empty()) write_f32_bin(out_dir + "/human.f32", res.human_f32);
                    if (!res.mouse_f32.empty()) write_f32_bin(out_dir + "/mouse.f32", res.mouse_f32);
                }
                return 0;
            }
            if (fam == vdna::ModelFamily::Borzoi) {
                vdna::metal::BorzoiMetalEngine engine;
                engine.load(weights_path, precision);
                auto res = engine.predict(seq, head, target_length, layers, !out_dir.empty());
                std::printf("vdna %s [borzoi/metal] | %s | mode=%s | bp=%d -> tr=%d -> unet=%d -> crop=%d | Time=%.2f ms | Peak=%.1f MiB\n",
                            cmd.c_str(), engine.device_name().c_str(),
                            precision == vdna::metal::PrecisionMode::Fast ? "fast" : "exact",
                            res.seq_len_bp, res.trunk_bins, res.unet_bins, res.target_bins, res.elapsed_ms,
                            engine.arena_stats().peak_used_bytes / (1024.0 * 1024.0));
                for (const auto& name : layers) {
                    const auto& cap = res.layers.at(name);
                    double l2 = 0.0;
                    for (float v : cap.data_f32) l2 += static_cast<double>(v) * v;
                    std::printf("  %s: shape=(%d, %d) norm=%.6e\n", name.c_str(), cap.rows, cap.cols, std::sqrt(l2));
                    if (!out_dir.empty()) write_f32_bin(out_dir + "/" + name + ".f32", cap.data_f32);
                }
                if (!out_dir.empty()) {
                    if (!res.embeddings_f32.empty()) write_f32_bin(out_dir + "/embeddings.f32", res.embeddings_f32);
                    write_f32_bin(out_dir + "/mean_embedding.f32", res.mean_embedding);
                    if (!res.human_f32.empty()) write_f32_bin(out_dir + "/human.f32", res.human_f32);
                    if (!res.mouse_f32.empty()) write_f32_bin(out_dir + "/mouse.f32", res.mouse_f32);
                }
                return 0;
            }
            if (fam == vdna::ModelFamily::StripedHyena2) {
                vdna::metal::Evo2MetalEngine engine;
                engine.load(weights_path, precision);
                auto toks = vdna::metal::Evo2MetalEngine::tokenize(seq, prepend_bos);
                auto res = engine.forward(toks, layers, want_logits);
                std::printf("vdna embed [evo2/metal] | %s | mode=%s | L=%d | Time=%.2f ms\n",
                            engine.device_name().c_str(),
                            precision == vdna::metal::PrecisionMode::Fast ? "fast" : "exact",
                            res.L, res.elapsed_ms);
                for (const auto& name : layers) {
                    const auto& cap = res.layers.at(name);
                    double l2 = 0.0;
                    for (float v : cap.data_f32) l2 += static_cast<double>(v) * v;
                    std::printf("  %s: shape=(%d, %d) norm=%.6e\n", name.c_str(), cap.rows, cap.cols, std::sqrt(l2));
                    if (!out_dir.empty()) write_f32_bin(out_dir + "/" + name + ".f32", cap.data_f32);
                }
                if (!out_dir.empty() && want_logits) {
                    write_f32_bin(out_dir + "/logits.f32", res.logits_f32);
                }
                return 0;
            }
            throw std::runtime_error("Unsupported model family for Metal embed/predict");
        }

        if (cmd == "serve") {
            if (weights_path.empty()) throw std::runtime_error("--weights is required");
            vdna::metal::MetalWeightSlab probe;
            probe.inspect_header(weights_path);
            auto fam = vdna::detect_model_family(probe.meta_json());
            if (fam == vdna::ModelFamily::DnaBert2) {
                vdna::metal::DnaBert2MetalEngine engine;
                engine.load(weights_path, precision);
                return run_dnabert2_serve_metal(engine);
            }
            if (fam == vdna::ModelFamily::Enformer) {
                vdna::metal::EnformerMetalEngine engine;
                engine.load(weights_path, precision);
                return run_track_serve_metal(engine, "enformer");
            }
            if (fam == vdna::ModelFamily::Borzoi) {
                vdna::metal::BorzoiMetalEngine engine;
                engine.load(weights_path, precision);
                return run_track_serve_metal(engine, "borzoi");
            }
            vdna::metal::Evo2MetalEngine engine;
            engine.load(weights_path, precision);
            return run_evo2_serve_metal(engine);
        }

        std::fprintf(stderr, "Unknown command: %s\n", cmd.c_str());
        print_usage();
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
