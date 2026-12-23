#include "models/evo2/evo2_engine.cuh"
#include "models/evo2/evo2_pipeline.cuh"
#include "models/dnabert2/dnabert2_engine.cuh"
#include "models/enformer/enformer_engine.cuh"
#include "models/borzoi/borzoi_engine.cuh"
#include "common/model_registry.hpp"
#include "common/serve_ipc.hpp"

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
                 "vdna - Native C++/CUDA Genomic Foundation Model Engine\n\n"
                 "Usage:\n"
                 "  vdna devices      [--json]\n"
                 "  vdna info         --weights <model.cudw>\n"
                 "  vdna score        --weights <model.cudw> [--seq <DNA> | --prompts-csv <csv> | --fasta <fa>]\n"
                 "                    [--fast | --exact] [--fp8-mode auto|native|surgery|dequant|emul] [--devices 0,1|auto]\n"
                 "                    [--prepend-bos] [--reverse-complement] [--expected-loss <f>] [--eps <f>]\n"
                 "  vdna embed        --weights <model.cudw> [--seq <DNA> | --fasta <fa>] --layer <name> [--layer <name>...]\n"
                 "                    [--out-dir <dir>] [--logits] [--head human|mouse|both|none] [--target-length <N>]\n"
                 "                    [--fast | --exact] [--fp8-mode ...]\n"
                 "  vdna predict      --weights <model.cudw> [--seq <DNA> | --fasta <fa>] [--head human|mouse|both|none]\n"
                 "                    [--target-length <N>] [--layer <name>...] [--out-dir <dir>] [--fast | --exact]\n"
                 "  vdna generate     --weights <model.cudw> --prompt <DNA> [--n-tokens <N>] [--batch-size <B>]\n"
                 "                    [--temperature <T>] [--top-k <K>] [--top-p <P>] [--seed <S>]\n"
                 "                    [--dna-only] [--no-graph] [--fast | --exact] [--fp8-mode ...]\n"
                 "  vdna check-decode --weights <model.cudw> [--seq <DNA> | --prompts-csv <csv>]\n"
                 "                    [--prefill-len <N>] [--decode-steps <M>] [--no-graph] [--fast | --exact]\n"
                 "  vdna serve        --weights <model.cudw> [--fast | --exact] [--fp8-mode ...]\n");
}

std::vector<std::string> read_prompts_csv(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open prompts CSV: " + path);
    std::vector<std::string> seqs;
    std::string line;
    bool first = true;
    while (std::getline(f, line)) {
        if (first && line.size() >= 3 &&
            static_cast<unsigned char>(line[0]) == 0xEF &&
            static_cast<unsigned char>(line[1]) == 0xBB &&
            static_cast<unsigned char>(line[2]) == 0xBF) {
            line = line.substr(3);
        }
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (first) {
            first = false;
            continue;
        }
        if (line.empty()) continue;
        std::string col;
        if (line[0] == '"') {
            size_t end = line.find('"', 1);
            col = (end != std::string::npos) ? line.substr(1, end - 1) : line.substr(1);
        } else {
            size_t comma = line.find(',');
            col = (comma != std::string::npos) ? line.substr(0, comma) : line;
        }
        if (!col.empty()) seqs.push_back(std::move(col));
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
    if (!cur_seq.empty()) {
        records.emplace_back(cur_name.empty() ? "seq0" : cur_name, cur_seq);
    }
    return records;
}

vdna::evo2::Fp8Mode parse_fp8_mode(const std::string& s) {
    if (s == "auto") return vdna::evo2::Fp8Mode::Auto;
    if (s == "native") return vdna::evo2::Fp8Mode::Native;
    if (s == "surgery") return vdna::evo2::Fp8Mode::Surgery;
    if (s == "dequant") return vdna::evo2::Fp8Mode::Dequant;
    if (s == "emul") return vdna::evo2::Fp8Mode::Emul;
    throw std::runtime_error("Unknown --fp8-mode: " + s);
}

const char* fp8_mode_name(vdna::evo2::Fp8Mode m) {
    switch (m) {
        case vdna::evo2::Fp8Mode::Auto: return "auto";
        case vdna::evo2::Fp8Mode::Native: return "native";
        case vdna::evo2::Fp8Mode::Surgery: return "surgery";
        case vdna::evo2::Fp8Mode::Dequant: return "dequant";
        case vdna::evo2::Fp8Mode::Emul: return "emul";
    }
    return "unknown";
}

void write_f32_bin(const std::string& path, const std::vector<float>& data) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot write output file: " + path);
    f.write(reinterpret_cast<const char*>(data.data()),
            static_cast<std::streamsize>(data.size() * sizeof(float)));
}

std::vector<int> parse_device_list(const std::string& spec) {
    std::vector<int> out;
    if (spec.empty()) return out;
    if (spec == "auto" || spec == "all") {
        int count = 0;
        if (cudaGetDeviceCount(&count) == cudaSuccess) {
            for (int i = 0; i < count; ++i) out.push_back(i);
        }
        return out;
    }
    std::stringstream ss(spec);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoi(tok));
    }
    return out;
}

int run_serve_loop(vdna::evo2::Evo2Engine& engine) {
    using namespace vdna::serve;
    auto st = engine.arena_stats();
    std::ostringstream extra;
    extra << "\"sm\":" << engine.device_sm()
          << ",\"fp8_mode\":" << json_escape(fp8_mode_name(engine.resolved_fp8_mode()))
          << ",\"weights_mb\":" << fmt_double(engine.weights().total_bytes() / (1024.0 * 1024.0), 2);
    emit_ready_banner(engine.config().source_config.empty() ? "evo2" : engine.config().source_config,
                      st.vmm_active, st.physical_mapped_bytes / (1024.0 * 1024.0), extra.str());

    std::string line;
    bool overflow = false;
    while (read_json_line(std::cin, line, overflow)) {
        if (overflow) {
            emit_error_reply("", "Request line exceeds 64 MiB limit");
            continue;
        }
        if (line.empty()) continue;
        std::string req_id;
        try {
            auto req = parse_json(line);
            req_id = req.get_id_string("id");
            std::string op = req.get_string("op", "");
            if (op == "quit" || op == "shutdown") {
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id) << ",\"ok\":true,\"event\":\"shutdown\"}";
                emit_json_line(oss.str());
                return 0;
            } else if (op == "ping") {
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id) << ",\"ok\":true,\"pong\":true}";
                emit_json_line(oss.str());
            } else if (op == "stats") {
                auto a = engine.arena_stats();
                double used_mb = 0, free_mb = 0, total_mb = 0;
                query_vram_mb(used_mb, free_mb, total_mb);
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"vmm_active\":" << (a.vmm_active ? "true" : "false")
                    << ",\"vmm_mapped_mb\":" << fmt_double(a.physical_mapped_bytes / (1024.0 * 1024.0), 2)
                    << ",\"vmm_peak_mb\":" << fmt_double(a.peak_used_bytes / (1024.0 * 1024.0), 2)
                    << ",\"vram_used_mb\":" << fmt_double(used_mb, 2)
                    << ",\"vram_free_mb\":" << fmt_double(free_mb, 2)
                    << ",\"prefix_cache_entries\":" << engine.prefix_cache_size() << "}";
                emit_json_line(oss.str());
            } else if (op == "trim") {
                int64_t keep_mb_raw = req.get_int64("keep_mb", 0);
                if (keep_mb_raw < 0 || keep_mb_raw > (1LL << 30)) {
                    throw std::runtime_error("keep_mb out of valid range");
                }
                if (req.get_bool("clear_prefix_cache", false)) {
                    engine.clear_prefix_cache();
                }
                size_t reclaimed = engine.trim_arena(static_cast<size_t>(keep_mb_raw) << 20);
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"reclaimed_mb\":" << fmt_double(reclaimed / (1024.0 * 1024.0), 2)
                    << ",\"prefix_cache_entries\":" << engine.prefix_cache_size() << "}";
                emit_json_line(oss.str());
            } else if (op == "score") {
                std::string seq = req.get_string("seq");
                bool bos = req.get_bool("prepend_bos", false);
                bool rc = req.get_bool("reverse_complement", false);
                auto r = engine.score_sequence(seq, bos, rc);
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"mean_nll\":" << fmt_double(r.mean_nll, 7)
                    << ",\"mean_logprob\":" << fmt_double(r.mean_logprob, 7)
                    << ",\"sum_logprob\":" << fmt_double(r.sum_logprob, 6)
                    << ",\"accuracy\":" << fmt_double(r.accuracy, 6)
                    << ",\"num_tokens\":" << r.num_tokens
                    << ",\"elapsed_ms\":" << fmt_double(r.elapsed_ms, 3) << "}";
                emit_json_line(oss.str());
            } else if (op == "generate") {
                std::string prompt = req.get_string("prompt");
                vdna::evo2::SampleConfig sc;
                sc.n_tokens = req.get_int("n_tokens", 128);
                sc.temperature = static_cast<float>(req.get_double("temperature", 1.0));
                sc.top_k = req.get_int("top_k", 4);
                sc.top_p = static_cast<float>(req.get_double("top_p", 1.0));
                sc.seed = static_cast<uint64_t>(req.get_int64("seed", 42));
                sc.dna_only = req.get_bool("dna_only", false);
                sc.use_cuda_graph = req.get_bool("use_cuda_graph", true);
                auto g = engine.generate(prompt, sc);
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"sequence\":" << json_escape(g.generated_seq)
                    << ",\"mean_logprob\":" << fmt_double(g.mean_logprob, 6)
                    << ",\"prefill_ms\":" << fmt_double(g.prefill_ms, 3)
                    << ",\"decode_ms\":" << fmt_double(g.decode_ms, 3)
                    << ",\"decode_tok_per_sec\":" << fmt_double(g.decode_tok_per_sec, 2)
                    << ",\"graph_used\":" << (g.graph_used ? "true" : "false")
                    << ",\"prefix_cache_hit\":" << (g.prefix_cache_hit ? "true" : "false")
                    << ",\"cached_prefix_tokens\":" << g.cached_prefix_tokens << "}";
                emit_json_line(oss.str());
            } else if (op == "generate_batch") {
                std::vector<std::string> prompts;
                auto it = req.obj.find("prompts");
                if (it != req.obj.end() && it->second.is_array()) {
                    for (const auto& item : it->second.arr) {
                        if (item.type != JsonValue::Type::String || item.str.empty()) {
                            throw std::runtime_error("generate_batch prompts must be non-empty strings");
                        }
                        prompts.push_back(item.str);
                    }
                } else {
                    std::string p = req.get_string("prompt");
                    int bs = req.get_int("batch_size", 1);
                    if (bs <= 0) throw std::runtime_error("batch_size must be > 0");
                    prompts.assign(static_cast<size_t>(bs), p);
                }
                if (prompts.empty()) throw std::runtime_error("generate_batch requires non-empty prompts");
                vdna::evo2::SampleConfig sc;
                sc.n_tokens = req.get_int("n_tokens", 128);
                sc.temperature = static_cast<float>(req.get_double("temperature", 1.0));
                sc.top_k = req.get_int("top_k", 4);
                sc.top_p = static_cast<float>(req.get_double("top_p", 1.0));
                sc.seed = static_cast<uint64_t>(req.get_int64("seed", 42));
                sc.dna_only = req.get_bool("dna_only", false);
                sc.use_cuda_graph = req.get_bool("use_cuda_graph", true);
                auto br = engine.generate_batch(prompts, sc);
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"batch_size\":" << br.items.size()
                    << ",\"prefill_ms\":" << fmt_double(br.prefill_ms, 3)
                    << ",\"decode_ms\":" << fmt_double(br.decode_ms, 3)
                    << ",\"aggregate_tok_per_sec\":" << fmt_double(br.aggregate_tok_per_sec, 2)
                    << ",\"graph_used\":" << (br.graph_used ? "true" : "false")
                    << ",\"prefix_cache_hits\":" << br.prefix_cache_hits
                    << ",\"sequences\":[";
                for (size_t i = 0; i < br.items.size(); ++i) {
                    if (i > 0) oss << ",";
                    oss << json_escape(br.items[i].generated_seq);
                }
                oss << "],\"mean_logprobs\":[";
                for (size_t i = 0; i < br.items.size(); ++i) {
                    if (i > 0) oss << ",";
                    oss << fmt_double(br.items[i].mean_logprob, 6);
                }
                oss << "]}";
                emit_json_line(oss.str());
            } else {
                emit_error_reply(req_id, "Unknown op: " + op);
            }
        } catch (const std::exception& e) {
            emit_error_reply(req_id, e.what());
        }
    }
    return 0;
}

int run_dnabert2_serve_loop(vdna::dnabert2::DnaBert2Engine& engine) {
    using namespace vdna::serve;
    auto st = engine.arena_stats();
    std::ostringstream extra;
    extra << "\"model_type\":\"dnabert2\""
          << ",\"sm\":" << engine.device_sm()
          << ",\"weights_mb\":" << fmt_double(engine.weights().total_bytes() / (1024.0 * 1024.0), 2);
    emit_ready_banner(engine.config().source_name,
                      st.vmm_active, st.physical_mapped_bytes / (1024.0 * 1024.0), extra.str());

    std::string line;
    bool overflow = false;
    while (read_json_line(std::cin, line, overflow)) {
        if (overflow) {
            emit_error_reply("", "Request line exceeds 64 MiB limit");
            continue;
        }
        if (line.empty()) continue;
        std::string req_id;
        try {
            auto req = parse_json(line);
            req_id = req.get_id_string("id");
            std::string op = req.get_string("op", "");
            if (op == "quit" || op == "shutdown") {
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id) << ",\"ok\":true,\"event\":\"shutdown\"}";
                emit_json_line(oss.str());
                return 0;
            } else if (op == "ping") {
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id) << ",\"ok\":true,\"pong\":true}";
                emit_json_line(oss.str());
            } else if (op == "stats") {
                auto a = engine.arena_stats();
                double used_mb = 0, free_mb = 0, total_mb = 0;
                query_vram_mb(used_mb, free_mb, total_mb);
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"model_type\":\"dnabert2\""
                    << ",\"vmm_active\":" << (a.vmm_active ? "true" : "false")
                    << ",\"vmm_mapped_mb\":" << fmt_double(a.physical_mapped_bytes / (1024.0 * 1024.0), 2)
                    << ",\"vmm_peak_mb\":" << fmt_double(a.peak_used_bytes / (1024.0 * 1024.0), 2)
                    << ",\"vram_used_mb\":" << fmt_double(used_mb, 2)
                    << ",\"vram_free_mb\":" << fmt_double(free_mb, 2) << "}";
                emit_json_line(oss.str());
            } else if (op == "trim") {
                int64_t keep_mb_raw = req.get_int64("keep_mb", 0);
                if (keep_mb_raw < 0 || keep_mb_raw > (1LL << 30)) {
                    throw std::runtime_error("keep_mb out of valid range");
                }
                size_t reclaimed = engine.trim_arena(static_cast<size_t>(keep_mb_raw) << 20);
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"reclaimed_mb\":" << fmt_double(reclaimed / (1024.0 * 1024.0), 2) << "}";
                emit_json_line(oss.str());
            } else if (op == "embed") {
                std::string seq = req.get_string("seq");
                std::string pooling = req.get_string("pooling", "mean");
                auto r = engine.embed_sequence(seq, {}, false);
                const auto& vec = (pooling == "cls") ? r.cls_embedding : r.mean_embedding;
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"num_tokens\":" << r.L
                    << ",\"hidden_size\":" << r.H
                    << ",\"pooling\":" << json_escape(pooling)
                    << ",\"elapsed_ms\":" << fmt_double(r.elapsed_ms, 3)
                    << ",\"embedding\":[";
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

int run_enformer_serve_loop(vdna::enformer::EnformerEngine& engine) {
    using namespace vdna::serve;
    auto st = engine.arena_stats();
    std::ostringstream extra;
    extra << "\"model_type\":\"enformer\""
          << ",\"sm\":" << engine.device_sm()
          << ",\"weights_mb\":" << fmt_double(engine.weights().total_bytes() / (1024.0 * 1024.0), 2)
          << ",\"human_tracks\":" << engine.config().human_tracks
          << ",\"mouse_tracks\":" << engine.config().mouse_tracks;
    emit_ready_banner(engine.config().source_name,
                      st.vmm_active, st.physical_mapped_bytes / (1024.0 * 1024.0), extra.str());

    std::string line;
    bool overflow = false;
    while (read_json_line(std::cin, line, overflow)) {
        if (overflow) {
            emit_error_reply("", "Request line exceeds 64 MiB limit");
            continue;
        }
        if (line.empty()) continue;
        std::string req_id;
        try {
            auto req = parse_json(line);
            req_id = req.get_id_string("id");
            std::string op = req.get_string("op", "");
            if (op == "quit" || op == "shutdown") {
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id) << ",\"ok\":true,\"event\":\"shutdown\"}";
                emit_json_line(oss.str());
                return 0;
            } else if (op == "ping") {
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id) << ",\"ok\":true,\"pong\":true}";
                emit_json_line(oss.str());
            } else if (op == "stats") {
                auto a = engine.arena_stats();
                double used_mb = 0, free_mb = 0, total_mb = 0;
                query_vram_mb(used_mb, free_mb, total_mb);
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"model_type\":\"enformer\""
                    << ",\"vmm_active\":" << (a.vmm_active ? "true" : "false")
                    << ",\"vmm_mapped_mb\":" << fmt_double(a.physical_mapped_bytes / (1024.0 * 1024.0), 2)
                    << ",\"vmm_peak_mb\":" << fmt_double(a.peak_used_bytes / (1024.0 * 1024.0), 2)
                    << ",\"vram_used_mb\":" << fmt_double(used_mb, 2)
                    << ",\"vram_free_mb\":" << fmt_double(free_mb, 2) << "}";
                emit_json_line(oss.str());
            } else if (op == "trim") {
                int64_t keep_mb_raw = req.get_int64("keep_mb", 0);
                if (keep_mb_raw < 0 || keep_mb_raw > (1LL << 30)) {
                    throw std::runtime_error("keep_mb out of valid range");
                }
                size_t reclaimed = engine.trim_arena(static_cast<size_t>(keep_mb_raw) << 20);
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"reclaimed_mb\":" << fmt_double(reclaimed / (1024.0 * 1024.0), 2) << "}";
                emit_json_line(oss.str());
            } else if (op == "embed") {
                std::string seq = req.get_string("seq");
                int target_len = req.get_int("target_length", -1);
                auto r = engine.predict(seq, "none", target_len, {}, false);
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"seq_len_bp\":" << r.seq_len_bp
                    << ",\"trunk_bins\":" << r.trunk_bins
                    << ",\"target_bins\":" << r.target_bins
                    << ",\"hidden_size\":" << r.emb_dim
                    << ",\"elapsed_ms\":" << fmt_double(r.elapsed_ms, 3)
                    << ",\"embedding\":[";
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
                    for (const auto& tv : it_tr->second.arr) {
                        tracks.push_back(static_cast<int>(tv.num));
                    }
                }
                auto r = engine.predict(seq, head, target_len, {}, false);
                const auto& data = (head == "mouse") ? r.mouse_f32 : r.human_f32;
                int n_tracks = (head == "mouse") ? r.mouse_tracks : r.human_tracks;

                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"head\":" << json_escape(head)
                    << ",\"seq_len_bp\":" << r.seq_len_bp
                    << ",\"trunk_bins\":" << r.trunk_bins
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
                            if (tr < 0 || tr >= n_tracks) {
                                throw std::runtime_error("Track index out of range: " + std::to_string(tr));
                            }
                            oss << fmt_double(data[static_cast<size_t>(b) * n_tracks + tr], 6);
                        }
                        oss << "]";
                    }
                    oss << "]";
                } else if (!data.empty()) {
                    double sum = 0.0;
                    float mx = 0.0f;
                    for (float v : data) {
                        sum += v;
                        if (v > mx) mx = v;
                    }
                    oss << ",\"mean_value\":" << fmt_double(sum / static_cast<double>(data.size()), 6)
                        << ",\"max_value\":" << fmt_double(mx, 6);
                }
                oss << "}";
                emit_json_line(oss.str());
            } else {
                emit_error_reply(req_id, "Unknown op for enformer: " + op);
            }
        } catch (const std::exception& e) {
            emit_error_reply(req_id, e.what());
        }
    }
    return 0;
}

int run_borzoi_serve_loop(vdna::borzoi::BorzoiEngine& engine) {
    using namespace vdna::serve;
    auto st = engine.arena_stats();
    std::ostringstream extra;
    extra << "\"model_type\":\"borzoi\""
          << ",\"sm\":" << engine.device_sm()
          << ",\"weights_mb\":" << fmt_double(engine.weights().total_bytes() / (1024.0 * 1024.0), 2)
          << ",\"human_tracks\":" << engine.config().human_tracks
          << ",\"mouse_tracks\":" << engine.config().mouse_tracks;
    emit_ready_banner(engine.config().source_name,
                      st.vmm_active, st.physical_mapped_bytes / (1024.0 * 1024.0), extra.str());

    std::string line;
    bool overflow = false;
    while (read_json_line(std::cin, line, overflow)) {
        if (overflow) {
            emit_error_reply("", "Request line exceeds 64 MiB limit");
            continue;
        }
        if (line.empty()) continue;
        std::string req_id;
        try {
            auto req = parse_json(line);
            req_id = req.get_id_string("id");
            std::string op = req.get_string("op", "");
            if (op == "quit" || op == "shutdown") {
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id) << ",\"ok\":true,\"event\":\"shutdown\"}";
                emit_json_line(oss.str());
                return 0;
            } else if (op == "ping") {
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id) << ",\"ok\":true,\"pong\":true}";
                emit_json_line(oss.str());
            } else if (op == "stats") {
                auto a = engine.arena_stats();
                double used_mb = 0, free_mb = 0, total_mb = 0;
                query_vram_mb(used_mb, free_mb, total_mb);
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"model_type\":\"borzoi\""
                    << ",\"vmm_active\":" << (a.vmm_active ? "true" : "false")
                    << ",\"vmm_mapped_mb\":" << fmt_double(a.physical_mapped_bytes / (1024.0 * 1024.0), 2)
                    << ",\"vmm_peak_mb\":" << fmt_double(a.peak_used_bytes / (1024.0 * 1024.0), 2)
                    << ",\"vram_used_mb\":" << fmt_double(used_mb, 2)
                    << ",\"vram_free_mb\":" << fmt_double(free_mb, 2) << "}";
                emit_json_line(oss.str());
            } else if (op == "trim") {
                int64_t keep_mb_raw = req.get_int64("keep_mb", 0);
                if (keep_mb_raw < 0 || keep_mb_raw > (1LL << 30)) {
                    throw std::runtime_error("keep_mb out of valid range");
                }
                size_t reclaimed = engine.trim_arena(static_cast<size_t>(keep_mb_raw) << 20);
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"reclaimed_mb\":" << fmt_double(reclaimed / (1024.0 * 1024.0), 2) << "}";
                emit_json_line(oss.str());
            } else if (op == "embed") {
                std::string seq = req.get_string("seq");
                int target_len = req.get_int("target_length", -1);
                auto r = engine.predict(seq, "none", target_len, {}, false);
                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"seq_len_bp\":" << r.seq_len_bp
                    << ",\"trunk_bins\":" << r.trunk_bins
                    << ",\"unet_bins\":" << r.unet_bins
                    << ",\"target_bins\":" << r.target_bins
                    << ",\"hidden_size\":" << r.emb_dim
                    << ",\"elapsed_ms\":" << fmt_double(r.elapsed_ms, 3)
                    << ",\"embedding\":[";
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
                    for (const auto& tv : it_tr->second.arr) {
                        tracks.push_back(static_cast<int>(tv.num));
                    }
                }
                auto r = engine.predict(seq, head, target_len, {}, false);
                const auto& data = (head == "mouse") ? r.mouse_f32 : r.human_f32;
                int n_tracks = (head == "mouse") ? r.mouse_tracks : r.human_tracks;

                std::ostringstream oss;
                oss << "{\"id\":" << json_escape(req_id)
                    << ",\"ok\":true,\"head\":" << json_escape(head)
                    << ",\"seq_len_bp\":" << r.seq_len_bp
                    << ",\"trunk_bins\":" << r.trunk_bins
                    << ",\"unet_bins\":" << r.unet_bins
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
                            if (tr < 0 || tr >= n_tracks) {
                                throw std::runtime_error("Track index out of range: " + std::to_string(tr));
                            }
                            oss << fmt_double(data[static_cast<size_t>(b) * n_tracks + tr], 6);
                        }
                        oss << "]";
                    }
                    oss << "]";
                } else if (!data.empty()) {
                    double sum = 0.0;
                    float mx = 0.0f;
                    for (float v : data) {
                        sum += v;
                        if (v > mx) mx = v;
                    }
                    oss << ",\"mean_value\":" << fmt_double(sum / static_cast<double>(data.size()), 6)
                        << ",\"max_value\":" << fmt_double(mx, 6);
                }
                oss << "}";
                emit_json_line(oss.str());
            } else {
                emit_error_reply(req_id, "Unknown op for borzoi: " + op);
            }
        } catch (const std::exception& e) {
            emit_error_reply(req_id, e.what());
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }

    std::string cmd = argv[1];
    std::string weights_path;
    std::string seq;
    std::string prompt;
    std::string prompts_csv;
    std::string fasta_path;
    std::string out_dir;
    std::string head = "human";
    std::string devices_spec;
    std::vector<std::string> layers;
    bool prepend_bos = false;
    bool avg_rc = false;
    bool want_logits = false;
    bool want_json = false;
    bool has_expected = false;
    double expected_loss = 0.0;
    double eps = 1e-3;
    int prefill_len = 160;
    int decode_steps = 32;
    int batch_size = 1;
    int target_length = -1;
    vdna::evo2::SampleConfig sample_cfg;
    vdna::evo2::PrecisionMode precision = vdna::evo2::PrecisionMode::Fast;
    vdna::evo2::Fp8Mode fp8_mode = vdna::evo2::Fp8Mode::Auto;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + flag);
            return argv[++i];
        };
        if (a == "--weights" || a == "-w") weights_path = need("--weights");
        else if (a == "--seq") seq = need("--seq");
        else if (a == "--prompt") prompt = need("--prompt");
        else if (a == "--prompts-csv") prompts_csv = need("--prompts-csv");
        else if (a == "--fasta") fasta_path = need("--fasta");
        else if (a == "--layer") layers.push_back(need("--layer"));
        else if (a == "--out-dir") out_dir = need("--out-dir");
        else if (a == "--head") head = need("--head");
        else if (a == "--devices") devices_spec = need("--devices");
        else if (a == "--target-length") target_length = std::stoi(need("--target-length"));
        else if (a == "--logits") want_logits = true;
        else if (a == "--json") want_json = true;
        else if (a == "--prepend-bos") prepend_bos = true;
        else if (a == "--reverse-complement") avg_rc = true;
        else if (a == "--fast") precision = vdna::evo2::PrecisionMode::Fast;
        else if (a == "--exact") precision = vdna::evo2::PrecisionMode::Exact;
        else if (a == "--fp8-mode") fp8_mode = parse_fp8_mode(need("--fp8-mode"));
        else if (a == "--n-tokens") sample_cfg.n_tokens = std::stoi(need("--n-tokens"));
        else if (a == "--batch-size") batch_size = std::stoi(need("--batch-size"));
        else if (a == "--temperature") sample_cfg.temperature = std::stof(need("--temperature"));
        else if (a == "--top-k") sample_cfg.top_k = std::stoi(need("--top-k"));
        else if (a == "--top-p") sample_cfg.top_p = std::stof(need("--top-p"));
        else if (a == "--seed") sample_cfg.seed = static_cast<uint64_t>(std::stoull(need("--seed")));
        else if (a == "--dna-only") sample_cfg.dna_only = true;
        else if (a == "--no-graph") sample_cfg.use_cuda_graph = false;
        else if (a == "--prefill-len") prefill_len = std::stoi(need("--prefill-len"));
        else if (a == "--decode-steps") decode_steps = std::stoi(need("--decode-steps"));
        else if (a == "--expected-loss") {
            expected_loss = std::stod(need("--expected-loss"));
            has_expected = true;
        } else if (a == "--eps") {
            eps = std::stod(need("--eps"));
        } else if (a == "--help" || a == "-h") {
            print_usage();
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            return 1;
        }
    }

    try {
        if (cmd == "devices") {
            int count = 0;
            cudaError_t err = cudaGetDeviceCount(&count);
            if (err != cudaSuccess) count = 0;
            if (want_json) {
                std::printf("{\"count\":%d,\"devices\":[", count);
                for (int i = 0; i < count; ++i) {
                    cudaDeviceProp prop{};
                    CUDA_CHECK(cudaGetDeviceProperties(&prop, i));
                    size_t free_b = 0, total_b = 0;
                    if (cudaSetDevice(i) == cudaSuccess) {
                        cudaMemGetInfo(&free_b, &total_b);
                    }
                    if (i > 0) std::printf(",");
                    std::printf("{\"id\":%d,\"name\":%s,\"sm\":%d,\"total_mb\":%.1f,\"free_mb\":%.1f}",
                                i, vdna::serve::json_escape(prop.name).c_str(),
                                prop.major * 10 + prop.minor,
                                prop.totalGlobalMem / (1024.0 * 1024.0),
                                free_b / (1024.0 * 1024.0));
                }
                std::printf("]}\n");
            } else {
                std::printf("Visible CUDA GPUs: %d\n", count);
                for (int i = 0; i < count; ++i) {
                    cudaDeviceProp prop{};
                    CUDA_CHECK(cudaGetDeviceProperties(&prop, i));
                    size_t free_b = 0, total_b = 0;
                    if (cudaSetDevice(i) == cudaSuccess) {
                        cudaMemGetInfo(&free_b, &total_b);
                    }
                    std::printf("  [%d] %s (sm_%d) | %.1f MiB free / %.1f MiB total\n",
                                i, prop.name, prop.major * 10 + prop.minor,
                                free_b / (1024.0 * 1024.0),
                                prop.totalGlobalMem / (1024.0 * 1024.0));
                }
            }
            return 0;
        }

        if (cmd == "info") {
            if (weights_path.empty()) throw std::runtime_error("--weights is required");
            vdna::WeightSlab slab;
            slab.inspect_header(weights_path);
            auto fam = vdna::detect_model_family(slab.meta_json());
            if (fam == vdna::ModelFamily::DnaBert2) {
                auto cfg = vdna::dnabert2::DnaBert2Config::from_json(slab.meta_json());
                std::printf("CUDW v%u: %s\n", slab.version(), weights_path.c_str());
                std::printf("  model_type      : %s\n", cfg.model_type.c_str());
                std::printf("  source_name     : %s\n", cfg.source_name.c_str());
                std::printf("  tensors         : %zu\n", slab.num_tensors());
                std::printf("  slab_size_mb    : %.2f MiB\n", slab.total_bytes() / (1024.0 * 1024.0));
                std::printf("  hidden_size     : %d\n", cfg.hidden_size);
                std::printf("  num_layers      : %d (heads=%d, head_dim=%d, mlp=%d)\n",
                            cfg.num_hidden_layers, cfg.num_attention_heads, cfg.head_dim(),
                            cfg.intermediate_size);
                std::printf("  vocab_size      : %d (bpe_merges=%zu)\n",
                            cfg.vocab_size, cfg.merge_ranks.size());
                return 0;
            }
            if (fam == vdna::ModelFamily::Enformer) {
                auto cfg = vdna::enformer::EnformerConfig::from_json(slab.meta_json());
                std::printf("CUDW v%u: %s\n", slab.version(), weights_path.c_str());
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
                return 0;
            }
            if (fam == vdna::ModelFamily::Borzoi) {
                auto cfg = vdna::borzoi::BorzoiConfig::from_json(slab.meta_json());
                std::printf("CUDW v%u: %s\n", slab.version(), weights_path.c_str());
                std::printf("  model_type      : %s\n", cfg.model_type.c_str());
                std::printf("  source_name     : %s\n", cfg.source_name.c_str());
                std::printf("  tensors         : %zu\n", slab.num_tensors());
                std::printf("  slab_size_mb    : %.2f MiB\n", slab.total_bytes() / (1024.0 * 1024.0));
                std::printf("  dim             : %d (depth=%d, heads=%d, d_qk=%d, d_v=%d, rel_pos=%d)\n",
                            cfg.dim, cfg.depth, cfg.heads, cfg.attn_dim_key, cfg.attn_dim_value,
                            cfg.num_rel_pos_features);
                std::printf("  unet_resolution : 32 bp (bins_to_return=%d, final_dim=%d)\n",
                            cfg.bins_to_return, cfg.final_channels);
                std::printf("  output_heads    : human=%d, mouse=%d\n",
                            cfg.human_tracks, cfg.mouse_tracks);
                return 0;
            }
            auto cfg = vdna::evo2::Evo2Config::from_json(slab.meta_json());
            std::printf("CUDW v%u: %s\n", slab.version(), weights_path.c_str());
            std::printf("  model_type      : %s\n", cfg.model_type.c_str());
            std::printf("  source_config   : %s\n", cfg.source_config.c_str());
            std::printf("  tensors         : %zu\n", slab.num_tensors());
            std::printf("  slab_size_mb    : %.2f MiB\n", slab.total_bytes() / (1024.0 * 1024.0));
            std::printf("  hidden_size     : %d\n", cfg.hidden_size);
            std::printf("  num_layers      : %d (heads=%d, head_dim=%d, mlp=%d)\n",
                        cfg.num_hidden_layers, cfg.num_attention_heads, cfg.head_dim(),
                        cfg.intermediate_size);
            std::printf("  max_context_len : %d (base=%d, rope_theta=%.0f, scale=%.1f)\n",
                        cfg.max_context_len(), cfg.max_position_embeddings,
                        cfg.rope_theta, cfg.rope_scaling_factor);
            std::printf("  fp8_in_proj     : %s (layer0_table=%s)\n",
                        cfg.use_fp8_input_projections ? "true" : "false",
                        slab.has("model.layers.0.mixer.in_proj_token_table") ? "embedded" : "none");
            return 0;
        }

        if (cmd == "score") {
            if (weights_path.empty()) throw std::runtime_error("--weights is required");
            std::vector<std::pair<std::string, std::string>> items;
            if (!seq.empty()) {
                items.emplace_back("seq0", seq);
            } else if (!prompts_csv.empty()) {
                auto seqs = read_prompts_csv(prompts_csv);
                for (size_t i = 0; i < seqs.size(); ++i) {
                    items.emplace_back("Sequence " + std::to_string(i + 1), seqs[i]);
                }
            } else if (!fasta_path.empty()) {
                items = read_fasta(fasta_path);
            } else {
                throw std::runtime_error("Provide --seq, --prompts-csv, or --fasta");
            }
            if (items.empty()) {
                throw std::runtime_error("No sequences found in input");
            }

            auto devs = parse_device_list(devices_spec);
            if (devs.size() > 1) {
                vdna::evo2::Evo2PipelineEngine engine;
                engine.load(weights_path, devs, precision, fp8_mode);
                std::printf("vdna score [pipeline=%zu GPUs] | %s (sm_%d) | mode=%s fp8=%s | weights=%.1f MiB | VMM=%s\n",
                            devs.size(), vdna::get_device_name().c_str(), engine.device_sm(),
                            precision == vdna::evo2::PrecisionMode::Fast ? "fast" : "exact",
                            fp8_mode_name(engine.resolved_fp8_mode()),
                            engine.total_weights_bytes() / (1024.0 * 1024.0),
                            engine.all_vmm_active() ? "on" : "fallback");

                double sum_nll = 0.0, sum_acc = 0.0, total_ms = 0.0;
                int64_t total_tok = 0;
                for (const auto& kv : items) {
                    auto r = engine.score_sequence(kv.second, prepend_bos, avg_rc);
                    sum_nll += r.mean_nll;
                    sum_acc += r.accuracy;
                    total_ms += r.elapsed_ms;
                    total_tok += r.num_tokens;
                    double tps = (r.elapsed_ms > 0.0) ? (r.num_tokens / (r.elapsed_ms * 1e-3)) : 0.0;
                    std::printf("  %s (L=%d): Loss = %.6f, Accuracy = %.2f%%, Time = %.2f ms (%.1f tok/s)\n",
                                kv.first.c_str(), r.num_tokens, r.mean_nll, r.accuracy * 100.0,
                                r.elapsed_ms, tps);
                }
                double mean_loss = sum_nll / static_cast<double>(items.size());
                double mean_acc = 100.0 * sum_acc / static_cast<double>(items.size());
                double tot_tps = (total_ms > 0.0) ? (total_tok / (total_ms * 1e-3)) : 0.0;
                std::printf("\nMean Loss     : %.7f\n", mean_loss);
                std::printf("Mean Accuracy : %.3f%%\n", mean_acc);
                std::printf("Total Time    : %.2f ms (%.1f tok/s) | Total Peak Arena: %.1f MiB\n",
                            total_ms, tot_tps, engine.total_peak_arena_bytes() / (1024.0 * 1024.0));
                if (has_expected) {
                    double delta = std::abs(mean_loss - expected_loss);
                    bool ok = delta < eps;
                    std::printf("\nGate %s: loss=%.7f expected=%.7f delta=%.2e (eps=%.0e)\n",
                                ok ? "PASSED" : "FAILED", mean_loss, expected_loss, delta, eps);
                    return ok ? 0 : 1;
                }
                return 0;
            }

            vdna::evo2::Evo2Engine engine;
            engine.load(weights_path, precision, fp8_mode);
            std::printf("vdna score | %s (sm_%d) | mode=%s fp8=%s | weights=%.1f MiB | VMM=%s\n",
                        vdna::get_device_name().c_str(), engine.device_sm(),
                        precision == vdna::evo2::PrecisionMode::Fast ? "fast" : "exact",
                        fp8_mode_name(engine.resolved_fp8_mode()),
                        engine.weights().total_bytes() / (1024.0 * 1024.0),
                        engine.arena_stats().vmm_active ? "on" : "fallback");

            double sum_nll = 0.0;
            double sum_acc = 0.0;
            double total_ms = 0.0;
            int64_t total_tok = 0;
            for (const auto& kv : items) {
                auto r = engine.score_sequence(kv.second, prepend_bos, avg_rc);
                sum_nll += r.mean_nll;
                sum_acc += r.accuracy;
                total_ms += r.elapsed_ms;
                total_tok += r.num_tokens;
                double tps = (r.elapsed_ms > 0.0) ? (r.num_tokens / (r.elapsed_ms * 1e-3)) : 0.0;
                std::printf("  %s (L=%d): Loss = %.6f, Accuracy = %.2f%%, Time = %.2f ms (%.1f tok/s)\n",
                            kv.first.c_str(), r.num_tokens, r.mean_nll, r.accuracy * 100.0,
                            r.elapsed_ms, tps);
            }
            double mean_loss = sum_nll / static_cast<double>(items.size());
            double mean_acc = 100.0 * sum_acc / static_cast<double>(items.size());
            double tot_tps = (total_ms > 0.0) ? (total_tok / (total_ms * 1e-3)) : 0.0;
            std::printf("\nMean Loss     : %.7f\n", mean_loss);
            std::printf("Mean Accuracy : %.3f%%\n", mean_acc);
            std::printf("Total Time    : %.2f ms (%.1f tok/s) | Peak Arena: %.1f MiB\n",
                        total_ms, tot_tps,
                        engine.arena_stats().peak_used_bytes / (1024.0 * 1024.0));

            if (has_expected) {
                double delta = std::abs(mean_loss - expected_loss);
                bool ok = delta < eps;
                std::printf("\nGate %s: loss=%.7f expected=%.7f delta=%.2e (eps=%.0e)\n",
                            ok ? "PASSED" : "FAILED", mean_loss, expected_loss, delta, eps);
                return ok ? 0 : 1;
            }
            return 0;
        }

        if (cmd == "embed" || cmd == "predict") {
            if (weights_path.empty()) {
                throw std::runtime_error(cmd + " requires --weights");
            }
            if (seq.empty() && !fasta_path.empty()) {
                auto recs = read_fasta(fasta_path);
                if (recs.empty()) throw std::runtime_error("No sequences found in FASTA: " + fasta_path);
                seq = recs[0].second;
            }
            if (seq.empty()) {
                throw std::runtime_error(cmd + " requires --seq or --fasta");
            }
            vdna::WeightSlab probe;
            probe.inspect_header(weights_path);
            auto fam = vdna::detect_model_family(probe.meta_json());
            if (fam == vdna::ModelFamily::Enformer) {
                vdna::enformer::EnformerEngine engine;
                auto pmode = (precision == vdna::evo2::PrecisionMode::Fast)
                                 ? vdna::enformer::PrecisionMode::Fast
                                 : vdna::enformer::PrecisionMode::Exact;
                engine.load(weights_path, pmode);
                bool want_emb = !out_dir.empty();
                auto res = engine.predict(seq, head, target_length, layers, want_emb);
                std::printf("vdna %s [enformer] | %s (sm_%d) | mode=%s | bp=%d -> bins=%d -> crop=%d | Time=%.2f ms | Peak Arena=%.1f MiB\n",
                            cmd.c_str(), vdna::get_device_name().c_str(), engine.device_sm(),
                            pmode == vdna::enformer::PrecisionMode::Fast ? "fast" : "exact",
                            res.seq_len_bp, res.trunk_bins, res.target_bins, res.elapsed_ms,
                            engine.arena_stats().peak_used_bytes / (1024.0 * 1024.0));
                for (const auto& name : layers) {
                    auto it = res.layers.find(name);
                    if (it == res.layers.end()) {
                        throw std::runtime_error("Requested layer was not captured: " + name);
                    }
                    const auto& cap = it->second;
                    double l2 = 0.0;
                    for (float v : cap.data_f32) l2 += static_cast<double>(v) * v;
                    std::printf("  %s: shape=(%d, %d) norm=%.6e\n",
                                name.c_str(), cap.rows, cap.cols, std::sqrt(l2));
                    if (!out_dir.empty()) {
                        std::string safe = name;
                        for (char& c : safe) if (c == '/') c = '_';
                        write_f32_bin(out_dir + "/" + safe + ".f32", cap.data_f32);
                    }
                }
                if (!out_dir.empty()) {
                    if (!res.embeddings_f32.empty()) {
                        write_f32_bin(out_dir + "/embeddings.f32", res.embeddings_f32);
                    }
                    write_f32_bin(out_dir + "/mean_embedding.f32", res.mean_embedding);
                    if (!res.human_f32.empty()) {
                        write_f32_bin(out_dir + "/human.f32", res.human_f32);
                    }
                    if (!res.mouse_f32.empty()) {
                        write_f32_bin(out_dir + "/mouse.f32", res.mouse_f32);
                    }
                }
                return 0;
            }
            if (fam == vdna::ModelFamily::Borzoi) {
                vdna::borzoi::BorzoiEngine engine;
                auto pmode = (precision == vdna::evo2::PrecisionMode::Fast)
                                 ? vdna::borzoi::PrecisionMode::Fast
                                 : vdna::borzoi::PrecisionMode::Exact;
                engine.load(weights_path, pmode);
                bool want_emb = !out_dir.empty();
                auto res = engine.predict(seq, head, target_length, layers, want_emb);
                std::printf("vdna %s [borzoi] | %s (sm_%d) | mode=%s | bp=%d -> tr=%d -> unet=%d -> crop=%d | Time=%.2f ms | Peak Arena=%.1f MiB\n",
                            cmd.c_str(), vdna::get_device_name().c_str(), engine.device_sm(),
                            pmode == vdna::borzoi::PrecisionMode::Fast ? "fast" : "exact",
                            res.seq_len_bp, res.trunk_bins, res.unet_bins, res.target_bins, res.elapsed_ms,
                            engine.arena_stats().peak_used_bytes / (1024.0 * 1024.0));
                for (const auto& name : layers) {
                    auto it = res.layers.find(name);
                    if (it == res.layers.end()) {
                        throw std::runtime_error("Requested layer was not captured: " + name);
                    }
                    const auto& cap = it->second;
                    double l2 = 0.0;
                    for (float v : cap.data_f32) l2 += static_cast<double>(v) * v;
                    std::printf("  %s: shape=(%d, %d) norm=%.6e\n",
                                name.c_str(), cap.rows, cap.cols, std::sqrt(l2));
                    if (!out_dir.empty()) {
                        std::string safe = name;
                        for (char& c : safe) if (c == '/') c = '_';
                        write_f32_bin(out_dir + "/" + safe + ".f32", cap.data_f32);
                    }
                }
                if (!out_dir.empty()) {
                    if (!res.embeddings_f32.empty()) {
                        write_f32_bin(out_dir + "/embeddings.f32", res.embeddings_f32);
                    }
                    write_f32_bin(out_dir + "/mean_embedding.f32", res.mean_embedding);
                    if (!res.human_f32.empty()) {
                        write_f32_bin(out_dir + "/human.f32", res.human_f32);
                    }
                    if (!res.mouse_f32.empty()) {
                        write_f32_bin(out_dir + "/mouse.f32", res.mouse_f32);
                    }
                }
                return 0;
            }
            if (fam == vdna::ModelFamily::DnaBert2) {
                vdna::dnabert2::DnaBert2Engine engine;
                auto pmode = (precision == vdna::evo2::PrecisionMode::Fast)
                                 ? vdna::dnabert2::PrecisionMode::Fast
                                 : vdna::dnabert2::PrecisionMode::Exact;
                engine.load(weights_path, pmode);
                auto res = engine.embed_sequence(seq, layers, want_logits);
                double tps = (res.elapsed_ms > 0.0) ? (res.L / (res.elapsed_ms * 1e-3)) : 0.0;
                std::printf("vdna embed [dnabert2] | %s (sm_%d) | mode=%s | bp=%zu -> L=%d tok | Time=%.2f ms (%.1f tok/s)\n",
                            vdna::get_device_name().c_str(), engine.device_sm(),
                            pmode == vdna::dnabert2::PrecisionMode::Fast ? "fast" : "exact",
                            seq.size(), res.L, res.elapsed_ms, tps);
                for (const auto& name : layers) {
                    auto it = res.layers.find(name);
                    if (it == res.layers.end()) {
                        throw std::runtime_error("Requested layer was not captured: " + name);
                    }
                    const auto& cap = it->second;
                    double l2 = 0.0;
                    for (float v : cap.data_f32) l2 += static_cast<double>(v) * v;
                    std::printf("  %s: shape=(%d, %d) norm=%.6e\n",
                                name.c_str(), cap.rows, cap.cols, std::sqrt(l2));
                    if (!out_dir.empty()) {
                        std::string safe = name;
                        for (char& c : safe) if (c == '/') c = '_';
                        write_f32_bin(out_dir + "/" + safe + ".f32", cap.data_f32);
                    }
                }
                if (want_logits && !out_dir.empty()) {
                    write_f32_bin(out_dir + "/logits.f32", res.mlm_logits_f32);
                }
                if (!out_dir.empty()) {
                    write_f32_bin(out_dir + "/mean_embedding.f32", res.mean_embedding);
                    write_f32_bin(out_dir + "/cls_embedding.f32", res.cls_embedding);
                }
                return 0;
            }

            vdna::evo2::Evo2Engine engine;
            engine.load(weights_path, precision, fp8_mode);
            auto tokens = vdna::evo2::Evo2Engine::tokenize(seq, prepend_bos);
            auto res = engine.forward(tokens, layers, want_logits);
            std::printf("vdna embed | L=%d | Time=%.2f ms | captured=%zu layers\n",
                        res.L, res.elapsed_ms, res.layers.size());
            for (const auto& name : layers) {
                auto it = res.layers.find(name);
                if (it == res.layers.end()) {
                    throw std::runtime_error("Requested layer was not captured: " + name);
                }
                const auto& cap = it->second;
                double l2 = 0.0;
                for (float v : cap.data_f32) l2 += static_cast<double>(v) * v;
                std::printf("  %s: shape=(%d, %d) norm=%.6e\n",
                            name.c_str(), cap.rows, cap.cols, std::sqrt(l2));
                if (!out_dir.empty()) {
                    std::string safe = name;
                    for (char& c : safe) if (c == '/') c = '_';
                    write_f32_bin(out_dir + "/" + safe + ".f32", cap.data_f32);
                }
            }
            if (want_logits && !out_dir.empty()) {
                write_f32_bin(out_dir + "/logits.f32", res.logits_f32);
            }
            return 0;
        }

        if (cmd == "generate") {
            if (weights_path.empty()) throw std::runtime_error("--weights is required");
            if (prompt.empty() && !seq.empty()) prompt = seq;
            if (prompt.empty()) throw std::runtime_error("generate requires --prompt <DNA>");
            if (batch_size <= 0) throw std::runtime_error("--batch-size must be >= 1");

            auto devs = parse_device_list(devices_spec);
            if (devs.size() > 1) {
                vdna::evo2::Evo2PipelineEngine engine;
                engine.load(weights_path, devs, precision, fp8_mode);
                auto g = engine.generate(prompt, sample_cfg);
                std::printf("vdna generate [pipeline=%zu GPUs] | %s (sm_%d) | mode=%s fp8=%s | graph=%s\n",
                            devs.size(), vdna::get_device_name().c_str(), engine.device_sm(),
                            precision == vdna::evo2::PrecisionMode::Fast ? "fast" : "exact",
                            fp8_mode_name(engine.resolved_fp8_mode()),
                            g.graph_used ? "on" : "off");
                std::printf("  prompt_len    : %zu\n", prompt.size());
                std::printf("  generated_len : %zu\n", g.generated_tokens.size());
                std::printf("  mean_logprob  : %.6f\n", g.mean_logprob);
                std::printf("  prefill_ms    : %.2f ms\n", g.prefill_ms);
                std::printf("  decode_ms     : %.2f ms (%.1f tok/s)\n", g.decode_ms, g.decode_tok_per_sec);
                std::printf("  generated_seq : %s\n", g.generated_seq.c_str());
                return 0;
            }

            vdna::evo2::Evo2Engine engine;
            engine.load(weights_path, precision, fp8_mode);
            if (batch_size == 1) {
                auto g = engine.generate(prompt, sample_cfg);
                std::printf("vdna generate | %s (sm_%d) | mode=%s fp8=%s | graph=%s\n",
                            vdna::get_device_name().c_str(), engine.device_sm(),
                            precision == vdna::evo2::PrecisionMode::Fast ? "fast" : "exact",
                            fp8_mode_name(engine.resolved_fp8_mode()),
                            g.graph_used ? "on" : "off");
                std::printf("  prompt_len    : %zu\n", prompt.size());
                std::printf("  generated_len : %zu\n", g.generated_tokens.size());
                std::printf("  mean_logprob  : %.6f\n", g.mean_logprob);
                std::printf("  prefill_ms    : %.2f ms\n", g.prefill_ms);
                std::printf("  decode_ms     : %.2f ms (%.1f tok/s)\n", g.decode_ms, g.decode_tok_per_sec);
                std::printf("  generated_seq : %s\n", g.generated_seq.c_str());
            } else {
                std::vector<std::string> prompts(static_cast<size_t>(batch_size), prompt);
                auto br = engine.generate_batch(prompts, sample_cfg);
                std::printf("vdna generate | %s (sm_%d) | mode=%s fp8=%s | B=%d graph=%s prefix_hits=%d\n",
                            vdna::get_device_name().c_str(), engine.device_sm(),
                            precision == vdna::evo2::PrecisionMode::Fast ? "fast" : "exact",
                            fp8_mode_name(engine.resolved_fp8_mode()),
                            batch_size, br.graph_used ? "on" : "off", br.prefix_cache_hits);
                std::printf("  prompt_len    : %zu\n", prompt.size());
                std::printf("  generated_len : %d x %d\n", batch_size, sample_cfg.n_tokens);
                std::printf("  prefill_ms    : %.2f ms\n", br.prefill_ms);
                std::printf("  decode_ms     : %.2f ms (%.1f tok/s agg | %.1f tok/s/seq)\n",
                            br.decode_ms, br.aggregate_tok_per_sec, br.aggregate_tok_per_sec / batch_size);
                for (int b = 0; b < batch_size; ++b) {
                    std::printf("  [%d] logp=%.6f seq=%s\n", b, br.items[b].mean_logprob,
                                br.items[b].generated_seq.c_str());
                }
            }
            return 0;
        }

        if (cmd == "check-decode") {
            if (weights_path.empty()) throw std::runtime_error("--weights is required");
            std::string test_seq = seq;
            if (test_seq.empty() && !prompts_csv.empty()) {
                auto seqs = read_prompts_csv(prompts_csv);
                if (!seqs.empty()) test_seq = seqs[0];
            }
            if (test_seq.empty()) throw std::runtime_error("check-decode requires --seq or --prompts-csv");

            int total_need = prefill_len + decode_steps;
            if (static_cast<int>(test_seq.size()) > total_need) {
                test_seq.resize(total_need);
            }
            auto toks = vdna::evo2::Evo2Engine::tokenize(test_seq, false);
            auto devs = parse_device_list(devices_spec);
            if (devs.size() > 1) {
                vdna::evo2::Evo2PipelineEngine engine;
                engine.load(weights_path, devs, precision, fp8_mode);
                auto rep = engine.verify_prefill_vs_decode(toks, prefill_len, sample_cfg.use_cuda_graph);
                std::printf("vdna check-decode [pipeline=%zu GPUs] | %s (sm_%d) | mode=%s fp8=%s | graph=%s\n",
                            devs.size(), vdna::get_device_name().c_str(), engine.device_sm(),
                            precision == vdna::evo2::PrecisionMode::Fast ? "fast" : "exact",
                            fp8_mode_name(engine.resolved_fp8_mode()),
                            sample_cfg.use_cuda_graph ? "on" : "off");
                std::printf("  prefill_len=%d decode_steps=%d | min_cos=%.6f mean_cos=%.6f max_abs=%.3e argmax=%d/%d -> %s\n",
                            rep.prefill_len, rep.decode_steps, rep.min_cos, rep.mean_cos,
                            rep.max_abs_diff, rep.argmax_matches, rep.decode_steps,
                            rep.passed ? "PASSED" : "FAILED");
                return rep.passed ? 0 : 1;
            }
            vdna::evo2::Evo2Engine engine;
            engine.load(weights_path, precision, fp8_mode);
            auto rep = engine.verify_prefill_vs_decode(toks, prefill_len, sample_cfg.use_cuda_graph);
            std::printf("vdna check-decode | %s (sm_%d) | mode=%s fp8=%s | graph=%s\n",
                        vdna::get_device_name().c_str(), engine.device_sm(),
                        precision == vdna::evo2::PrecisionMode::Fast ? "fast" : "exact",
                        fp8_mode_name(engine.resolved_fp8_mode()),
                        sample_cfg.use_cuda_graph ? "on" : "off");
            std::printf("  prefill_len=%d decode_steps=%d | min_cos=%.6f mean_cos=%.6f max_abs=%.3e argmax=%d/%d -> %s\n",
                        rep.prefill_len, rep.decode_steps, rep.min_cos, rep.mean_cos,
                        rep.max_abs_diff, rep.argmax_matches, rep.decode_steps,
                        rep.passed ? "PASSED" : "FAILED");
            return rep.passed ? 0 : 1;
        }

        if (cmd == "serve") {
            if (weights_path.empty()) throw std::runtime_error("--weights is required");
            vdna::WeightSlab probe;
            probe.inspect_header(weights_path);
            auto fam = vdna::detect_model_family(probe.meta_json());
            if (fam == vdna::ModelFamily::DnaBert2) {
                vdna::dnabert2::DnaBert2Engine engine;
                auto pmode = (precision == vdna::evo2::PrecisionMode::Fast)
                                 ? vdna::dnabert2::PrecisionMode::Fast
                                 : vdna::dnabert2::PrecisionMode::Exact;
                engine.load(weights_path, pmode);
                return run_dnabert2_serve_loop(engine);
            }
            if (fam == vdna::ModelFamily::Enformer) {
                vdna::enformer::EnformerEngine engine;
                auto pmode = (precision == vdna::evo2::PrecisionMode::Fast)
                                 ? vdna::enformer::PrecisionMode::Fast
                                 : vdna::enformer::PrecisionMode::Exact;
                engine.load(weights_path, pmode);
                return run_enformer_serve_loop(engine);
            }
            if (fam == vdna::ModelFamily::Borzoi) {
                vdna::borzoi::BorzoiEngine engine;
                auto pmode = (precision == vdna::evo2::PrecisionMode::Fast)
                                 ? vdna::borzoi::PrecisionMode::Fast
                                 : vdna::borzoi::PrecisionMode::Exact;
                engine.load(weights_path, pmode);
                return run_borzoi_serve_loop(engine);
            }
            vdna::evo2::Evo2Engine engine;
            engine.load(weights_path, precision, fp8_mode);
            return run_serve_loop(engine);
        }

        std::fprintf(stderr, "Unknown command: %s\n", cmd.c_str());
        print_usage();
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
