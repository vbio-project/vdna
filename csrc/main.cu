#include "models/evo2/evo2_engine.cuh"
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
                 "  vdna info  --weights <model.cudw>\n"
                 "  vdna score --weights <model.cudw> [--seq <DNA> | --prompts-csv <csv> | --fasta <fa>]\n"
                 "             [--fast | --exact] [--fp8-mode auto|native|surgery|emul]\n"
                 "             [--prepend-bos] [--reverse-complement] [--expected-loss <f>] [--eps <f>]\n"
                 "  vdna embed --weights <model.cudw> --seq <DNA> --layer <name> [--layer <name>...]\n"
                 "             [--out-dir <dir>] [--logits] [--fast | --exact] [--fp8-mode ...]\n");
}

std::vector<std::string> read_prompts_csv(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open prompts CSV: " + path);
    std::vector<std::string> seqs;
    std::string line;
    bool first = true;
    while (std::getline(f, line)) {
        // Strip UTF-8 BOM and trailing CR/LF
        if (first && line.size() >= 3 &&
            static_cast<unsigned char>(line[0]) == 0xEF &&
            static_cast<unsigned char>(line[1]) == 0xBB &&
            static_cast<unsigned char>(line[2]) == 0xBF) {
            line = line.substr(3);
        }
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (first) {
            first = false;  // skip header
            continue;
        }
        if (line.empty()) continue;
        // Take first CSV column (supports quoted or unquoted)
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

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }

    std::string cmd = argv[1];
    std::string weights_path;
    std::string seq;
    std::string prompts_csv;
    std::string fasta_path;
    std::string out_dir;
    std::vector<std::string> layers;
    bool prepend_bos = false;
    bool avg_rc = false;
    bool want_logits = false;
    bool has_expected = false;
    double expected_loss = 0.0;
    double eps = 1e-3;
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
        else if (a == "--prompts-csv") prompts_csv = need("--prompts-csv");
        else if (a == "--fasta") fasta_path = need("--fasta");
        else if (a == "--layer") layers.push_back(need("--layer"));
        else if (a == "--out-dir") out_dir = need("--out-dir");
        else if (a == "--logits") want_logits = true;
        else if (a == "--prepend-bos") prepend_bos = true;
        else if (a == "--reverse-complement") avg_rc = true;
        else if (a == "--fast") precision = vdna::evo2::PrecisionMode::Fast;
        else if (a == "--exact") precision = vdna::evo2::PrecisionMode::Exact;
        else if (a == "--fp8-mode") fp8_mode = parse_fp8_mode(need("--fp8-mode"));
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
        if (cmd == "info") {
            if (weights_path.empty()) throw std::runtime_error("--weights is required");
            vdna::WeightSlab slab;
            slab.inspect_header(weights_path);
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
                std::printf("  %s (L=%d): Loss = %.6f, Accuracy = %.2f%%, Time = %.2f ms (%.1f tok/s)\n",
                            kv.first.c_str(), r.num_tokens, r.mean_nll, r.accuracy * 100.0,
                            r.elapsed_ms, r.num_tokens / (r.elapsed_ms * 1e-3));
            }
            double mean_loss = sum_nll / static_cast<double>(items.size());
            double mean_acc = 100.0 * sum_acc / static_cast<double>(items.size());
            std::printf("\nMean Loss     : %.7f\n", mean_loss);
            std::printf("Mean Accuracy : %.3f%%\n", mean_acc);
            std::printf("Total Time    : %.2f ms (%.1f tok/s) | Peak Arena: %.1f MiB\n",
                        total_ms, total_tok / (total_ms * 1e-3),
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

        if (cmd == "embed") {
            if (weights_path.empty() || seq.empty()) {
                throw std::runtime_error("embed requires --weights and --seq");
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

        std::fprintf(stderr, "Unknown command: %s\n", cmd.c_str());
        print_usage();
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
