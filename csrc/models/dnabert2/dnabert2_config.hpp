#pragma once

#include "serve_ipc.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vdna {
namespace dnabert2 {

struct DnaBert2Config {
    std::string model_type = "dnabert2";
    std::string source_name = "DNABERT-2-117M";
    int vocab_size = 4096;
    int hidden_size = 768;
    int num_hidden_layers = 12;
    int num_attention_heads = 12;
    int intermediate_size = 3072;
    int type_vocab_size = 2;
    float layer_norm_eps = 1e-12f;

    int unk_token_id = 0;
    int cls_token_id = 1;
    int sep_token_id = 2;
    int pad_token_id = 3;
    int mask_token_id = 4;

    // Embedded BPE tokenizer tables (zero runtime dependency on Python/tokenizers)
    std::unordered_map<std::string, int32_t> vocab;
    std::vector<std::string> id_to_token;
    std::unordered_map<std::string, int> merge_ranks;  // "a b" -> rank (lower = earlier)

    int head_dim() const { return hidden_size / num_attention_heads; }

    // Exact MosaicBERT / Press et al. ALiBi head slopes (supports non-power-of-2 heads like 12)
    static std::vector<float> compute_alibi_slopes(int n_heads) {
        auto power_of_2 = [](int n) -> std::vector<float> {
            double start = std::pow(2.0, -std::pow(2.0, -(std::log2(static_cast<double>(n)) - 3.0)));
            std::vector<float> out(n);
            double cur = start;
            for (int i = 0; i < n; ++i) {
                out[i] = static_cast<float>(cur);
                cur *= start;
            }
            return out;
        };
        if ((n_heads & (n_heads - 1)) == 0) {
            return power_of_2(n_heads);
        }
        int closest = 1;
        while ((closest << 1) <= n_heads) closest <<= 1;
        auto slopes_a = power_of_2(closest);
        auto slopes_b = power_of_2(2 * closest);
        std::vector<float> out = slopes_a;
        for (int i = 0; i < static_cast<int>(slopes_b.size()) && static_cast<int>(out.size()) < n_heads; i += 2) {
            out.push_back(slopes_b[i]);
        }
        return out;
    }

    // Native BPE encoder matching DNABERT-2 tokenizer.json (Whitespace pre-tokenizer + BPE + [CLS]..[SEP])
    std::vector<int32_t> encode(const std::string& text, bool add_special_tokens = true) const {
        std::vector<int32_t> ids;
        if (add_special_tokens) ids.push_back(cls_token_id);

        // Whitespace pre-tokenizer
        size_t i = 0;
        const size_t n = text.size();
        while (i < n) {
            while (i < n && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
            if (i >= n) break;
            size_t j = i;
            while (j < n && !std::isspace(static_cast<unsigned char>(text[j]))) ++j;
            std::string word = text.substr(i, j - i);
            i = j;

            // Split word into single-byte characters (DNA is ASCII)
            std::vector<std::string> syms;
            syms.reserve(word.size());
            for (char ch : word) syms.emplace_back(1, ch);

            // Standard BPE greedy merge loop by lowest rank
            while (syms.size() >= 2) {
                int best_rank = std::numeric_limits<int>::max();
                size_t best_pos = syms.size();
                for (size_t k = 0; k + 1 < syms.size(); ++k) {
                    std::string pair = syms[k] + " " + syms[k + 1];
                    auto it = merge_ranks.find(pair);
                    if (it != merge_ranks.end() && it->second < best_rank) {
                        best_rank = it->second;
                        best_pos = k;
                    }
                }
                if (best_pos == syms.size()) break;
                const std::string first = syms[best_pos];
                const std::string second = syms[best_pos + 1];
                std::vector<std::string> next_syms;
                next_syms.reserve(syms.size());
                size_t k = 0;
                while (k < syms.size()) {
                    if (k + 1 < syms.size() && syms[k] == first && syms[k + 1] == second) {
                        next_syms.push_back(first + second);
                        k += 2;
                    } else {
                        next_syms.push_back(std::move(syms[k]));
                        ++k;
                    }
                }
                syms = std::move(next_syms);
            }

            for (const auto& s : syms) {
                auto it = vocab.find(s);
                ids.push_back(it != vocab.end() ? it->second : unk_token_id);
            }
        }

        if (add_special_tokens) ids.push_back(sep_token_id);
        return ids;
    }

    static DnaBert2Config from_json(const std::string& json_str) {
        auto j = serve::parse_json(json_str);
        if (!j.is_object()) {
            throw std::runtime_error("Invalid DnaBert2Config JSON");
        }
        DnaBert2Config cfg;
        cfg.model_type = j.get_string("model_type", "dnabert2");
        cfg.source_name = j.get_string("_name_or_path", "DNABERT-2-117M");
        cfg.vocab_size = j.get_int("vocab_size", 4096);
        cfg.hidden_size = j.get_int("hidden_size", 768);
        cfg.num_hidden_layers = j.get_int("num_hidden_layers", 12);
        cfg.num_attention_heads = j.get_int("num_attention_heads", 12);
        cfg.intermediate_size = j.get_int("intermediate_size", 3072);
        cfg.type_vocab_size = j.get_int("type_vocab_size", 2);
        cfg.layer_norm_eps = static_cast<float>(j.get_double("layer_norm_eps", 1e-12));
        cfg.unk_token_id = j.get_int("unk_token_id", 0);
        cfg.cls_token_id = j.get_int("cls_token_id", 1);
        cfg.sep_token_id = j.get_int("sep_token_id", 2);
        cfg.pad_token_id = j.get_int("pad_token_id", 3);
        cfg.mask_token_id = j.get_int("mask_token_id", 4);

        auto vit = j.obj.find("bpe_vocab");
        if (vit != j.obj.end() && vit->second.is_array()) {
            cfg.id_to_token.reserve(vit->second.arr.size());
            for (size_t idx = 0; idx < vit->second.arr.size(); ++idx) {
                const auto& tok = vit->second.arr[idx].str;
                cfg.id_to_token.push_back(tok);
                cfg.vocab[tok] = static_cast<int32_t>(idx);
            }
        }
        auto mit = j.obj.find("bpe_merges");
        if (mit != j.obj.end() && mit->second.is_array()) {
            cfg.merge_ranks.reserve(mit->second.arr.size() * 2);
            for (size_t r = 0; r < mit->second.arr.size(); ++r) {
                cfg.merge_ranks[mit->second.arr[r].str] = static_cast<int>(r);
            }
        }
        return cfg;
    }
};

}  // namespace dnabert2
}  // namespace vdna
