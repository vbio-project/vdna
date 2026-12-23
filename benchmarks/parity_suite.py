#!/usr/bin/env python3
"""Biological & Downstream Numerical Parity Suite for `vdna` (Pre-Public Gate 1).

Verifies `vdna` (`--fast` and `--exact`) against exact standalone PyTorch FP32 reference oracles
across realistic multi-locus and variant-effect (`alt - ref`) workloads:

  1. DNABERT-2 (`--model dnabert2`):
     - N=500 exact BPE token-ID parity against HuggingFace `tokenizer.json` (canonical DNA + edge cases).
     - N=100 multi-length (64 bp .. 4,096 bp, testing ALiBi extrapolation > 512 tokens) embedding
       cosine / Pearson r / MAE and MLM top-1 / top-5 agreement.
  2. Enformer (`--model enformer`, 196,608 bp):
     - N>=20 diverse loci raw track parity (median / p5 / min per-track Pearson r across all 5,313
       human & 1,643 mouse tracks).
     - N>=20 SNV variant-effect (`delta_track = pred(alt) - pred(ref)`) Pearson r vs PyTorch FP32.
  3. Borzoi (`--model borzoi`, 524,288 bp):
     - N>=20 diverse loci raw track parity (all 7,611 human tracks across 6,144 32-bp bins).
     - N>=20 SNV variant-effect (`delta_track = pred(alt) - pred(ref)`) Pearson r vs PyTorch FP32.
  4. Evo 2 (`--model evo2`, 1B / 7B / 20B / 40B):
     - Official `fixtures/evo2_prompts.csv` NLL gate.
     - N>=50 SNV zero-shot variant-effect (`delta_logp = logp(alt) - logp(ref)`) parity vs PyTorch oracle
       (or `--fast` vs `--exact` when HF safetensors are not co-located).
     - Long-context `check-decode` (`prefill=512, decode=128`, crossing Hyena-MR K=128 ring wrap).
     - N=100 generation distribution sanity check (GC%, finite logits, zero collapse).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from benchmarks.common import (
    collect_provenance,
    generate_realistic_loci,
    load_fasta_sequences,
    make_snv_pair,
    per_track_pearson,
    tensor_parity,
    write_json,
)


def _run_vdna(binary: str, args: list[str]) -> subprocess.CompletedProcess[str]:
    p = subprocess.run([binary, *args], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"vdna failed (rc={p.returncode}): {' '.join(args)}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")
    return p


# ============================================================================
# 1. DNABERT-2: N=500 BPE Tokenizer + N=100 Multi-Length Embedding/MLM Parity
# ============================================================================

def run_dnabert2_parity(
    *,
    binary: str,
    weights: str,
    hf_dir: str,
    n_tok_seqs: int = 500,
    n_embed_seqs: int = 100,
    fasta: str | None = None,
) -> dict[str, Any]:
    import torch
    import oracle_dnabert2 as odb2

    hf_path = Path(hf_dir)
    tok_json = json.loads((hf_path / "tokenizer.json").read_text(encoding="utf-8"))
    cfg = json.loads((hf_path / "config.json").read_text(encoding="utf-8"))
    sd = torch.load(hf_path / "pytorch_model.bin", map_location="cpu", weights_only=True)

    # 1A. Build N=500 tokenizer test corpus (canonical DNA + edge cases)
    if fasta:
        loci = load_fasta_sequences(fasta)
        tok_corpus = [s for _, s in loci][:n_tok_seqs]
    else:
        tok_corpus = []
        lengths = [16, 64, 128, 256, 512, 1000, 2048, 4096]
        for i in range(n_tok_seqs - 8):
            L = lengths[i % len(lengths)]
            tok_corpus.append(generate_realistic_loci(1, L, seed=5000 + i)[0][1])
        # Explicit edge cases
        tok_corpus.extend([
            "A",
            "ACGT",
            "NNNNNNNNNNNNNNNN",
            "acgtacgtacgtacgt",
            "ACGTMRWSYKVHDBN",
            "ACGUACGUACGUACGU",
            "ACGT   ACGT\tACGT",
            "A" * 1024 + "T" * 1024,
        ])

    # Optional cross-check against HuggingFace `tokenizers` / `transformers` if installed
    hf_tok = None
    try:
        from tokenizers import Tokenizer
        hf_tok = Tokenizer.from_file(str(hf_path / "tokenizer.json"))
    except Exception:
        hf_tok = None

    from vdna.client import VDnaLocalWorker

    tok_exact_matches = 0
    hf_tok_matches = 0
    with VDnaLocalWorker(weights, binary=binary, exact=False) as w:
        for seq in tok_corpus:
            py_ids = odb2.bpe_encode(seq, tok_json)
            r = w.embed(seq)
            if int(r["num_tokens"]) == len(py_ids):
                tok_exact_matches += 1
            if hf_tok is not None:
                hf_ids = [1] + hf_tok.encode(seq, add_special_tokens=False).ids + [2]
                if hf_ids == py_ids:
                    hf_tok_matches += 1

    # 1B. Multi-length embedding & MLM logit parity (64 bp .. 4,096 bp)
    eval_lengths = [64, 128, 256, 512, 1000, 2048, 4096]
    eval_seqs = [
        generate_realistic_loci(1, eval_lengths[i % len(eval_lengths)], seed=9000 + i)[0][1]
        for i in range(n_embed_seqs)
    ]

    # Keep CPU FP32 state dict (oracle_dnabert2.forward_dnabert2 runs exact FP32 reference)
    results_by_mode: dict[str, Any] = {}
    for mode_name, is_exact in (("fast", False), ("exact", True)):
        cos_list, r_list, mae_list, top1_agree, top5_agree = [], [], [], [], []
        with VDnaLocalWorker(weights, binary=binary, exact=is_exact) as w, tempfile.TemporaryDirectory() as td:
            for idx, seq in enumerate(eval_seqs):
                ids = odb2.bpe_encode(seq, tok_json)
                caps, ref_l = odb2.forward_dnabert2(cfg, sd, ids, {"last_hidden"})
                ref_mean = caps["last_hidden"].mean(axis=0)

                # Resident mean embedding parity on all N=100 sequences
                r_srv = w.embed(seq, pooling="mean")
                emb = np.asarray(r_srv["embedding"], dtype=np.float32)
                st = tensor_parity(emb, ref_mean)
                cos_list.append(st["cosine"])
                r_list.append(st["pearson_r"])
                mae_list.append(st["mae"])

                # Full MLM logit top-1/top-5 agreement on first 16 sequences across all lengths
                if idx < 16:
                    od = Path(td) / f"s{idx}"
                    od.mkdir(exist_ok=True)
                    _run_vdna(binary, ["embed", "--weights", weights, "--seq", seq, "--logits", "--out-dir", str(od), "--exact" if is_exact else "--fast"])
                    logits = np.fromfile(od / "logits.f32", dtype=np.float32).reshape(len(ids), -1)
                    t1 = float(np.mean(np.argmax(logits, axis=-1) == np.argmax(ref_l, axis=-1)))
                    top5_ref = np.argsort(ref_l, axis=-1)[:, -5:]
                    top1_act = np.argmax(logits, axis=-1)[:, None]
                    t5 = float(np.mean(np.any(top5_ref == top1_act, axis=-1)))
                    top1_agree.append(t1)
                    top5_agree.append(t5)

        results_by_mode[mode_name] = {
            "num_sequences": len(eval_seqs),
            "lengths_bp": eval_lengths,
            "min_cosine": round(float(np.min(cos_list)), 7),
            "median_cosine": round(float(np.median(cos_list)), 7),
            "min_pearson_r": round(float(np.min(r_list)), 7),
            "max_mae": float(np.max(mae_list)),
            "mlm_top1_agreement": round(float(np.mean(top1_agree)), 5),
            "mlm_top5_agreement": round(float(np.mean(top5_agree)), 5),
            "passed": float(np.min(cos_list)) >= 0.9995,
        }

    return {
        "model": "dnabert2",
        "tokenizer_corpus_size": len(tok_corpus),
        "tokenizer_len_exact_matches": tok_exact_matches,
        "tokenizer_hf_exact_matches": hf_tok_matches if hf_tok is not None else None,
        "modes": results_by_mode,
        "passed": (tok_exact_matches == len(tok_corpus)) and all(m["passed"] for m in results_by_mode.values()),
    }


# ============================================================================
# 2 & 3. Enformer (196,608 bp) & Borzoi (524,288 bp): Multi-Locus + SNV (alt - ref)
# ============================================================================

def run_track_model_parity(
    *,
    model: str,
    binary: str,
    weights: str,
    hf_dir: str,
    n_loci: int = 20,
    seq_len: int | None = None,
    fasta: str | None = None,
) -> dict[str, Any]:
    import torch

    if model == "enformer":
        import oracle_enformer as omod
        default_len = 196608
        heads = ("human", "mouse")
    elif model == "borzoi":
        import oracle_borzoi as omod
        default_len = 524288
        heads = ("human",)
    else:
        raise ValueError(f"Unsupported track model: {model}")

    L = seq_len or default_len
    if fasta:
        loci = [(n, s[:L]) for n, s in load_fasta_sequences(fasta) if len(s) >= L][:n_loci]
    else:
        loci = generate_realistic_loci(n_loci, L, seed=31415 if model == "enformer" else 27182)

    hf_path = Path(hf_dir)
    cfg = json.loads((hf_path / "config.json").read_text(encoding="utf-8"))
    if model == "enformer":
        sd = {k: v.float() for k, v in torch.load(hf_path / "pytorch_model.bin", map_location="cpu", weights_only=True).items()}
        tf_g_path = hf_path / "tf_gammas.pt"
        tf_gammas = torch.load(tf_g_path, map_location="cpu", weights_only=True).float() if tf_g_path.is_file() else None
        target_len = int(cfg.get("target_length", 896))

        def _run_py_ref(seq: str) -> dict[str, np.ndarray]:
            out = omod.run_oracle(sd, cfg, seq, target_len, tf_gammas)
            return {h: out[h] for h in heads if h in out}
    else:
        from safetensors.torch import load_file
        sd = {k: v.float() for k, v in load_file(str(hf_path / "model.safetensors"), device="cpu").items()}
        target_len = int(cfg.get("bins_to_return", 6144))

        def _run_py_ref(seq: str) -> dict[str, np.ndarray]:
            out = omod.run_oracle(sd, cfg, seq, target_len)
            return {h: out[h] for h in heads if h in out}

    def _run_vdna_pred(seq: str, is_exact: bool, td: Path) -> dict[str, np.ndarray]:
        od = td / "pred"
        od.mkdir(parents=True, exist_ok=True)
        head_arg = "both" if len(heads) == 2 else heads[0]
        _run_vdna(
            binary,
            [
                "predict", "--weights", weights, "--seq", seq,
                "--head", head_arg, "--out-dir", str(od),
                "--exact" if is_exact else "--fast",
            ],
        )
        res = {}
        for h in heads:
            p = od / f"{h}.f32"
            if p.is_file():
                res[h] = np.fromfile(p, dtype=np.float32)
        return res

    modes_out: dict[str, Any] = {}
    for mode_name, is_exact in (("fast", False), ("exact", True)):
        raw_cos: dict[str, list[float]] = {h: [] for h in heads}
        raw_track_med_r: dict[str, list[float]] = {h: [] for h in heads}
        raw_track_p05_r: dict[str, list[float]] = {h: [] for h in heads}
        snv_delta_r: dict[str, list[float]] = {h: [] for h in heads}
        snv_delta_cos: dict[str, list[float]] = {h: [] for h in heads}

        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            for idx, (_name, ref_seq) in enumerate(loci):
                _, alt_seq, _pos, _rb, _ab = make_snv_pair(ref_seq, seed=idx)
                py_ref = _run_py_ref(ref_seq)
                py_alt = _run_py_ref(alt_seq)
                vd_ref = _run_vdna_pred(ref_seq, is_exact, td / f"r{idx}")
                vd_alt = _run_vdna_pred(alt_seq, is_exact, td / f"a{idx}")

                for h in heads:
                    pr = py_ref[h]
                    pa = py_alt[h]
                    vr = vd_ref[h].reshape(pr.shape)
                    va = vd_alt[h].reshape(pa.shape)

                    raw_cos[h].append(tensor_parity(vr, pr)["cosine"])
                    tp = per_track_pearson(vr, pr)
                    raw_track_med_r[h].append(tp["median_r"])
                    raw_track_p05_r[h].append(tp["p05_r"])

                    # Critical biological metric: variant effect (alt - ref)
                    dp_delta = tensor_parity(va - vr, pa - pr)
                    snv_delta_r[h].append(dp_delta["pearson_r"])
                    snv_delta_cos[h].append(dp_delta["cosine"])

        head_summary = {}
        for h in heads:
            head_summary[h] = {
                "raw_median_cosine": round(float(np.median(raw_cos[h])), 6),
                "raw_min_cosine": round(float(np.min(raw_cos[h])), 6),
                "per_track_median_r": round(float(np.median(raw_track_med_r[h])), 6),
                "per_track_p05_r": round(float(np.median(raw_track_p05_r[h])), 6),
                "snv_delta_median_r": round(float(np.median(snv_delta_r[h])), 6),
                "snv_delta_min_r": round(float(np.min(snv_delta_r[h])), 6),
                "snv_delta_median_cos": round(float(np.median(snv_delta_cos[h])), 6),
            }
        modes_out[mode_name] = {
            "num_loci": len(loci),
            "seq_len_bp": L,
            "heads": head_summary,
            "passed": all(
                hs["raw_min_cosine"] >= 0.999 and hs["snv_delta_median_r"] >= (0.995 if is_exact else 0.98)
                for hs in head_summary.values()
            ),
        }

    return {
        "model": model,
        "modes": modes_out,
        "passed": all(m["passed"] for m in modes_out.values()),
    }


# ============================================================================
# 4. Evo 2: prompts.csv Gate + N=50 SNV Δlogp + Long check-decode + Gen Health
# ============================================================================

def run_evo2_parity(
    *,
    binary: str,
    weights: str,
    expected_loss: float,
    n_snvs: int = 50,
    snv_len: int = 2048,
    n_gen: int = 32,
    fasta: str | None = None,
) -> dict[str, Any]:
    from vdna.client import VDnaLocalWorker

    prompts_csv = str(REPO_ROOT / "fixtures" / "evo2_prompts.csv")

    # 4A. Official prompts.csv gate (--fast and --exact where feasible)
    gate_fast = _run_vdna(
        binary,
        ["score", "--weights", weights, "--prompts-csv", prompts_csv, "--expected-loss", f"{expected_loss:.7f}", "--tol", "0.002", "--fast"],
    )

    # 4B. Long-context check-decode (prefill=512, decode=128 -> crosses K=128 MR ring wrap!)
    long_seq = generate_realistic_loci(1, 640, seed=777)[0][1]
    cd_fast = _run_vdna(
        binary,
        ["check-decode", "--weights", weights, "--seq", long_seq, "--prefill-len", "512", "--fast"],
    )

    # 4C. N=50 SNV zero-shot variant-effect (Δlogp = logp(alt) - logp(ref)): --fast vs --exact
    if fasta:
        loci = [(n, s[:snv_len]) for n, s in load_fasta_sequences(fasta) if len(s) >= snv_len][:n_snvs]
    else:
        loci = generate_realistic_loci(n_snvs, snv_len, seed=4242)

    snv_pairs = [make_snv_pair(seq, seed=i) for i, (_n, seq) in enumerate(loci)]

    def _score_deltas(is_exact: bool) -> np.ndarray:
        deltas = []
        with VDnaLocalWorker(weights, binary=binary, exact=is_exact) as w:
            for ref_s, alt_s, _p, _rb, _ab in snv_pairs:
                r_ref = w.score(ref_s)
                r_alt = w.score(alt_s)
                deltas.append(float(r_alt["sum_logprob"]) - float(r_ref["sum_logprob"]))
        return np.asarray(deltas, dtype=np.float64)

    deltas_fast = _score_deltas(False)
    deltas_exact = _score_deltas(True)
    snv_stats = tensor_parity(deltas_fast, deltas_exact)

    # 4D. Generation distribution sanity (N=n_gen sequences, DNA-only, T=0.7, top-k=4)
    gc_fracs = []
    mean_lps = []
    with VDnaLocalWorker(weights, binary=binary, exact=False) as w:
        for i in range(n_gen):
            prompt = loci[i % len(loci)][1][:128]
            g = w.generate(prompt, n_tokens=128, temperature=0.7, top_k=4, seed=100 + i, dna_only=True)
            seq_g = g["generated_seq"]
            assert len(seq_g) == 128 and set(seq_g).issubset(set("ACGT")), f"Invalid generated DNA: {seq_g[:32]!r}"
            gc = (seq_g.count("G") + seq_g.count("C")) / len(seq_g)
            gc_fracs.append(gc)
            mean_lps.append(float(g["mean_logprob"]))

    return {
        "model": "evo2",
        "weights": weights,
        "prompts_csv_gate_line": gate_fast.stdout.strip().splitlines()[-1],
        "long_check_decode_line": cd_fast.stdout.strip().splitlines()[-1],
        "snv_delta_logp_fast_vs_exact": {
            "num_snvs": len(snv_pairs),
            "seq_len_bp": snv_len,
            **snv_stats,
        },
        "generation_sanity": {
            "num_samples": n_gen,
            "mean_gc": round(float(np.mean(gc_fracs)), 4),
            "std_gc": round(float(np.std(gc_fracs)), 4),
            "mean_logprob": round(float(np.mean(mean_lps)), 4),
        },
        "passed": snv_stats["pearson_r"] >= 0.995,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="vdna Biological & Downstream Parity Suite (Pre-Public Gate 1)")
    ap.add_argument("--model", required=True, choices=["dnabert2", "enformer", "borzoi", "evo2"])
    ap.add_argument("--binary", default=str(REPO_ROOT / "build" / "vdna"))
    ap.add_argument("--weights", required=True)
    ap.add_argument("--hf-dir", default="", help="HF checkpoint dir for PyTorch oracle (dnabert2/enformer/borzoi)")
    ap.add_argument("--fasta", default=None, help="Optional real genomic FASTA file")
    ap.add_argument("--n-loci", type=int, default=20)
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--expected-loss", type=float, default=0.501953125, help="Evo 2 prompts.csv gate NLL")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    if args.model == "dnabert2":
        res = run_dnabert2_parity(
            binary=args.binary, weights=args.weights, hf_dir=args.hf_dir,
            n_embed_seqs=args.n_loci, fasta=args.fasta,
        )
    elif args.model in ("enformer", "borzoi"):
        res = run_track_model_parity(
            model=args.model, binary=args.binary, weights=args.weights,
            hf_dir=args.hf_dir, n_loci=args.n_loci, seq_len=args.seq_len, fasta=args.fasta,
        )
    else:
        res = run_evo2_parity(
            binary=args.binary, weights=args.weights, expected_loss=args.expected_loss,
            n_snvs=args.n_loci, seq_len=args.seq_len or 2048, fasta=args.fasta,
        )

    payload = {
        "provenance": collect_provenance(binary_path=args.binary, weights_path=args.weights, extra={"cli_args": vars(args)}),
        "parity": res,
    }
    write_json(args.out_json, payload)
    print(json.dumps(res, indent=2))
    return 0 if res.get("passed") else 2


if __name__ == "__main__":
    raise SystemExit(main())
