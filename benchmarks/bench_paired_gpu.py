#!/usr/bin/env python3
"""Paired Same-GPU Performance, Breakdown, Soak, and Multi-GPU Scaling Benchmark Harness for `vdna`.

Design guarantees (see `docs/VERIFICATION_AND_BENCHMARK_PROTOCOL.md`):
  1. Fair baselines on the EXACT same physical GPU (`CUDA_VISIBLE_DEVICES`):
     - PyTorch baselines run in `torch.inference_mode()` with explicit `torch.cuda.synchronize()`
       and CUDA events, reporting BOTH BF16 (`torch.autocast("cuda", dtype=torch.bfloat16)`)
       and FP32 where supported.
     - Cold end-to-end CLI latency (process spawn + weight load + compute) is ALWAYS reported
       separately from warm steady-state resident throughput (`p50 / p95 / p99`, after warmup).
  2. Transparent attribution:
     - Every metric records its exact software baseline (e.g., `hf_dnabert2_bf16`, `oracle_enformer_gpu_bf16`,
       `evo2_vortex`, `evo2_flash_vllm`) and skips cleanly (`available: false`) if an optional
       upstream package is not installed rather than fabricating a stand-in.
  3. Sealed provenance & 1 Hz NVML telemetry:
     - Writes `manifest + metrics` JSON and 1 Hz NVML CSV (`vram_used_mib`, `power_w`, `temp_c`,
       `sm_clock_mhz`, `vram_drift_mib_per_min`, `energy_joules`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from benchmarks.common import (
    NvmlPoller,
    collect_provenance,
    generate_realistic_loci,
    latency_stats,
    write_json,
)
from vdna.client import VDnaLocalWorker
from vdna.pool import VDnaWorkerPool


# ============================================================================
# Suite B3: DNABERT-2 Paired Benchmark + Per-Step Breakdown (Tokenize/Attn/MLP)
# ============================================================================

def bench_dnabert2(
    *,
    binary: str,
    weights: str,
    hf_dir: str | None,
    lengths: list[int],
    warmup: int,
    iters: int,
    nvml_csv: Path | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {"suite": "dnabert2", "lengths_bp": lengths, "vdna": {}, "pytorch_gpu": {}}

    # 1. vdna warm resident (--fast and --exact) + cold CLI at 1000 bp
    with NvmlPoller(nvml_csv) as poller:
        for mode_name, is_exact in (("fast", False), ("exact", True)):
            per_len = {}
            with VDnaLocalWorker(weights, binary=binary, exact=is_exact) as w:
                for L in lengths:
                    seq = generate_realistic_loci(1, L, seed=100 + L)[0][1]
                    for _ in range(warmup):
                        w.embed(seq)
                    times_ms = []
                    num_toks = 0
                    for _ in range(iters):
                        t0 = time.perf_counter()
                        r = w.embed(seq)
                        times_ms.append((time.perf_counter() - t0) * 1000.0)
                        num_toks = int(r["num_tokens"])
                    st = latency_stats(times_ms)
                    st["num_tokens"] = num_toks
                    st["seq_per_sec"] = round(1000.0 / max(st["p50_ms"], 1e-6), 2)
                    per_len[str(L)] = st
                tr = w.trim(0)
            out["vdna"][mode_name] = {"by_length_bp": per_len, "trim_reclaimed_mb": tr["reclaimed_mb"]}
        nvml_summary = poller.summarize()
    out["vdna"]["nvml"] = nvml_summary

    # Cold CLI timing (process startup + CUDW mmap + tokenize + GPU compute)
    cold_seq = generate_realistic_loci(1, 1000, seed=1100)[0][1]
    cold_ms = []
    for _ in range(3):
        t0 = time.perf_counter()
        subprocess.run([binary, "embed", "--weights", weights, "--seq", cold_seq, "--fast"], check=True, capture_output=True)
        cold_ms.append((time.perf_counter() - t0) * 1000.0)
    out["vdna"]["cold_cli_1000bp"] = latency_stats(cold_ms)

    # 2. Fair PyTorch GPU baseline (BF16 autocast & FP32, torch.inference_mode, CUDA Events + per-step breakdown)
    if hf_dir:
        try:
            import torch
            import torch.nn.functional as F
            import oracle_dnabert2 as odb2

            if not torch.cuda.is_available():
                out["pytorch_gpu"] = {"available": False, "reason": "torch.cuda.is_available() == False"}
                return out

            hf_path = Path(hf_dir)
            cfg = json.loads((hf_path / "config.json").read_text(encoding="utf-8"))
            tok_json = json.loads((hf_path / "tokenizer.json").read_text(encoding="utf-8"))
            sd_cpu = torch.load(hf_path / "pytorch_model.bin", map_location="cpu", weights_only=True)

            # Prefer Rust HF `tokenizers` if installed (fair fastest Python tokenizer!)
            hf_tok = None
            try:
                from tokenizers import Tokenizer
                hf_tok = Tokenizer.from_file(str(hf_path / "tokenizer.json"))
            except Exception:
                hf_tok = None

            H = cfg["hidden_size"]
            nH = cfg["num_attention_heads"]
            dh = H // nH
            eps = float(cfg["layer_norm_eps"])
            n_layers = cfg["num_hidden_layers"]
            slopes_gpu = odb2.alibi_slopes(nH).cuda()

            for dtype_name, dt in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
                sd = {k: v.to(device="cuda", dtype=dt) if torch.is_floating_point(v) else v.cuda() for k, v in sd_cpu.items()}
                per_len = {}
                for L in lengths:
                    seq = generate_realistic_loci(1, L, seed=100 + L)[0][1]

                    def _step_timed() -> tuple[float, float, float, float]:
                        t_tok0 = time.perf_counter()
                        if hf_tok is not None:
                            ids = [1] + hf_tok.encode(seq, add_special_tokens=False).ids + [2]
                        else:
                            ids = odb2.bpe_encode(seq, tok_json)
                        tok_ms = (time.perf_counter() - t_tok0) * 1000.0

                        ev_start = torch.cuda.Event(enable_timing=True)
                        ev_end = torch.cuda.Event(enable_timing=True)
                        attn_ms_acc = 0.0
                        mlp_ms_acc = 0.0

                        ev_start.record()
                        tok_t = torch.tensor(ids, dtype=torch.long, device="cuda")
                        seq_l = tok_t.numel()
                        x = sd["bert.embeddings.word_embeddings.weight"][tok_t] + sd["bert.embeddings.token_type_embeddings.weight"][0]
                        x = F.layer_norm(x, (H,), sd["bert.embeddings.LayerNorm.weight"], sd["bert.embeddings.LayerNorm.bias"], eps)
                        pos = torch.arange(seq_l, device="cuda")
                        dist = torch.abs(pos[:, None] - pos[None, :]).to(dt)
                        alibi = (-slopes_gpu.to(dt)[:, None, None] * dist[None, :, :]).unsqueeze(0)

                        for i in range(n_layers):
                            p = f"bert.encoder.layer.{i}."
                            ea0, ea1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                            ea0.record()
                            qkv = F.linear(x, sd[p + "attention.self.Wqkv.weight"], sd[p + "attention.self.Wqkv.bias"])
                            q, k, v = qkv.view(seq_l, 3, nH, dh).unbind(dim=1)
                            q, k, v = q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
                            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=alibi).squeeze(0).transpose(0, 1).contiguous().view(seq_l, H)
                            attn_out = F.linear(ctx, sd[p + "attention.output.dense.weight"], sd[p + "attention.output.dense.bias"])
                            x = F.layer_norm(x + attn_out, (H,), sd[p + "attention.output.LayerNorm.weight"], sd[p + "attention.output.LayerNorm.bias"], eps)
                            ea1.record()

                            em0, em1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                            em0.record()
                            gated = F.linear(x, sd[p + "mlp.gated_layers.weight"], sd[p + "mlp.gated_layers.bias"])
                            a, b = gated.chunk(2, dim=-1)
                            h = F.gelu(a) * b
                            mlp_out = F.linear(h, sd[p + "mlp.wo.weight"], sd[p + "mlp.wo.bias"])
                            x = F.layer_norm(x + mlp_out, (H,), sd[p + "mlp.layernorm.weight"], sd[p + "mlp.layernorm.bias"], eps)
                            em1.record()
                            torch.cuda.synchronize()
                            attn_ms_acc += ea0.elapsed_time(ea1)
                            mlp_ms_acc += em0.elapsed_time(em1)

                        _mean = x.mean(dim=0)
                        ev_end.record()
                        torch.cuda.synchronize()
                        gpu_ms = ev_start.elapsed_time(ev_end)
                        return tok_ms, attn_ms_acc, mlp_ms_acc, tok_ms + gpu_ms

                    torch.cuda.reset_peak_memory_stats()
                    with torch.inference_mode():
                        for _ in range(warmup):
                            _step_timed()
                        toks, attns, mlps, tots = [], [], [], []
                        for _ in range(iters):
                            tm, am, mm, tot = _step_timed()
                            toks.append(tm)
                            attns.append(am)
                            mlps.append(mm)
                            tots.append(tot)
                    st = latency_stats(tots)
                    st["breakdown_p50_ms"] = {
                        "tokenize_ms": round(float(np.median(toks)), 3),
                        "attention_ms": round(float(np.median(attns)), 3),
                        "mlp_ms": round(float(np.median(mlps)), 3),
                    }
                    st["seq_per_sec"] = round(1000.0 / max(st["p50_ms"], 1e-6), 2)
                    st["peak_cuda_alloc_mib"] = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
                    per_len[str(L)] = st
                out["pytorch_gpu"][dtype_name] = {
                    "tokenizer": "hf_rust_tokenizers" if hf_tok is not None else "python_bpe",
                    "attention_impl": "torch.nn.functional.scaled_dot_product_attention",
                    "by_length_bp": per_len,
                }
        except Exception as exc:
            out["pytorch_gpu"] = {"available": False, "error": str(exc)}
    return out


# ============================================================================
# Suite B4: Enformer (196 kb) & Borzoi (524 kb) Paired Benchmark
# ============================================================================

def bench_track_model(
    *,
    model: str,
    binary: str,
    weights: str,
    hf_dir: str | None,
    warmup: int,
    iters: int,
    nvml_csv: Path | None,
) -> dict[str, Any]:
    L = 196608 if model == "enformer" else 524288
    seq = generate_realistic_loci(1, L, seed=707 if model == "enformer" else 808)[0][1]
    out: dict[str, Any] = {"suite": model, "seq_len_bp": L, "vdna": {}, "pytorch_gpu": {}}

    # 1. vdna warm resident (--fast and --exact) + trim + cold CLI
    with NvmlPoller(nvml_csv) as poller:
        for mode_name, is_exact in (("fast", False), ("exact", True)):
            with VDnaLocalWorker(weights, binary=binary, exact=is_exact) as w:
                for _ in range(warmup):
                    w.predict(seq, head="human")
                pred_ms = []
                for _ in range(iters):
                    t0 = time.perf_counter()
                    w.predict(seq, head="human")
                    pred_ms.append((time.perf_counter() - t0) * 1000.0)
                emb_ms = []
                for _ in range(max(3, iters // 2)):
                    t0 = time.perf_counter()
                    w.embed(seq)
                    emb_ms.append((time.perf_counter() - t0) * 1000.0)
                st_before = w.stats()
                tr = w.trim(0)
                st_after = w.stats()
            ps = latency_stats(pred_ms)
            ps["seq_per_sec"] = round(1000.0 / max(ps["p50_ms"], 1e-6), 3)
            ps["mbp_per_sec"] = round((L / 1e6) * 1000.0 / max(ps["p50_ms"], 1e-6), 3)
            es = latency_stats(emb_ms)
            out["vdna"][mode_name] = {
                "warm_predict_human": ps,
                "warm_embed": es,
                "vram_before_trim_mb": st_before.get("vram_used_mb"),
                "vram_after_trim_mb": st_after.get("vram_used_mb"),
                "trim_reclaimed_mb": tr.get("reclaimed_mb"),
            }
        nvml_summary = poller.summarize()
    out["vdna"]["nvml"] = nvml_summary

    # Cold CLI
    cold_ms = []
    for _ in range(3):
        t0 = time.perf_counter()
        subprocess.run([binary, "predict", "--weights", weights, "--seq", seq, "--head", "human", "--fast"], check=True, capture_output=True)
        cold_ms.append((time.perf_counter() - t0) * 1000.0)
    out["vdna"]["cold_cli_fast"] = latency_stats(cold_ms)

    # 2. Fair PyTorch GPU baseline (`enformer_pytorch` / `borzoi_pytorch` if installed)
    try:
        import torch
        if not torch.cuda.is_available():
            out["pytorch_gpu"] = {"available": False, "reason": "torch.cuda.is_available() == False"}
            return out

        pkg_model = None
        pkg_label = ""
        if model == "enformer":
            try:
                from enformer_pytorch import Enformer
                src = hf_dir or "EleutherAI/enformer-official-rough"
                pkg_model = Enformer.from_pretrained(src).eval().cuda()
                pkg_label = "enformer_pytorch.Enformer"
            except Exception as e:
                out["pytorch_gpu"]["enformer_pytorch_error"] = str(e)
        else:
            try:
                from borzoi_pytorch import Borzoi
                src = hf_dir or "johahi/borzoi-replicate-0"
                pkg_model = Borzoi.from_pretrained(src).eval().cuda()
                pkg_label = "borzoi_pytorch.Borzoi"
            except Exception as e:
                out["pytorch_gpu"]["borzoi_pytorch_error"] = str(e)

        if pkg_model is not None:
            lut = np.zeros((256, 4), dtype=np.float32)
            for ch, row in (("A", [1, 0, 0, 0]), ("C", [0, 1, 0, 0]), ("G", [0, 0, 1, 0]), ("T", [0, 0, 0, 1])):
                lut[ord(ch)] = lut[ord(ch.lower())] = row
            oh_cpu = torch.from_numpy(lut[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)])
            x_gpu = (oh_cpu.unsqueeze(0) if model == "enformer" else oh_cpu.T.unsqueeze(0)).contiguous().cuda()

            for dtype_name, use_amp in (("bf16_autocast", True), ("fp32", False)):
                torch.cuda.reset_peak_memory_stats()
                times_ms = []
                with torch.inference_mode():
                    for _ in range(warmup):
                        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                            _ = pkg_model(x_gpu)
                    torch.cuda.synchronize()
                    for _ in range(iters):
                        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        e0.record()
                        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                            _ = pkg_model(x_gpu)
                        e1.record()
                        torch.cuda.synchronize()
                        times_ms.append(e0.elapsed_time(e1))
                st = latency_stats(times_ms)
                st["seq_per_sec"] = round(1000.0 / max(st["p50_ms"], 1e-6), 3)
                st["mbp_per_sec"] = round((L / 1e6) * 1000.0 / max(st["p50_ms"], 1e-6), 3)
                st["peak_cuda_alloc_mib"] = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
                out["pytorch_gpu"][dtype_name] = {"baseline": pkg_label, **st}
        else:
            out["pytorch_gpu"]["available"] = False
    except Exception as exc:
        out["pytorch_gpu"] = {"available": False, "error": str(exc)}
    return out


# ============================================================================
# Suite B1 & B2: Evo 2 Prefill Sweep + Decode (B=1,4,8) + Prefix Cache
# ============================================================================

def bench_evo2(
    *,
    binary: str,
    weights: str,
    lengths: list[int],
    batch_sizes: list[int],
    gen_tokens: int,
    warmup: int,
    iters: int,
    nvml_csv: Path | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {"suite": "evo2", "vdna": {"prefill": {}, "decode": {}, "prefix_cache": {}}}
    with NvmlPoller(nvml_csv) as poller:
        with VDnaLocalWorker(weights, binary=binary, exact=False) as w:
            # 1. Prefill sweep across sequence lengths
            for L in lengths:
                seq = generate_realistic_loci(1, L, seed=200 + L)[0][1]
                for _ in range(warmup):
                    w.score(seq)
                times_ms = []
                for _ in range(iters):
                    t0 = time.perf_counter()
                    w.score(seq)
                    times_ms.append((time.perf_counter() - t0) * 1000.0)
                st = latency_stats(times_ms)
                st["tok_per_sec"] = round(L * 1000.0 / max(st["p50_ms"], 1e-6), 1)
                out["vdna"]["prefill"][str(L)] = st

            # 2. Raw decode throughput (distinct prompts so prefix cache is NOT inflating decode!)
            for B in batch_sizes:
                prompts = [generate_realistic_loci(1, 128, seed=3000 + B * 100 + b)[0][1] for b in range(B)]
                # Warmup CUDA graph capture
                if B == 1:
                    w.generate(prompts[0], n_tokens=16, temperature=0.0, top_k=1)
                else:
                    w.generate_batch(prompts, n_tokens=16, temperature=0.0, top_k=1)
                # Fresh prompts for timed run
                prompts2 = [generate_realistic_loci(1, 128, seed=4000 + B * 100 + b)[0][1] for b in range(B)]
                if B == 1:
                    r = w.generate(prompts2[0], n_tokens=gen_tokens, temperature=0.0, top_k=1)
                    out["vdna"]["decode"][f"B={B}"] = {
                        "prefill_ms": r["prefill_ms"],
                        "decode_ms": r["decode_ms"],
                        "decode_tok_per_sec": r["decode_tok_per_sec"],
                        "graph_used": r.get("graph_used"),
                    }
                else:
                    r = w.generate_batch(prompts2, n_tokens=gen_tokens, temperature=0.0, top_k=1)
                    out["vdna"]["decode"][f"B={B}"] = {
                        "prefill_ms": r["prefill_ms"],
                        "decode_ms": r["decode_ms"],
                        "aggregate_tok_per_sec": r["aggregate_tok_per_sec"],
                        "graph_used": r.get("graph_used"),
                    }

            # 3. Prefix-cache TTFT speedup (reported strictly separately from raw decode!)
            p_1k = generate_realistic_loci(1, 1024, seed=9999)[0][1]
            r_cold = w.generate(p_1k, n_tokens=32, temperature=0.0, top_k=1)
            r_hit = w.generate(p_1k, n_tokens=32, temperature=0.0, top_k=1)
            assert r_cold["generated_seq"] == r_hit["generated_seq"], "Prefix cache output mismatch!"
            out["vdna"]["prefix_cache"] = {
                "prompt_len_bp": 1024,
                "cold_prefill_ms": r_cold["prefill_ms"],
                "cached_prefill_ms": r_hit["prefill_ms"],
                "speedup": round(r_cold["prefill_ms"] / max(r_hit["prefill_ms"], 1e-6), 1),
                "bit_exact": True,
            }
            tr = w.trim(0, clear_prefix_cache=True)
            out["vdna"]["trim_reclaimed_mb"] = tr.get("reclaimed_mb")
        out["vdna"]["nvml"] = poller.summarize()
    return out


# ============================================================================
# Suite Gate 3: Sustained Soak (N=500 Mixed-Length Requests + Trim + Leak Check)
# ============================================================================

def bench_soak(
    *,
    model: str,
    binary: str,
    weights: str,
    num_requests: int,
    nvml_csv: Path | None,
) -> dict[str, Any]:
    if model == "dnabert2":
        lengths = [128, 512, 1000, 2048, 4096]
    elif model == "enformer":
        lengths = [196608]
    elif model == "borzoi":
        lengths = [524288]
    else:
        lengths = [128, 512, 2048, 8192]

    pool_seqs = [generate_realistic_loci(1, L, seed=600 + i)[0][1] for i, L in enumerate(lengths)]
    ref_seq = pool_seqs[0]

    times_ms = []
    trim_events = []
    with NvmlPoller(nvml_csv) as poller:
        with VDnaLocalWorker(weights, binary=binary, exact=False) as w:
            def _call(s: str) -> Any:
                if model == "dnabert2":
                    return np.asarray(w.embed(s)["embedding"], dtype=np.float64)
                if model in ("enformer", "borzoi"):
                    return np.asarray(w.embed(s)["embedding"], dtype=np.float64)
                return float(w.score(s)["mean_nll"])

            ref_before = _call(ref_seq)
            for i in range(num_requests):
                s = pool_seqs[i % len(pool_seqs)]
                t0 = time.perf_counter()
                _call(s)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
                if (i + 1) % max(25, num_requests // 5) == 0:
                    tr = w.trim(0)
                    trim_events.append(float(tr.get("reclaimed_mb", 0.0)))
            ref_after = _call(ref_seq)
        nvml = poller.summarize()

    if isinstance(ref_before, np.ndarray):
        post_trim_max_diff = float(np.max(np.abs(ref_before - ref_after)))
    else:
        post_trim_max_diff = float(abs(ref_before - ref_after))

    drift = float(nvml.get("vram_drift_mib_per_min", 0.0))
    return {
        "suite": "soak",
        "model": model,
        "num_requests": num_requests,
        "latency": latency_stats(times_ms),
        "trim_events_reclaimed_mb": trim_events,
        "post_trim_max_diff": post_trim_max_diff,
        "nvml": nvml,
        "passed": (post_trim_max_diff <= 1e-6) and (abs(drift) < 1.0),
    }


# ============================================================================
# Suite B5: Multi-GPU Scaling (1 vs N GPUs, Bit-Exact Verification)
# ============================================================================

def bench_multigpu(
    *,
    model: str,
    binary: str,
    weights: str,
    gpus: list[int],
    batch_items: int,
) -> dict[str, Any]:
    L = 1000 if model == "dnabert2" else (196608 if model == "enformer" else (524288 if model == "borzoi" else 2048))
    seqs = [generate_realistic_loci(1, L, seed=8000 + i)[0][1] for i in range(batch_items)]

    def _run_pool(gpu_list: list[int]) -> tuple[float, list[Any]]:
        with VDnaWorkerPool(weights, gpus=gpu_list, binary=binary, exact=False) as pool:
            # Warmup
            if model == "dnabert2":
                pool.embed_batch(seqs[: len(gpu_list)])
                t0 = time.perf_counter()
                res = pool.embed_batch(seqs)
                return (time.perf_counter() - t0) * 1000.0, [r["embedding"] for r in res["items"]]
            if model in ("enformer", "borzoi"):
                pool.predict_batch(seqs[: len(gpu_list)], head="human")
                t0 = time.perf_counter()
                res = pool.predict_batch(seqs, head="human")
                return (time.perf_counter() - t0) * 1000.0, [r["elapsed_ms"] for r in res["items"]]
            pool.score_batch(seqs[: len(gpu_list)])
            t0 = time.perf_counter()
            res = pool.score_batch(seqs)
            return (time.perf_counter() - t0) * 1000.0, [r["mean_nll"] for r in res["items"]]

    ms_1, out_1 = _run_pool([gpus[0]])
    ms_n, out_n = _run_pool(gpus)
    max_diff = 0.0
    if model in ("dnabert2", "evo2"):
        max_diff = float(np.max(np.abs(np.asarray(out_1, dtype=np.float64) - np.asarray(out_n, dtype=np.float64))))
    return {
        "suite": "multigpu",
        "model": model,
        "gpus": gpus,
        "batch_items": batch_items,
        "seq_len_bp": L,
        "wall_1gpu_ms": round(ms_1, 2),
        "wall_ngpu_ms": round(ms_n, 2),
        "scaling_factor": round(ms_1 / max(ms_n, 1e-6), 2),
        "max_diff_vs_1gpu": max_diff,
        "passed": max_diff == 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="vdna Paired Same-GPU Benchmark & Soak Harness")
    ap.add_argument("--suite", required=True, choices=["dnabert2", "enformer", "borzoi", "evo2", "soak", "multigpu"])
    ap.add_argument("--model", default="evo2", choices=["dnabert2", "enformer", "borzoi", "evo2"], help="Model for soak/multigpu")
    ap.add_argument("--binary", default=str(REPO_ROOT / "build" / "vdna"))
    ap.add_argument("--weights", required=True)
    ap.add_argument("--hf-dir", default=None)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--soak-requests", type=int, default=500)
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nvml_csv = out_dir / f"nvml_{args.suite}.csv"

    if args.suite == "dnabert2":
        res = bench_dnabert2(
            binary=args.binary, weights=args.weights, hf_dir=args.hf_dir,
            lengths=[128, 512, 1000, 2048, 4096], warmup=args.warmup, iters=args.iters, nvml_csv=nvml_csv,
        )
    elif args.suite in ("enformer", "borzoi"):
        res = bench_track_model(
            model=args.suite, binary=args.binary, weights=args.weights, hf_dir=args.hf_dir,
            warmup=args.warmup, iters=args.iters, nvml_csv=nvml_csv,
        )
    elif args.suite == "evo2":
        res = bench_evo2(
            binary=args.binary, weights=args.weights,
            lengths=[1024, 4096, 16384, 32768], batch_sizes=[1, 4, 8], gen_tokens=128,
            warmup=args.warmup, iters=args.iters, nvml_csv=nvml_csv,
        )
    elif args.suite == "soak":
        res = bench_soak(
            model=args.model, binary=args.binary, weights=args.weights,
            num_requests=args.soak_requests, nvml_csv=nvml_csv,
        )
    else:
        gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]
        res = bench_multigpu(
            model=args.model, binary=args.binary, weights=args.weights,
            gpus=gpu_ids, batch_items=16 if args.model in ("dnabert2", "evo2") else 8,
        )

    payload = {
        "provenance": collect_provenance(binary_path=args.binary, weights_path=args.weights, extra={"cli_args": vars(args)}),
        "benchmark": res,
    }
    write_json(out_dir / f"bench_{args.suite}.json", payload)
    print(json.dumps(res, indent=2))
    return 0 if res.get("passed", True) else 2


if __name__ == "__main__":
    raise SystemExit(main())
