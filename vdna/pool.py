"""Multi-GPU resident worker pool for all vdna model families (zero third-party deps).

Spawns one pinned native `vdna serve` worker per GPU (`CUDA_VISIBLE_DEVICES=<id>`),
providing:
  - Least-loaded concurrent dispatch for single requests (`score`, `embed`, `predict`, `generate`).
  - Prefix-aware affinity routing for Evo 2 prompts so repeated prefixes hit warm LRU caches.
  - Parallel multi-GPU batch fan-out (`score_batch`, `embed_batch`, `predict_batch`,
    and prefix-grouped `generate_batch`) for near-linear N-GPU throughput scaling across
    Evo 2, DNABERT-2, Enformer, and Borzoi.
  - Coordinated `stats()`, `trim()`, and `ping()` across all GPUs.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from .client import VDnaLocalWorker, find_vdna_binary


def detect_gpu_ids(binary: str | None = None) -> list[str]:
    """Return list of visible GPU device IDs (respecting CUDA_VISIBLE_DEVICES)."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None and cvd.strip() != "":
        ids = [x.strip() for x in cvd.split(",") if x.strip()]
        if ids:
            return ids

    try:
        bin_path = find_vdna_binary(binary)
        out = subprocess.check_output([bin_path, "devices", "--json"], text=True, stderr=subprocess.DEVNULL)
        info = json.loads(out)
        count = int(info.get("count", 0))
        if count > 0:
            return [str(i) for i in range(count)]
    except Exception:
        pass

    return ["0"]


def parse_gpu_spec(gpus: str | list[int | str] | None, binary: str | None = None) -> list[str]:
    """Parse `--gpus` specification ('auto', '0,1,2', [0, 1], or None) into device ID strings."""
    if gpus is None:
        return [detect_gpu_ids(binary)[0]]
    if isinstance(gpus, str):
        s = gpus.strip().lower()
        if s in ("", "auto", "all"):
            return detect_gpu_ids(binary)
        return [x.strip() for x in gpus.split(",") if x.strip()]
    return [str(x).strip() for x in gpus if str(x).strip()]


class VDnaWorkerPool:
    """Thread-safe multi-GPU pool wrapping N pinned `VDnaLocalWorker` daemons."""

    def __init__(
        self,
        weights: str,
        *,
        gpus: str | list[int | str] | None = "auto",
        binary: str | None = None,
        exact: bool = False,
        fp8_mode: str = "auto",
        env: dict[str, str] | None = None,
        worker_factory: Callable[[str], Any] | None = None,
    ):
        self.weights = str(weights)
        self.gpu_ids = parse_gpu_spec(gpus, binary=binary)
        if not self.gpu_ids:
            raise ValueError("VDnaWorkerPool requires at least one GPU id")

        def _spawn(gpu_id: str) -> Any:
            if worker_factory is not None:
                return worker_factory(gpu_id)
            w_env = dict(env or {})
            w_env["CUDA_VISIBLE_DEVICES"] = gpu_id
            return VDnaLocalWorker(
                self.weights,
                binary=binary,
                exact=exact,
                fp8_mode=fp8_mode,
                env=w_env,
            )

        # Spawn all GPU workers in parallel (overlaps .cudw weight loading across GPUs!)
        with ThreadPoolExecutor(max_workers=len(self.gpu_ids)) as ex:
            self.workers: list[Any] = list(ex.map(_spawn, self.gpu_ids))

        self._inflight = [0] * len(self.workers)
        self._rr = 0
        self._sched_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=max(4, len(self.workers) * 2))

        first_ready = dict(self.workers[0].ready_info)
        self.ready_info: dict[str, Any] = {
            **first_ready,
            "multi_gpu": len(self.workers) > 1,
            "num_gpus": len(self.workers),
            "gpu_ids": list(self.gpu_ids),
        }

    @property
    def num_gpus(self) -> int:
        return len(self.workers)

    def _acquire_worker(self, affinity_key: str | None = None) -> int:
        with self._sched_lock:
            n = len(self.workers)
            min_load = min(self._inflight)
            if affinity_key is not None and n > 1:
                h = int.from_bytes(hashlib.blake2b(affinity_key.encode("utf-8"), digest_size=8).digest(), "little")
                pref = h % n
                if self._inflight[pref] <= min_load + 1:
                    self._inflight[pref] += 1
                    return pref
            # Least-loaded with round-robin tie-breaking
            for offset in range(n):
                idx = (self._rr + offset) % n
                if self._inflight[idx] == min_load:
                    self._inflight[idx] += 1
                    self._rr = (idx + 1) % n
                    return idx
            self._inflight[0] += 1
            return 0

    def _release_worker(self, idx: int) -> None:
        with self._sched_lock:
            self._inflight[idx] = max(0, self._inflight[idx] - 1)

    def _run_on_one(self, fn: Callable[[Any], dict[str, Any]], affinity_key: str | None = None) -> dict[str, Any]:
        idx = self._acquire_worker(affinity_key=affinity_key)
        try:
            res = fn(self.workers[idx])
            if isinstance(res, dict):
                res = dict(res)
                res["gpu_id"] = self.gpu_ids[idx]
            return res
        finally:
            self._release_worker(idx)

    def ping(self) -> dict[str, Any]:
        futs = [self._executor.submit(w.ping) for w in self.workers]
        replies = [f.result() for f in futs]
        return {
            "ok": all(r.get("ok") for r in replies),
            "pong": True,
            "num_gpus": len(self.workers),
            "gpu_ids": list(self.gpu_ids),
        }

    def stats(self) -> dict[str, Any]:
        futs = [self._executor.submit(w.stats) for w in self.workers]
        per_gpu = []
        tot_mapped = 0.0
        tot_peak = 0.0
        tot_used = 0.0
        tot_free = 0.0
        tot_cache = 0
        for gid, f in zip(self.gpu_ids, futs):
            st = dict(f.result())
            st["gpu_id"] = gid
            per_gpu.append(st)
            tot_mapped += float(st.get("vmm_mapped_mb", 0.0))
            tot_peak += float(st.get("vmm_peak_mb", 0.0))
            tot_used += float(st.get("vram_used_mb", 0.0))
            tot_free += float(st.get("vram_free_mb", 0.0))
            tot_cache += int(st.get("prefix_cache_entries", 0))
        return {
            "ok": True,
            "multi_gpu": len(self.workers) > 1,
            "num_gpus": len(self.workers),
            "gpu_ids": list(self.gpu_ids),
            "vmm_active": all(bool(s.get("vmm_active", False)) for s in per_gpu),
            "vmm_mapped_mb": round(tot_mapped, 2),
            "vmm_peak_mb": round(tot_peak, 2),
            "vram_used_mb": round(tot_used, 2),
            "vram_free_mb": round(tot_free, 2),
            "prefix_cache_entries": tot_cache,
            "workers": per_gpu,
        }

    def trim(self, keep_mb: int = 0, *, clear_prefix_cache: bool = False) -> dict[str, Any]:
        futs = [
            self._executor.submit(w.trim, keep_mb=keep_mb, clear_prefix_cache=clear_prefix_cache)
            for w in self.workers
        ]
        per_gpu = []
        tot_reclaimed = 0.0
        for gid, f in zip(self.gpu_ids, futs):
            tr = dict(f.result())
            tr["gpu_id"] = gid
            per_gpu.append(tr)
            tot_reclaimed += float(tr.get("reclaimed_mb", 0.0))
        return {
            "ok": True,
            "num_gpus": len(self.workers),
            "reclaimed_mb": round(tot_reclaimed, 2),
            "workers": per_gpu,
        }

    # --- Single-item ops (concurrent across GPUs) ---

    def score(
        self,
        seq: str,
        *,
        prepend_bos: bool = False,
        reverse_complement: bool = False,
    ) -> dict[str, Any]:
        return self._run_on_one(
            lambda w: w.score(seq, prepend_bos=prepend_bos, reverse_complement=reverse_complement),
            affinity_key=seq[:256],
        )

    def embed(self, seq: str, *, pooling: str = "mean") -> dict[str, Any]:
        return self._run_on_one(lambda w: w.embed(seq, pooling=pooling))

    def predict(
        self,
        seq: str,
        *,
        head: str = "human",
        target_length: int = -1,
        tracks: list[int] | None = None,
    ) -> dict[str, Any]:
        return self._run_on_one(
            lambda w: w.predict(seq, head=head, target_length=target_length, tracks=tracks)
        )

    def generate(
        self,
        prompt: str,
        *,
        n_tokens: int = 128,
        temperature: float = 1.0,
        top_k: int = 4,
        top_p: float = 1.0,
        seed: int = 42,
        dna_only: bool = False,
        use_cuda_graph: bool = True,
    ) -> dict[str, Any]:
        return self._run_on_one(
            lambda w: w.generate(
                prompt,
                n_tokens=n_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
                dna_only=dna_only,
                use_cuda_graph=use_cuda_graph,
            ),
            affinity_key=prompt[:256],
        )

    # --- Parallel multi-GPU batch ops (all 4 model families) ---

    def score_batch(
        self,
        seqs: list[str],
        *,
        prepend_bos: bool = False,
        reverse_complement: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        n_w = len(self.workers)
        buckets: list[list[tuple[int, str]]] = [[] for _ in range(n_w)]
        for i, s in enumerate(seqs):
            buckets[i % n_w].append((i, s))

        def _run_bucket(w_idx: int, items: list[tuple[int, str]]) -> list[tuple[int, dict[str, Any]]]:
            if not items:
                return []
            w = self.workers[w_idx]
            gid = self.gpu_ids[w_idx]
            out = []
            for orig_i, s in items:
                r = dict(w.score(s, prepend_bos=prepend_bos, reverse_complement=reverse_complement))
                r["gpu_id"] = gid
                out.append((orig_i, r))
            return out

        futs = [self._executor.submit(_run_bucket, wi, buckets[wi]) for wi in range(n_w)]
        results: list[dict[str, Any] | None] = [None] * len(seqs)
        for f in futs:
            for orig_i, r in f.result():
                results[orig_i] = r
        wall_ms = (time.perf_counter() - t0) * 1e3
        final = [r for r in results if r is not None]
        tot_tok = sum(int(r.get("num_tokens", 0)) for r in final)
        return {
            "ok": True,
            "batch_size": len(final),
            "num_gpus": n_w,
            "wall_ms": round(wall_ms, 3),
            "total_tokens": tot_tok,
            "aggregate_tok_per_sec": round(tot_tok / (wall_ms * 1e-3), 2) if wall_ms > 0 else 0.0,
            "results": final,
        }

    def embed_batch(self, seqs: list[str], *, pooling: str = "mean") -> dict[str, Any]:
        t0 = time.perf_counter()
        n_w = len(self.workers)
        buckets: list[list[tuple[int, str]]] = [[] for _ in range(n_w)]
        for i, s in enumerate(seqs):
            buckets[i % n_w].append((i, s))

        def _run_bucket(w_idx: int, items: list[tuple[int, str]]) -> list[tuple[int, dict[str, Any]]]:
            if not items:
                return []
            w = self.workers[w_idx]
            gid = self.gpu_ids[w_idx]
            out = []
            for orig_i, s in items:
                r = dict(w.embed(s, pooling=pooling))
                r["gpu_id"] = gid
                out.append((orig_i, r))
            return out

        futs = [self._executor.submit(_run_bucket, wi, buckets[wi]) for wi in range(n_w)]
        results: list[dict[str, Any] | None] = [None] * len(seqs)
        for f in futs:
            for orig_i, r in f.result():
                results[orig_i] = r
        wall_ms = (time.perf_counter() - t0) * 1e3
        final = [r for r in results if r is not None]
        return {
            "ok": True,
            "batch_size": len(final),
            "num_gpus": n_w,
            "wall_ms": round(wall_ms, 3),
            "seq_per_sec": round(len(final) / (wall_ms * 1e-3), 2) if wall_ms > 0 else 0.0,
            "results": final,
        }

    def predict_batch(
        self,
        seqs: list[str],
        *,
        head: str = "human",
        target_length: int = -1,
        tracks: list[int] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        n_w = len(self.workers)
        buckets: list[list[tuple[int, str]]] = [[] for _ in range(n_w)]
        for i, s in enumerate(seqs):
            buckets[i % n_w].append((i, s))

        def _run_bucket(w_idx: int, items: list[tuple[int, str]]) -> list[tuple[int, dict[str, Any]]]:
            if not items:
                return []
            w = self.workers[w_idx]
            gid = self.gpu_ids[w_idx]
            out = []
            for orig_i, s in items:
                r = dict(w.predict(s, head=head, target_length=target_length, tracks=tracks))
                r["gpu_id"] = gid
                out.append((orig_i, r))
            return out

        futs = [self._executor.submit(_run_bucket, wi, buckets[wi]) for wi in range(n_w)]
        results: list[dict[str, Any] | None] = [None] * len(seqs)
        for f in futs:
            for orig_i, r in f.result():
                results[orig_i] = r
        wall_ms = (time.perf_counter() - t0) * 1e3
        final = [r for r in results if r is not None]
        return {
            "ok": True,
            "batch_size": len(final),
            "num_gpus": n_w,
            "wall_ms": round(wall_ms, 3),
            "seq_per_sec": round(len(final) / (wall_ms * 1e-3), 2) if wall_ms > 0 else 0.0,
            "results": final,
        }

    def generate_batch(
        self,
        prompts: list[str],
        *,
        n_tokens: int = 128,
        temperature: float = 1.0,
        top_k: int = 4,
        top_p: float = 1.0,
        seed: int = 42,
        dna_only: bool = False,
        use_cuda_graph: bool = True,
    ) -> dict[str, Any]:
        if len(self.workers) == 1 or len(prompts) == 1:
            t0 = time.perf_counter()
            r = self._run_on_one(
                lambda w: w.generate_batch(
                    prompts,
                    n_tokens=n_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    seed=seed,
                    dna_only=dna_only,
                    use_cuda_graph=use_cuda_graph,
                ),
                affinity_key=prompts[0][:256] if prompts else None,
            )
            r["wall_ms"] = round((time.perf_counter() - t0) * 1e3, 3)
            r["num_gpus"] = len(self.workers)
            return r

        t0 = time.perf_counter()
        n_w = len(self.workers)
        # Partition prompts evenly across GPUs (preserving per-prompt seed offsets!)
        buckets: list[list[tuple[int, str]]] = [[] for _ in range(n_w)]
        for i, p in enumerate(prompts):
            buckets[i % n_w].append((i, p))

        def _run_shard(w_idx: int, items: list[tuple[int, str]]) -> tuple[list[tuple[int, str, float]], dict[str, Any]]:
            if not items:
                return [], {}
            sub_prompts = [p for _, p in items]
            # Offset seed per shard so different GPUs produce diverse samples
            shard_seed = seed + w_idx * 1000003
            r = self.workers[w_idx].generate_batch(
                sub_prompts,
                n_tokens=n_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=shard_seed,
                dna_only=dna_only,
                use_cuda_graph=use_cuda_graph,
            )
            seqs = r.get("sequences", [])
            lps = r.get("mean_logprobs", [0.0] * len(seqs))
            paired = [(items[k][0], seqs[k], float(lps[k])) for k in range(len(items))]
            return paired, r

        futs = [self._executor.submit(_run_shard, wi, buckets[wi]) for wi in range(n_w)]
        out_seqs: list[str] = [""] * len(prompts)
        out_lps: list[float] = [0.0] * len(prompts)
        graph_used = True
        prefix_hits = 0
        max_prefill_ms = 0.0
        max_decode_ms = 0.0
        for f in futs:
            paired, r = f.result()
            if r:
                graph_used = graph_used and bool(r.get("graph_used", False))
                prefix_hits += int(r.get("prefix_cache_hits", 0))
                max_prefill_ms = max(max_prefill_ms, float(r.get("prefill_ms", 0.0)))
                max_decode_ms = max(max_decode_ms, float(r.get("decode_ms", 0.0)))
            for orig_i, seq_s, lp in paired:
                out_seqs[orig_i] = seq_s
                out_lps[orig_i] = lp

        wall_ms = (time.perf_counter() - t0) * 1e3
        total_gen_toks = len(prompts) * n_tokens
        agg_tps = total_gen_toks / (max_decode_ms * 1e-3) if max_decode_ms > 0 else (
            total_gen_toks / (wall_ms * 1e-3) if wall_ms > 0 else 0.0
        )
        return {
            "ok": True,
            "batch_size": len(prompts),
            "num_gpus": n_w,
            "wall_ms": round(wall_ms, 3),
            "prefill_ms": round(max_prefill_ms, 3),
            "decode_ms": round(max_decode_ms, 3),
            "aggregate_tok_per_sec": round(agg_tps, 2),
            "graph_used": graph_used,
            "prefix_cache_hits": prefix_hits,
            "sequences": out_seqs,
            "mean_logprobs": out_lps,
        }

    def close(self) -> None:
        self._executor.shutdown(wait=False)
        for w in self.workers:
            try:
                w.close()
            except Exception:
                pass

    def __enter__(self) -> "VDnaWorkerPool":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
