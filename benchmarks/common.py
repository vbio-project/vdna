"""Shared provenance, 1 Hz NVML telemetry, statistical, and genomic-fixture utilities for `vdna` benchmarks.

Every benchmark and parity run records a self-contained JSON manifest so every published number
traces directly to an immutable hardware/software snapshot (git SHA, binary SHA-256, GPU UUID,
driver, upstream package versions, warmup count, raw per-sample timings, and 1 Hz NVML telemetry).
"""
from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]


# ============================================================================
# Provenance & Environment Fingerprinting
# ============================================================================

def sha256_file(path: Path | str) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_short(cmd: list[str], cwd: Path | None = None) -> str:
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=10)
        return (r.stdout or r.stderr).strip() if r.returncode == 0 else ""
    except Exception:
        return ""


def query_gpu_info(gpu_index: int = 0) -> dict[str, Any]:
    """Query exact GPU model, UUID, VRAM, driver, and compute capability via nvidia-smi."""
    if shutil.which("nvidia-smi") is None:
        return {"backend": "metal" if platform.system() == "Darwin" else "cpu", "name": platform.processor()}
    out = _run_short(
        [
            "nvidia-smi",
            "--query-gpu=index,name,uuid,driver_version,memory.total,compute_cap",
            "--format=csv,noheader,nounits",
        ]
    )
    rows = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 6:
            rows.append(
                {
                    "index": int(parts[0]),
                    "name": parts[1],
                    "uuid": parts[2],
                    "driver_version": parts[3],
                    "memory_total_mib": float(parts[4]),
                    "compute_cap": parts[5],
                }
            )
    if not rows:
        return {}
    chosen = rows[gpu_index] if gpu_index < len(rows) else rows[0]
    chosen["all_visible_gpus"] = rows
    return chosen


def collect_provenance(
    *,
    binary_path: Path | str,
    weights_path: Path | str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a reproducible provenance manifest for any parity or benchmark artifact."""
    git_sha = _run_short(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT)
    git_dirty = bool(_run_short(["git", "status", "--porcelain"], cwd=REPO_ROOT))
    nvcc_ver = _run_short(["nvcc", "--version"])
    pkgs: dict[str, str | None] = {}
    for mod_name in ("numpy", "torch", "transformers", "safetensors", "vllm", "evo2", "enformer_pytorch", "borzoi_pytorch"):
        try:
            m = __import__(mod_name)
            pkgs[mod_name] = getattr(m, "__version__", "installed")
        except Exception:
            pkgs[mod_name] = None

    manifest: dict[str, Any] = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "nvcc_version": nvcc_ver.splitlines()[-1] if nvcc_ver else None,
        "binary_path": str(binary_path),
        "binary_sha256": sha256_file(binary_path),
        "weights_path": str(weights_path) if weights_path else None,
        "weights_size_bytes": Path(weights_path).stat().st_size if weights_path and Path(weights_path).is_file() else None,
        "gpu": query_gpu_info(0),
        "packages": pkgs,
    }
    if extra:
        manifest.update(extra)
    return manifest


def write_json(path: Path | str, data: Any) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return p


# ============================================================================
# 1 Hz NVML Telemetry Recorder (VRAM drift & Energy Integration)
# ============================================================================

@dataclass
class NvmlSample:
    t_sec: float
    vram_used_mib: float
    vram_total_mib: float
    gpu_util_pct: float
    power_w: float
    temp_c: float
    sm_clock_mhz: float


class NvmlPoller:
    """Background 1 Hz `nvidia-smi` telemetry recorder for peak VRAM, VRAM drift (MiB/min), and energy (J)."""

    def __init__(self, csv_path: Path | str | None = None, gpu_id: int = 0, interval_s: float = 1.0) -> None:
        self.csv_path = Path(csv_path) if csv_path else None
        self.gpu_id = int(gpu_id)
        self.interval_s = float(interval_s)
        self.samples: list[NvmlSample] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = 0.0

    def _poll_once(self) -> NvmlSample | None:
        if shutil.which("nvidia-smi") is None:
            return None
        try:
            r = subprocess.run(
                [
                    "nvidia-smi",
                    f"-i={self.gpu_id}",
                    "--query-gpu=memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu,clocks.sm",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
            )
            if r.returncode != 0 or not r.stdout.strip():
                return None
            parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
            if len(parts) < 6:
                return None

            def _f(s: str) -> float:
                try:
                    return float(s)
                except ValueError:
                    return 0.0

            return NvmlSample(
                t_sec=time.monotonic() - self._t0,
                vram_used_mib=_f(parts[0]),
                vram_total_mib=_f(parts[1]),
                gpu_util_pct=_f(parts[2]),
                power_w=_f(parts[3]),
                temp_c=_f(parts[4]),
                sm_clock_mhz=_f(parts[5]),
            )
        except Exception:
            return None

    def _loop(self) -> None:
        while not self._stop.is_set():
            s = self._poll_once()
            if s is not None:
                self.samples.append(s)
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self.samples.clear()
        self._stop.clear()
        self._t0 = time.monotonic()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self.csv_path and self.samples:
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["t_sec", "vram_used_mib", "vram_total_mib", "gpu_util_pct", "power_w", "temp_c", "sm_clock_mhz"])
                for s in self.samples:
                    w.writerow([round(s.t_sec, 3), s.vram_used_mib, s.vram_total_mib, s.gpu_util_pct, s.power_w, s.temp_c, s.sm_clock_mhz])
        return self.summarize()

    def summarize(self) -> dict[str, Any]:
        if not self.samples:
            return {"num_samples": 0}
        ts = np.array([s.t_sec for s in self.samples], dtype=np.float64)
        vram = np.array([s.vram_used_mib for s in self.samples], dtype=np.float64)
        power = np.array([s.power_w for s in self.samples], dtype=np.float64)
        util = np.array([s.gpu_util_pct for s in self.samples], dtype=np.float64)
        temp = np.array([s.temp_c for s in self.samples], dtype=np.float64)
        # Trapezoidal energy integration (Joules)
        energy_j = float(np.trapezoid(power, ts)) if hasattr(np, "trapezoid") else float(np.trapz(power, ts))
        # Linear slope of steady-state VRAM (second half of run, MiB/min) to detect memory leaks
        drift_mib_per_min = 0.0
        if len(ts) >= 6:
            half = len(ts) // 2
            t_sub = ts[half:] - ts[half]
            v_sub = vram[half:]
            denom = float(np.sum((t_sub - t_sub.mean()) ** 2))
            if denom > 1e-9:
                slope_mib_per_s = float(np.sum((t_sub - t_sub.mean()) * (v_sub - v_sub.mean())) / denom)
                drift_mib_per_min = slope_mib_per_s * 60.0
        return {
            "num_samples": len(self.samples),
            "duration_sec": round(float(ts[-1] - ts[0]), 2) if len(ts) > 1 else 0.0,
            "peak_vram_mib": round(float(np.max(vram)), 1),
            "median_vram_mib": round(float(np.median(vram)), 1),
            "vram_drift_mib_per_min": round(drift_mib_per_min, 4),
            "mean_power_w": round(float(np.mean(power)), 1),
            "energy_joules": round(energy_j, 2),
            "mean_gpu_util_pct": round(float(np.mean(util)), 1),
            "max_temp_c": round(float(np.max(temp)), 1),
        }

    def __enter__(self) -> NvmlPoller:
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stop()


# ============================================================================
# Statistical & Numerical Parity Metrics
# ============================================================================

def latency_stats(ms_list: list[float]) -> dict[str, float]:
    arr = np.asarray(ms_list, dtype=np.float64)
    if arr.size == 0:
        return {}
    return {
        "n": int(arr.size),
        "min_ms": round(float(np.min(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "max_ms": round(float(np.max(arr)), 3),
        "std_ms": round(float(np.std(arr)), 3),
    }


def tensor_parity(actual: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    """Compute exact numerical agreement between two tensors (FP64 accumulation)."""
    a = np.asarray(actual, dtype=np.float64).ravel()
    b = np.asarray(reference, dtype=np.float64).ravel()
    assert a.shape == b.shape, f"Shape mismatch: {a.shape} vs {b.shape}"
    diff = np.abs(a - b)
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    a_c = a - a.mean()
    b_c = b - b.mean()
    r = float(np.dot(a_c, b_c) / (np.linalg.norm(a_c) * np.linalg.norm(b_c) + 1e-30))
    return {
        "cosine": round(cos, 7),
        "pearson_r": round(r, 7),
        "mae": float(np.mean(diff)),
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "max_abs": float(np.max(diff)),
    }


def per_track_pearson(actual: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    """Compute per-track Pearson r across [bins, tracks] predictions (Enformer 5313 / Borzoi 7611 tracks)."""
    a = np.asarray(actual, dtype=np.float64)
    b = np.asarray(reference, dtype=np.float64)
    assert a.shape == b.shape and a.ndim == 2, f"Expected 2D [bins, tracks], got {a.shape} vs {b.shape}"
    a_c = a - a.mean(axis=0, keepdims=True)
    b_c = b - b.mean(axis=0, keepdims=True)
    num = np.sum(a_c * b_c, axis=0)
    den = np.sqrt(np.sum(a_c * a_c, axis=0) * np.sum(b_c * b_c, axis=0))
    valid = den > 1e-18
    rs = num[valid] / den[valid]
    if rs.size == 0:
        return {"num_valid_tracks": 0}
    return {
        "num_valid_tracks": int(rs.size),
        "median_r": round(float(np.median(rs)), 6),
        "mean_r": round(float(np.mean(rs)), 6),
        "p05_r": round(float(np.percentile(rs, 5)), 6),
        "p01_r": round(float(np.percentile(rs, 1)), 6),
        "min_r": round(float(np.min(rs)), 6),
    }


# ============================================================================
# Deterministic Genomic Sequence & SNV Pair Generators (or FASTA Loader)
# ============================================================================

def load_fasta_sequences(fasta_path: Path | str) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    name, chunks = "", []
    with Path(fasta_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if chunks:
                    records.append((name, "".join(chunks)))
                    chunks = []
                name = line[1:].strip()
            else:
                chunks.append(line)
    if chunks:
        records.append((name or "seq0", "".join(chunks)))
    return records


def generate_realistic_loci(
    count: int,
    length: int,
    *,
    seed: int = 2026,
    gc_range: tuple[float, float] = (0.35, 0.65),
    include_motifs: bool = True,
) -> list[tuple[str, str]]:
    """Generate deterministic GC-varied DNA loci with embedded regulatory motifs (TATA, CTCF, CpG islands).

    When a real human/phage FASTA is supplied via `--fasta`, benchmarks use the real FASTA;
    otherwise this deterministic generator creates non-repetitive, GC-diverse loci with real
    biological motif density so track heads & variant effects are strongly activated.
    """
    rng = np.random.default_rng(seed)
    motifs = [
        "TATAAA", "CAAT", "GGGCGG", "CCGCGNGGNGGCAG".replace("N", "A"),
        "TGACTCA", "CACGTG", "AATTAA", "GCGCGCGC",
    ]
    out: list[tuple[str, str]] = []
    for i in range(count):
        gc = float(rng.uniform(gc_range[0], gc_range[1]))
        probs = np.array([(1.0 - gc) / 2.0, gc / 2.0, gc / 2.0, (1.0 - gc) / 2.0])
        bases = np.array(list("ACGT"))
        seq_arr = rng.choice(bases, size=length, p=probs)
        if include_motifs and length >= 128:
            # Sprinkle promoter/enhancer motifs near center so Enformer/Borzoi crop windows see strong signal
            center = length // 2
            span = min(length // 2, 16384)
            n_motifs = max(4, span // 256)
            for _ in range(n_motifs):
                m = motifs[int(rng.integers(0, len(motifs)))]
                pos = int(rng.integers(max(0, center - span // 2), min(length - len(m), center + span // 2)))
                seq_arr[pos : pos + len(m)] = list(m)
        out.append((f"locus_{i:03d}_gc{int(gc * 100)}", "".join(seq_arr.tolist())))
    return out


def make_snv_pair(seq: str, pos: int | None = None, *, seed: int = 0) -> tuple[str, str, int, str, str]:
    """Create a deterministic `(ref_seq, alt_seq, pos, ref_base, alt_base)` SNV pair at center (or `pos`)."""
    p = (len(seq) // 2) if pos is None else int(pos)
    ref_b = seq[p].upper()
    alts = [b for b in "ACGT" if b != ref_b]
    alt_b = alts[seed % len(alts)]
    alt_seq = seq[:p] + alt_b + seq[p + 1 :]
    return seq, alt_seq, p, ref_b, alt_b
