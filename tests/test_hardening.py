"""Adversarial, edge-case, HTTP hardening, and benchmark-harness unit tests for `vdna` (Pre-Public Gate 4).

Runs on CPU (Linux & macOS) without requiring model weight downloads, and additionally exercises
the compiled native `vdna` binary (CUDA or Apple Silicon Metal) when present at `build/vdna`.
"""
from __future__ import annotations

import http.client
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from benchmarks.common import (
    NvmlPoller,
    NvmlSample,
    generate_realistic_loci,
    latency_stats,
    make_snv_pair,
    per_track_pearson,
    tensor_parity,
)
from vdna.serve import create_server


# ============================================================================
# 1. Benchmark & Parity Math Unit Tests (`benchmarks/common.py`)
# ============================================================================

def test_benchmark_common_parity_and_track_metrics() -> None:
    rng = np.random.default_rng(7)
    ref = rng.normal(size=(128, 32)).astype(np.float32)
    noisy = ref + rng.normal(scale=1e-4, size=ref.shape).astype(np.float32)

    exact_st = tensor_parity(ref, ref)
    assert exact_st["cosine"] == pytest.approx(1.0, abs=1e-7)
    assert exact_st["pearson_r"] == pytest.approx(1.0, abs=1e-7)
    assert exact_st["max_abs"] == 0.0

    noisy_st = tensor_parity(noisy, ref)
    assert noisy_st["cosine"] > 0.99999
    assert noisy_st["pearson_r"] > 0.99999

    tp = per_track_pearson(noisy, ref)
    assert tp["num_valid_tracks"] == 32
    assert tp["min_r"] > 0.9999
    assert tp["median_r"] > 0.99999


def test_nvml_poller_energy_and_vram_drift_math(tmp_path: Path) -> None:
    csv_path = tmp_path / "nvml.csv"
    poller = NvmlPoller(csv_path=csv_path)
    # 10 seconds at constant 200 W -> 1800 J; steady-state VRAM flat at 4000 MiB -> 0.0 MiB/min drift
    poller.samples = [
        NvmlSample(t_sec=float(t), vram_used_mib=4000.0, vram_total_mib=46068.0,
                   gpu_util_pct=95.0, power_w=200.0, temp_c=62.0, sm_clock_mhz=2520.0)
        for t in range(10)
    ]
    summary = poller.summarize()
    assert summary["energy_joules"] == pytest.approx(1800.0, abs=1e-2)
    assert summary["vram_drift_mib_per_min"] == pytest.approx(0.0, abs=1e-4)
    assert summary["peak_vram_mib"] == 4000.0

    # Simulate a +60 MiB/min leak (+1 MiB/sec) in the second half -> must be detected!
    poller.samples = [
        NvmlSample(t_sec=float(t), vram_used_mib=4000.0 + float(t), vram_total_mib=46068.0,
                   gpu_util_pct=95.0, power_w=200.0, temp_c=62.0, sm_clock_mhz=2520.0)
        for t in range(10)
    ]
    leak_summary = poller.summarize()
    assert leak_summary["vram_drift_mib_per_min"] == pytest.approx(60.0, abs=1e-2)


def test_realistic_loci_and_snv_pair_determinism() -> None:
    l1 = generate_realistic_loci(4, 512, seed=42)
    l2 = generate_realistic_loci(4, 512, seed=42)
    assert l1 == l2
    assert all(len(seq) == 512 and set(seq).issubset(set("ACGT")) for _, seq in l1)

    ref_s, alt_s, pos, rb, ab = make_snv_pair(l1[0][1], seed=3)
    assert len(ref_s) == len(alt_s) == 512
    assert rb != ab
    assert ref_s[pos] == rb and alt_s[pos] == ab
    diffs = [i for i in range(len(ref_s)) if ref_s[i] != alt_s[i]]
    assert diffs == [pos]

    ls = latency_stats([10.0, 20.0, 30.0, 40.0, 50.0])
    assert ls["p50_ms"] == 30.0 and ls["min_ms"] == 10.0 and ls["max_ms"] == 50.0


# ============================================================================
# 2. HTTP Server Adversarial Hardening (`vdna.serve`)
# ============================================================================

class _StubWorker:
    ready_info = {"event": "ready", "model": "stub", "model_type": "striped_hyena2"}
    weights_path = "stub.cudw"

    def stats(self) -> dict[str, Any]:
        return {"ok": True, "vram_used_mb": 128.0}

    def score(self, seq: str, **_kw: Any) -> dict[str, Any]:
        if not seq:
            raise ValueError("Sequence cannot be empty")
        return {"ok": True, "mean_nll": 0.5, "num_tokens": len(seq)}

    def embed(self, seq: str, **_kw: Any) -> dict[str, Any]:
        return {"ok": True, "embedding": [0.1, 0.2], "num_tokens": len(seq)}

    def predict(self, seq: str, **_kw: Any) -> dict[str, Any]:
        return {"ok": True, "target_bins": 4, "num_tracks": 1}

    def generate(self, prompt: str, **_kw: Any) -> dict[str, Any]:
        return {"ok": True, "generated_seq": "ACGT"}

    def trim(self, keep_mb: int = 0, **_kw: Any) -> dict[str, Any]:
        return {"ok": True, "reclaimed_mb": 0.0}

    def close(self) -> None:
        return None


def test_http_server_rejects_malformed_json_and_missing_fields() -> None:
    srv = create_server("127.0.0.1", 0, _StubWorker())
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # 1. Malformed JSON returns 4xx (never crashes server!)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("POST", "/v1/score", body=b"{not-valid-json", headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        resp.read()
        assert 400 <= resp.status < 500
        conn.close()

        # 2. Non-object JSON body returns 400
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("POST", "/v1/score", body=b"[1, 2, 3]", headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 400
        conn.close()

        # 3. Unknown endpoint returns 404
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("POST", "/v1/nonexistent", body=b"{}", headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 404
        conn.close()

        # 4. Empty and 1-bp sequences handled cleanly with 400
        for bad_seq in ("", "A"):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("POST", "/v1/score", body=json.dumps({"seq": bad_seq}).encode(), headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            resp.read()
            assert resp.status == 400
            conn.close()

        # 5. Invalid numeric field type returns 400 (no 500 crash)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST",
            "/v1/generate",
            body=json.dumps({"prompt": "ACGT", "n_tokens": "not-an-int"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 400
        conn.close()

        # 6. Oversized Content-Length (> 64 MiB) rejected immediately with 400
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.putrequest("POST", "/v1/score")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", str((65 << 20)))
        conn.endheaders()
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 400
        conn.close()

        # 7. Abrupt client disconnect mid-request leaves server completely healthy
        raw_sock = socket.create_connection(("127.0.0.1", port), timeout=5)
        raw_sock.sendall(b"POST /v1/score HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 9999\r\n\r\n{\"seq\":\"AC")
        raw_sock.close()

        # 8. Server still responds 200 OK to valid requests immediately after all adversarial inputs
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            assert r.status == 200
            body = json.loads(r.read().decode())
            assert body.get("ok") is True
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)


def test_http_server_enforces_bearer_api_key() -> None:
    srv = create_server("127.0.0.1", 0, _StubWorker(), api_key="secret-token")
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # /health remains accessible without auth
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            assert r.status == 200

        # Missing or wrong Bearer token returns 401
        for hdrs in ({}, {"Authorization": "Bearer wrong-token"}):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/v1/stats", headers=hdrs)
            resp = conn.getresponse()
            resp.read()
            assert resp.status == 401
            conn.close()

        # Valid Bearer token returns 200
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/v1/stats", headers={"Authorization": "Bearer secret-token"})
        resp = conn.getresponse()
        payload = json.loads(resp.read().decode())
        assert resp.status == 200 and payload.get("ok") is True
        conn.close()
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)


# ============================================================================
# 3. Native Binary Edge-Case Hardening (Corrupt .cudw, Bad CLI, Wrong Family)
# ============================================================================

def _find_native_binary() -> Path | None:
    cand = REPO_ROOT / "build" / "vdna"
    return cand if cand.is_file() and os.access(cand, os.X_OK) else None


def test_native_binary_rejects_corrupt_and_truncated_cudw(tmp_path: Path) -> None:
    vdna_bin = _find_native_binary()
    if vdna_bin is None:
        pytest.skip("Native build/vdna binary not built yet")

    # 1. Bad magic bytes -> clean non-zero exit (no segfault / signal < 0!)
    bad_magic = tmp_path / "bad_magic.cudw"
    bad_magic.write_bytes(b"NOPE" + b"\x00" * 64)
    p1 = subprocess.run([str(vdna_bin), "info", "--weights", str(bad_magic)], capture_output=True, text=True)
    assert p1.returncode > 0, f"Expected clean error exit (>0), got rc={p1.returncode}"

    # 2. Valid magic + truncated header -> clean non-zero exit (no segfault!)
    trunc = tmp_path / "truncated.cudw"
    trunc.write_bytes(b"CUDW" + struct.pack("<III", 2, 100, 16) + b'{"model_type":')
    p2 = subprocess.run([str(vdna_bin), "info", "--weights", str(trunc)], capture_output=True, text=True)
    assert p2.returncode > 0, f"Expected clean error exit (>0), got rc={p2.returncode}"

    # 3. Missing weights file -> clean non-zero exit
    p3 = subprocess.run([str(vdna_bin), "info", "--weights", str(tmp_path / "missing.cudw")], capture_output=True, text=True)
    assert p3.returncode > 0

    # 4. Unknown subcommand -> clean non-zero exit
    p4 = subprocess.run([str(vdna_bin), "totally-unknown-cmd"], capture_output=True, text=True)
    assert p4.returncode > 0

    # 5. Native device discovery returns valid JSON without crashing
    p5 = subprocess.run([str(vdna_bin), "devices", "--json"], capture_output=True, text=True)
    assert p5.returncode == 0, f"devices --json failed: {p5.stderr}"
    devs = json.loads(p5.stdout)
    assert isinstance(devs, (list, dict))
