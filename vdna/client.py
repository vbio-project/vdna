"""Client SDK for vdna: resident stdio worker and HTTP/1.1 client (zero third-party deps)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def find_vdna_binary(explicit: str | None = None) -> str:
    """Locate the native `vdna` CUDA binary."""
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"vdna binary not found at {explicit}")
        return str(p)
    env_bin = os.environ.get("VDNA_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    repo_bin = Path(__file__).resolve().parent.parent / "build" / "vdna"
    if repo_bin.is_file():
        return str(repo_bin)
    found = shutil.which("vdna")
    if found:
        return found
    raise FileNotFoundError("Could not find native `vdna` binary; build with CMake or set VDNA_BIN")


class VDnaLocalWorker:
    """Manages a resident `vdna serve` GPU subprocess over JSON-over-stdio."""

    def __init__(
        self,
        weights: str,
        *,
        binary: str | None = None,
        exact: bool = False,
        fp8_mode: str = "auto",
        env: dict[str, str] | None = None,
    ):
        self.binary = find_vdna_binary(binary)
        self.weights = str(weights)
        cmd = [
            self.binary,
            "serve",
            "--weights",
            self.weights,
            "--exact" if exact else "--fast",
            "--fp8-mode",
            fp8_mode,
        ]
        proc_env = os.environ.copy()
        if env:
            proc_env.update(env)
        self._lock = threading.Lock()
        self._next_id = 1
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=proc_env,
        )
        assert self._proc.stdout is not None
        banner_line = self._proc.stdout.readline()
        if not banner_line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"vdna worker exited before ready banner:\n{err}")
        self.ready_info: dict[str, Any] = json.loads(banner_line)
        if self.ready_info.get("event") != "ready":
            raise RuntimeError(f"Unexpected ready banner: {self.ready_info}")

    def request(self, op: str, **payload: Any) -> dict[str, Any]:
        with self._lock:
            if self._proc.poll() is not None:
                raise RuntimeError(f"vdna worker exited with code {self._proc.returncode}")
            req_id = str(self._next_id)
            self._next_id += 1
            msg = {"id": req_id, "op": op, **payload}
            assert self._proc.stdin is not None and self._proc.stdout is not None
            self._proc.stdin.write(json.dumps(msg, separators=(",", ":")) + "\n")
            self._proc.stdin.flush()
            line = self._proc.stdout.readline()
            if not line:
                err = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"vdna worker closed stdout unexpectedly:\n{err}")
            reply = json.loads(line)
            if not reply.get("ok"):
                raise RuntimeError(f"vdna worker error ({op}): {reply.get('error')}")
            return reply

    def ping(self) -> dict[str, Any]:
        return self.request("ping")

    def stats(self) -> dict[str, Any]:
        return self.request("stats")

    def trim(self, keep_mb: int = 0, *, clear_prefix_cache: bool = False) -> dict[str, Any]:
        return self.request("trim", keep_mb=keep_mb, clear_prefix_cache=clear_prefix_cache)

    def embed(self, seq: str, *, pooling: str = "mean") -> dict[str, Any]:
        return self.request("embed", seq=seq, pooling=pooling)

    def embed_batch(self, seqs: list[str], *, pooling: str = "mean") -> dict[str, Any]:
        results = [self.embed(s, pooling=pooling) for s in seqs]
        return {"ok": True, "batch_size": len(results), "num_gpus": 1, "results": results}

    def predict(
        self,
        seq: str,
        *,
        head: str = "human",
        target_length: int = -1,
        tracks: list[int] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"seq": seq, "head": head, "target_length": target_length}
        if tracks is not None:
            payload["tracks"] = tracks
        return self.request("predict", **payload)

    def predict_batch(
        self,
        seqs: list[str],
        *,
        head: str = "human",
        target_length: int = -1,
        tracks: list[int] | None = None,
    ) -> dict[str, Any]:
        results = [
            self.predict(s, head=head, target_length=target_length, tracks=tracks) for s in seqs
        ]
        return {"ok": True, "batch_size": len(results), "num_gpus": 1, "results": results}

    def score_batch(
        self,
        seqs: list[str],
        *,
        prepend_bos: bool = False,
        reverse_complement: bool = False,
    ) -> dict[str, Any]:
        results = [
            self.score(s, prepend_bos=prepend_bos, reverse_complement=reverse_complement)
            for s in seqs
        ]
        return {"ok": True, "batch_size": len(results), "num_gpus": 1, "results": results}

    def score(
        self,
        seq: str,
        *,
        prepend_bos: bool = False,
        reverse_complement: bool = False,
    ) -> dict[str, Any]:
        return self.request(
            "score",
            seq=seq,
            prepend_bos=prepend_bos,
            reverse_complement=reverse_complement,
        )

    def score_sequences(
        self,
        seqs: list[str],
        *,
        prepend_bos: bool = False,
        reduce_method: str = "mean",
        average_reverse_complement: bool = False,
    ) -> list[float]:
        key = "mean_logprob" if reduce_method == "mean" else "sum_logprob"
        return [
            float(
                self.score(
                    s,
                    prepend_bos=prepend_bos,
                    reverse_complement=average_reverse_complement,
                )[key]
            )
            for s in seqs
        ]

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
        return self.request(
            "generate",
            prompt=prompt,
            n_tokens=n_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
            dna_only=dna_only,
            use_cuda_graph=use_cuda_graph,
        )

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
        return self.request(
            "generate_batch",
            prompts=prompts,
            n_tokens=n_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
            dna_only=dna_only,
            use_cuda_graph=use_cuda_graph,
        )

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                self.request("quit")
            except Exception:
                pass
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()

    def __enter__(self) -> "VDnaLocalWorker":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class VDnaClient:
    """Zero-dependency HTTP/1.1 client for `vdna-serve`."""

    def __init__(self, base_url: str = "http://127.0.0.1:8080", api_key: str | None = None, timeout: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def _call(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        url = self.base_url + path
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {e.code} {path}: {raw}") from None

    def health(self) -> dict[str, Any]:
        return self._call("GET", "/health")

    def stats(self) -> dict[str, Any]:
        return self._call("GET", "/v1/stats")

    def embed(self, seq: str, *, pooling: str = "mean") -> dict[str, Any]:
        return self._call("POST", "/v1/embed", {"seq": seq, "pooling": pooling})

    def embed_batch(self, seqs: list[str], *, pooling: str = "mean") -> dict[str, Any]:
        return self._call("POST", "/v1/embed_batch", {"seqs": seqs, "pooling": pooling})

    def predict(
        self,
        seq: str,
        *,
        head: str = "human",
        target_length: int = -1,
        tracks: list[int] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"seq": seq, "head": head, "target_length": target_length}
        if tracks is not None:
            body["tracks"] = tracks
        return self._call("POST", "/v1/predict", body)

    def predict_batch(
        self,
        seqs: list[str],
        *,
        head: str = "human",
        target_length: int = -1,
        tracks: list[int] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"seqs": seqs, "head": head, "target_length": target_length}
        if tracks is not None:
            body["tracks"] = tracks
        return self._call("POST", "/v1/predict_batch", body)

    def score(self, seq: str, *, prepend_bos: bool = False, reverse_complement: bool = False) -> dict[str, Any]:
        return self._call(
            "POST",
            "/v1/score",
            {"seq": seq, "prepend_bos": prepend_bos, "reverse_complement": reverse_complement},
        )

    def score_batch(
        self,
        seqs: list[str],
        *,
        prepend_bos: bool = False,
        reverse_complement: bool = False,
    ) -> dict[str, Any]:
        return self._call(
            "POST",
            "/v1/score_batch",
            {"seqs": seqs, "prepend_bos": prepend_bos, "reverse_complement": reverse_complement},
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
    ) -> dict[str, Any]:
        return self._call(
            "POST",
            "/v1/generate",
            {
                "prompt": prompt,
                "n_tokens": n_tokens,
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
                "seed": seed,
                "dna_only": dna_only,
            },
        )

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
    ) -> dict[str, Any]:
        return self._call(
            "POST",
            "/v1/generate_batch",
            {
                "prompts": prompts,
                "n_tokens": n_tokens,
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
                "seed": seed,
                "dna_only": dna_only,
            },
        )

    def trim(self, keep_mb: int = 0, *, clear_prefix_cache: bool = False) -> dict[str, Any]:
        return self._call("POST", "/v1/trim", {"keep_mb": keep_mb, "clear_prefix_cache": clear_prefix_cache})
