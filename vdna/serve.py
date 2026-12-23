"""Zero-dependency HTTP/1.1 server wrapping a resident `vdna serve` GPU worker."""

from __future__ import annotations

import argparse
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .client import VDnaLocalWorker
from .pool import VDnaWorkerPool, parse_gpu_spec


def make_handler(worker: Any, api_key: str | None = None):
    class VDnaHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, status: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _check_auth(self) -> bool:
            if not api_key:
                return True
            hdr = self.headers.get("Authorization", "")
            if hdr == f"Bearer {api_key}":
                return True
            self._send_json(HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "Unauthorized"})
            return False

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            if length > (64 << 20):
                raise ValueError("Request body exceeds 64 MiB")
            raw = self.rfile.read(length)
            obj = json.loads(raw.decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("JSON body must be an object")
            return obj

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(HTTPStatus.OK, {"ok": True, "ready": worker.ready_info})
                return
            if not self._check_auth():
                return
            try:
                if self.path == "/v1/stats":
                    self._send_json(HTTPStatus.OK, worker.stats())
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})
            except Exception as e:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(e)})

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            try:
                body = self._read_json()
                if self.path == "/v1/embed":
                    seq = body.get("seq")
                    if not isinstance(seq, str) or not seq:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "seq must be a non-empty string"})
                        return
                    res = worker.embed(seq, pooling=str(body.get("pooling", "mean")))
                    self._send_json(HTTPStatus.OK, res)
                elif self.path == "/v1/embed_batch":
                    seqs = body.get("seqs")
                    if not isinstance(seqs, list) or not seqs or not all(isinstance(s, str) and s for s in seqs):
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "seqs must be a non-empty list of strings"})
                        return
                    res = worker.embed_batch(seqs, pooling=str(body.get("pooling", "mean")))
                    self._send_json(HTTPStatus.OK, res)
                elif self.path == "/v1/predict":
                    seq = body.get("seq")
                    if not isinstance(seq, str) or not seq:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "seq must be a non-empty string"})
                        return
                    tracks = body.get("tracks")
                    if tracks is not None and (not isinstance(tracks, list) or not all(isinstance(t, int) for t in tracks)):
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "tracks must be a list of integers"})
                        return
                    res = worker.predict(
                        seq,
                        head=str(body.get("head", "human")),
                        target_length=int(body.get("target_length", -1)),
                        tracks=tracks,
                    )
                    self._send_json(HTTPStatus.OK, res)
                elif self.path == "/v1/predict_batch":
                    seqs = body.get("seqs")
                    if not isinstance(seqs, list) or not seqs or not all(isinstance(s, str) and s for s in seqs):
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "seqs must be a non-empty list of strings"})
                        return
                    tracks = body.get("tracks")
                    if tracks is not None and (not isinstance(tracks, list) or not all(isinstance(t, int) for t in tracks)):
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "tracks must be a list of integers"})
                        return
                    res = worker.predict_batch(
                        seqs,
                        head=str(body.get("head", "human")),
                        target_length=int(body.get("target_length", -1)),
                        tracks=tracks,
                    )
                    self._send_json(HTTPStatus.OK, res)
                elif self.path == "/v1/score":
                    seq = body.get("seq")
                    if not isinstance(seq, str) or len(seq) < 2:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "seq must be a string of length >= 2"})
                        return
                    res = worker.score(
                        seq,
                        prepend_bos=bool(body.get("prepend_bos", False)),
                        reverse_complement=bool(body.get("reverse_complement", False)),
                    )
                    self._send_json(HTTPStatus.OK, res)
                elif self.path == "/v1/score_batch":
                    seqs = body.get("seqs")
                    if not isinstance(seqs, list) or not seqs or not all(isinstance(s, str) and len(s) >= 2 for s in seqs):
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "seqs must be a non-empty list of strings (len >= 2)"})
                        return
                    res = worker.score_batch(
                        seqs,
                        prepend_bos=bool(body.get("prepend_bos", False)),
                        reverse_complement=bool(body.get("reverse_complement", False)),
                    )
                    self._send_json(HTTPStatus.OK, res)
                elif self.path == "/v1/generate":
                    prompt = body.get("prompt")
                    if not isinstance(prompt, str) or not prompt:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "prompt must be a non-empty string"})
                        return
                    res = worker.generate(
                        prompt,
                        n_tokens=int(body.get("n_tokens", 128)),
                        temperature=float(body.get("temperature", 1.0)),
                        top_k=int(body.get("top_k", 4)),
                        top_p=float(body.get("top_p", 1.0)),
                        seed=int(body.get("seed", 42)),
                        dna_only=bool(body.get("dna_only", False)),
                        use_cuda_graph=bool(body.get("use_cuda_graph", True)),
                    )
                    self._send_json(HTTPStatus.OK, res)
                elif self.path == "/v1/generate_batch":
                    prompts = body.get("prompts")
                    if not isinstance(prompts, list) or not prompts or not all(isinstance(p, str) and p for p in prompts):
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "prompts must be a non-empty list of strings"})
                        return
                    res = worker.generate_batch(
                        prompts,
                        n_tokens=int(body.get("n_tokens", 128)),
                        temperature=float(body.get("temperature", 1.0)),
                        top_k=int(body.get("top_k", 4)),
                        top_p=float(body.get("top_p", 1.0)),
                        seed=int(body.get("seed", 42)),
                        dna_only=bool(body.get("dna_only", False)),
                        use_cuda_graph=bool(body.get("use_cuda_graph", True)),
                    )
                    self._send_json(HTTPStatus.OK, res)
                elif self.path == "/v1/trim":
                    res = worker.trim(
                        keep_mb=int(body.get("keep_mb", 0)),
                        clear_prefix_cache=bool(body.get("clear_prefix_cache", False)),
                    )
                    self._send_json(HTTPStatus.OK, res)
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})
            except ValueError as e:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(e)})
            except Exception as e:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(e)})

    return VDnaHandler


def create_server(host: str, port: int, worker: Any, api_key: str | None = None) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(worker, api_key=api_key))


def main() -> None:
    ap = argparse.ArgumentParser(description="Resident HTTP/1.1 server for native vdna")
    ap.add_argument("--weights", required=True, help="Path to packed .cudw weights")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--binary", default=None)
    ap.add_argument("--gpus", default=None, help="GPU ids ('auto' for all visible GPUs, or comma-separated e.g. '0,1,2,3')")
    ap.add_argument("--exact", action="store_true")
    ap.add_argument("--fp8-mode", default="auto", choices=["auto", "native", "surgery", "dequant", "emul"])
    ap.add_argument("--api-key", default=None)
    args = ap.parse_args()

    gpu_ids = parse_gpu_spec(args.gpus, binary=args.binary) if args.gpus is not None else []
    if len(gpu_ids) > 1 or args.gpus is not None:
        ctx = VDnaWorkerPool(
            args.weights, gpus=args.gpus, binary=args.binary, exact=args.exact, fp8_mode=args.fp8_mode
        )
    else:
        ctx = VDnaLocalWorker(
            args.weights, binary=args.binary, exact=args.exact, fp8_mode=args.fp8_mode
        )

    with ctx as worker:
        srv = create_server(args.host, args.port, worker, api_key=args.api_key)
        print(f"[vdna-serve] Listening on http://{args.host}:{args.port} | {worker.ready_info}", flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()


if __name__ == "__main__":
    main()
