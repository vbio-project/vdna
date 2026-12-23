#!/usr/bin/env python3
"""Pack an Evo 2 (StripedHyena2) checkpoint into a self-describing CUDW v2 .cudw file.

Supports:
  1. Pre-converted HF directories (e.g. `gbrixi/evo2_1b_base_vllm`, `gbrixi/evo2_7b_vllm`)
     including optional `surgery/tensors.safetensors` sidecars! When a surgery sidecar is
     present, the layer-0 token table (and any hybrid emulated channel tensors) are embedded
     directly alongside the native FP8 E4M3 weights so ONE .cudw file runs natively on both
     sm_89+ (L40S/H200/Blackwell) and sm_80 (A100).
  2. Automatic HuggingFace Hub download (`--hf-repo gbrixi/evo2_1b_base_vllm`), respecting
     `HF_HOME` so caches stay in your chosen scratch/work directory.
  3. Optional on-the-fly layer-0 token table computation (`--compute-token-table`) if no
     surgery sidecar is present.

CUDW v2 layout:
  [4B "CUDW"][u32 version=2][u32 num_tensors][u32 meta_json_bytes]
  [meta_json UTF-8 bytes]
  For each tensor:
    [u32 name_len][name bytes][u32 ndim][i64 shape[ndim]][u32 dtype][u64 offset][u64 nbytes]
    dtype: 0=f32, 1=bf16, 2=f16, 3=i32, 4=i64, 5=fp8_e4m3
  [u64 data_offset (256B aligned)]
  [raw 256B-aligned tensor payloads...]
"""

import argparse
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

ALIGN = 256

DTYPE_MAP = {
    torch.float32: 0,
    torch.bfloat16: 1,
    torch.float16: 2,
    torch.int32: 3,
    torch.int64: 4,
    torch.float8_e4m3fn: 5,
}

PUBLISHED_REPOS = {
    "evo2_1b_base": "gbrixi/evo2_1b_base_vllm",
    "evo2_7b": "gbrixi/evo2_7b_vllm",
    "evo2_7b_base": "gbrixi/evo2_7b_base_vllm",
    "evo2_7b_262k": "gbrixi/evo2_7b_262k_vllm",
    "evo2_20b": "gbrixi/evo2_20b_vllm",
}


def align_up(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) & ~(a - 1)


def tensor_to_raw_bytes(t: torch.Tensor) -> tuple[int, bytes]:
    t = t.detach().cpu().contiguous()
    if t.dtype not in DTYPE_MAP:
        raise ValueError(f"Unsupported tensor dtype: {t.dtype}")
    code = DTYPE_MAP[t.dtype]
    raw = t.view(torch.uint8).numpy().tobytes()
    return code, raw


def normalize_tensor(name: str, t: torch.Tensor) -> torch.Tensor:
    """Normalize filter shapes & dtypes for clean direct CUDA indexing."""
    # Depthwise conv filters: squeeze middle singleton dim (C, 1, K) -> (C, K)
    if name.endswith(("mixer.short_filter.weight", "mixer.short_filter",
                      "mixer.conv.weight", "mixer.conv")):
        if t.ndim == 3 and t.shape[1] == 1:
            t = t.squeeze(1)
        return t.to(torch.bfloat16).contiguous()

    # Hyena-LI log_poles: squeeze trailing singleton dim (H, S, 1) -> (H, S), strictly FP32
    if name.endswith("mixer.log_poles"):
        if t.ndim == 3 and t.shape[2] == 1:
            t = t.squeeze(-1)
        return t.to(torch.float32).contiguous()

    if name.endswith("mixer.residues"):
        return t.to(torch.float32).contiguous()

    # FP8 scales stay FP32
    if name.endswith((".weight_scale", ".input_scale", "in_proj_emul_scales")):
        return t.to(torch.float32).contiguous()

    # FP8 weights stay E4M3FN
    if t.dtype == torch.float8_e4m3fn:
        return t.contiguous()

    # Integer index tensors stay int64
    if t.dtype in (torch.int32, torch.int64):
        return t.contiguous()

    # Everything else (embeddings, norms, standard linears, D, biases, token table) -> BF16
    return t.to(torch.bfloat16).contiguous()


def pack_hf_dir(src_dir: Path, out_path: Path, embed_surgery: bool = True) -> None:
    cfg_path = src_dir / "config.json"
    st_path = src_dir / "model.safetensors"
    if not cfg_path.exists() or not st_path.exists():
        raise FileNotFoundError(f"Expected config.json and model.safetensors in {src_dir}")

    cfg = json.loads(cfg_path.read_text())
    if cfg.get("model_type") != "striped_hyena2":
        raise ValueError(f"Unsupported model_type={cfg.get('model_type')!r}")

    # Collect tensor sources (key -> (safetensors_path, source_key))
    sources: list[tuple[str, Path, str]] = []
    seen = set()
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            sources.append((k, st_path, k))
            seen.add(k)

    # Optionally embed surgery sidecar tensors (e.g. layer 0 token table!)
    surgery_meta_path = src_dir / "surgery" / "surgery.json"
    surgery_st_path = src_dir / "surgery" / "tensors.safetensors"
    if embed_surgery and surgery_meta_path.exists() and surgery_st_path.exists():
        smeta = json.loads(surgery_meta_path.read_text())
        ov = smeta.get("config_overrides", {})
        if "hyena_token_table_layers" in ov:
            cfg["hyena_token_table_layers"] = ov["hyena_token_table_layers"]
        if "hyena_fp8_emulated_layers" in ov:
            cfg["hyena_fp8_emulated_layers"] = ov["hyena_fp8_emulated_layers"]
        if "hyena_fp8_emulated_channels" in ov:
            cfg["hyena_fp8_emulated_channels"] = ov["hyena_fp8_emulated_channels"]
        with safe_open(str(surgery_st_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k not in seen:
                    sources.append((k, surgery_st_path, k))
                    seen.add(k)
        print(f"[pack_evo2] Embedded surgery sidecar from {surgery_st_path}")

    meta_bytes = json.dumps(cfg, separators=(",", ":")).encode("utf-8")

    # First pass: inspect shapes, normalized dtypes, and assign 256B-aligned offsets
    entries = []
    cur_off = 0
    open_files = {}
    try:
        for dst_name, fpath, src_key in sources:
            if fpath not in open_files:
                open_files[fpath] = safe_open(str(fpath), framework="pt", device="cpu")
            t = normalize_tensor(dst_name, open_files[fpath].get_tensor(src_key))
            code = DTYPE_MAP[t.dtype]
            nbytes = t.numel() * t.element_size()
            offset = align_up(cur_off, ALIGN)
            entries.append((dst_name, list(t.shape), code, offset, nbytes, fpath, src_key))
            cur_off = offset + nbytes

        # Compute header size to align data_offset to 256B
        header_buf = bytearray()
        header_buf += b"CUDW"
        header_buf += struct.pack("<III", 2, len(entries), len(meta_bytes))
        header_buf += meta_bytes
        for dst_name, shape, code, offset, nbytes, _, _ in entries:
            nb = dst_name.encode("utf-8")
            header_buf += struct.pack("<I", len(nb))
            header_buf += nb
            header_buf += struct.pack("<I", len(shape))
            for dim in shape:
                header_buf += struct.pack("<q", int(dim))
            header_buf += struct.pack("<IQQ", code, offset, nbytes)
        data_offset = align_up(len(header_buf) + 8, ALIGN)
        header_buf += struct.pack("<Q", data_offset)
        header_buf += b"\x00" * (data_offset - len(header_buf))

        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out_path.with_suffix(out_path.suffix + ".partial")
        with open(tmp_out, "wb") as out_f:
            out_f.write(header_buf)
            written = 0
            for dst_name, shape, code, offset, nbytes, fpath, src_key in entries:
                if offset > written:
                    out_f.write(b"\x00" * (offset - written))
                    written = offset
                t = normalize_tensor(dst_name, open_files[fpath].get_tensor(src_key))
                _, raw = tensor_to_raw_bytes(t)
                assert len(raw) == nbytes, (dst_name, len(raw), nbytes)
                out_f.write(raw)
                written += nbytes
        os.replace(tmp_out, out_path)
    finally:
        open_files.clear()

    total_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[pack_evo2] Wrote {out_path} ({total_mb:.2f} MiB, {len(entries)} tensors, CUDW v2)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack Evo 2 HF checkpoint into CUDW v2 .cudw")
    ap.add_argument("--src", type=str, help="Path to HF converted Evo 2 directory")
    ap.add_argument("--model", type=str, choices=sorted(PUBLISHED_REPOS),
                    help="Download published converted checkpoint from HuggingFace Hub")
    ap.add_argument("--hf-repo", type=str, help="Explicit HF repo id to download")
    ap.add_argument("--out", type=str, required=True, help="Output .cudw file path")
    ap.add_argument("--no-surgery", action="store_true", help="Do not embed surgery/ sidecar")
    args = ap.parse_args()

    if args.src:
        src_dir = Path(args.src)
    else:
        repo = args.hf_repo or (PUBLISHED_REPOS[args.model] if args.model else None)
        if not repo:
            raise SystemExit("Provide --src, --model, or --hf-repo")
        from huggingface_hub import snapshot_download
        print(f"[pack_evo2] Downloading {repo} (HF_HOME={os.environ.get('HF_HOME')})...")
        snap = snapshot_download(
            repo_id=repo,
            allow_patterns=["config.json", "model.safetensors", "surgery/*"],
        )
        src_dir = Path(snap)

    pack_hf_dir(src_dir, Path(args.out), embed_surgery=not args.no_surgery)


if __name__ == "__main__":
    main()
