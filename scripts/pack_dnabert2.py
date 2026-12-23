#!/usr/bin/env python3
"""Pack a DNABERT-2 checkpoint (e.g. zhihan1996/DNABERT-2-117M) into CUDW v2 .cudw.

Embeds config.json + the BPE tokenizer vocab & merge table directly inside the CUDW v2
JSON metadata header so `vdna` runs DNABERT-2 with zero Python or HuggingFace runtime
dependencies.
"""

import argparse
import json
import os
import struct
from pathlib import Path

import torch

ALIGN = 256
DTYPE_BF16 = 1


def align_up(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) & ~(a - 1)


def pack_dnabert2_dir(src_dir: Path, out_path: Path) -> None:
    cfg = json.loads((src_dir / "config.json").read_text())
    tok = json.loads((src_dir / "tokenizer.json").read_text())

    # Build ordered id -> token list and merge strings for zero-dep C++ BPE tokenizer
    vocab_map = tok["model"]["vocab"]
    id_to_token = [""] * len(vocab_map)
    for token_str, tid in vocab_map.items():
        id_to_token[int(tid)] = token_str

    raw_merges = tok["model"]["merges"]
    merges = [m if isinstance(m, str) else f"{m[0]} {m[1]}" for m in raw_merges]

    meta = {
        "model_type": "dnabert2",
        "_name_or_path": cfg.get("_name_or_path", "DNABERT-2-117M"),
        "vocab_size": int(cfg["vocab_size"]),
        "hidden_size": int(cfg["hidden_size"]),
        "num_hidden_layers": int(cfg["num_hidden_layers"]),
        "num_attention_heads": int(cfg["num_attention_heads"]),
        "intermediate_size": int(cfg["intermediate_size"]),
        "type_vocab_size": int(cfg.get("type_vocab_size", 2)),
        "layer_norm_eps": float(cfg.get("layer_norm_eps", 1e-12)),
        "unk_token_id": int(vocab_map.get("[UNK]", 0)),
        "cls_token_id": int(vocab_map.get("[CLS]", 1)),
        "sep_token_id": int(vocab_map.get("[SEP]", 2)),
        "pad_token_id": int(vocab_map.get("[PAD]", 3)),
        "mask_token_id": int(vocab_map.get("[MASK]", 4)),
        "bpe_vocab": id_to_token,
        "bpe_merges": merges,
    }
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")

    bin_path = src_dir / "pytorch_model.bin"
    st_path = src_dir / "model.safetensors"
    if st_path.exists():
        from safetensors.torch import load_file
        sd = load_file(str(st_path))
    elif bin_path.exists():
        sd = torch.load(str(bin_path), map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"No pytorch_model.bin or model.safetensors in {src_dir}")

    entries = []
    cur_off = 0
    for name in sorted(sd.keys()):
        t = sd[name].detach().cpu().to(torch.bfloat16).contiguous()
        raw = t.view(torch.uint8).numpy().tobytes()
        offset = align_up(cur_off, ALIGN)
        entries.append((name, list(t.shape), DTYPE_BF16, offset, len(raw), raw))
        cur_off = offset + len(raw)

    header_buf = bytearray()
    header_buf += b"CUDW"
    header_buf += struct.pack("<III", 2, len(entries), len(meta_bytes))
    header_buf += meta_bytes
    for name, shape, code, offset, nbytes, _ in entries:
        nb = name.encode("utf-8")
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
    with open(tmp_out, "wb") as f:
        f.write(header_buf)
        written = 0
        for _, _, _, offset, nbytes, raw in entries:
            if offset > written:
                f.write(b"\x00" * (offset - written))
                written = offset
            f.write(raw)
            written += nbytes
    os.replace(tmp_out, out_path)

    total_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[pack_dnabert2] Wrote {out_path} ({total_mb:.2f} MiB, {len(entries)} tensors, {len(id_to_token)} BPE tokens, CUDW v2)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack DNABERT-2 HF checkpoint into CUDW v2 .cudw")
    ap.add_argument("--src", type=str, help="Local HF directory containing config.json, tokenizer.json, pytorch_model.bin")
    ap.add_argument("--hf-repo", type=str, default="zhihan1996/DNABERT-2-117M")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    if args.src:
        src_dir = Path(args.src)
    else:
        from huggingface_hub import snapshot_download
        print(f"[pack_dnabert2] Downloading {args.hf_repo} (HF_HOME={os.environ.get('HF_HOME')})...")
        snap = snapshot_download(
            repo_id=args.hf_repo,
            allow_patterns=["config.json", "tokenizer.json", "pytorch_model.bin", "model.safetensors"],
        )
        src_dir = Path(snap)

    pack_dnabert2_dir(src_dir, Path(args.out))


if __name__ == "__main__":
    main()
