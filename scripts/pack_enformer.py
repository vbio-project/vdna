#!/usr/bin/env python3
"""Pack an Enformer checkpoint (EleutherAI/enformer-official-rough) into CUDW v2 .cudw.

Performs offline layout & BatchNorm folding for zero-overhead CUDA execution:
  - Skips duplicate `_trunk.*` aliases present in `enformer-official-rough`.
  - Folds every BatchNorm1d (`eps=1e-5`) in FP64 into exact FP32 `(bn_scale, bn_shift)`.
  - Packs `stem.0.weight` `[768, 4, 15]` -> `[768, 64]` BF16 for single-GEMM Tensor Core stem.
  - Permutes `conv_tower.{b}.0.2.weight` `[C_out, C_in, 5]` -> `[5, C_out, C_in]` BF16
    for zero-im2col 5-slice Tensor Core Conv1D.
  - Squeezes `K=1` Conv1d & `AttentionPool` weights to 2D `[C_out, C_in]` BF16.
  - Keeps `rel_content_bias` / `rel_pos_bias` (`[8, 64]`) and optional `tf_gammas` in FP32.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
from pathlib import Path

import torch

ALIGN = 256
DTYPE_F32 = 0
DTYPE_BF16 = 1


def align_up(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) & ~(a - 1)


def exponential_linspace_int(start: int, end: int, num: int, divisible_by: int = 1) -> list[int]:
    base = math.exp(math.log(end / start) / (num - 1))
    return [int(round(start * (base**i) / divisible_by) * divisible_by) for i in range(num)]


def fold_bn(sd: dict[str, torch.Tensor], prefix: str, eps: float = 1e-5) -> tuple[torch.Tensor, torch.Tensor]:
    gamma = sd[f"{prefix}.weight"].detach().cpu().to(torch.float64)
    beta = sd[f"{prefix}.bias"].detach().cpu().to(torch.float64)
    mean = sd[f"{prefix}.running_mean"].detach().cpu().to(torch.float64)
    var = sd[f"{prefix}.running_var"].detach().cpu().to(torch.float64)
    scale = gamma / torch.sqrt(var + eps)
    shift = beta - mean * scale
    return scale.to(torch.float32).contiguous(), shift.to(torch.float32).contiguous()


def pack_enformer_dir(src_dir: Path, out_path: Path, tf_gammas_path: Path | None = None) -> None:
    cfg = json.loads((src_dir / "config.json").read_text())

    dim = int(cfg.get("dim", 1536))
    half_dim = dim // 2
    depth = int(cfg.get("depth", 11))
    heads = int(cfg.get("heads", 8))
    attn_dim_key = int(cfg.get("attn_dim_key", 64))
    dim_div = int(cfg.get("dim_divisible_by", 128))
    num_downsamples = int(cfg.get("num_downsamples", 7))
    target_length = int(cfg.get("target_length", 896))
    output_heads = cfg.get("output_heads", {"human": 5313, "mouse": 1643})
    bn_eps = 1e-5
    ln_eps = 1e-5

    conv_channels = [half_dim] + exponential_linspace_int(
        half_dim, dim, num=num_downsamples - 1, divisible_by=dim_div
    )

    meta = {
        "model_type": "enformer",
        "_name_or_path": cfg.get("_name_or_path", "EleutherAI/enformer-official-rough"),
        "dim": dim,
        "depth": depth,
        "heads": heads,
        "attn_dim_key": attn_dim_key,
        "dim_divisible_by": dim_div,
        "num_downsamples": num_downsamples,
        "target_length": target_length,
        "layer_norm_eps": ln_eps,
        "batch_norm_eps": bn_eps,
        "conv_channels": conv_channels,
        "output_heads": {k: int(v) for k, v in output_heads.items()},
    }
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")

    st_path = src_dir / "model.safetensors"
    bin_path = src_dir / "pytorch_model.bin"
    if st_path.exists():
        from safetensors.torch import load_file
        sd = load_file(str(st_path))
    elif bin_path.exists():
        sd = torch.load(str(bin_path), map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"No pytorch_model.bin or model.safetensors in {src_dir}")

    packed: list[tuple[str, torch.Tensor, int]] = []

    def add_bf16(name: str, tensor: torch.Tensor) -> None:
        packed.append((name, tensor.detach().cpu().to(torch.bfloat16).contiguous(), DTYPE_BF16))

    def add_f32(name: str, tensor: torch.Tensor) -> None:
        packed.append((name, tensor.detach().cpu().to(torch.float32).contiguous(), DTYPE_F32))

    # 1. Stem: Conv1d(4 -> 768, K=15) -> [768, 64] padded im2col matrix
    w_stem0 = sd["stem.0.weight"].detach().cpu().to(torch.float32)  # [768, 4, 15]
    assert w_stem0.shape == (half_dim, 4, 15), f"Unexpected stem.0.weight shape: {w_stem0.shape}"
    w_im2col = torch.zeros((half_dim, 64), dtype=torch.float32)
    # col = k * 4 + b
    w_im2col[:, :60] = w_stem0.permute(0, 2, 1).reshape(half_dim, 60)
    add_bf16("stem.0.weight_im2col", w_im2col)
    add_bf16("stem.0.bias", sd["stem.0.bias"])

    s, sh = fold_bn(sd, "stem.1.fn.0", bn_eps)
    add_f32("stem.1.bn_scale", s)
    add_f32("stem.1.bn_shift", sh)
    add_bf16("stem.1.conv.weight", sd["stem.1.fn.2.weight"].squeeze(-1))
    add_bf16("stem.1.conv.bias", sd["stem.1.fn.2.bias"])
    add_bf16("stem.2.pool.weight", sd["stem.2.to_attn_logits.weight"].squeeze(-1).squeeze(-1))

    # 2. Conv Tower (6 blocks)
    for b in range(num_downsamples - 1):
        p = f"conv_tower.{b}."
        s, sh = fold_bn(sd, f"{p}0.0", bn_eps)
        add_f32(f"{p}0.bn_scale", s)
        add_f32(f"{p}0.bn_shift", sh)
        # [C_out, C_in, 5] -> [5, C_out, C_in]
        w_k5 = sd[f"{p}0.2.weight"].permute(2, 0, 1).contiguous()
        add_bf16(f"{p}0.conv.weight", w_k5)
        add_bf16(f"{p}0.conv.bias", sd[f"{p}0.2.bias"])

        s, sh = fold_bn(sd, f"{p}1.fn.0", bn_eps)
        add_f32(f"{p}1.bn_scale", s)
        add_f32(f"{p}1.bn_shift", sh)
        add_bf16(f"{p}1.conv.weight", sd[f"{p}1.fn.2.weight"].squeeze(-1))
        add_bf16(f"{p}1.conv.bias", sd[f"{p}1.fn.2.bias"])
        add_bf16(f"{p}2.pool.weight", sd[f"{p}2.to_attn_logits.weight"].squeeze(-1).squeeze(-1))

    # 3. Transformer (11 layers)
    for l in range(depth):
        p = f"transformer.{l}."
        add_bf16(f"{p}attn_ln.weight", sd[f"{p}0.fn.0.weight"])
        add_bf16(f"{p}attn_ln.bias", sd[f"{p}0.fn.0.bias"])
        add_bf16(f"{p}attn.to_q.weight", sd[f"{p}0.fn.1.to_q.weight"])
        add_bf16(f"{p}attn.to_k.weight", sd[f"{p}0.fn.1.to_k.weight"])
        add_bf16(f"{p}attn.to_v.weight", sd[f"{p}0.fn.1.to_v.weight"])
        add_bf16(f"{p}attn.to_out.weight", sd[f"{p}0.fn.1.to_out.weight"])
        add_bf16(f"{p}attn.to_out.bias", sd[f"{p}0.fn.1.to_out.bias"])
        add_bf16(f"{p}attn.to_rel_k.weight", sd[f"{p}0.fn.1.to_rel_k.weight"])
        add_f32(f"{p}attn.rel_content_bias", sd[f"{p}0.fn.1.rel_content_bias"].reshape(heads, attn_dim_key))
        add_f32(f"{p}attn.rel_pos_bias", sd[f"{p}0.fn.1.rel_pos_bias"].reshape(heads, attn_dim_key))

        add_bf16(f"{p}mlp_ln.weight", sd[f"{p}1.fn.0.weight"])
        add_bf16(f"{p}mlp_ln.bias", sd[f"{p}1.fn.0.bias"])
        add_bf16(f"{p}mlp.fc1.weight", sd[f"{p}1.fn.1.weight"])
        add_bf16(f"{p}mlp.fc1.bias", sd[f"{p}1.fn.1.bias"])
        add_bf16(f"{p}mlp.fc2.weight", sd[f"{p}1.fn.4.weight"])
        add_bf16(f"{p}mlp.fc2.bias", sd[f"{p}1.fn.4.bias"])

    # 4. Final pointwise + human/mouse heads
    s, sh = fold_bn(sd, "final_pointwise.1.0", bn_eps)
    add_f32("final_pointwise.bn_scale", s)
    add_f32("final_pointwise.bn_shift", sh)
    add_bf16("final_pointwise.conv.weight", sd["final_pointwise.1.2.weight"].squeeze(-1))
    add_bf16("final_pointwise.conv.bias", sd["final_pointwise.1.2.bias"])

    add_bf16("heads.human.weight", sd["_heads.human.0.weight"])
    add_bf16("heads.human.bias", sd["_heads.human.0.bias"])
    add_bf16("heads.mouse.weight", sd["_heads.mouse.0.weight"])
    add_bf16("heads.mouse.bias", sd["_heads.mouse.0.bias"])

    # 5. Optional embedded TF gamma table for exact L_bins=1536 parity with TF Enformer
    if tf_gammas_path and tf_gammas_path.is_file():
        tf_g = torch.load(str(tf_gammas_path), map_location="cpu", weights_only=True)
        add_f32("rel_pos.tf_gammas", tf_g)

    entries = []
    cur_off = 0
    for name, t, code in packed:
        raw = t.view(torch.uint8).numpy().tobytes()
        offset = align_up(cur_off, ALIGN)
        entries.append((name, list(t.shape), code, offset, len(raw), raw))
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
        for d in shape:
            header_buf += struct.pack("<q", int(d))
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
    print(f"[pack_enformer] Wrote {out_path} ({total_mb:.2f} MiB, {len(entries)} tensors, CUDW v2)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack Enformer HF checkpoint into CUDW v2 .cudw")
    ap.add_argument("--src", type=str, help="Local HF directory containing config.json & pytorch_model.bin")
    ap.add_argument("--hf-repo", type=str, default="EleutherAI/enformer-official-rough")
    ap.add_argument("--tf-gammas", type=str, default=None, help="Optional precomputed tf_gammas.pt for exact L=1536 parity")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    if args.src:
        src_dir = Path(args.src)
    else:
        from huggingface_hub import snapshot_download
        print(f"[pack_enformer] Downloading {args.hf_repo} (HF_HOME={os.environ.get('HF_HOME')})...")
        snap = snapshot_download(
            repo_id=args.hf_repo,
            allow_patterns=["config.json", "pytorch_model.bin", "model.safetensors"],
        )
        src_dir = Path(snap)

    tf_p = Path(args.tf_gammas) if args.tf_gammas else None
    pack_enformer_dir(src_dir, Path(args.out), tf_gammas_path=tf_p)


if __name__ == "__main__":
    main()
