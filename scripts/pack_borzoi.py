#!/usr/bin/env python3
"""Pack a Borzoi checkpoint (e.g. johahi/borzoi-replicate-0) into CUDW v2 .cudw.

Performs offline layout & BatchNorm folding (eps=1e-3, matching Calico/Borzoi):
  - Folds every BatchNorm1d (`eps=0.001`) in FP64 into exact FP32 `(bn_scale, bn_shift)`.
  - Packs `conv_dna.conv_layer.weight` `[512, 4, 15]` -> `[512, 64]` BF16 for single-GEMM stem.
  - Permutes `res_tower.{0,2,4,6,8}` & `unet1.1` `[C_out, C_in, 5]` -> `[5, C_out, C_in]` BF16
    for zero-im2col 5-slice Tensor Core Conv1D.
  - Squeezes `K=1` pointwise & depthwise `K=3` weights into contiguous 2D tensors.
  - Keeps `rel_content_bias` / `rel_pos_bias` (`[8, 64]`) in FP32.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
from pathlib import Path

import torch

ALIGN = 256
DTYPE_F32 = 0
DTYPE_BF16 = 1
BORZOI_BN_EPS = 1e-3


def align_up(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) & ~(a - 1)


def fold_bn(sd: dict[str, torch.Tensor], prefix: str, eps: float = BORZOI_BN_EPS) -> tuple[torch.Tensor, torch.Tensor]:
    gamma = sd[f"{prefix}.weight"].detach().cpu().to(torch.float64)
    beta = sd[f"{prefix}.bias"].detach().cpu().to(torch.float64)
    mean = sd[f"{prefix}.running_mean"].detach().cpu().to(torch.float64)
    var = sd[f"{prefix}.running_var"].detach().cpu().to(torch.float64)
    scale = gamma / torch.sqrt(var + eps)
    shift = beta - mean * scale
    return scale.to(torch.float32).contiguous(), shift.to(torch.float32).contiguous()


def pack_borzoi_dir(src_dir: Path, out_path: Path) -> None:
    cfg = json.loads((src_dir / "config.json").read_text())

    st_path = src_dir / "model.safetensors"
    bin_path = src_dir / "pytorch_model.bin"
    if st_path.exists():
        from safetensors.torch import load_file
        sd = load_file(str(st_path))
    elif bin_path.exists():
        sd = torch.load(str(bin_path), map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"No model.safetensors or pytorch_model.bin in {src_dir}")

    dim = int(cfg.get("dim", 1536))
    depth = int(cfg.get("depth", 8))
    heads = int(cfg.get("heads", 8))
    attn_dim_key = int(cfg.get("attn_dim_key", 64))
    attn_dim_value = int(cfg.get("attn_dim_value", 192))
    bins_to_return = int(cfg.get("bins_to_return", 6144))
    return_center_bins_only = bool(cfg.get("return_center_bins_only", True))

    stem_c = int(sd["conv_dna.conv_layer.weight"].shape[0])
    res_channels = [stem_c] + [int(sd[f"res_tower.{2 * i}.conv_layer.weight"].shape[0]) for i in range(5)]
    final_c = int(sd["final_joined_convs.0.conv_layer.weight"].shape[0])
    rel_pos_feat = int(sd["transformer.0.0.fn.1.to_rel_k.weight"].shape[1])
    human_tracks = int(sd["human_head.weight"].shape[0]) if "human_head.weight" in sd else 0
    mouse_tracks = int(sd["mouse_head.weight"].shape[0]) if "mouse_head.weight" in sd else 0

    meta = {
        "model_type": "borzoi",
        "_name_or_path": cfg.get("_name_or_path") or "johahi/borzoi-replicate-0",
        "dim": dim,
        "depth": depth,
        "heads": heads,
        "attn_dim_key": attn_dim_key,
        "attn_dim_value": attn_dim_value,
        "num_rel_pos_features": rel_pos_feat,
        "seq_len_train": 4096,
        "stem_channels": stem_c,
        "res_tower_channels": res_channels,
        "final_channels": final_c,
        "bins_to_return": bins_to_return,
        "return_center_bins_only": return_center_bins_only,
        "human_tracks": human_tracks,
        "mouse_tracks": mouse_tracks,
        "layer_norm_eps": 1e-3,
        "batch_norm_eps": BORZOI_BN_EPS,
    }
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")

    packed: list[tuple[str, torch.Tensor, int]] = []

    def add_bf16(name: str, tensor: torch.Tensor) -> None:
        packed.append((name, tensor.detach().cpu().to(torch.bfloat16).contiguous(), DTYPE_BF16))

    def add_f32(name: str, tensor: torch.Tensor) -> None:
        packed.append((name, tensor.detach().cpu().to(torch.float32).contiguous(), DTYPE_F32))

    def add_conv_block(dst_prefix: str, src_prefix: str, k5: bool) -> None:
        s, sh = fold_bn(sd, f"{src_prefix}.norm", BORZOI_BN_EPS)
        add_f32(f"{dst_prefix}.bn_scale", s)
        add_f32(f"{dst_prefix}.bn_shift", sh)
        w = sd[f"{src_prefix}.conv_layer.weight"]
        if k5:
            w = w.permute(2, 0, 1).contiguous()  # [5, C_out, C_in]
        else:
            w = w.squeeze(-1).contiguous()       # [C_out, C_in]
        add_bf16(f"{dst_prefix}.conv.weight", w)
        add_bf16(f"{dst_prefix}.conv.bias", sd[f"{src_prefix}.conv_layer.bias"])

    # 1. Stem: conv_dna (4 -> 512, K=15) -> [512, 64]
    w_dna = sd["conv_dna.conv_layer.weight"].detach().cpu().to(torch.float32)  # [512, 4, 15]
    assert w_dna.shape == (stem_c, 4, 15), f"Unexpected conv_dna shape: {w_dna.shape}"
    w_im2col = torch.zeros((stem_c, 64), dtype=torch.float32)
    w_im2col[:, :60] = w_dna.permute(0, 2, 1).reshape(stem_c, 60)
    add_bf16("conv_dna.weight_im2col", w_im2col)
    add_bf16("conv_dna.bias", sd["conv_dna.conv_layer.bias"])

    # 2. Encoder: res_tower.{0,2,4,6,8} + unet1.1
    for i in range(5):
        add_conv_block(f"res_tower.{i}", f"res_tower.{2 * i}", k5=True)
    add_conv_block("unet1", "unet1.1", k5=True)

    # 3. Transformer (8 layers)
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

    # 4. U-Net Decoder
    add_conv_block("horizontal_conv0", "horizontal_conv0", k5=False)
    add_conv_block("horizontal_conv1", "horizontal_conv1", k5=False)
    add_conv_block("upsampling_unet1", "upsampling_unet1.0", k5=False)
    add_conv_block("upsampling_unet0", "upsampling_unet0.0", k5=False)

    for sname in ("separable1", "separable0"):
        add_bf16(f"{sname}.dw.weight", sd[f"{sname}.conv_layer.0.weight"].squeeze(1))  # [D, 3]
        add_bf16(f"{sname}.pw.weight", sd[f"{sname}.conv_layer.1.weight"].squeeze(-1))  # [D, D]
        add_bf16(f"{sname}.pw.bias", sd[f"{sname}.conv_layer.1.bias"])

    # 5. Final joined convs & head(s)
    add_conv_block("final_joined_convs", "final_joined_convs.0", k5=False)

    if "human_head.weight" in sd:
        add_bf16("heads.human.weight", sd["human_head.weight"].squeeze(-1))
        add_bf16("heads.human.bias", sd["human_head.bias"])
    if "mouse_head.weight" in sd:
        add_bf16("heads.mouse.weight", sd["mouse_head.weight"].squeeze(-1))
        add_bf16("heads.mouse.bias", sd["mouse_head.bias"])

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
    print(f"[pack_borzoi] Wrote {out_path} ({total_mb:.2f} MiB, {len(entries)} tensors, CUDW v2)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack Borzoi HF checkpoint into CUDW v2 .cudw")
    ap.add_argument("--src", type=str, help="Local HF directory containing config.json & model.safetensors")
    ap.add_argument("--hf-repo", type=str, default="johahi/borzoi-replicate-0")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    if args.src:
        src_dir = Path(args.src)
    else:
        from huggingface_hub import snapshot_download
        print(f"[pack_borzoi] Downloading {args.hf_repo} (HF_HOME={os.environ.get('HF_HOME')})...")
        snap = snapshot_download(
            repo_id=args.hf_repo,
            allow_patterns=["config.json", "model.safetensors"],
        )
        src_dir = Path(snap)

    pack_borzoi_dir(src_dir, Path(args.out))


if __name__ == "__main__":
    main()
