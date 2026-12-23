#!/usr/bin/env python3
"""Standalone pure-PyTorch Borzoi oracle for verifying `vdna` layer-by-layer parity.

Requires ONLY `torch`, `numpy`, and `safetensors` (no `borzoi-pytorch`, `transformers`,
or `einops` dependency). Matches `johahi/borzoi-replicate-0` exactly in FP32.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file


def one_hot_dna(seq: str) -> torch.Tensor:
    lut = np.zeros((256, 4), dtype=np.float32)
    lut[ord("A")] = lut[ord("a")] = [1.0, 0.0, 0.0, 0.0]
    lut[ord("C")] = lut[ord("c")] = [0.0, 1.0, 0.0, 0.0]
    lut[ord("G")] = lut[ord("g")] = [0.0, 0.0, 1.0, 0.0]
    lut[ord("T")] = lut[ord("t")] = [0.0, 0.0, 0.0, 1.0]
    lut[ord(".")] = [0.25, 0.25, 0.25, 0.25]
    idx = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    oh = lut[idx]
    return torch.from_numpy(oh.T.copy()).unsqueeze(0)  # [1, 4, L]


def conv_block(x: torch.Tensor, sd: dict[str, torch.Tensor], prefix: str, kernel_size: int) -> torch.Tensor:
    h = F.batch_norm(
        x,
        sd[f"{prefix}.norm.running_mean"],
        sd[f"{prefix}.norm.running_var"],
        sd[f"{prefix}.norm.weight"],
        sd[f"{prefix}.norm.bias"],
        training=False,
        eps=1e-3,
    )
    h = F.gelu(h, approximate="tanh")
    return F.conv1d(h, sd[f"{prefix}.conv_layer.weight"], sd[f"{prefix}.conv_layer.bias"], padding=kernel_size // 2)


def separable_block(x: torch.Tensor, sd: dict[str, torch.Tensor], prefix: str) -> torch.Tensor:
    dw_w = sd[f"{prefix}.conv_layer.0.weight"]
    pw_w = sd[f"{prefix}.conv_layer.1.weight"]
    pw_b = sd[f"{prefix}.conv_layer.1.bias"]
    h = F.conv1d(x, dw_w, bias=None, padding=1, groups=x.shape[1])
    return F.conv1d(h, pw_w, bias=pw_b)


def get_positional_embed(seq_len: int, seq_len_train: int, feature_size: int) -> torch.Tensor:
    distances = torch.arange(-seq_len + 1, seq_len, dtype=torch.float32)
    nb = feature_size // 2
    pow_rate = math.exp(math.log(seq_len_train + 1) / nb)
    center_widths = torch.pow(pow_rate, torch.arange(1, nb + 1, dtype=torch.float32)) - 1.0
    sym = (center_widths[None, :] > distances.abs()[:, None]).float()
    asym = torch.sign(distances)[:, None] * sym
    return torch.cat([sym, asym], dim=-1)


def relative_shift(x: torch.Tensor) -> torch.Tensor:
    to_pad = torch.zeros_like(x[..., :1])
    x = torch.cat((to_pad, x), dim=-1)
    _, h, t1, t2 = x.shape
    x = x.reshape(-1, h, t2, t1)
    x = x[:, :, 1:, :]
    x = x.reshape(-1, h, t1, t2 - 1)
    return x[..., : ((t2 + 1) // 2)]


@torch.no_grad()
def run_oracle(sd: dict[str, torch.Tensor], cfg: dict, seq: str, target_length: int) -> dict[str, np.ndarray]:
    dim = int(cfg.get("dim", 1536))
    depth = int(cfg.get("depth", 8))
    heads = int(cfg.get("heads", 8))
    d_qk = int(cfg.get("attn_dim_key", 64))
    d_v = int(cfg.get("attn_dim_value", 192))
    bins_to_return = int(cfg.get("bins_to_return", 6144))
    ret_center = bool(cfg.get("return_center_bins_only", True))
    captures: dict[str, np.ndarray] = {}

    # 1. conv_dna
    x = one_hot_dna(seq)
    x = F.conv1d(x, sd["conv_dna.conv_layer.weight"], sd["conv_dna.conv_layer.bias"], padding=7)
    x = F.max_pool1d(x, kernel_size=2)
    captures["conv_dna"] = x[0].transpose(0, 1).contiguous().numpy()

    # 2. res_tower
    for i in range(5):
        x = conv_block(x, sd, f"res_tower.{2 * i}", kernel_size=5)
        if i < 4:
            x = F.max_pool1d(x, kernel_size=2)
    x_unet0 = x
    captures["x_unet0"] = x_unet0[0].transpose(0, 1).contiguous().numpy()

    # 3. unet1 + max_pool
    x_unet1 = conv_block(F.max_pool1d(x_unet0, kernel_size=2), sd, "unet1.1", kernel_size=5)
    captures["x_unet1"] = x_unet1[0].transpose(0, 1).contiguous().numpy()
    x = F.max_pool1d(x_unet1, kernel_size=2)

    # Horizontal skip projections
    h1 = conv_block(x_unet1, sd, "horizontal_conv1", kernel_size=1)
    h0 = conv_block(x_unet0, sd, "horizontal_conv0", kernel_size=1)

    # 4. Transformer [1, L, D]
    x = x.transpose(1, 2).contiguous()
    L = x.shape[1]
    positions = get_positional_embed(L, 4096, 32)
    scale = d_qk**-0.5

    for l in range(depth):
        p = f"transformer.{l}."
        h = F.layer_norm(x, (dim,), sd[f"{p}0.fn.0.weight"], sd[f"{p}0.fn.0.bias"], eps=1e-3)
        q = F.linear(h, sd[f"{p}0.fn.1.to_q.weight"]).reshape(1, L, heads, d_qk).transpose(1, 2) * scale
        k = F.linear(h, sd[f"{p}0.fn.1.to_k.weight"]).reshape(1, L, heads, d_qk).transpose(1, 2)
        v = F.linear(h, sd[f"{p}0.fn.1.to_v.weight"]).reshape(1, L, heads, d_v).transpose(1, 2)
        rc = sd[f"{p}0.fn.1.rel_content_bias"]
        rp = sd[f"{p}0.fn.1.rel_pos_bias"]
        content_logits = torch.einsum("bhid,bhjd->bhij", q + rc, k)
        rel_k = F.linear(positions, sd[f"{p}0.fn.1.to_rel_k.weight"]).reshape(2 * L - 1, heads, d_qk).transpose(0, 1)
        rel_logits = relative_shift(torch.einsum("bhid,hjd->bhij", q + rp, rel_k))
        attn = (content_logits + rel_logits).softmax(dim=-1)
        out = torch.einsum("bhij,bhjd->bhid", attn, v).transpose(1, 2).reshape(1, L, dim)
        x = x + F.linear(out, sd[f"{p}0.fn.1.to_out.weight"], sd[f"{p}0.fn.1.to_out.bias"])

        h = F.layer_norm(x, (dim,), sd[f"{p}1.fn.0.weight"], sd[f"{p}1.fn.0.bias"], eps=1e-3)
        h = F.relu(F.linear(h, sd[f"{p}1.fn.1.weight"], sd[f"{p}1.fn.1.bias"]))
        x = x + F.linear(h, sd[f"{p}1.fn.4.weight"], sd[f"{p}1.fn.4.bias"])
        captures[f"transformer.{l}"] = x[0].contiguous().numpy()

    # 5. U-Net Decoder
    x = x.transpose(1, 2).contiguous()
    u1 = F.interpolate(conv_block(x, sd, "upsampling_unet1.0", kernel_size=1), scale_factor=2, mode="nearest")
    x = separable_block(u1 + h1, sd, "separable1")
    captures["separable1"] = x[0].transpose(0, 1).contiguous().numpy()

    u0 = F.interpolate(conv_block(x, sd, "upsampling_unet0.0", kernel_size=1), scale_factor=2, mode="nearest")
    x = separable_block(u0 + h0, sd, "separable0")
    captures["separable0"] = x[0].transpose(0, 1).contiguous().numpy()

    # 6. Crop
    x = x.transpose(1, 2).contiguous()  # [1, L_unet, D]
    L_u = x.shape[1]
    default_crop = bins_to_return if ret_center else (L_u - 32)
    tlen = target_length if target_length >= 0 else (default_crop if L_u >= default_crop else L_u)
    if tlen < L_u:
        trim = (tlen - L_u) // 2
        x = x[:, -trim:trim]

    # 7. Final joined convs + human head
    x_c = conv_block(x.transpose(1, 2).contiguous(), sd, "final_joined_convs.0", kernel_size=1)
    x_c = F.gelu(x_c, approximate="tanh")
    emb = x_c[0].transpose(0, 1).contiguous().numpy()
    captures["final_joined_convs"] = emb
    captures["embeddings"] = emb

    if "human_head.weight" in sd:
        h_out = F.softplus(F.conv1d(x_c, sd["human_head.weight"], sd["human_head.bias"]))
        captures["human"] = h_out[0].transpose(0, 1).contiguous().numpy()
    if "mouse_head.weight" in sd:
        m_out = F.softplus(F.conv1d(x_c, sd["mouse_head.weight"], sd["mouse_head.bias"]))
        captures["mouse"] = m_out[0].transpose(0, 1).contiguous().numpy()
    return captures


def compare(name: str, ref: np.ndarray, got: np.ndarray) -> tuple[float, float, float]:
    a = ref.astype(np.float64).ravel()
    b = got.astype(np.float64).ravel()
    assert a.shape == b.shape, f"{name}: shape mismatch ref={ref.shape} got={got.shape}"
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    ac = a - a.mean()
    bc = b - b.mean()
    corr = float(np.dot(ac, bc) / (np.linalg.norm(ac) * np.linalg.norm(bc) + 1e-12))
    max_abs = float(np.max(np.abs(a - b)))
    print(f"  {name:20s} shape={str(ref.shape):16s} cos={cos:.6f} pearson={corr:.6f} max_abs={max_abs:.3e}")
    return cos, corr, max_abs


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure-PyTorch Borzoi oracle comparator")
    ap.add_argument("--hf-dir", required=True, help="Snapshot dir containing config.json & model.safetensors")
    ap.add_argument("--fasta", required=True, help="FASTA file containing input DNA sequence")
    ap.add_argument("--vdna-dir", required=True, help="Directory with vdna .f32 dumps")
    ap.add_argument("--target-length", type=int, default=-1)
    ap.add_argument("--min-cos", type=float, default=0.999)
    args = ap.parse_args()

    src = Path(args.hf_dir)
    cfg = json.loads((src / "config.json").read_text())
    st_p = src / "model.safetensors"
    sd = load_file(str(st_p)) if st_p.exists() else torch.load(str(src / "pytorch_model.bin"), map_location="cpu", weights_only=True)

    seq_lines = [ln.strip() for ln in Path(args.fasta).read_text().splitlines() if ln.strip() and not ln.startswith(">")]
    seq = "".join(seq_lines)
    print(f"[oracle_borzoi] Running pure-PyTorch FP32 reference on {len(seq)} bp...")
    refs = run_oracle(sd, cfg, seq, args.target_length)

    vdna_dir = Path(args.vdna_dir)
    ok = True
    checked = 0
    for key in [
        "conv_dna",
        "x_unet0",
        "x_unet1",
        "transformer.0",
        "transformer.7",
        "separable1",
        "separable0",
        "final_joined_convs",
        "embeddings",
        "human",
        "mouse",
    ]:
        p = vdna_dir / f"{key}.f32"
        if not p.exists() or key not in refs:
            continue
        got = np.fromfile(str(p), dtype=np.float32).reshape(refs[key].shape)
        cos, _, _ = compare(key, refs[key], got)
        checked += 1
        if cos < args.min_cos:
            ok = False

    if checked == 0:
        raise RuntimeError(f"No .f32 dumps found in {vdna_dir}")
    print(f"[oracle_borzoi] Checked {checked} tensors -> {'PASSED' if ok else 'FAILED'} (min_cos={args.min_cos})")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
