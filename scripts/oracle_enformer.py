#!/usr/bin/env python3
"""Standalone pure-PyTorch Enformer oracle for verifying `vdna` layer-by-layer parity.

Requires ONLY `torch`, `numpy`, and `huggingface_hub` (no `enformer-pytorch`, `transformers`,
or `einops` dependency). Matches `EleutherAI/enformer-official-rough` exactly in FP32.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def quick_gelu(x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(1.702 * x) * x


def one_hot_dna(seq: str) -> torch.Tensor:
    # Returns [1, 4, L] float32 (A, C, G, T; N -> 0, '.' -> 0.25)
    lut = np.zeros((256, 4), dtype=np.float32)
    lut[ord("A")] = lut[ord("a")] = [1.0, 0.0, 0.0, 0.0]
    lut[ord("C")] = lut[ord("c")] = [0.0, 1.0, 0.0, 0.0]
    lut[ord("G")] = lut[ord("g")] = [0.0, 0.0, 1.0, 0.0]
    lut[ord("T")] = lut[ord("t")] = [0.0, 0.0, 0.0, 1.0]
    lut[ord(".")] = [0.25, 0.25, 0.25, 0.25]
    idx = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    oh = lut[idx]  # [L, 4]
    return torch.from_numpy(oh.T.copy()).unsqueeze(0)  # [1, 4, L]


def bn1d_eval(x: torch.Tensor, sd: dict[str, torch.Tensor], prefix: str, eps: float = 1e-5) -> torch.Tensor:
    return F.batch_norm(
        x,
        sd[f"{prefix}.running_mean"],
        sd[f"{prefix}.running_var"],
        sd[f"{prefix}.weight"],
        sd[f"{prefix}.bias"],
        training=False,
        eps=eps,
    )


def conv_block(x: torch.Tensor, sd: dict[str, torch.Tensor], prefix: str, kernel_size: int) -> torch.Tensor:
    h = quick_gelu(bn1d_eval(x, sd, f"{prefix}.0"))
    return F.conv1d(h, sd[f"{prefix}.2.weight"], sd[f"{prefix}.2.bias"], padding=kernel_size // 2)


def attn_pool_2x(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    # x: [B, C, L], w: [C, C, 1, 1]
    b, c, n = x.shape
    rem = n % 2
    if rem:
        x = F.pad(x, (0, 1), value=0.0)
        mask = torch.zeros((b, 1, n), dtype=torch.bool, device=x.device)
        mask = F.pad(mask, (0, 1), value=True).reshape(b, 1, -1, 2)
    x4 = x.reshape(b, c, -1, 2)
    logits = F.conv2d(x4, w)
    if rem:
        logits = logits.masked_fill(mask, -torch.finfo(logits.dtype).max)
    attn = logits.softmax(dim=-1)
    return (x4 * attn).sum(dim=-1)


def get_positional_embed(seq_len: int, feature_size: int, tf_gammas: torch.Tensor | None) -> torch.Tensor:
    distances = torch.arange(-seq_len + 1, seq_len, dtype=torch.float32)
    nb = feature_size // 6

    max_range = math.log(seq_len) / math.log(2.0)
    half_life = (2.0 ** torch.linspace(3.0, max_range, nb))[None, :]
    exp_feat = torch.exp(-math.log(2.0) / half_life * distances.abs()[:, None])

    center_widths = (2.0 ** torch.arange(1, nb + 1, dtype=torch.float32)) - 1.0
    mask_feat = (center_widths[None, :] > distances.abs()[:, None]).float()

    if tf_gammas is not None and tf_gammas.shape == (2 * seq_len - 1, nb):
        gamma_feat = tf_gammas.float()
    else:
        stddev = seq_len / (2.0 * nb)
        start_mean = seq_len / nb
        mean = torch.linspace(start_mean, seq_len, nb)[None, :]
        conc = (mean / stddev) ** 2
        rate = mean / (stddev**2)
        x = distances.abs()[:, None]
        log_u = (conc - 1.0) * torch.log(x.clamp(min=1e-30)) - rate * x
        log_z = torch.lgamma(conc) - conc * torch.log(rate)
        p = torch.where(x > 0, torch.exp(log_u - log_z), torch.zeros_like(x)) + 1e-8
        gamma_feat = p / torch.amax(p, dim=0, keepdim=True)

    sym = torch.cat([exp_feat, mask_feat, gamma_feat], dim=-1)
    asym = torch.sign(distances)[:, None] * sym
    return torch.cat([sym, asym], dim=-1)  # [2*L - 1, feature_size]


def relative_shift(x: torch.Tensor) -> torch.Tensor:
    to_pad = torch.zeros_like(x[..., :1])
    x = torch.cat((to_pad, x), dim=-1)
    _, h, t1, t2 = x.shape
    x = x.reshape(-1, h, t2, t1)
    x = x[:, :, 1:, :]
    x = x.reshape(-1, h, t1, t2 - 1)
    return x[..., : ((t2 + 1) // 2)]


@torch.no_grad()
def run_oracle(
    sd: dict[str, torch.Tensor],
    cfg: dict,
    seq: str,
    target_length: int,
    tf_gammas: torch.Tensor | None,
) -> dict[str, np.ndarray]:
    dim = int(cfg.get("dim", 1536))
    depth = int(cfg.get("depth", 11))
    heads = int(cfg.get("heads", 8))
    d_qk = int(cfg.get("attn_dim_key", 64))
    d_v = dim // heads
    num_down = int(cfg.get("num_downsamples", 7))
    captures: dict[str, np.ndarray] = {}

    # 1. Stem
    x = one_hot_dna(seq)  # [1, 4, L_bp]
    x = F.conv1d(x, sd["stem.0.weight"], sd["stem.0.bias"], padding=7)
    captures["stem.0"] = x[0].transpose(0, 1).contiguous().numpy()
    x = x + conv_block(x, sd, "stem.1.fn", kernel_size=1)
    captures["stem.1"] = x[0].transpose(0, 1).contiguous().numpy()
    x = attn_pool_2x(x, sd["stem.2.to_attn_logits.weight"])
    captures["stem"] = x[0].transpose(0, 1).contiguous().numpy()

    # 2. Conv tower
    for b in range(num_down - 1):
        p = f"conv_tower.{b}."
        x = conv_block(x, sd, f"{p}0", kernel_size=5)
        x = x + conv_block(x, sd, f"{p}1.fn", kernel_size=1)
        x = attn_pool_2x(x, sd[f"{p}2.to_attn_logits.weight"])
        captures[f"conv_tower.{b}"] = x[0].transpose(0, 1).contiguous().numpy()

    # [1, D, L] -> [1, L, D]
    x = x.transpose(1, 2).contiguous()
    L = x.shape[1]
    positions = get_positional_embed(L, d_v, tf_gammas)  # [2*L - 1, 192]
    scale = d_qk**-0.5

    # 3. Transformer
    for l in range(depth):
        p = f"transformer.{l}."
        # Attention
        h = F.layer_norm(x, (dim,), sd[f"{p}0.fn.0.weight"], sd[f"{p}0.fn.0.bias"], eps=1e-5)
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

        # MLP
        h = F.layer_norm(x, (dim,), sd[f"{p}1.fn.0.weight"], sd[f"{p}1.fn.0.bias"], eps=1e-5)
        h = F.relu(F.linear(h, sd[f"{p}1.fn.1.weight"], sd[f"{p}1.fn.1.bias"]))
        x = x + F.linear(h, sd[f"{p}1.fn.4.weight"], sd[f"{p}1.fn.4.bias"])
        captures[f"transformer.{l}"] = x[0].contiguous().numpy()

    # 4. TargetLengthCrop
    tlen = target_length if target_length >= 0 else (int(cfg.get("target_length", 896)) if L >= int(cfg.get("target_length", 896)) else L)
    if tlen < L:
        trim = (tlen - L) // 2
        x = x[:, -trim:trim]

    # 5. Final pointwise
    x_c = x.transpose(1, 2).contiguous()
    x_c = conv_block(x_c, sd, "final_pointwise.1", kernel_size=1)
    emb = quick_gelu(x_c.transpose(1, 2).contiguous())
    captures["final_pointwise"] = emb[0].numpy()
    captures["embeddings"] = emb[0].numpy()

    # 6. Species heads
    human = F.softplus(F.linear(emb, sd["_heads.human.0.weight"], sd["_heads.human.0.bias"]))
    mouse = F.softplus(F.linear(emb, sd["_heads.mouse.0.weight"], sd["_heads.mouse.0.bias"]))
    captures["human"] = human[0].numpy()
    captures["mouse"] = mouse[0].numpy()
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
    ap = argparse.ArgumentParser(description="Pure-PyTorch Enformer oracle comparator")
    ap.add_argument("--hf-dir", required=True, help="Snapshot dir containing config.json & pytorch_model.bin")
    ap.add_argument("--fasta", required=True, help="FASTA file containing input DNA sequence")
    ap.add_argument("--vdna-dir", required=True, help="Directory with vdna .f32 layer/head dumps")
    ap.add_argument("--tf-gammas", default=None, help="Optional tf_gammas.pt path")
    ap.add_argument("--target-length", type=int, default=-1)
    ap.add_argument("--min-cos", type=float, default=0.999)
    args = ap.parse_args()

    src = Path(args.hf_dir)
    cfg = json.loads((src / "config.json").read_text())
    sd = torch.load(str(src / "pytorch_model.bin"), map_location="cpu", weights_only=True)
    tf_g = torch.load(args.tf_gammas, map_location="cpu", weights_only=True) if args.tf_gammas else None

    seq_lines = [ln.strip() for ln in Path(args.fasta).read_text().splitlines() if ln.strip() and not ln.startswith(">")]
    seq = "".join(seq_lines)
    print(f"[oracle_enformer] Running pure-PyTorch FP32 reference on {len(seq)} bp...")
    refs = run_oracle(sd, cfg, seq, args.target_length, tf_g)

    vdna_dir = Path(args.vdna_dir)
    ok = True
    checked = 0
    for key in [
        "stem",
        "conv_tower.0",
        "conv_tower.5",
        "transformer.0",
        "transformer.10",
        "final_pointwise",
        "embeddings",
        "human",
        "mouse",
    ]:
        p = vdna_dir / f"{key}.f32"
        if not p.exists():
            continue
        got = np.fromfile(str(p), dtype=np.float32).reshape(refs[key].shape)
        cos, _, _ = compare(key, refs[key], got)
        checked += 1
        if cos < args.min_cos:
            ok = False

    if checked == 0:
        raise RuntimeError(f"No .f32 dumps found in {vdna_dir}")
    print(f"[oracle_enformer] Checked {checked} tensors -> {'PASSED' if ok else 'FAILED'} (min_cos={args.min_cos})")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
