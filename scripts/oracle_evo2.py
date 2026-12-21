#!/usr/bin/env python3
"""Standalone pure-PyTorch StripedHyena2 (Evo 2) oracle verifier (zero vLLM dependency).

Loads a converted HF checkpoint (`config.json` + `model.safetensors` + optional
`surgery/tensors.safetensors`), runs the exact Evo 2 forward pass, and optionally
compares per-layer activations and `prompts.csv` scores directly against `vdna`.
"""

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file


def evo2_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    h = x.shape[-1]
    xf = x.float()
    denom = xf.norm(2, dim=-1, keepdim=True) * (h ** -0.5) + eps
    y = (xf / denom) * weight.float()
    return y.to(x.dtype)


def apply_neox_rope(x: torch.Tensor, theta: float, scale: float) -> torch.Tensor:
    # x: [nH, L, dh]
    _, L, dh = x.shape
    half = dh // 2
    t = torch.arange(L, device=x.device, dtype=torch.float64) / scale
    j = torch.arange(half, device=x.device, dtype=torch.float64)
    inv_freq = theta ** (-2.0 * j / dh)
    ang = t[:, None] * inv_freq[None, :]
    c = torch.cos(ang).float()[None, :, :]
    s = torch.sin(ang).float()[None, :, :]
    xf = x.float()
    x0, x1 = xf[..., :half], xf[..., half:]
    out = torch.cat([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1)
    return out.to(x.dtype)


def causal_depthwise_conv1d(u: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    # u: [L, C], w: [C, K] (cross-correlation order)
    L, C = u.shape
    K = w.shape[-1]
    uf = u.transpose(0, 1).float().unsqueeze(0)  # [1, C, L]
    wf = w.float().unsqueeze(1)                  # [C, 1, K]
    uf_pad = F.pad(uf, (K - 1, 0))
    y = F.conv1d(uf_pad, wf, groups=C)[0].transpose(0, 1)
    return y.to(u.dtype)


def hyena_li_fft(u: torch.Tensor, residues: torch.Tensor, log_poles: torch.Tensor) -> torch.Tensor:
    # u: [L, H], residues/log_poles: [H, S] fp32
    L, H = u.shape
    S = residues.shape[1]
    t = torch.arange(L, device=u.device, dtype=torch.float32)
    h = torch.zeros(H, L, device=u.device, dtype=torch.float32)
    for s in range(S):
        h += residues[:, s:s + 1] * torch.exp(log_poles[:, s:s + 1] * t[None, :])
    n = 2 * L
    seq = u.float().transpose(0, 1)
    y = torch.fft.irfft(
        torch.fft.rfft(seq, n=n) * (torch.fft.rfft(h, n=n) / n),
        n=n, norm="forward"
    )[..., :L]
    return y.transpose(0, 1).to(u.dtype)


@torch.no_grad()
def forward_evo2(cfg: dict, weights: dict, token_ids: list[int],
                 device: str = "cuda", dtype: torch.dtype = torch.bfloat16,
                 capture_layers: set[str] | None = None) -> tuple[torch.Tensor, dict]:
    capture_layers = capture_layers or set()
    caps = {}
    H = cfg["hidden_size"]
    n_layers = cfg["num_hidden_layers"]
    nH = cfg["num_attention_heads"]
    dh = H // nH
    eps = float(cfg["rms_norm_eps"])
    theta = float(cfg["rope_theta"])
    rope_scale = float((cfg.get("rope_scaling") or {}).get("factor", 1.0))

    attn_set = set(cfg["attn_layer_idxs"])
    hcs_set = set(cfg["hcs_layer_idxs"])
    hcm_set = set(cfg["hcm_layer_idxs"])
    hcl_set = set(cfg["hcl_layer_idxs"])

    tok = torch.tensor(token_ids, dtype=torch.long, device=device)
    emb_w = weights["model.embed_tokens.weight"].to(device=device, dtype=dtype)
    x = emb_w[tok]
    if "embedding_layer" in capture_layers:
        caps["embedding_layer"] = x.float().cpu().numpy()

    for i in range(n_layers):
        p = f"model.layers.{i}."
        blk = f"blocks.{i}"
        pre = evo2_rms_norm(x, weights[p + "pre_norm.weight"].to(device=device, dtype=dtype), eps)
        if f"{blk}.pre_norm" in capture_layers:
            caps[f"{blk}.pre_norm"] = pre.float().cpu().numpy()

        if i in attn_set:
            wqkv = weights[p + "mixer.qkv_proj.weight"].to(device=device, dtype=dtype)
            qkv = F.linear(pre, wqkv)
            q, k, v = qkv.split([H, H, H], dim=-1)
            q = q.view(-1, nH, dh).transpose(0, 1)  # [nH, L, dh]
            k = k.view(-1, nH, dh).transpose(0, 1)
            v = v.view(-1, nH, dh).transpose(0, 1)
            q = apply_neox_rope(q, theta, rope_scale)
            k = apply_neox_rope(k, theta, rope_scale)
            ctx = F.scaled_dot_product_attention(
                q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), is_causal=True
            )[0].transpose(0, 1).contiguous().view(-1, H)
            wo = weights[p + "mixer.o_proj.weight"].to(device=device, dtype=dtype)
            bo = weights.get(p + "mixer.o_proj.bias")
            bo = bo.to(device=device, dtype=dtype) if bo is not None else None
            m = F.linear(ctx, wo, bo)
        else:
            tt_key = p + "mixer.in_proj_token_table"
            if tt_key in weights:
                z = weights[tt_key].to(device=device, dtype=dtype)[tok]
            else:
                wip = weights[p + "mixer.in_proj.weight"]
                if wip.dtype == torch.float8_e4m3fn:
                    sw = weights[p + "mixer.in_proj.weight_scale"].float().to(device)
                    wip = (wip.to(device).float() * sw).to(dtype)
                else:
                    wip = wip.to(device=device, dtype=dtype)
                z = F.linear(pre, wip)
            if f"{blk}.projections" in capture_layers:
                caps[f"{blk}.projections"] = z.float().cpu().numpy()

            sf = weights.get(p + "mixer.short_filter.weight", weights.get(p + "mixer.short_filter"))
            sf = sf.squeeze(1).to(device=device, dtype=dtype)
            zf = causal_depthwise_conv1d(z, sf)
            x2, x1, v = zf[:, 0::3], zf[:, 1::3], zf[:, 2::3]
            u = x1 * v

            if i in hcl_set:
                res = weights[p + "mixer.residues"].float().to(device)
                lp = weights[p + "mixer.log_poles"].float().squeeze(-1).to(device)
                y = hyena_li_fft(u, res, lp)
                D = weights[p + "mixer.D"].to(device=device, dtype=dtype)
                y = y + D * u
            else:
                cw = weights.get(p + "mixer.conv.weight", weights.get(p + "mixer.conv"))
                cw = cw.squeeze(1).to(device=device, dtype=dtype)
                y = causal_depthwise_conv1d(u, cw)
                if p + "mixer.D" in weights:
                    D = weights[p + "mixer.D"].to(device=device, dtype=dtype)
                    y = y + D * u
            g = x2 * y
            if f"{blk}.filter" in capture_layers:
                caps[f"{blk}.filter"] = g.float().cpu().numpy()

            wout = weights[p + "mixer.out_proj.weight"].to(device=device, dtype=dtype)
            bout = weights[p + "mixer.out_proj.bias"].to(device=device, dtype=dtype)
            m = F.linear(g, wout, bout)

        x = x + m
        post = evo2_rms_norm(x, weights[p + "post_norm.weight"].to(device=device, dtype=dtype), eps)
        z1 = F.linear(post, weights[p + "mlp.l1.weight"].to(device=device, dtype=dtype))
        z2 = F.linear(post, weights[p + "mlp.l2.weight"].to(device=device, dtype=dtype))
        if i == 0:
            z1 = F.gelu(z1)
        mlp_out = F.linear(z1 * z2, weights[p + "mlp.l3.weight"].to(device=device, dtype=dtype))
        x = x + mlp_out
        if blk in capture_layers:
            caps[blk] = x.float().cpu().numpy()

    h_final = evo2_rms_norm(x, weights["model.norm.weight"].to(device=device, dtype=dtype), eps)
    if "norm" in capture_layers:
        caps["norm"] = h_final.float().cpu().numpy()
    logits = F.linear(h_final.float(), emb_w.float())
    return logits, caps


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure-PyTorch Evo 2 oracle & vdna parity checker")
    ap.add_argument("--src", required=True, help="Path to HF converted Evo 2 checkpoint dir")
    ap.add_argument("--prompts-csv", required=True, help="Path to prompts CSV")
    ap.add_argument("--vdna-dump-dir", help="Optional dir with vdna embed .f32 dumps for seq 0")
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    src = Path(args.src)
    cfg = json.loads((src / "config.json").read_text())
    weights = load_file(str(src / "model.safetensors"))
    surg_st = src / "surgery" / "tensors.safetensors"
    if surg_st.exists():
        weights.update(load_file(str(surg_st)))
        print(f"[oracle] Loaded surgery sidecar from {surg_st}")

    with open(args.prompts_csv, encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f)
        next(rows)
        seqs = [r[0] for r in rows if r]

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    losses, accs = [], []
    caps_seq0 = {}
    want_caps = {"blocks.0", "blocks.3", "blocks.24", "norm"} if args.vdna_dump_dir else set()

    for idx, s in enumerate(seqs):
        toks = list(s.encode("utf-8"))
        logits, caps = forward_evo2(
            cfg, weights, toks, device=args.device, dtype=dtype,
            capture_layers=want_caps if idx == 0 else set()
        )
        if idx == 0:
            caps_seq0 = caps
            logits0 = logits.float().cpu().numpy()
        logp = F.log_softmax(logits[:-1].float(), dim=-1)
        tgt = torch.tensor(toks[1:], dtype=torch.long, device=logits.device)
        nll = -logp[torch.arange(len(tgt), device=logits.device), tgt].mean().item()
        acc = (logits[:-1].argmax(dim=-1) == tgt).float().mean().item()
        losses.append(nll)
        accs.append(acc)
        print(f"  Sequence {idx+1} (L={len(toks)}): Loss = {nll:.6f}, Acc = {acc*100:.2f}%")

    print(f"\nOracle Mean Loss: {np.mean(losses):.7f} | Mean Acc: {100*np.mean(accs):.3f}%")

    if args.vdna_dump_dir:
        ddir = Path(args.vdna_dump_dir)
        print(f"\nLayer-by-layer comparison vs vdna dumps in {ddir}:")
        for name, ref in list(caps_seq0.items()) + [("logits", logits0)]:
            p = ddir / f"{name}.f32"
            if not p.exists():
                continue
            got = np.fromfile(p, dtype=np.float32).reshape(ref.shape).astype(np.float64)
            ref64 = ref.astype(np.float64)
            diff = np.abs(got - ref64)
            cos = float(np.dot(got.ravel(), ref64.ravel()) /
                        (np.linalg.norm(got) * np.linalg.norm(ref64) + 1e-12))
            rel = float(np.linalg.norm(got - ref64) / (np.linalg.norm(ref64) + 1e-12))
            print(f"  {name:<14s} shape={str(ref.shape):<14s} cos={cos:.6f} rel_l2={rel:.3e} max_abs={diff.max():.3e}")


if __name__ == "__main__":
    main()
