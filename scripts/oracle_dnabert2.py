#!/usr/bin/env python3
"""Standalone pure-PyTorch DNABERT-2 oracle verifier (zero transformers/triton dependency).

Loads config.json + tokenizer.json + pytorch_model.bin directly, runs exact DNABERT-2
forward math (BPE + ALiBi + Post-LN GEGLU + MLM head), and compares layer-by-layer
activations and MLM logits against `vdna embed --out-dir` dumps.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def alibi_slopes(n_heads: int) -> torch.Tensor:
    def p2(n: int) -> list[float]:
        start = 2.0 ** (-(2.0 ** -(math.log2(n) - 3.0)))
        return [start * (start ** i) for i in range(n)]

    if math.log2(n_heads).is_integer():
        return torch.tensor(p2(n_heads), dtype=torch.float32)
    closest = 2 ** math.floor(math.log2(n_heads))
    a = p2(closest)
    b = p2(2 * closest)[0::2][: n_heads - closest]
    return torch.tensor(a + b, dtype=torch.float32)


def bpe_encode(text: str, tok_json: dict) -> list[int]:
    vocab = tok_json["model"]["vocab"]
    raw_merges = tok_json["model"]["merges"]
    merges = {
        (m if isinstance(m, str) else f"{m[0]} {m[1]}"): rank
        for rank, m in enumerate(raw_merges)
    }
    ids = [vocab["[CLS]"]]
    for word in text.split():
        syms = list(word)
        while len(syms) >= 2:
            best_rank = 10**9
            best_pair = None
            for k in range(len(syms) - 1):
                p = f"{syms[k]} {syms[k + 1]}"
                r = merges.get(p)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = (syms[k], syms[k + 1])
            if best_pair is None:
                break
            nxt = []
            k = 0
            while k < len(syms):
                if k + 1 < len(syms) and syms[k] == best_pair[0] and syms[k + 1] == best_pair[1]:
                    nxt.append(best_pair[0] + best_pair[1])
                    k += 2
                else:
                    nxt.append(syms[k])
                    k += 1
            syms = nxt
        for s in syms:
            ids.append(vocab.get(s, vocab["[UNK]"]))
    ids.append(vocab["[SEP]"])
    return ids


@torch.no_grad()
def forward_dnabert2(cfg: dict, sd: dict, token_ids: list[int],
                     capture: set[str]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    H = cfg["hidden_size"]
    nH = cfg["num_attention_heads"]
    dh = H // nH
    D_mlp = cfg["intermediate_size"]
    eps = float(cfg["layer_norm_eps"])
    L = len(token_ids)

    tok = torch.tensor(token_ids, dtype=torch.long)
    x = sd["bert.embeddings.word_embeddings.weight"].float()[tok]
    x = x + sd["bert.embeddings.token_type_embeddings.weight"].float()[0]
    x = F.layer_norm(
        x, (H,),
        sd["bert.embeddings.LayerNorm.weight"].float(),
        sd["bert.embeddings.LayerNorm.bias"].float(),
        eps,
    )
    caps = {}
    if "embeddings" in capture:
        caps["embeddings"] = x.numpy()

    pos = torch.arange(L)
    dist = torch.abs(pos[:, None] - pos[None, :]).float()  # [L, L]
    slopes = alibi_slopes(nH)
    alibi = -slopes[:, None, None] * dist[None, :, :]  # [nH, L, L]
    scale = 1.0 / math.sqrt(dh)

    for i in range(cfg["num_hidden_layers"]):
        p = f"bert.encoder.layer.{i}."
        qkv = F.linear(x, sd[p + "attention.self.Wqkv.weight"].float(), sd[p + "attention.self.Wqkv.bias"].float())
        q, k, v = qkv.split([H, H, H], dim=-1)
        q = q.view(L, nH, dh).transpose(0, 1)  # [nH, L, dh]
        k = k.view(L, nH, dh).transpose(0, 1)
        v = v.view(L, nH, dh).transpose(0, 1)

        scores = torch.matmul(q, k.transpose(-2, -1)) * scale + alibi
        probs = F.softmax(scores, dim=-1)
        ctx = torch.matmul(probs, v).transpose(0, 1).contiguous().view(L, H)
        attn_out = F.linear(ctx, sd[p + "attention.output.dense.weight"].float(), sd[p + "attention.output.dense.bias"].float())
        x = F.layer_norm(
            attn_out + x, (H,),
            sd[p + "attention.output.LayerNorm.weight"].float(),
            sd[p + "attention.output.LayerNorm.bias"].float(),
            eps,
        )

        gb = F.linear(x, sd[p + "mlp.gated_layers.weight"].float())
        g = F.gelu(gb[:, :D_mlp], approximate="none") * gb[:, D_mlp:]
        mlp_out = F.linear(g, sd[p + "mlp.wo.weight"].float(), sd[p + "mlp.wo.bias"].float())
        x = F.layer_norm(
            mlp_out + x, (H,),
            sd[p + "mlp.layernorm.weight"].float(),
            sd[p + "mlp.layernorm.bias"].float(),
            eps,
        )
        if f"layer.{i}" in capture:
            caps[f"layer.{i}"] = x.numpy()

    if "last_hidden" in capture:
        caps["last_hidden"] = x.numpy()

    t = F.linear(x, sd["cls.predictions.transform.dense.weight"].float(), sd["cls.predictions.transform.dense.bias"].float())
    t = F.gelu(t, approximate="none")
    t = F.layer_norm(
        t, (H,),
        sd["cls.predictions.transform.LayerNorm.weight"].float(),
        sd["cls.predictions.transform.LayerNorm.bias"].float(),
        eps,
    )
    logits = F.linear(t, sd["cls.predictions.decoder.weight"].float(), sd["cls.predictions.decoder.bias"].float())
    return caps, logits.numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure-PyTorch DNABERT-2 oracle & vdna parity checker")
    ap.add_argument("--src", required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--vdna-dump-dir", required=True)
    args = ap.parse_args()

    src = Path(args.src)
    cfg = json.loads((src / "config.json").read_text())
    tok = json.loads((src / "tokenizer.json").read_text())
    sd = torch.load(str(src / "pytorch_model.bin"), map_location="cpu", weights_only=True)

    token_ids = bpe_encode(args.seq, tok)
    print(f"[oracle_dnabert2] BPE encoded {len(args.seq)} bp -> {len(token_ids)} tokens")
    want = {"embeddings", "layer.0", "layer.5", "layer.11", "last_hidden"}
    caps, logits = forward_dnabert2(cfg, sd, token_ids, want)

    ddir = Path(args.vdna_dump_dir)
    all_ok = True
    for name, ref in list(caps.items()) + [("logits", logits)]:
        p = ddir / f"{name}.f32"
        if not p.exists():
            continue
        got = np.fromfile(p, dtype=np.float32).reshape(ref.shape).astype(np.float64)
        ref64 = ref.astype(np.float64)
        cos = float(np.dot(got.ravel(), ref64.ravel()) / (np.linalg.norm(got) * np.linalg.norm(ref64) + 1e-12))
        rel = float(np.linalg.norm(got - ref64) / (np.linalg.norm(ref64) + 1e-12))
        max_abs = float(np.abs(got - ref64).max())
        ok = cos > 0.999
        all_ok = all_ok and ok
        print(f"  {name:<14s} shape={str(ref.shape):<14s} cos={cos:.6f} rel_l2={rel:.3e} max_abs={max_abs:.3e} {'PASS' if ok else 'FAIL'}")

    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
