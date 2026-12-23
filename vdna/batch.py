"""Multi-GPU CLI batch runner for all vdna models (Evo 2, DNABERT-2, Enformer, Borzoi).

Usage:
  vdna-batch score    --weights evo2_7b.cudw --fasta seqs.fa --gpus auto --out scores.jsonl
  vdna-batch embed    --weights dnabert2_117m.cudw --fasta seqs.fa --gpus auto --out embs.jsonl
  vdna-batch predict  --weights enformer.cudw --fasta regions.fa --head human --tracks 0,100 --gpus auto --out preds.jsonl
  vdna-batch generate --weights evo2_1b_base.cudw --fasta prompts.fa --n-tokens 256 --gpus auto --out gen.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from .pool import VDnaWorkerPool


def read_fasta(path: Path) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    name = ""
    parts: list[str] = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if parts:
                records.append((name or f"seq_{len(records)}", "".join(parts)))
                parts = []
            name = line[1:].strip()
        else:
            parts.append(line)
    if parts:
        records.append((name or f"seq_{len(records)}", "".join(parts)))
    return records


def read_prompts_csv(path: Path) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    with path.open(newline="") as f:
        for i, row in enumerate(csv.reader(f)):
            if i == 0 or not row or not row[0].strip():
                continue
            records.append((f"row_{i}", row[0].strip()))
    return records


def load_inputs(fasta: str | None, prompts_csv: str | None) -> list[tuple[str, str]]:
    if fasta:
        recs = read_fasta(Path(fasta))
    elif prompts_csv:
        recs = read_prompts_csv(Path(prompts_csv))
    else:
        raise ValueError("Provide --fasta or --prompts-csv")
    if not recs:
        raise ValueError("No input sequences found")
    return recs


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Multi-GPU batch CLI runner for all vdna models")
    ap.add_argument("cmd", choices=["score", "embed", "predict", "generate"])
    ap.add_argument("--weights", required=True, help="Path to .cudw weights")
    ap.add_argument("--fasta", default=None, help="Input FASTA file")
    ap.add_argument("--prompts-csv", default=None, help="Input CSV file (first column = DNA)")
    ap.add_argument("--gpus", default="auto", help="GPU IDs ('auto' or comma-separated e.g. '0,1,2,3')")
    ap.add_argument("--binary", default=None, help="Path to native vdna binary")
    ap.add_argument("--exact", action="store_true")
    ap.add_argument("--fp8-mode", default="auto", choices=["auto", "native", "surgery", "dequant", "emul"])
    ap.add_argument("--out", default=None, help="Optional JSONL output file")
    # Task-specific flags
    ap.add_argument("--prepend-bos", action="store_true")
    ap.add_argument("--reverse-complement", action="store_true")
    ap.add_argument("--pooling", default="mean", choices=["mean", "cls"])
    ap.add_argument("--head", default="human", choices=["human", "mouse", "both", "none"])
    ap.add_argument("--target-length", type=int, default=-1)
    ap.add_argument("--tracks", default=None, help="Comma-separated track indices for predict")
    ap.add_argument("--n-tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dna-only", action="store_true")
    args = ap.parse_args(argv)

    records = load_inputs(args.fasta, args.prompts_csv)
    names = [r[0] for r in records]
    seqs = [r[1] for r in records]
    tracks = [int(x.strip()) for x in args.tracks.split(",") if x.strip()] if args.tracks else None

    with VDnaWorkerPool(
        args.weights,
        gpus=args.gpus,
        binary=args.binary,
        exact=args.exact,
        fp8_mode=args.fp8_mode,
    ) as pool:
        if args.cmd == "score":
            res = pool.score_batch(
                seqs,
                prepend_bos=args.prepend_bos,
                reverse_complement=args.reverse_complement,
            )
            rows = [{"name": n, **r} for n, r in zip(names, res["results"])]
            print(
                f"[vdna-batch score] n={res['batch_size']} gpus={res['num_gpus']} "
                f"wall={res['wall_ms']:.1f}ms ({res['aggregate_tok_per_sec']:.1f} tok/s)"
            )
        elif args.cmd == "embed":
            res = pool.embed_batch(seqs, pooling=args.pooling)
            rows = [{"name": n, **r} for n, r in zip(names, res["results"])]
            print(
                f"[vdna-batch embed] n={res['batch_size']} gpus={res['num_gpus']} "
                f"wall={res['wall_ms']:.1f}ms ({res['seq_per_sec']:.1f} seq/s)"
            )
        elif args.cmd == "predict":
            res = pool.predict_batch(
                seqs,
                head=args.head,
                target_length=args.target_length,
                tracks=tracks,
            )
            rows = [{"name": n, **r} for n, r in zip(names, res["results"])]
            print(
                f"[vdna-batch predict] n={res['batch_size']} gpus={res['num_gpus']} "
                f"wall={res['wall_ms']:.1f}ms ({res['seq_per_sec']:.2f} seq/s)"
            )
        else:
            res = pool.generate_batch(
                seqs,
                n_tokens=args.n_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                seed=args.seed,
                dna_only=args.dna_only,
            )
            rows = [
                {"name": n, "sequence": s, "mean_logprob": lp}
                for n, s, lp in zip(names, res["sequences"], res["mean_logprobs"])
            ]
            print(
                f"[vdna-batch generate] n={res['batch_size']} gpus={res['num_gpus']} "
                f"wall={res['wall_ms']:.1f}ms ({res['aggregate_tok_per_sec']:.1f} tok/s, graph={res['graph_used']})"
            )

        if args.out:
            write_jsonl(Path(args.out), rows)
            print(f"[vdna-batch] Wrote {len(rows)} records to {args.out}")


if __name__ == "__main__":
    main()
