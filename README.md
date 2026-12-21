# `vdna`

Standalone native C++20/CUDA inference and serving engine for genomic foundation models, part of [`vbio-project`](https://github.com/vbio-project).

## Highlights

- **Zero Python runtime dependency:** Single native C++/CUDA binary (`vdna`) compiled as a multi-architecture fatbin (`sm_80, sm_89, sm_90, sm_120`).
- **Evo 2 (StripedHyena2) Native Engine:** Supports `evo2_1b_base`, `evo2_7b`, `evo2_7b_262k`, `evo2_20b`, and `evo2_40b` with:
  - Fused `Evo2RMSNorm` (+ residual add), layer-0 GeGLU / layers `1+` bilinear MLP.
  - Fused Hyena-SE (`K=7`), Hyena-MR (`K=128`), and Hyena-LI (`S=16` register-accumulated modal filter + `cuFFT` causal convolution).
  - Causal FlashAttention with linear-interpolated NeoX RoPE.
  - Selective static FP8 E4M3 `cuBLASLt` GEMMs on `sm_89+` (L40S / H200 / Blackwell) and automatic Hopper-emulated layer-0 token-table surgery on `sm_80` (A100).
- **Two-Mode Precision:** Default `--fast` (BF16/FP8 Tensor Cores) and opt-in `--exact` (IEEE FP32 + exact FP8 contract).
- **CUDA VMM Arena:** Virtualized non-relocating GPU scratch memory (`2 MiB` physical pages, zero `libcuda.so` link dependency).

See [docs/ARCHITECTURE_BLUEPRINT.md](docs/ARCHITECTURE_BLUEPRINT.md) for the full design specification.

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Quick Start

```bash
# Pack an Evo 2 checkpoint into a self-describing .cudw file
python3 scripts/pack_evo2.py --src /path/to/evo2_1b_base_hf --out evo2_1b_base.cudw

# Inspect packed checkpoint metadata
./build/vdna info --weights evo2_1b_base.cudw

# Score DNA sequences (including official Evo 2 correctness gate)
./build/vdna score --weights evo2_1b_base.cudw --prompts-csv fixtures/evo2_prompts.csv

# Extract layer embeddings
./build/vdna embed --weights evo2_1b_base.cudw --seq ACGTACGT --layer blocks.24.mlp.l3 --out emb.bin
```
