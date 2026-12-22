# `vdna`

Standalone native C++17/CUDA inference and serving engine for genomic foundation models, part of [`vbio-project`](https://github.com/vbio-project) ([`vbio-project/vdna`](https://github.com/vbio-project/vdna)).

## Highlights

- **Zero Python runtime dependency:** Single standalone native C++/CUDA binary (`vdna`) compiled as a multi-architecture fatbin (`sm_80, sm_89, sm_90, sm_120`).
- **Evo 2 (StripedHyena2) Native Engine:** Supports `evo2_1b_base`, `evo2_7b`, `evo2_7b_262k`, `evo2_20b`, and `evo2_40b`:
  - **Prefill (`score`, `embed`):** FP64-accumulated `Evo2RMSNorm` (handles `1e19+` residual streams without overflow), layer-0 exact GeGLU / layers `1+` bilinear `Evo2MLP`, fused `HyenaShortFIR` (`K=3` + de-interleave + `x1*v`), fused `HyenaInnerFIR` (`K=7` SE and shared-memory tiled `K=128` MR), channel-chunked register-accumulated `HyenaLI` (`S=16` modal filter + `cuFFT` causal convolution), linear-interpolated NeoX RoPE + BF16/FP32 online-softmax causal FlashAttention (`dh=128`), and GPU FP32 log-softmax scorer.
  - **Stateful Decode (`generate`, `check-decode`):** Persistent KV + Hyena state cache with zero-shift `K=128` MR ring buffer (`127×` fewer state writes), single-launch fused Hyena-SE/MR/LI decode kernel, 8-warp split-K GQA-safe FlashDecoding, zero-scratch `M=1` FP8-weight GEMV, and full-step CUDA Graph capture (`cudaGraphLaunch`).
  - **Selective FP8 E4M3 & Cross-Arch Surgery:** Native `cuBLASLt` static per-tensor E4M3 GEMMs on `sm_89+` (L40S / H200 / Blackwell) and automatic embedded layer-0 token-table surgery / dequantized E4M3 Tensor Core fallback on `sm_80` (A100).
- **Two-Mode Precision:** Default `--fast` (BF16/FP8 Tensor Cores) and opt-in `--exact` (strict IEEE FP32 `CUBLAS_PEDANTIC_MATH`).
- **Resident Serving (`vdna serve`, `vdna-serve`):** CUDA VMM virtualized non-relocating arena (`2 MiB` physical pages, live `trim_physical()`), JSON-over-stdio worker daemon, and zero-dependency Python HTTP/1.1 server & SDK (`vdna.serve`, `vdna.client`).

See [docs/ARCHITECTURE_BLUEPRINT.md](docs/ARCHITECTURE_BLUEPRINT.md) for the full design specification.

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Run native CUDA kernel unit tests
./build/vdna-test-kernels
```

## Quick Start

```bash
# 1. Pack an Evo 2 checkpoint into a self-describing CUDW v2 file
python3 scripts/pack_evo2.py --model evo2_1b_base --out weights/evo2_1b_base.cudw

# 2. Inspect packed checkpoint metadata
./build/vdna info --weights weights/evo2_1b_base.cudw

# 3. Score DNA sequences (official Evo 2 correctness gate)
./build/vdna score --weights weights/evo2_1b_base.cudw \
  --prompts-csv fixtures/evo2_prompts.csv --expected-loss 0.501953125

# 4. Extract layer embeddings (vortex-compatible layer names)
./build/vdna embed --weights weights/evo2_1b_base.cudw \
  --seq ACGTACGT --layer blocks.24 --layer norm --out-dir ./emb_out

# 5. Autoregressive DNA generation (with CUDA Graph decode)
./build/vdna generate --weights weights/evo2_1b_base.cudw \
  --prompt ACGTACGTACGT --n-tokens 256 --temperature 0.8 --top-k 4 --seed 42

# 6. Verify prefill-vs-decode numerical equivalence
./build/vdna check-decode --weights weights/evo2_1b_base.cudw \
  --prompts-csv fixtures/evo2_prompts.csv --prefill-len 160 --decode-steps 32

# 7. Resident JSON-over-stdio daemon or HTTP/1.1 server
./build/vdna serve --weights weights/evo2_1b_base.cudw
vdna-serve --weights weights/evo2_1b_base.cudw --host 127.0.0.1 --port 8080
```
