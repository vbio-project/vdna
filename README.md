# `vdna`

Standalone native C++17/CUDA & Apple Silicon Metal inference and serving engine for genomic foundation models, part of [`vbio-project`](https://github.com/vbio-project) ([`vbio-project/vdna`](https://github.com/vbio-project/vdna)).

## Supported Backends & Model Families

All 4 model families run from a single zero-dependency native binary (`vdna`) sharing identical self-describing CUDW v2 weight slabs and two-mode precision (`--fast` BF16/FP8 Tensor Cores on CUDA or FP16 MPS -> FP32 accum on Apple Silicon Metal; `--exact` strict IEEE FP32):

- **NVIDIA CUDA (`sm_80, sm_89, sm_90, sm_120`):** A100, L40S, H100/H200, Blackwell — CUDA VMM virtualized arenas, Tensor Core FlashAttention-2, native `cuBLASLt` FP8, CUDA-Graph decode, and multi-GPU pool / pipeline parallelism.
- **Apple Silicon Metal (`arm64` macOS — M1/M2/M3/M4):** Runtime-compiled MSL shaders + `MPSMatrixMultiplication` + `Accelerate/vDSP` zero-copy unified-memory FFT (Hyena-LI), max-scaled overflow-free FP32 `Evo2RMSNorm` (`1e38`-safe), row-scaled overflow-safe MPS GEMM, and `MTLMathModeSafe` (`--exact`). Supports `devices`, `info`, `score`, `embed`, `predict`, `generate`, `check-decode`, and `serve` across all 4 models (`Evo 2 1B/7B`, `DNABERT-2`, `Enformer`, `Borzoi`).

- **Evo 2 (`StripedHyena2`: `1B`, `7B`, `20B`, `40B`):**
  - BF16 Tensor Core FlashAttention-2 (`dh=128`, causal/GQA), FP64-accumulated `Evo2RMSNorm` (`1e19+` safe), Hyena-SE/MR/LI, selective FP8 E4M3 `in_proj` (`cuBLASLt` W8A8 on `sm_89+`, embedded layer-0 token-table & 20B layer-23 hybrid surgery), batched `B >= 1` CUDA-Graph decode (`generate`, `generate_batch`), LRU prefix caching, and **native multi-GPU pipeline parallelism (`--devices 0,1,...`)**.
- **DNABERT-2 (`117M`):**
  - Zero-dependency embedded C++ BPE tokenizer (`4,096` vocab), BF16 Tensor Core ALiBi FlashAttention-2, GeGLU MLP, pooled sequence embeddings (`mean` / `cls`) and MLM logits.
- **Enformer (`196,608 bp`):**
  - Single-GEMM Tensor Core `K=15` stem, offline FP64-folded BatchNorm + fused `QuickGELU`, zero-`im2col` 5-slice Tensor Core `Conv1D (K=5)` tower (`FP32` tap accumulation), 2× `AttentionPool`, batched TC `RelPos` Transformer (`d_qk=64, d_v=192`), and `human (5313)` / `mouse (1643)` Softplus track heads.
- **Borzoi (`524,288 bp` U-Net):**
  - Single-GEMM TC `conv_dna`, 5-block `res_tower` + `unet1` (`K=5`, `BN eps=1e-3`, `GELU tanh`), 8-layer `RelPos` Transformer (`L=4,096`, central-mask basis), 2-stage U-Net decoder (`32 bp` resolution, `horizontal_conv` + 2× upsample + separable DW/PW), and `human (7611)` Softplus track head.

## Multi-GPU Support (All Models)

- **Native GPU discovery:** `vdna devices [--json]`
- **Multi-GPU resident HTTP/1.1 server:** `vdna-serve --weights <model.cudw> --gpus auto` spawns 1 pinned native worker per GPU with least-loaded scheduling, Evo 2 prefix-aware routing, coordinated `/v1/stats` & `/v1/trim`, and parallel batch endpoints (`/v1/score_batch`, `/v1/embed_batch`, `/v1/predict_batch`, `/v1/generate_batch`).
- **Multi-GPU CLI batch runner:** `vdna-batch {score|embed|predict|generate} --weights <model.cudw> --fasta seqs.fa --gpus auto --out out.jsonl`
- **Native multi-GPU pipeline parallelism (Evo 2):** `vdna {score|generate|check-decode} --weights evo2_20b.cudw --devices 0,1` shards layers across GPUs via `WeightSlab::load_filtered` + P2P `cudaMemcpyPeerAsync` with per-stage CUDA Graph decode.

## Build

CMake automatically selects **CUDA** on Linux and **Metal + MPS + Accelerate** on macOS (`arm64`):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Quick Start

```bash
# Discover visible CUDA GPUs
./build/vdna devices

# Pack any supported model into self-describing CUDW v2
python3 scripts/pack_evo2.py --model evo2_1b_base --out weights/evo2_1b_base.cudw
python3 scripts/pack_dnabert2.py --out weights/dnabert2_117m.cudw
python3 scripts/pack_enformer.py --out weights/enformer.cudw
python3 scripts/pack_borzoi.py --out weights/borzoi_rep0.cudw

# Inspect metadata
./build/vdna info --weights weights/enformer.cudw

# Evo 2 scoring, generation, and multi-GPU pipeline parallelism
./build/vdna score --weights weights/evo2_1b_base.cudw \
  --prompts-csv fixtures/evo2_prompts.csv --expected-loss 0.501953125
./build/vdna score --weights weights/evo2_20b.cudw \
  --prompts-csv fixtures/evo2_prompts.csv --devices 0,1
./build/vdna generate --weights weights/evo2_1b_base.cudw \
  --prompt ACGTACGTACGT --n-tokens 256 --batch-size 4 --seed 42

# Enformer / Borzoi track prediction & DNABERT-2 embeddings
./build/vdna predict --weights weights/enformer.cudw --fasta region_196k.fa --head human --out-dir ./out
./build/vdna predict --weights weights/borzoi_rep0.cudw --fasta region_524k.fa --head human --out-dir ./out
./build/vdna embed --weights weights/dnabert2_117m.cudw --seq ACGTACGT --out-dir ./out

# Multi-GPU resident HTTP/1.1 server & CLI batch runner (all 4 models)
vdna-serve --weights weights/enformer.cudw --gpus auto --host 127.0.0.1 --port 8080
vdna-batch predict --weights weights/borzoi_rep0.cudw --fasta regions.fa --gpus auto --out preds.jsonl
```

See [docs/ARCHITECTURE_BLUEPRINT.md](docs/ARCHITECTURE_BLUEPRINT.md) for the full design specification, [docs/VERIFICATION_AND_BENCHMARK_PROTOCOL.md](docs/VERIFICATION_AND_BENCHMARK_PROTOCOL.md) for the pre-release parity, hardening, and paired GPU benchmark protocol, and [benchmarks/README.md](benchmarks/README.md) for the exact metric-to-code benchmark guide.

## License

`vdna` is licensed under the Apache License, Version 2.0 ([LICENSE](LICENSE)). Upstream model weights are never bundled in this repository and remain governed by their original authors' licenses (see [NOTICE](NOTICE)).
