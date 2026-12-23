# `vdna` Benchmarks & Parity Harness — Technical Guide

This directory contains the reproducible parity, performance, soak, and multi-GPU scaling harness for `vdna`. Every published metric is designed to be **non-strawman**, **reproducible on a single command**, and **traceable to an immutable JSON provenance manifest + 1 Hz NVML telemetry CSV**.

---

## 1. File Map: What Each File Measures & Implements

| File | Purpose | Key Functions / Classes |
| --- | --- | --- |
| `benchmarks/common.py` | Shared provenance fingerprinting, 1 Hz NVML polling, exact FP64 statistics, and deterministic genomic locus + SNV generators | `collect_provenance()`, `NvmlPoller`, `latency_stats()`, `tensor_parity()`, `per_track_pearson()`, `generate_realistic_loci()`, `make_snv_pair()` |
| `benchmarks/parity_suite.py` | **Gate 1 — Biological & Downstream Parity** (`--fast` & `--exact` vs. standalone FP32 PyTorch oracles, including SNV `alt - ref` variant effects) | `run_dnabert2_parity()`, `run_track_model_parity()`, `run_evo2_parity()` |
| `benchmarks/bench_paired_gpu.py` | **Gate 3 — Paired Same-GPU Performance, Per-Step Breakdown, Soak, & Multi-GPU Scaling** | `bench_dnabert2()`, `bench_track_model()`, `bench_evo2()`, `bench_soak()`, `bench_multigpu()` |
| `tests/test_hardening.py` | **Gate 4 — Adversarial & Edge-Case Hardening** (corrupt `.cudw`, degenerate sequences, HTTP malformed JSON / `NaN` / disconnects, benchmark metric math) | `test_corrupt_and_truncated_cudw_*`, `test_http_hardening_*`, `test_benchmark_common_*` |

---

## 2. Exactly What Is Measured — And Which Engine Code Implements It

### A. Provenance & NVML Telemetry (`benchmarks/common.py`)
- **What is recorded:** `git_sha`, `git_dirty`, native `vdna` binary SHA-256 (`sha256_file`), `.cudw` file size, `nvcc --version`, GPU model/UUID/driver/compute capability (`nvidia-smi`), installed Python package versions (`torch`, `transformers`, `vllm`, `evo2`, `enformer_pytorch`, `borzoi_pytorch`), and exact CLI arguments.
- **How VRAM drift & energy are computed:** `NvmlPoller` polls `nvidia-smi` at `1 Hz` on the target GPU (`memory.used`, `utilization.gpu`, `power.draw`, `temperature.gpu`, `clocks.sm`):
  - **Energy (`energy_joules`):** Trapezoidal integral $\int P(t)\,dt$ over wall-clock duration.
  - **Steady-state VRAM leak (`vram_drift_mib_per_min`):** OLS linear slope of `memory.used` over the second half of the run (eliminating initial warmup allocation). A healthy run must have `|drift| < 1.0 MiB/min`.

### B. DNABERT-2 (`117M`) — Parity & Per-Step Breakdown
- **What is tested:**
  1. **Tokenizer exactness (`N=500`):** Compares `vdna`'s embedded C++ BPE tokenizer (`csrc/models/dnabert2/dnabert2_config.hpp` — BPE merge table loaded from CUDW v2 JSON metadata) against Python `scripts/oracle_dnabert2.py:bpe_encode()` and Rust HuggingFace `tokenizers` across `16–4,096 bp` plus lowercase, `N`, IUPAC codes, RNA `U`, and whitespace.
  2. **Multi-length ALiBi parity (`N=100`, `64–4,096 bp`):** Verifies ALiBi distance extrapolation well past 512 tokens (`mean` embedding cosine/Pearson `r`/MAE + MLM top-1/top-5 agreement).
  3. **Paired GPU per-step breakdown (`bench_dnabert2`):** Compares warm resident `vdna` (`--fast` BF16 TC ALiBi FlashAttention-2 in `csrc/common/flash_attn_tc.cuh` + `csrc/models/dnabert2/dnabert2_engine.cu`; `--exact` FP32) and cold CLI `vdna` against GPU PyTorch (`torch.inference_mode()`, `F.scaled_dot_product_attention`, BF16 & FP32) using CUDA Events to isolate:
     - `tokenize_ms` (HF Rust BPE vs. embedded C++ BPE),
     - `attention_ms` (QKV projection + ALiBi SDPA + output proj + LayerNorm),
     - `mlp_ms` (GeGLU gated projections + LayerNorm),
     - `total_ms` and `peak_cuda_alloc_mib`.

### C. Enformer (`196,608 bp`) & Borzoi (`524,288 bp`) — Raw Tracks, SNV `alt - ref`, & Paired GPU Timing
- **Why SNV `alt - ref` (`Δtrack`) matters:** Raw track cosine (`0.9999`) is dominated by static baseline signal; subtracting `pred(alt) - pred(ref)` for a single-nucleotide substitution cancels the baseline and amplifies BF16/kernel numerical drift by 10–100×. `run_track_model_parity()` therefore measures **both**:
  - **Per-track Pearson `r`** (median, `p05`, `p01`, min) across all `5,313` Enformer human, `1,643` Enformer mouse, and `7,611` Borzoi human tracks, AND
  - **SNV `Δtrack` Pearson `r` & cosine** across `N ≥ 20` GC-diverse, motif-containing loci (`TATA`, `CTCF`, `CpG`, etc. via `generate_realistic_loci` or user-supplied `--fasta`).
- **Engine code exercised:**
  - **Enformer:** `csrc/models/enformer/enformer_engine.cu` (CUDA) / `csrc/metal/enformer/enformer_metal.mm` (Metal) — single-GEMM `K=15` stem, offline FP64-folded BatchNorm + QuickGELU, zero-`im2col` 5-slice `K=5` ConvTower (`FP32` tap accumulation), 2× `AttentionPool`, batched `RelPos` Transformer with embedded `tf_gammas`, and FP32 Softplus heads.
  - **Borzoi:** `csrc/models/borzoi/borzoi_engine.cu` (CUDA) / `csrc/metal/borzoi/borzoi_metal.mm` (Metal) — `conv_dna`, 5-block `res_tower` + `unet1` (`BN eps=1e-3`, `GELU tanh`), 8-layer `RelPos` Transformer (`L=4096`), 2-stage U-Net decoder (2× upsample + skip + depthwise `K=3` / pointwise `K=1`), and `7,611`-track Softplus head.
- **Paired PyTorch GPU baseline (`bench_track_model`):** Loads `enformer_pytorch.Enformer` / `borzoi_pytorch.Borzoi` onto the exact same GPU and times both `BF16 autocast` and `FP32` under `torch.inference_mode()` with CUDA Events, alongside `vdna` warm resident (`predict` & `embed`), `trim(0)` VRAM reclamation, and cold CLI latency.

### D. Evo 2 (`1B`, `7B`, `20B`, `40B`) — Scoring, SNV `Δlogp`, Decode Consistency, & Prefix Cache
- **What is tested:**
  1. **Official `prompts.csv` gate:** Verified against exact published NLL targets (`0.5019531` / `0.3476563` / `0.2166748` / `0.2159424`).
  2. **SNV `Δlogp = sum_logp(alt) - sum_logp(ref)` (`N=50`):** Compares `--fast` (BF16 + native static FP8 E4M3 `cuBLASLt` / Layer-0 token-table & 20B hybrid surgery in `csrc/common/gemm_ops.cuh`) against `--exact` (strict FP32).
  3. **Long-context `check-decode` (`prefill=512, decode=128`):** Crosses the `K=128` Hyena-MR zero-shift ring buffer wrap (`csrc/models/evo2/evo2_decode_kernels.cuh`) and multi-block causal GQA KV cache (`csrc/common/flash_attn_tc.cuh`), asserting prefill-vs-decode logit parity.
  4. **Prefill sweep vs. raw decode vs. prefix cache (`bench_evo2`):**
     - Prefill sweep across `L ∈ {1024, 4096, 16384, 32768}` bp.
     - Raw decode throughput (`B ∈ {1, 4, 8}`, CUDA Graphs) uses **fresh distinct prompts** so LRU prefix hits never inflate raw decode `tok/s`.
     - LRU prefix-cache TTFT speedup (`1,024 bp` cold vs. cached hit in `csrc/models/evo2/evo2_engine.cu`) is measured and reported in its own separate block, with exact generated-sequence equality asserted.

### E. Sustained Soak & Multi-GPU Scaling (`bench_soak`, `bench_multigpu`)
- **Soak (`N=500` mixed-length requests):** Exercises CUDA VMM non-relocating arena growth & physical page reclamation (`csrc/common/vmm_arena.cuh`) and Metal `MetalArena::trim_physical` (`csrc/metal/common/metal_ctx.mm`), verifying `|vram_drift| < 1.0 MiB/min` and `post_trim_max_diff <= 1e-6`.
- **Multi-GPU scaling (`VDnaWorkerPool` in `vdna/pool.py`):** Compares `1-GPU` vs `N-GPU` wall-clock time on identical batches and asserts **`max_diff_vs_1gpu == 0.0` (bit-exact)**.

---

## 3. Running the Suites

```bash
# Biological & downstream parity (Gate 1)
python3 benchmarks/parity_suite.py --model dnabert2 --weights weights/dnabert2_117m.cudw \
  --hf-dir /path/to/DNABERT-2-117M --out-json results/parity_dnabert2.json

python3 benchmarks/parity_suite.py --model enformer --weights weights/enformer.cudw \
  --hf-dir /path/to/enformer-official-rough --n-loci 20 --out-json results/parity_enformer.json

python3 benchmarks/parity_suite.py --model borzoi --weights weights/borzoi_rep0.cudw \
  --hf-dir /path/to/borzoi-replicate-0 --n-loci 20 --out-json results/parity_borzoi.json

python3 benchmarks/parity_suite.py --model evo2 --weights weights/evo2_1b_base.cudw \
  --expected-loss 0.501953125 --n-loci 50 --out-json results/parity_evo2_1b.json

# Paired same-GPU performance, soak, and multi-GPU scaling (Gate 3)
python3 benchmarks/bench_paired_gpu.py --suite dnabert2 --weights weights/dnabert2_117m.cudw \
  --hf-dir /path/to/DNABERT-2-117M --out-dir results/bench_dnabert2

python3 benchmarks/bench_paired_gpu.py --suite soak --model evo2 \
  --weights weights/evo2_1b_base.cudw --soak-requests 500 --out-dir results/soak_evo2

python3 benchmarks/bench_paired_gpu.py --suite multigpu --model enformer \
  --weights weights/enformer.cudw --gpus 0,1 --out-dir results/mgpu_enformer
```
