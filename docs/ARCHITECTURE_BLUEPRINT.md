# `vdna` Architecture Blueprint

Native C++20/CUDA inference and serving engine for genomic / DNA foundation models (`vbio-project/vdna`).

## 1. Design Philosophy & Scope

`vdna` is the genomic sister engine to `vprot`: zero Python/PyTorch/vLLM/Triton runtime dependencies, a single standalone native binary compiled as a multi-architecture CUDA fatbin (`sm_80, sm_89, sm_90, sm_120`), packed self-describing `.cudw` weight slabs, CUDA VMM virtualized scratch arenas, and two-mode precision (`--fast` default, `--exact` opt-in).

### Repository Layout (Modular Multi-Model)

```
vdna/
├── CMakeLists.txt
├── docs/
│   └── ARCHITECTURE_BLUEPRINT.md
├── csrc/
│   ├── common/                     # Model-agnostic CUDA/C++ primitives
│   │   ├── vmm_arena.cuh           # CUDA VMM virtualized non-relocating arena
│   │   ├── graph_pool.cuh          # LRU CUDA Graph pool
│   │   ├── weight_slab.cuh         # Self-describing CUDW v2 multi-dtype weight loader
│   │   ├── cuda_utils.cuh          # Error macros, ArenaScope, StreamCaptureGuard
│   │   ├── gemm_ops.cuh            # cuBLAS BF16/FP32 + cuBLASLt static FP8 E4M3 + Hopper emulator
│   │   └── serve_ipc.hpp           # Zero-dependency JSON-over-stdio daemon framing
│   ├── models/
│   │   └── evo2/                   # StripedHyena2 (Evo 2: 1B, 7B, 20B, 40B)
│   │       ├── evo2_config.hpp     # Config parsing & layer topology
│   │       ├── evo2_kernels.cuh    # RMSNorm, MLP, Hyena-SE/MR/LI, RoPE, FlashAttn, Scoring
│   │       ├── evo2_engine.cuh     # Engine class (prefill + future decode state)
│   │       └── evo2_engine.cu      # Engine implementation
│   ├── tests/
│   │   └── test_evo2_kernels.cu    # Standalone GPU kernel numerical unit tests
│   └── main.cu                     # Unified `vdna` CLI (info, score, embed, [generate, serve])
├── scripts/
│   ├── pack_evo2.py                # HF / vortex .pt -> .cudw v2 packer (+ surgery support)
│   └── oracle_evo2.py              # Reference PyTorch verifier for layer-by-layer parity
└── fixtures/
    └── evo2_prompts.csv            # Official Evo 2 4-sequence correctness gate prompts
```

### Staged Roadmap

- **Phase 1 (Current — Prefill Engine & Parity Gate):**
  - `vdna info`, `vdna score` (sequence NLL, per-token logprobs, reverse-complement averaging, official `prompts.csv` gate), `vdna embed` (arbitrary layer extraction with vortex-compatible layer names).
  - Full `evo2_1b_base` bring-up -> `evo2_7b` (1M context) -> `evo2_20b` / `evo2_40b`.
  - Strict numerical verification on all 4 CRC GPU architectures (`sm_80` A100, `sm_89` L40S, `sm_90` H200, `sm_120` RTX PRO 6000).
- **Phase 2 (Stateful Decode, Prefix Caching & Serving):**
  - Paged KV cache (for attention layers) + unified Hyena state pool (outer `K=3` FIR window, inner `K=7`/`K=128` FIR window, FP32 `S=16` IIR modal state).
  - Single-launch fused Hyena decode kernel (`SE`/`MR`/`LI`), prefix caching, continuous batching, sampling (`temperature`, `top_k`, `top_p`, `seed`), classifier-free guidance (CFG), full CUDA Graph capture via `LruGraphPool`.
  - Resident `--serve` daemon (JSON-over-stdio + zero-dependency HTTP/SSE server).
- **Phase 3 (Additional Genomic Model Families):**
  - Add sibling model directories under `csrc/models/` (e.g., HyenaDNA, Caduceus, Nucleotide Transformer, Borzoi) reusing `csrc/common/`.

---

## 2. StripedHyena2 (Evo 2) Mathematical Specification

Derived and verified against `evo-design/evo2_flash` and `Zymrael/vortex`.

### Model Configurations

| Model | Layers | $H$ | Heads ($d_h$) | $D_{\text{mlp}}$ | Attn / SE / MR / LI | Max Context | RoPE Base / Scale | Gate NLL (`prompts.csv`) |
|---|---|---|---|---|---|---|---|---|
| `evo2_1b_base` | 25 | 1920 | 15 (128) | 5120 | 4 / 7 / 7 / 7 | 8,192 | `1e4` / 1 | `0.5019531` |
| `evo2_7b_base` | 32 | 4096 | 32 (128) | 11264 | 5 / 9 / 9 / 9 | 8,192 | `1e4` / 1 | `0.3520508` |
| `evo2_7b_262k` | 32 | 4096 | 32 (128) | 11008 | 5 / 9 / 9 / 9 | 262,144 | `1e4` / 32 | — |
| `evo2_7b` (1M) | 32 | 4096 | 32 (128) | 11264 | 5 / 9 / 9 / 9 | 1,048,576 | `1e4` / 128 | `0.3476563` |
| `evo2_20b` (1M) | 24 | 8192 | 64 (128) | 22528 | 3 / 7 / 7 / 7 | 1,048,576 | `1e6` / 128 | `0.2166748` |
| `evo2_40b` (1M) | 50 | 8192 | 64 (128) | 22528 | 8 / 14 / 14 / 14 | 1,048,576 | `1e6` / 128 | `0.2159424` |

### Critical Numerical Contracts

1. **Dynamic Range (`1e12`–`1e17`):**
   - Residual activations reach magnitudes up to $10^{17}$. FP16 overflows to `NaN`; all activation paths use **BF16** (`--fast`) or **FP32** (`--exact`).
2. **Tokenizer:**
   - Byte-level `CharLevelTokenizer(512)`: UTF-8 bytes directly as token IDs in `[0, 512)`; `EOD=0`, `PAD=1`.
   - Tied embeddings (`embed_tokens.weight` == `lm_head.weight`, shape `[512, H]`).
3. **`Evo2RMSNorm` (Non-Standard Epsilon Placement):**
   $$y = w \odot \frac{x}{\|x\|_2 \cdot H^{-1/2} + \epsilon}$$
   - $\epsilon = 10^{-6}$ is added **outside** the square root, never inside `rsqrt(mean(x^2) + eps)`.
   - Sum of squares is accumulated in FP32.
4. **Decoder Block Topology:**
   - Pre-norm residual mixer: `m = mixer(pre_norm(x))`
   - Post-norm fused residual: `x = x + m`, `post = post_norm(x)`
   - Gated MLP residual: `x = x + mlp(post)`
5. **Gated MLP (`evo2_style_activations`):**
   - `z1 = x @ W_l1^T`, `z2 = x @ W_l2^T` (no biases)
   - **Layer 0 ONLY:** `h = gelu_exact(z1) * z2`
   - **Layers `1..N-1`:** `h = z1 * z2` (pure bilinear gate!)
   - `out = h @ W_l3^T` (no bias)
6. **Hyena Mixers (`hcs` / `hcm` / `hcl`):**
   - **Input projection (`in_proj`):** `z = proj(pre)` of shape `[L, 3H]` (no bias). Supports 4 execution modes (see Section 3).
   - **Outer short FIR (`K_short = 3`):** Causal depthwise cross-correlation across `3H` channels with weights `short_filter[3H, 3]` (`w[c, 2]` multiplies current sample `t`, `w[c, 0]` multiplies `t-2`, zero-padded left).
   - **De-interleave & gate:** Triple `(3c, 3c+1, 3c+2)` splits into `(x2[t, c], x1[t, c], v[t, c])`. Form `u[t, c] = x1[t, c] * v[t, c]`.
   - **Inner Operator:**
     - **Hyena-SE (`hcs`, `K=7`):** Causal depthwise cross-correlation on `u` with expanded `conv[H, 7]`. No `D` skip.
     - **Hyena-MR (`hcm`, `K=128`):** Causal depthwise cross-correlation on `u` with pre-flipped, expanded `conv[H, 128]`. Add skip `y = y + D * u`.
     - **Hyena-LI (`hcl`, `S=16`):** Strictly FP32 parameters `log_poles[H, 16]` and `residues[H, 16]`.
       - Modal filter (fused in registers, zero `(H, S, L)` temp):
         $$h[c, t] = \sum_{s=0}^{15} r_{c,s} \exp(\lambda_{c,s} \cdot t), \quad t \in [0, L)$$
       - Causal linear convolution via `cuFFT` real-to-complex FFT of size $N_{\text{fft}} = 2L$ (matching `torch.fft.rfft(seq, n=2*L)` / `irfft(..., norm="forward")` truncated to `[0, L)`).
       - Add skip `y = y + D * u`.
   - **Output gate & projection:** `g = x2 * y`, `out = g @ W_out^T + b_out`.
7. **Attention (`attn`):**
   - `qkv = pre @ W_qkv^T` (`[L, 3H]`, no bias). Weight packer permutes vortex per-head-interleaved `[H, nH, 3, d_h]` into contiguous `[Wq; Wk; Wv]`.
   - **NeoX-style RoPE** with linear position scaling `pos_eff = pos / factor`:
     - `inv_freq[j] = rope_theta^(-2j / d_h)` (resolved from checkpoint `inv_freq`, not stale YAML).
     - Pairs `(q[j], q[j + d_h/2])` rotated by `(cos, sin)`.
   - **Causal FlashAttention** (`scale = 1 / sqrt(d_h)`, online FP32 softmax, `O(L)` memory — never materializes `[nH, L, L]`).
   - `out = attn_out @ W_o^T + b_o` (with bias).

---

## 3. Selective Static FP8 E4M3 & Cross-Architecture Strategy

Released Evo 2 checkpoints (`1B`, `7B`, `20B`, `40B`) were trained with Transformer Engine static per-tensor E4M3 quantization on Hyena `in_proj` (`input_scale = scale_inv_fwd[0]`, `weight_scale = scale_inv_fwd[1]`).

`vdna` handles all 4 GPU architectures seamlessly via `.cudw` tensor metadata and `--fp8-mode`:

| Architecture | Native Hardware | Default Behavior (`--fp8-mode auto`) |
|---|---|---|
| `sm_89` (L40S), `sm_90` (H200), `sm_120` (RTX PRO 6000) | FP8 E4M3 Tensor Cores | Native `cuBLASLt` static per-tensor W8A8 FP8 E4M3 GEMM (`CUBLASLT_MATMUL_DESC_FAST_ACCUM = 1`) for Hyena `in_proj`; BF16 Tensor Cores for all other linears. |
| `sm_80` (A100) | BF16 Tensor Cores (no FP8 TC) | Automatic FP8-surgery mode: layer 0 uses exact precomputed `(512, 3H)` Hopper-emulated token table; layers `>0` use dequantized E4M3 weights in BF16 (plus emulated hybrid channels if present, e.g. 20B layer 23). |
| Any GPU (`--exact`) | IEEE FP32 | FP32 activations/GEMMs (`CUBLAS_PEDANTIC_MATH`); for FP8 checkpoints, uses exact software Hopper fast-accum emulator (or token table for layer 0) so `--exact` matches the released FP8 model rather than catastrophically diverging. |

> **Why `--exact` respects FP8 scales:** On `evo2_1b_base`, ignoring the checkpoint's FP8 scales degrades NLL from `0.502` to `1.388`. Therefore `--exact` computes all non-FP8 ops in strict IEEE FP32 while honoring the checkpoint's exact FP8 quantization contract (token table + dequantized E4M3 or exact Hopper fast-accum emulation).

---

## 4. Self-Describing `.cudw` v2 Binary Format

Extends `vprot`'s `CUDW` v1 format cleanly so a single file supports heterogeneous dtypes (BF16, FP32, FP8 E4M3, INT64) and embeds `config.json` with zero external sidecar required:

```
Header:
  [4B magic "CUDW"]
  [u32 version = 2]
  [u32 num_tensors]
  [u32 meta_json_bytes]
  [meta_json_bytes UTF-8 JSON config]
Tensor table (repeat num_tensors times):
  [u32 name_len][name bytes]
  [u32 ndim][i64 shape[ndim]]
  [u32 dtype]         # 0=f32, 1=bf16, 2=f16, 3=i32, 4=i64, 5=fp8_e4m3
  [u64 offset_bytes]  # 256-byte aligned offset inside data slab
  [u64 nbytes]
Data slab header:
  [u64 data_offset]   # 256-byte aligned file offset
  [raw data slab ...]
```

### Memory Footprint Advantage
Unlike `vprot`'s small protein models (where loading an FP32 slab + BF16 shadow is cheap), Evo 2 models are 2 GB (`1B`) to 80 GB (`40B`). Storing weights natively in their packed dtypes inside `.cudw` v2 (BF16 for standard linears/embeddings/norms, FP8 E4M3 for Hyena `in_proj` weights, FP32 for `log_poles`/`residues`/scales) halves VRAM usage and eliminates redundant host-to-device transfers.

---

## 5. Verification Gates

1. **Kernel Unit Gate (`vdna-test-kernels`):**
   - `Evo2RMSNorm` (+ fused residual add) against FP64 CPU reference (including `1e15` residual stress test).
   - `HyenaShortFIR` (`K=3`) + de-interleave against FP64 CPU reference.
   - `HyenaInnerFIR` (`K=7` and `K=128`) + `D` skip against FP64 CPU reference.
   - `HyenaLI` (fused modal filter + `cuFFT` causal conv + `D` skip) against direct `O(L^2)` FP64 CPU convolution.
   - `RoPE` (NeoX, linear scaling) + `FlashAttention` (causal) against direct FP64 CPU attention.
   - `HopperFastAccum` FP8 E4M3 emulator + `cuBLASLt` FP8 GEMM parity.
2. **Model Parity Gate (`scripts/oracle_evo2.py` vs `vdna`):**
   - Official Evo 2 4-sequence `prompts.csv` gate: `|mean_loss - expected| < 1e-3` (`evo2_1b_base`: `0.5019531`, `evo2_7b`: `0.3476563`).
   - Layer-by-layer cosine similarity / max-abs comparison on `blocks.0`, `blocks.3` (attn), `blocks.24`, and final logits against pure PyTorch reference (`evo2_flash` math).
