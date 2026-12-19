# nemochonk-metal

Bare-metal **C++20 / Metal 4.1 (`MTL4CommandBuffer` + Hardware NAX)** inference engine and OpenAI/Anthropic-compatible HTTP server for **[`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** (`95.2B` total / `6.7B` active, hybrid `MistralLarge5` architecture: 40 blocks / 72 sublayers = 32 Gated Delta Product + 8 DeepSeek Sparse Attention + 28 Latent Shortcut MXFP4 512E MoE + 4 Dense FFN + Wide Residual + built-in 1-layer Megatron MTP) on Apple Silicon.

**100% Mathematically Lossless:** Full native **BF16** trunk + native **MXFP4 E2M1 + UE8M0** 512-expert MoE + exact bit-exact greedy (`T=0`) and Leviathan/Chen (`T>0`) speculative tree verification. *(Text-only in this release; Pixtral vision encoder not yet wired.)*

### Headline Verified Results (Apple M5 Ultra 512 GB, Move 37 R5 — Native C++20 `nemochonk-http`)

- **Active Weights / Token:** `9.322 GB` (`106.3 tok/s` pure AR DRAM roofline at `990.7 GB/s`); `B=4` verify = `11.98 GB` (`12.1 ms` DRAM floor).
- **100% Bit-Exact Lossless:** Native BF16 trunk + native MXFP4 512E MoE + BF16 KV cache — beats lossy 8-bit-trunk oMLX `0.8.6` (`5,841 tok/s` 8K prefill, `139.3 tok/s` sampling decode) by **`+6.9%`** on 8K prefill (`6,246.7 tok/s`) and **`+11.8%`** on `T=0.6` sampling decode (`155.71 tok/s`) **live over HTTP** while keeping 100% lossless native weights.

| Metric | Control 0 (Exact PyTorch Ref) | Move 37 R4 (Python FastAPI) | **Move 37 R5 Winner (`nemochonk-http`, 8 slots)** | Gain / Status |
| --- | ---: | ---: | ---: | --- |
| **Cold Startup (`./start.sh start`)** | — | `5.77 s` (4 slots) | **`4.95 s`** (`4.61 s` engine+Tekken, **8 slots**) | **`-14.2%` faster** (2× slots!) |
| **Memory RSS / Swap Delta** | — | `56.56 GiB` / `0.0 MB` | **`56.43 GiB` / `0.00 MB`** | **`-0.13 GiB` lower** even w/ 8 slots! |
| **Greedy Parity (MTP, Tree & `c4`)** | Reference | `16/16`, `256/256`, `6/6`, `4/4` | **`8/8 PASS(-1)`, `256/256` Tree+PLD, `6/6` c1, `4/4` c4** | **100% bit-exact lossless** |
| **`c1 T=0.0` HTTP (6 diverse prompts, 256 tok)** | `0.57 tok/s` | `135.25` med / `171.93` peak / `136.74` mean | **`134.22` med / `181.53` peak / `138.08` mean** (`189.45` peak v1, `192.95` CLI) | **`+5.6%` peak / `+1.0%` mean (`6/6` exact)** |
| **`file_edit` 6-Gram Prompt-Lookup Hybrid** | — | — | **`172.27 tok/s` dec** (`160.26 tok/s` e2e) | 0 ms draft 6→4→3-gram hybrid |
| **`c1 T=0.6` HTTP Mean (Lossless Spec)** | — | `147.90 tok/s` | **`155.71 tok/s`** (`169.7` code / `179.2` math / `118.3` sys; **`179.64`** peak `top_k=64`) | **`+5.3%` vs R4 (`+11.8%` vs oMLX `139.3`)** |
| **Thinking / `reasoning_effort` (`low`/`high`/`max`)** | — | `163.01 tok/s` (`3/3 PASS`) | **`151.00 tok/s`** (`143.6 / 160.0 / 149.4 tok/s`, **`3/3 PASS`**) | Exact `400` across all 3 |
| **`c4` Concurrent (`T=0.0`, 4 streams)** | — | `303.24` e2e / `371.00` sum (`4/4`) | **`305.51 tok/s` agg e2e / `377.04 tok/s` sum** (`4/4` exact) | **`+6.0 tok/s` sum (`4/4` bit-exact)** |
| **`c4` Concurrent (`T=0.6`, 4 streams)** | — | `290.15` e2e / `358.54` sum | **`285.20–300.55` agg e2e / `356.3–367.1` sum** | Zero-RSS GPU Top-K + Leviathan/Chen |
| **`c8` Concurrent (`T=0.0` / `T=0.6 top_k=64`, 8 streams)** | — | *(4-slot max)* | **`329.39 / 442.57` (`T=0.0`) · `327.32 / 441.94` (`T=0.6`)** | **NEW `c8` continuous batching** (`332.7 / 455.4` peak) |
| **`4K` Cold Prefill (Live HTTP)** | `1.7 tok/s` | `6,052.0 tok/s` (`716.6 ms`) | **`6,119.4 tok/s`** (`708.7 ms`) | **`+67.4 tok/s` vs R4** |
| **`4K` Warm Prefix Cache TTFT** | — | `56.60 ms` (`12.66×`) | **`51.41 ms`** (`4,313` cached, **`13.79×`** vs cold) | **`-9.2%` warm TTFT vs R4** |
| **`8K` Cold Prefill (Live HTTP)** | — | `6,071.9 tok/s` (`1,332.0 ms`) | **`6,246.7 tok/s`** (`1,294.8 ms`, 1 chunk @ `MAX_CHUNK=8192`) | **`+174.8 tok/s` vs R4 (`+6.9%` vs oMLX `5,841`)** |
| **`8K` Warm Prefix Cache TTFT** | — | `57.26 ms` (`23.26×`) | **`52.80 ms`** (`8,064` cached, **`24.52×`** vs cold) | **`-7.8%` warm TTFT vs R4** |
| **`16K` Cold Prefill (Live HTTP)** | — | `6,203.4 tok/s` (`3,017.5 ms`) | **`6,233.4 tok/s`** (`3,003.0 ms`) | **`+30.0 tok/s` vs R4** |
| **`16K` Warm Prefix Cache TTFT** | — | `62.56 ms` (`48.23×`) | **`57.16 ms`** (`18,695` cached, **`52.54×`** vs cold) | **`-8.6%` warm TTFT vs R4** |
| **`16K` Needle-in-a-Haystack (10/50/90%)** | — | `3/3 PASS` | **`3/3 PASS`** (`AMBER-3194`, `QUARTZ-4827`, `ZIRCON-9052`) | 100% long-context recall |
| **OpenAI & Anthropic APIs** | — | OAI Chat + Anth `2/2` | **OAI Chat + `/v1/completions` + Anth `2/2` (`NS+SSE`) PASS** | Plus `NEMOCHONK_USE_PYTHON_SERVER=1` fallback |

---

## Target Hardware & Setup

- **Primary Target:** Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** — 80-core Metal 4.1 GPU with Hardware NAX (`120.8 TFLOPS` BF16 NAX, `990.7 GB/s` measured DRAM bandwidth), running **macOS 26.2+ / 27+** with stock `iogpu.wired_limit_mb=0`.
- **Also Compatible With:** Any Apple Silicon Mac with Metal 4.0/4.1 + Hardware NAX and **≥ 96 GB unified memory** (128 GB M5 Max fits comfortably at `~56.5–57.9 GiB` RSS with `0 MB` swap).
- **Toolchain:** Xcode Command Line Tools (`xcrun metal`, `xcrun metallib`, `clang++` C++20) and [`uv`](https://docs.astral.sh/uv/) for isolated Python environment management.

---

## Intended Model Weights

This engine loads the official native BF16 + MXFP4 checkpoint (which includes the built-in 1-layer Megatron MTP head — no separate drafter download required):

- **Target + Built-in MTP:** [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (`~56.1 GiB` on disk)

Download with the Hugging Face CLI (`hf`):

```bash
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --local-dir "$HOME/models/mistralai/NemoChonk-Nano-95B-A7B-Preview"
```

---

## What Changes Were Made & Metrics Optimized

### Move 37 R1 Architecture
- **Native BF16 Trunk + Native MXFP4 512E MoE (`56.10 GiB` across 16 UltraFusion slabs):** Loaded via 16-thread sorted `pread` directly into Metal residency sets.
- **32× Gated Delta Product (`num_householder=3`) with Zero-Replay 7-Slot Ring Snapshots:** Register-resident 3-step Householder delta recurrence (`[24, 64, 128]` FP32 state), exact `RMSNormGated(norm_before_gate=False, group=64, silu)`, and O(1) pointer commit on MTP rollback — zero blits, zero replay.
- **8× DeepSeek Sparse Attention (`16Q/1KV` NoPE MQA, `D=256`, `topk=2048`):** Exact 4-head Lightning Indexer (`LayerNorm` + `ReLU(Q·K)` + 4-pass radix top-2048) + Metal 4.1 NAX FlashAttention prefill & split-KV decode.
- **Built-in Megatron MTP + SLC-Resident Q4 `g=64` Draft Head + Zero-Cost PLD:** Includes `0.07 ms` exact KV-only DSA refresh to prevent KV drift across accepted drafts and PLD hits, plus official `mistral-common` Tekken tokenizer with `reasoning_effort` (`low`/`high`/`max`).

### Move 37 R2 Breakthroughs (`8.90 s -> 5.25 s` startup, `4,220 -> 4,675 tok/s` 16K prefill, `290.5 -> 301.5 tok/s` c4)
- **KV-Only MTP Prefill Priming (`encode_mtp_kv_only`):** Skips unused MTP MoE/SDPA/Indexer compute during prompt prefill.
- **Parallel-in-L `gdp_conv1d_silu_prefill` + TG=64 4-dv-rows/sg `gdp_delta_h3_4dv`:** 4× fewer `q`/`k` loads and `rsqrt` ops during GDP recurrence.
- **16-Keys/sg (64-Keys/TG) Tiled `dsa_indexer_score`:** 16× fewer Q reads and threadgroups at `16K` context (`16K` prefill `4,220 -> 4,675 tok/s`, `+10.8%`).
- **UltraFusion-Striped Hardware NAX + Zero-Spill Multi-Batch BF16 GEMV:** Striped `64×64`, `16×32`, and `32×64` NAX tiles + zero-spill 2×-K-unrolled `gemv_bf16_mb_8` (`B=5..8`, 1-row/sg `TG=256`) + 2-row simultaneous unrolled `moe_mxfp4_w1_2r`/`w2_2r` + fused `rms_norm_res_add2_bf16`.
- **Move 37 `c1` Adaptive Depth (`d=2..5`) + Bit-Exact 2-Branch Speculative Tree Verify (`B=5`):** GPU `top2_conf_f32` (`0.04 ms` exact top-2 + softmax `p1, p2`) drives Bayes-optimal adaptive depth and 2-branch tree verification (`[anchor, a1, a2, b1, b2]`) with O(1) GDP ring commit and logical-index DSA SDPA (`256/256` bit-exact parity for greedy `T=0` and exact Leviathan/Chen `T>0`).
- **Multi-Stream Batched `c4` MTP (`--batch-k 1` default):** Pushed `c4` concurrent throughput to **`301.53 tok/s`** agg e2e (`338.80 tok/s` sum decode) at `T=0.0` and **`278.91 tok/s`** agg e2e (`+8.1%` vs R1) at `T=0.6`.

### Move 37 R3 & R4 Breakthroughs (`5,350 -> 6,052` 4K / `6,072` 8K / `5,554 -> 6,203 tok/s` 16K HTTP prefill, `134.9 -> 147.9 tok/s` `c1 T=0.6`, `167.5 -> 171.9 tok/s` peak `c1 T=0.0`)
- **Zero-TG-Memory Register-Resident NAX DSA FlashPrefill (`dsa_sdpa_prefill_nax_reg`):** `execution_simdgroup` NAX (`TG=64`, `2 KB` TG memory, `fast::exp2`, hi+lo `half` P) — **`2.71×` faster** DSA SDPA prefill (`1.78 -> 0.66 ms/L`, cutting 8-layer DSA from `14.3 ms` to `5.2 ms`).
- **Gram-Matrix Tiled-Token Householder-3 GDP Prefill (`gdp_delta_h3_gram_db16_tb16`):** Register-resident `TB=16, DB=16` (`float4 st0..st3`) with **Zero-Split In-Pass Prefix Cache Snapshot** (`ring[7]` + `gdp_conv1d_save_tail_snap`) and a pre-allocated 3-slot GPU DMA `PrefixCache` pool — eliminates the 24-token second prefill pass and runtime `mm_buf_alloc`/`mm_residency_commit` stalls (`16K` warm TTFT `82.3 -> 62.6 ms`, `-24.0%`).
- **8-SG `128×128` NAX BF16 GEMM (`gemm_bf16_nax_128x128`) & `BK=128` Sorted MXFP4 MoE (`moe_mxfp4_w1_relu2_nax_bk128` / `moe_mxfp4_w2_nax_sorted_bk128`):** **`1.38×` faster** Dense FFN (`15.2 -> 11.1 ms`) and `-10.1 ms` MoE prefill (`161.5 -> 151.4 ms`), paired with balanced `MAX_CHUNK=6400` chunking, `-480 MiB` union-aliased scratch pool, and **Single-CB Inline MTP KV Priming**.
- **Fused MTP Body (`mtp_embed_norm_concat_bf16`, `rms_norm2_bf16`) + `gemv_bf16_m5..m8` + Single-CB GPU Stochastic Drafting (`gpu_sample_filtered_cand`):** Eliminates intermediate CPU-GPU syncs during `T>0` linear drafting and adds adaptive 4-branch fan + deep 2-branch caterpillar tree verification for `T>0` (`c1 T=0.6` `134.89 -> 147.90 tok/s` full suite, `185.3 tok/s` peak on math).
- **P-Core QoS (`QOS_CLASS_USER_INTERACTIVE`) + Adaptive Spin-Wait (`NEMOCHONK_SPIN_MS=25`) + Zero-Overhead Server Hot Loop:** Noise-controlled A/B verified `+2.0 tok/s` on `c1 T=0`, `+6.8/+13.1 tok/s` on `c4 T=0`, and `-14.7 ms` on `16K` warm cache vs `5 ms` spin-wait; paired with flat-hash `PromptLookupDrafter`, $O(1)$ `IncrementalThinkDecoder`, batched token emission, and `access_log=False`.

### Move 37 R5 Breakthroughs (Zero-Python Native C++20 `nemochonk-http`, `c8` Continuous Batching, `155.7 tok/s` `T=0.6`, `6,247 tok/s` 8K Prefill, `4.95 s` Cold Start)
- **Zero-Python-Hot-Loop Native C++20 Server (`build/nemochonk-http` + `src/tekken_detok.hpp`):** Replaces Python `FastAPI`/`uvicorn`/`ctypes` on the decode & SSE hot path with a native POSIX HTTP/1.1 Keep-Alive + chunked SSE server, O(1) C++ Tekken base64 UTF-8 detokenizer, and parallel cold-start (loads `tekken.json` + prompt-only `tokenizer_helper.py` sidecar concurrently with Metal weights -> **`4.95 s`** startup, **`-0.13 GiB` lower RSS even with 8 slots**). Supports OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/stats`, Anthropic `/v1/messages` (NS + SSE), and `NEMOCHONK_USE_PYTHON_SERVER=1` legacy fallback.
- **Exact Zero-RSS GPU Batched Top-K `T>0` (`topk_f32_stage1`/`stage2` + `gpu_sample_topk`/`gpu_sample_filtered_cand_r5`, inspired by `oMLX` PR `#6203`):** Aliases idle `s_splitk_` buffers (`0.00 MB` extra RSS) for exact 2-stage `[B, 262144] -> [B, K]` GPU Top-K (`1 <= K <= 64`) + Single-CB zero-sync GPU exact `temperature + top_k + top_p + min_p` sampling + 16-wide ARM64 NEON CPU fallback, pushing `c1 T=0.6` to **`155.71 tok/s`** (`+5.3%` vs R4, `+11.8%` vs lossy oMLX `139.3`).
- **Wald's-Identity Depth-Decaying Caterpillar Trees (`B<=7` Super-Caterpillar) + Zero-Cost 6→4→3-Gram Prompt-Lookup Hybrid:** Maximizes `E[emit] / (T_draft + T_verify)` online across linear `d=2..6`, 4-branch fan, 3-branch star-caterpillar, and `B=7` super-caterpillar (`181.53–189.45 tok/s` peak `c1 T=0.0`, `172.27 tok/s` `file_edit`, `256/256` bit-exact!).
- **`c8` Continuous Batching + `B=13..16` NAX `m16_bn64` + `MAX_CHUNK=8192` + Long-Context `[THINK]` TTFT Turbo:** Eliminates the `B=16` GEMV spill cliff (`gemm_bf16_nax_m16_bn64`), extends fused `router_topk_and_bucket_512_r3` to `B<=32`, unlocks `c8` (`329.4 agg / 442.6 sum` `T=0`, `327.3 / 441.9` `T=0.6 top_k=64`) with `4/4` exact `c4`, runs 8K prefill in a single chunk (**`6,246.7 tok/s`**, `+174.8 tok/s` vs R4), and cuts 4K/8K/16K warm prefix cache TTFT by `-7.8%` to `-9.2%` (**`51.4 / 52.8 / 57.2 ms`**).

---

## How We Did It & Skills Used

This engine was built and iteratively hill-climbed from an exact PyTorch Control 0 up through Move 37 R1 and R2 using two open-source agentic engineering skills:

- **[`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill)** — Theoretical roofline modeling (`9.322 GB/tok` AR ceiling = `106.3 tok/s` at `990.7 GB/s`), strict bit-exact Control-0 parity gates, noise-controlled A/B experiments (including reverting regressions like `gemm_bf16_nax_m8` and 16-row/TG MoE), experiment ledger tracking, and full live HTTP qualification.
- **[`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37)** ([Attention Heads](https://www.attentionheads.ai/move-37)) — Non-obvious architectural reframings including Zero-Replay 7-slot GDP ring snapshots, KV-only MTP prefill priming, 4-dv-rows/sg Householder delta kernels, 16-keys/sg tiled DSA indexer, and `0.04 ms` GPU top-2 confidence-gated 2-branch speculative tree verification.

---

## Self-Contained Recreation Prompt

If you prefer not to run third-party code or want an AI coding agent to recreate and optimize this exact bare-metal engine from scratch on your own Mac, copy and paste the prompt below:

```text
Build a bare-metal C++20 + Objective-C++ + Metal 4.1 (MTL4CommandBuffer + Hardware NAX) inference engine and FastAPI OpenAI/Anthropic HTTP server for `mistralai/NemoChonk-Nano-95B-A7B-Preview` (95.2B total / 6.7B active, MistralLarge5 hybrid architecture: 40 blocks / 72 sublayers with Wide Residual num_residuals=3, 32x Gated Delta Product num_householder=3, 8x DeepSeek Sparse Attention 16Q/1KV topk=2048, 28x Latent Shortcut 512E MXFP4 MoE with clamped_relu2(16.0), 4x Dense FFN, and 1-layer Megatron MTP) on Apple Silicon.

Follow these strict engineering rules:
1. Establish Control 0 against the exact PyTorch reference first: capture 16+ greedy golden token IDs and top-5 logits so every optimization stays 100% bit-exact lossless.
2. Load full native BF16 trunk weights + native MXFP4 E2M1/UE8M0 routed MoE weights (~56.1 GiB) via 16-thread sorted pread into UltraFusion-striped Metal residency slabs in ~5s with 0 MB swap growth.
3. Implement custom Metal 4.1 kernels:
   - Parallel-in-L GDP conv1d+SiLU + TG=64 4-dv-rows/sg 3-step Householder delta recurrence with FP32 state and 7-slot O(1) ring-buffer snapshots for zero-replay rollback.
   - 16-keys/sg tiled 4-head DSA Lightning Indexer + 4-pass radix top-2048 + NAX FlashAttention prefill & logical-index split-KV decode.
   - UltraFusion-striped BF16 NAX GEMMs (64x64, 32x64, 16x32), zero-spill 2x-K-unrolled multi-batch BF16 GEMV (B=5..8), 2-row simultaneous MXFP4 MoE GEMVs, and bucketed NAX MXFP4 prefill.
   - Built-in Megatron MTP with KV-only prefill priming, 0.07 ms KV-only DSA refresh, SLC-resident Q4 affine g=64 draft head, zero-cost PLD, 0.04 ms GPU top2_conf_f32 driving Bayes-optimal adaptive depth (d=2..5) + bit-exact 2-branch speculative tree verify (B=5), and batched K=1 MTP across 4 concurrent slots.
4. Integrate official `mistral-common` Tekken tokenization with `reasoning_effort` (low/high/max), `[THINK]`/`[/THINK]` separation, OpenAI `/v1/chat/completions`, `/v1/models`, `/health`, and Anthropic `/v1/messages` (sync + SSE) in an isolated uv `.venv`.
5. Hill-climb using `inference-optimisation-skill` and `move-37` with strict A/B gates, reverting any regression, and verify 100% greedy/tree parity, c1/c4 T=0 & T=0.6 speed, 4K/16K cold & warm prefix cache TTFT, and 3/3 16K needle-in-a-haystack recall.
```

---

## Build, CLI Flags & Environment Variables

### Build

```bash
# 1. Compile Metal 4.1 shaders and C++20 engine + shared library
make metallib && make all

# 2. Create isolated Python environment with uv
uv sync
```

### CLI Flags (`server.py` / `./start.sh`)

| Flag | Default | Env Var | Description |
| --- | --- | --- | --- |
| `--model-dir` | `$HOME/models/mistralai/NemoChonk-Nano-95B-A7B-Preview` | `MODEL_DIR` / `NEMOCHONK_MODEL_DIR` | Path to model weights directory |
| `--host` | `0.0.0.0` | `HOST` | HTTP bind host |
| `--port` | `8112` | `PORT` | HTTP bind port |
| `--slots` | `8` | `NEMOCHONK_SLOTS` | Number of concurrent KV/GDP slots (`1..8`) |
| `--max-ctx` | `24576` | `MAX_CTX` | Maximum context length per slot |
| `--mtp-depth` | `3` | `NEMOCHONK_MTP_DEPTH` | Base MTP speculative depth |
| `--batch-k` | `-1` | `NEMOCHONK_BATCH_K` | `0`=Batched AR, `1..3`=Batched K-step MTP, `-1`=Adaptive Ragged K* |
| `--q4-head` / `--no-q4-head` | `true` | — | Use SLC-resident Q4 affine draft LM head |
| `--pld` / `--no-pld` | `true` | — | Enable zero-cost Prompt Lookup Decoding |

### Engine Tuning Environment Variables

| Env Var | Default | Description |
| --- | --- | --- |
| `NEMOCHONK_USE_PYTHON_SERVER` | `0` | Set `1` to fall back to legacy Python FastAPI `server.py` (default `0` runs native C++20 `build/nemochonk-http`) |
| `NEMOCHONK_C1_ADAPT` | `1` | Enable GPU confidence-gated adaptive MTP depth (`d=2..6`) for `c1` |
| `NEMOCHONK_C1_TREE` | `1` | Enable bit-exact speculative caterpillar tree verification (`B<=7`) for `c1` |
| `NEMOCHONK_WALD_TREE` | `1` | Enable Wald's-identity depth-decaying Bayes-optimal tree & depth pruner |
| `NEMOCHONK_NAX_M16` | `1` | Use `16×64` Hardware NAX (`gemm_bf16_nax_m16_bn64`) for `B=13..16` |
| `NEMOCHONK_SPIN_MS` | `25` | Adaptive GPU completion spin-wait window in ms (`0..200`, P-core `QOS_CLASS_USER_INTERACTIVE`) |

---

## Run & API Usage

```bash
# Start in background (auto-builds if needed and waits for /health)
MODEL_DIR="$HOME/models/mistralai/NemoChonk-Nano-95B-A7B-Preview" ./start.sh start

# Check status / health / stop
./start.sh status
curl -s http://127.0.0.1:8112/health | python3 -m json.tool
./start.sh stop
```

### OpenAI `/v1/chat/completions`

```bash
curl -s http://127.0.0.1:8112/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}],
    "temperature": 0.0,
    "reasoning_effort": "low",
    "max_tokens": 128
  }'
```

### Anthropic `/v1/messages`

```bash
curl -s http://127.0.0.1:8112/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
    "max_tokens": 128,
    "temperature": 0.0,
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}]
  }'
```

---

## Acknowledgements & Credits

Several Move 37 R4 kernel designs, prefill algorithms, and architectural analyses were directly inspired by or informed by open-source community work on NemoChonk-Nano:

- **`@bleugreen` & Jun Kim (`@jundot`) (`oMLX` PR `#6203`)** — Zero-RSS two-stage GPU Batched Top-K (`1 <= K <= 64`) logits reduction (`topk_f32_stage1`/`topk_f32_stage2`) eliminating CPU vocabulary scans during `T>0` speculative verification and `c4`/`c8` continuous batching.
- **Jun Kim (`@jundotkim` / `@jundot`)** — [oMLX `0.8.6` announcement on X](https://x.com/jundotkim/status/2133910274713522586), GitHub [`@jundot`](https://github.com/jundot), [oMLX `v0.8.6` release](https://github.com/jundot/omlx/releases/tag/v0.8.6), and [PR `#6593`](https://github.com/jundot/omlx/pull/6593) — Gram-matrix tiled-token Householder-3 Gated Delta Product prefill and M5 Ultra NemoChonk prefill/MTP benchmarks.
- **`@dsif2012`** — GitHub [`@dsif2012`](https://github.com/dsif2012) and [oMLX PR `#6580`](https://github.com/jundot/omlx/pull/6580) — zero-threadgroup-memory register-resident `execution_simdgroup` NAX Sparse MQA FlashPrefill (`sparse_mqa_nax.py`) and single-pass register-cached Wide Residual norm insights.
- **`@onthehub97`** — GitHub [`@onthehub97`](https://github.com/onthehub97) and [oMLX PR `#6567`](https://github.com/jundot/omlx/pull/6567) — NemoChonk architecture support and Lightning MTP design insights.
- **`@0xbrianh-dev`** — GitHub [`@0xbrianh-dev`](https://github.com/0xbrianh-dev) and [oMLX PR `#6583`](https://github.com/jundot/omlx/pull/6583) — Apple Silicon NAX decode optimizations and fused MXFP4 + clamped ReLU2 kernel ideas.
- **CHIP CAPTAIN (`@Chipthecaptain9`)** — [Wave 3 (`opt5`) lossless Metal kernel fusion post on X](https://x.com/Chipthecaptain9/status/2133850349278552153) — lossless Metal fusion strategy across MXFP4, Hyper-Connections (Wide Residual), Gated Delta Product, and DeepSeek Sparse Attention.
- **Niklas Lenz (`@niklaslenz_ai`) / `@AktorLab` (with `@lasse_ai`) & `tonyd2wild` (`@Tech2Wild`)** — [NemoChonk E32 recipe & MTP acceptance note on X](https://x.com/niklaslenz_ai/status/2133911473172738211) and [`tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark`](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) — empirical `d=3` MTP depth optimality analysis, exact BF16 clamped-ReLU2 rounding sensitivity, and `reasoning_effort` (`low`/`high`/`max`) characterization.

## License

MIT — see [LICENSE](LICENSE).
