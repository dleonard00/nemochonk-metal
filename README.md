# nemochonk-metal

Bare-metal **C++20 / Metal 4.1 (`MTL4CommandBuffer` + Hardware NAX)** inference engine and OpenAI/Anthropic-compatible HTTP server for **[`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** (`95.2B` total / `6.7B` active, hybrid `MistralLarge5` architecture: 40 blocks / 72 sublayers = 32 Gated Delta Product + 8 DeepSeek Sparse Attention + 28 Latent Shortcut MXFP4 512E MoE + 4 Dense FFN + Wide Residual + built-in 1-layer Megatron MTP) on Apple Silicon.

**100% Mathematically Lossless:** Full native **BF16** trunk + native **MXFP4 E2M1 + UE8M0** 512-expert MoE + exact bit-exact greedy (`T=0`) and Leviathan/Chen (`T>0`) speculative tree verification. *(Text-only in this release; Pixtral vision encoder not yet wired.)*

### Headline Verified Results (Apple M5 Ultra 512 GB, Move 37 R6 — Native C++20 `nemochonk-http`, 16 Lazy Slots)

- **Active Weights / Token:** `9.322 GB` (`106.3 tok/s` pure AR DRAM roofline at `990.7 GB/s`); `B=4` verify = `11.98 GB` (`12.1 ms` DRAM floor).
- **100% Bit-Exact Lossless:** Native BF16 trunk + native MXFP4 512E MoE + BF16 KV cache — beats lossy 8-bit-trunk oMLX `0.8.6` (`5,841 tok/s` 8K prefill) by **`+13.4%`** live over HTTP (**`6,622.7 tok/s`** HTTP / **`7,105.9 tok/s`** CLI) while keeping 100% lossless native weights and scaling cleanly to **`16` concurrent slots (`653.4 agg / 757.6 sum` at `56.69 GiB` peak RSS, `0.00 MB` swap)**.

| Metric | Control 0 (Exact PyTorch Ref) | Move 37 R5 (`33c7e3f`, 8 slots) | **Move 37 R6 Winner (`nemochonk-http`, 16 lazy slots)** | Gain / Status |
| --- | ---: | ---: | ---: | --- |
| **Cold Startup (`./start.sh start`)** | — | `4.95 s` (8 slots) | **`4.94 s`** (`4.68 s` engine+Tekken+sidecar, **16 lazy slots**) | **2× slots, 3-way parallel init** |
| **Memory RSS (Cold → Peak) / Swap Delta** | — | `56.43 GiB` / `0.00 MB` | **`56.22 → 56.69 GiB` / `0.00 MB`** (after `c16` + `16K`!) | **Split Lazy `kv_arena_` (flat RSS!)** |
| **Greedy Parity (MTP, Tree & `c4`)** | Reference | `16/16`, `8/8`, `256/256`, `6/6`, `4/4` | **`16/16` C0, `8/8 PASS(-1)` MTP, `256/256` Tree, `6/6` c1, `4/4` c4** | **100% bit-exact lossless** |
| **`c1 T=0.0` HTTP (6 diverse prompts, 256 tok)** | `0.57 tok/s` | `134.22` med / `181.53` peak / `138.08` mean | **`137.49` med / `183.13` peak / `139.85` mean** (`172.44` CLI Q4 `d=2`) | **`+3.27` med / `+1.60` peak (`6/6` exact)** |
| **`c1 T=0.6` HTTP Mean (Lossless Spec)** | — | `155.71 tok/s` | **`146.17–164.45 tok/s`** (`157.25` W3b / `164.45` W3a / `146.17` qual) | Exact Leviathan/Chen + Zero-RSS GPU Top-K |
| **Thinking / `reasoning_effort` (`low`/`high`/`max`)** | — | `151.00 tok/s` (`3/3 PASS`) | **`150.42 tok/s`** (**`3/3 PASS`**) | Exact `400` across all 3 |
| **`c4` Concurrent (`T=0.0`, 4 streams)** | — | `305.51` e2e / `377.04` sum (`4/4`) | **`306.47` agg e2e / `379.35` sum** (**`4/4` exact**) | **`+2.3` sum (`4/4` bit-exact `c4==c1`)** |
| **`c4` Concurrent (`T=0.6`, 4 streams)** | — | `285.20–300.55` e2e / `356.3–367.1` sum | **`316.30` agg e2e / `389.17` sum** (`141.2 ms` burst TTFT) | **`+5.2%–+10.9%` agg / `+6.0%` sum** |
| **`c8` Concurrent (`T=0.0`, 8 streams)** | — | `329.39` e2e / `442.57` sum (`349 ms` TTFT) | **`459.85` agg e2e / `564.28` sum** (**`133.2 ms` burst TTFT**) | **`+39.6%` agg / `+27.5%` sum / `2.62×` TTFT!** |
| **`c8` Concurrent (`T=0.6`, 8 streams)** | — | `327.32` e2e / `441.94` sum | **`442.30` agg e2e / `517.10` sum** (`132.6–190.0 ms` TTFT) | **`+35.1%` agg / `+17.0%` sum!** |
| **`c16` Concurrent (`T=0.0`, 16 streams)** | — | *(8-slot max)* | **`653.39` agg e2e / `757.60` sum** (`679.4 / 779.0` W2 peak) | **NEW `c16` continuous batching (`HETERO_BATCH`)** |
| **`c16` Concurrent (`T=0.6`, 16 streams)** | — | *(8-slot max)* | **`594.59` agg e2e / `696.80` sum** (`167.8 ms` med TTFT) | **NEW `c16` stochastic MTP (`0.00 MB` swap)** |
| **`4K` Cold Prefill (Live HTTP / CLI)** | `1.7 tok/s` | `6,119.4 tok/s` (`708.7 ms`) | **`6,632.0 tok/s` HTTP** (`654.0 ms`) · **`7,142.8 tok/s` CLI** | **`+512.6 tok/s` (`+8.4%`) vs R5!** |
| **`4K` Warm Prefix Cache TTFT** | — | `51.41 ms` (`13.79×`) | **`34.09 ms`** (`4,313` cached, **`19.18×`** vs cold) | **`-33.7%` warm TTFT vs R5!** |
| **`8K` Cold Prefill (Live HTTP / CLI)** | — | `6,246.7 tok/s` (`1,294.8 ms`) | **`6,622.7 tok/s` HTTP** (`1,221.3 ms`) · **`7,105.9 tok/s` CLI** | **`+376.0 tok/s` (`+6.0%` vs R5, `+13.4%` vs oMLX `5,841`)** |
| **`8K` Warm Prefix Cache TTFT** | — | `52.80 ms` (`24.52×`) | **`51.23 ms`** (`8,064` cached, **`23.84×`**, `33.5 ms` W3b) | Faster warm TTFT |
| **`16K` Cold Prefill (Live HTTP / CLI)** | — | `6,233.4 tok/s` (`3,003.0 ms`) | **`6,676.9 tok/s` HTTP** (`2,803.5 ms`) · **`7,043.8 tok/s` CLI** | **`+443.5 tok/s` (`+7.1%`) vs R5!** |
| **`16K` Warm Prefix Cache TTFT** | — | `57.16 ms` (`52.54×`) | **`57.03 ms`** (`18,695` cached, **`49.16×`** vs cold) | Sub-60 ms 16K warm TTFT |
| **`16K` Needle-in-a-Haystack (10/50/90%)** | — | `3/3 PASS` | **`3/3 PASS`** (`AMBER-3194`, `QUARTZ-4827`, `ZIRCON-9052`) | 100% long-context recall |
| **OpenAI & Anthropic APIs** | — | OAI Chat + `/v1/completions` + Anth `2/2` | **OAI Chat + `/v1/completions` + Anth `2/2` (`NS+SSE`) PASS** | Plus `0` IOGPU errors & Zero-Xcode Metal 4.1 |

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

### Move 37 R6 Breakthroughs (`7,143 / 7,106 / 7,044` CLI & `6,632 / 6,623 / 6,677` HTTP Prefill, `c8` `+39.6%` to `459.9 / 564.3`, NEW `c16` `653.4 / 757.6` at `56.69 GiB` RSS, `137.5` med `c1`)
- **Direct-Gather `BM=128 BN=64 BK=128` 8-SG Padded `Ws[64×136]` MXFP4 MoE + Size-Adaptive `BN=128` Contiguous W2 (`metal/kernels_r6.metal`):** Eliminates the `moe_gather_x` DRAM copy (`w1`: `2.05 -> 1.42 ms/L` = **`1.44×` faster**, `w2`: `2.08 -> 1.68 ms/L` = **`1.24×` faster**), pairs zero-scatter contiguous `moe_mxfp4_w2_contig_r6` / `moe_mxfp4_w2_bn128_r6` (`B >= 3072`, halving `mid_sorted` DRAM reads from `12× -> 6×`) with inverse-gather `moe_combine_inv_r6`, and balanced `chunk_cap = 4704` (1-chunk 4K / 2-chunk 8K / 4-chunk 16K inside M5 Ultra SLC) — lifting `B=2048` prefill to **`7,242.0 tok/s`**, `4K/8K/16K` CLI cold prefill to **`7,142.8 / 7,105.9 / 7,043.8 tok/s`**, and Live HTTP cold prefill to **`6,632.0 / 6,622.7 / 6,676.9 tok/s`** (`+6.0%–+8.4%` vs R5, **`+13.4%`** faster than lossy oMLX `5,841`).
- **Move 37 Heterogeneous Per-Stream Marginal-Gain Bayes Packing (`HETERO_BATCH`) + Fixed Multi-Batch Q4 Draft Head (`gemv_q4_draft_head_r6_mb8`) + `MAX_SLOTS=16` (`c16`!):** Fixes R5's `B > 4` Q4 draft head bug (where slots `4..7` in `c8` had uncomputed draft logits) and adds online self-calibrated `t_ver_bt_ema_[65]` marginal-gain packing (`6/6` clean A/B sweep over `HETERO_BATCH=0` across `c4`/`c8`/`c16` `T=0.0` & `T=0.6`!) while keeping `c4 T=0` capped at `B_tot <= 12` and `use_nax >= 192` for **`4/4` bit-exact `c4 == c1`** — boosting `c8 T=0` by **`+39.6%`** (`329.4 -> 459.85 agg / 564.28 sum`), `c8 T=0.6` by **`+35.1%`** (`327.3 -> 442.30 agg`), and unlocking **`c16`** at **`653.39 agg / 757.60 sum`** (`T=0`) and **`594.59 / 696.80`** (`T=0.6`).
- **Multi-Slot `prefill_batch_cold` + Zero-`c1`-Penalty Atomic `TokGuard` Burst Coalescing + Split Lazy `kv_arena_`:** Coalesces simultaneous `c4`/`c8`/`c16` cold bursts into ONE batched GPU prefill pass (`c8` burst TTFT **`349 ms -> 133.2 ms` = `2.62×` faster!**; `0.000 ms` wait on `c1`), while Split Lazy `kv_arena_` allocates slot 0 eagerly (`0.53 GiB`) and slots `1..15` on demand — holding peak RSS after full `c16` + `16K` testing at **`56.69 GiB`** (`0.00 MB` swap!).
- **`NSActivityLatencyCritical` + `caffeinate -dims` + 3-Way Parallel Cold Start + 8→6→4→3-Gram PLD (`ngram_cooldown`) + Zero-Xcode Runtime Metal 4.1:** Prevents macOS SSH GPU frequency downclocking (`c1 T=0` lifts to **`137.49 med / 183.13 peak / 139.85 mean`**, `4K` warm cache drops to **`34.09 ms`**), launches Tekken detokenizer, Python tokenizer sidecar, and Metal weights in 3-way parallel (**`4.68 s`** ready for 16 slots!), and supports Zero-Xcode runtime Metal 4.1 `.metal` compilation (including `kernels_r5.metal` and `kernels_r6.metal`) on CommandLineTools-only Macs.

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
| `--slots` | `16` | `NEMOCHONK_SLOTS` | Number of concurrent lazy KV/GDP slots (`1..16`) |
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
| `NEMOCHONK_HETERO_BATCH` | `1` | Enable Move 37 per-stream marginal-gain Bayes packing (`c2..c16`, live `t_ver_bt_ema_[65]`) |
| `NEMOCHONK_BATCH_COLD_PF` | `1` | Pack simultaneous cold short bursts into ONE `prefill_batch_cold` GPU pass (`TokGuard` coalescing) |
| `NEMOCHONK_MOE_R6` | `1` | Enable direct-gather `BM=128 BN=64 BK=128` 8-SG padded `Ws[64×136]` MXFP4 MoE (`kernels_r6.metal`) |
| `NEMOCHONK_MOE_W2_CONTIG` | `1` | Enable zero-scatter contiguous MoE W2 + inverse-gather `moe_combine_inv_r6` |
| `NEMOCHONK_MOE_W2_BN128` | `1` | Enable `BN=128` W2 for `B >= 3072` (halves `mid_sorted` DRAM reads on 4K/8K/16K prefill) |
| `NEMOCHONK_MAX_CHUNK` | `4704` | Balanced prefill chunk cap (`1024..8192`; `4704` gives 1-chunk 4K / 2-chunk 8K / 4-chunk 16K inside SLC) |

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

Several Move 37 R4–R6 kernel designs, prefill algorithms, and architectural analyses were directly inspired by or informed by open-source community work on Apple Silicon Metal 4.1 + NAX and NemoChonk-Nano:

- **`@LazyLocalLLM` (Loaf)** — [X post (1M-context BF16 KV & M5 Ultra benchmarks)](https://x.com/LazyLocalLLM/status/2131403134408991219) and verified GitHub repository [`LazyLocalLLM/glm53-m5-ultra`](https://github.com/LazyLocalLLM/glm53-m5-ultra) (`engine/opt-v8b.patch`) — directly inspired our Move 37 R6 direct-gather `BM=128 BN=64 BK=128` 8-simdgroup padded `Ws[64×136]` threadgroup MXFP4 MoE prefill kernels (`moe_mxfp4_w1_relu2_r6` / `moe_mxfp4_w2_contig_r6`, `+44%` W1 / `+24%` W2 speedup).
- **`@u1tra_instinct` (`drowzeys`)** — Verified GitHub repository [`drowzeys/keys-Apple-M5U-TF-Full-GLM5.3-MLX-4bit`](https://github.com/drowzeys/keys-Apple-M5U-TF-Full-GLM5.3-MLX-4bit) — upstream Apple M5 Ultra Metal/TensorFold MoE kernels that `@LazyLocalLLM`'s patches built on.
- **`@ashxhart` (Ash Hart) & TensorFold contributors** — TensorFold Apple Silicon Metal engine architecture underlying the upstream M5 Ultra MoE work.
- **`@bleugreen` & Jun Kim (`@jundot`) (`oMLX` PR `#6203`)** — Zero-RSS two-stage GPU Batched Top-K (`1 <= K <= 64`) logits reduction (`topk_f32_stage1`/`topk_f32_stage2`) eliminating CPU vocabulary scans during `T>0` speculative verification and `c4`/`c8`/`c16` continuous batching.
- **Jun Kim (`@jundotkim` / `@jundot`)** — [oMLX `0.8.6` announcement on X](https://x.com/jundotkim/status/2133910274713522586), GitHub [`@jundot`](https://github.com/jundot), [oMLX `v0.8.6` release](https://github.com/jundot/omlx/releases/tag/v0.8.6), and [PR `#6593`](https://github.com/jundot/omlx/pull/6593) — Gram-matrix tiled-token Householder-3 Gated Delta Product prefill and M5 Ultra NemoChonk prefill/MTP benchmarks.
- **`@dsif2012`** — GitHub [`@dsif2012`](https://github.com/dsif2012) and [oMLX PR `#6580`](https://github.com/jundot/omlx/pull/6580) — zero-threadgroup-memory register-resident `execution_simdgroup` NAX Sparse MQA FlashPrefill (`sparse_mqa_nax.py`) and single-pass register-cached Wide Residual norm insights.
- **`@onthehub97`** — GitHub [`@onthehub97`](https://github.com/onthehub97) and [oMLX PR `#6567`](https://github.com/jundot/omlx/pull/6567) — NemoChonk architecture support and Lightning MTP design insights.
- **`@0xbrianh-dev`** — GitHub [`@0xbrianh-dev`](https://github.com/0xbrianh-dev) and [oMLX PR `#6583`](https://github.com/jundot/omlx/pull/6583) — Apple Silicon NAX decode optimizations and fused MXFP4 + clamped ReLU2 kernel ideas.
- **CHIP CAPTAIN (`@Chipthecaptain9`)** — [Wave 3 (`opt5`) lossless Metal kernel fusion post on X](https://x.com/Chipthecaptain9/status/2133850349278552153) — lossless Metal fusion strategy across MXFP4, Hyper-Connections (Wide Residual), Gated Delta Product, and DeepSeek Sparse Attention.
- **Niklas Lenz (`@niklaslenz_ai`) / `@AktorLab` (with `@lasse_ai`) & `tonyd2wild` (`@Tech2Wild`)** — [NemoChonk E32 recipe & MTP acceptance note on X](https://x.com/niklaslenz_ai/status/2133911473172738211) and [`tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark`](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) — empirical `d=3` MTP depth optimality analysis, exact BF16 clamped-ReLU2 rounding sensitivity, and `reasoning_effort` (`low`/`high`/`max`) characterization.

## License

MIT — see [LICENSE](LICENSE).
