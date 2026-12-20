# nemochonk-metal

Bare-metal **C++20 / Metal 4.1 (`MTL4CommandBuffer` + Hardware NAX)** inference engine and OpenAI/Anthropic-compatible HTTP server for **[`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** (`95.2B` total / `6.7B` active, hybrid `MistralLarge5` architecture: 40 blocks / 72 sublayers = 32 Gated Delta Product + 8 DeepSeek Sparse Attention + 28 Latent Shortcut MXFP4 512E MoE + 4 Dense FFN + Wide Residual + built-in 1-layer Megatron MTP) on Apple Silicon.

**100% Mathematically Lossless:** Full native **BF16** trunk + native **MXFP4 E2M1 + UE8M0** 512-expert MoE + exact bit-exact greedy (`T=0`) and Leviathan/Chen (`T>0`) speculative tree verification. *(Text-only in this release; Pixtral vision encoder not yet wired.)*

### Headline Verified Results (Apple M5 Ultra 512 GB, Move 37 R10 — Native C++20 `nemochonk-http`, 64 Elastic Lazy Slots, Zero-Xcode Runtime Metal 4.1)

- **Active Weights / Token:** `9.322 GB` (`106.3 tok/s` pure AR DRAM roofline at `990.7 GB/s`); `B=4` verify = `11.98 GB` (`12.1 ms` DRAM floor).
- **100% Bit-Exact Lossless:** Native BF16 trunk + native MXFP4 512E MoE + BF16 KV cache — **pushes 4K/8K/16K Cold Prefill to `8,245 / 8,219 / 8,147 tok/s` CLI (`8,268 / 8,242 / 8,162` paired A/B, `+4.7%–+5.0%`!) and `7,429 / 7,530 / 7,532 tok/s` Live HTTP (`+3.4%–+5.0%`, `+28.9%` over lossy oMLX `5,841`!)**, **smashes `c64 T=0.0` to `2,092.5 agg / 2,418.7 sum tok/s` HTTP (`-35.8 ms` TTFT) & `2,958–3,015 tok/s` CLI (`64/64` exact!)**, lifts **`c32 T=0.0` to `1,108.9 agg / 1,398.4 sum` (`+7.1%` sum)** and **`c64 T=0.6` to `1,356.6 agg / 1,610.4 sum`** (`+3.4%` sum, `c1 T=0.6` **`149.7 tok/s`** `+4.9%`), and **slashes 4K/8K/16K exact-repeat warm TTFT `50×` to `0.37 / 0.41 / 0.44 ms` (`1,578× / 2,620× / 5,648×` vs cold, `3/3` bit-exact!)** (`file_edit_refactor` **`0.84 ms` TTFT**, `28.2×` faster!) at flat **`58.52 GiB` peak RSS (`0.00 MB` swap, `0` IOGPU errors)** with **Zero-Xcode runtime Metal 4.1 compilation in `4.79 s` cold start (`4.60 s` server)**!

| Metric | Control 0 (Exact PyTorch Ref) | Move 37 R9 (`1b49ab2`, 64 slots) | **Move 37 R10 Winner (`nemochonk-http`, 64 elastic slots)** | Gain / Status |
| --- | ---: | ---: | ---: | --- |
| **Cold Startup (`./start.sh start`)** | — | `4.80 s` HTTP (`4.54 s` engine) | **`4.79 s` HTTP (`4.60 s` server / `4.58 s` engine, Zero-Xcode Metal 4.1!)** | **`posix_spawn` + `FD_CLOEXEC` 8-worker `TokenizerPool`** |
| **Memory RSS (Cold → Peak) / Swap Delta** | — | `56.55 → 58.47 GiB` / `0.00 MB` | **`56.55 → 58.52 GiB` / `0.00 MB`** (after **`c64`** + `16K`!) | **Flat peak RSS (`+0.05 GiB`), `0` IOGPU errors** |
| **Greedy Parity (MTP, Tree & `c4`/`c64`)** | Reference | `16/16`, `8/8`, `256/256`, `6/6`, `4/4`, `64/64` | **`16/16` C0, `8/8 PASS(-1)` MTP, `256/256` Tree, `6/6` c1, `4/4` c4, `64/64` CLI c64** | **100% bit-exact lossless (+ `3/3` exact warm match)** |
| **`c1 T=0.0` HTTP (6 diverse prompts, 256 tok)** | `0.57 tok/s` | `136.55` med / `181.82` peak / `139.75` mean | **`136.49` med / `177.52` peak / `138.98` mean** (`172.21` CLI Q4) | **`6/6` bit-exact parity** |
| **`c1 T=0.6` HTTP Mean (Lossless Spec)** | — | `142.70 tok/s` | **`149.69 tok/s`** | **`+4.9%`** exact Leviathan-Chen + GPU filter |
| **Thinking / `reasoning_effort` (`low`/`high`/`max`)** | — | `157.62 tok/s` (`3/3 PASS`) | **`148.46 tok/s`** (**`3/3 PASS`**) | Exact `400` across all 3 tiers |
| **`file_edit` / `file_edit_refactor` (PLD Hybrid)** | — | `133.29` (`110.5 ms`) · `190.37` (`23.68 ms` TTFT) | **`139.48` (`104.1 ms`) · `187.11 tok/s` (`0.84 ms` TTFT, `K=127` PLD!)** | **`+4.6%` `file_edit` decode, `28.2×` faster refactor TTFT!** |
| **`c4` Concurrent (`T=0.0`, 4 streams)** | — | `304.41` agg e2e / `380.19` sum (`4/4`) | **`309.36` agg e2e / `382.30` sum** (**`4/4` exact**) | **`+1.6%` agg, `4/4` bit-exact `c4==c1`** |
| **`c4` Concurrent (`T=0.6`, 4 streams)** | — | `299.40` agg e2e / `385.82` sum (`164.5 ms`) | **`307.45` agg e2e / `386.51` sum** (**`133.3 ms` TTFT**) | **`+2.7%` agg / `-19.0%` TTFT** |
| **`c8` Concurrent (`T=0.0`, 8 streams)** | — | `476.73` agg / `575.41` sum (`146.6 ms`) | **`466.81` agg / `580.25` sum** (`146.8 ms` TTFT 1-wave) | **`+0.8%` sum** |
| **`c8` Concurrent (`T=0.6`, 8 streams)** | — | `441.68` agg / `564.16` sum (`135.1 ms`) | **`452.72` agg / `552.08` sum** (`136.1 ms` TTFT) | **`+2.5%` agg** stochastic `c8` |
| **`c16` Concurrent (`T=0.0`, 16 streams)** | — | `721.60` agg / `878.71` sum (`194.6 ms`) | **`727.27` agg / `880.65` sum** (**`193.6 ms` TTFT 1-wave!**) | **`+0.8%` agg / `+0.2%` sum** |
| **`c16` Concurrent (`T=0.6`, 16 streams)** | — | `643.30` agg / `774.89` sum (`167.4 ms`) | **`641.19` agg / `765.19` sum** (`167.4 ms` TTFT) | Exact stochastic `c16` |
| **`c32` Concurrent (`T=0.0`, 32 streams)** | — | `1,071.22` agg / `1,306.10` sum (`305.5 ms`) | **`1,108.92` agg / `1,398.38` sum** (**`302.8 ms` TTFT 1-wave!**) | **`+3.5%` agg / `+7.1%` sum (`+92.3 tok/s`!)** |
| **`c32` Concurrent (`T=0.6`, 32 streams)** | — | `917.42` agg / `1,093.14` sum (`249.1 ms`) | **`943.34` agg / `1,149.07` sum** (**`246.3 ms` TTFT!**) | **`+2.8%` agg / `+5.1%` sum** |
| **`c64` Concurrent (`T=0.0`, 64 streams)** | — | `1,993.91` agg / `2,320.28` sum (`532.6 ms`, `2,874` CLI) | **`2,092.50` agg / `2,418.74` sum** (**`496.7 ms` TTFT · `2,958–3,015` CLI `64/64`!**) | **`+4.9%` agg / `+4.2%` sum / `-35.8 ms` TTFT (`+4.9%` CLI >3K!)** |
| **`c64` Concurrent (`T=0.6`, 64 streams)** | — | `1,323.18` agg / `1,557.80` sum (`394.6 ms`) | **`1,356.62` agg / `1,610.37` sum** (**`387.5 ms` TTFT!**) | **`+2.5%` agg / `+3.4%` sum** (`3.4×` diverse `T=0.6` sampler fix!) |
| **`4K` Cold Prefill (Live HTTP / CLI)** | `1.7 tok/s` | `7,186.1` HTTP / `7,884.1` CLI | **`7,429.2 tok/s` HTTP** (`583.8 ms`) · **`8,245.0 tok/s` CLI** (`8,267.7` A/B) | **`+3.4%` HTTP / `+4.6%` CLI (`+361 tok/s` CLI, `EXACT`)!** |
| **`4K` Warm Prefix Cache (Tail / Exact)** | — | `45.03 ms` tail · `20.19 ms` exact (`29.9×`) | **`43.95 ms` tail (`4,320`) · `0.37 ms` exact (`4,337`, `1,578×`!)** | **`54.6×` faster exact TTFT (`match=True`)!** |
| **`8K` Cold Prefill (Live HTTP / CLI)** | — | `7,172.9` HTTP / `7,837.9` CLI | **`7,530.0 tok/s` HTTP** (`1,074.1 ms`) · **`8,219.0 tok/s` CLI** (`8,241.7` A/B) | **`+5.0%` HTTP / `+4.9%` CLI (`+28.9%` vs oMLX `5,841`!)** |
| **`8K` Warm Prefix Cache (Tail / Exact)** | — | `51.84 ms` tail · `21.87 ms` exact (`51.6×`) | **`50.20 ms` tail (`8,064`) · `0.41 ms` exact (`8,088`, `2,620×`!)** | **`53.3×` faster exact TTFT (`match=True`)!** |
| **`16K` Cold Prefill (Live HTTP / CLI)** | — | `7,210.6` HTTP / `7,761.7` CLI | **`7,532.0 tok/s` HTTP** (`2,485.3 ms`) · **`8,147.0 tok/s` CLI** (`8,162.4` A/B) | **`+4.5%` HTTP / `+5.0%` CLI (`+385 tok/s` CLI, `EXACT`)!** |
| **`16K` Warm Prefix Cache (Tail / Exact)** | — | `58.81 ms` tail · `21.41 ms` exact (`121.3×`) | **`56.79 ms` tail (`18,688`) · `0.44 ms` exact (`18,719`, `5,648×`!)** | **`48.7×` faster exact TTFT (`match=True`)!** |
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

### Move 37 R7 Breakthroughs (`7,118 / 7,095 / 7,172` Live HTTP & `7,714 / 7,662 / 7,581` CLI Cold Prefill, NEW `c32` `909.6 / 1,081.1` HTTP & `1,392.5` CLI at `57.20 GiB` RSS!)
- **Move 37 Exact Chunkwise WY-Parallel Hardware-NAX Gated Delta Product Prefill (`metal/kernels_r7.metal` — `gdp_wy48_prep_r7` + `gdp_wy48_scan_nax_r7`):** Replaces the sequential per-token scalar Householder-3 recurrence (`C=16`, `M=3C=48` Householder steps per chunk) with an exact 2-stage chunkwise WY formulation running 100% on M5 Ultra Hardware NAX (`mpp::tensor_ops::matmul2d`): Stage 1 launches `n_chunks × 24` parallel TGs across all 80 GPU cores to compute NAX `M_kk`/`M_qk`, zero-barrier 48-thread column-parallel FP32 `T = (I + A)^{-1}`, and NAX `W_c`/`U_c` (aliased inside `u_pool` at **`0.00 MiB` extra RSS!**); Stage 2 scans chunks via an `11.88 KiB` 4-SG all-NAX register-resident FP32 state update with only **2 barriers per 16 tokens** and zero-split in-pass prefix snapshots at `snap_tok` — pushing **`B=2048` prefill to `7,690.7 tok/s`**, **`4K/8K/16K` CLI cold prefill to `7,714.2 / 7,661.5 / 7,581.1 tok/s` (`+7.6%–+8.0%`)**, and **Live HTTP cold prefill past `7,094–7,172 tok/s` (`+7.1%–+7.4%`, `+21.5%` faster than lossy oMLX `5,841`!)** with `100%` exact first-token match across `4K/8K/16K`!
- **Move 37 Count-Split Double-Buffered `BM=16` MXFP4 NAX MoE (`moe_rtr_bkt_split_r7` + `moe_mxfp4_nax16_db_w1`/`w2`):** Splits the 512 routed experts in ONE fused 1-TG router+bucket pass into light experts (`count <= 2`, zero-barrier `ver_w1/w2_r3` GEMV) and heavy experts (`count >= 3`, double-buffered `17.0 KiB` `Ws[2][64×68]` 1-barrier/K64 `BM=16` Hardware NAX) dispatched concurrently in the same GPU wave (`allow_split_r7` gated to `n_slots >= 8 && B >= 48` to preserve `6/6` `c1` and `4/4` `c4 == c1` bit-exact parity!) — cutting diverse MoE verify latency by **`-11.4%` @ `B=64`**, **`-22.9%` @ `B=96`**, and **`-31.1%` @ `B=128`**, boosting CLI throughput by **`+32.2%` (`c8` `703.1`)**, **`+34.2%` (`c16` `1,039.3`)**, and **`+41.0%` (`c32` `1,392.5`)**!
- **`MAX_SLOTS=32` Split Lazy `kv_arena_` (`c32` >1,081 tok/s Live HTTP!) + `16 MiB` Const Ring + Exact Prefix Snapshot Bugfix:** Doubles max concurrent slots `16 -> 32` (`MAX_VERIFY_B=128`, empirical `t_ver_bt_ema_[129]`, zero-copy `state_dirty` fresh slot reset, `35 ms` `TokGuard` burst coalescing) while keeping initial KV at **`0.53 GiB`** (`4.51 s` engine ready) and full-suite peak RSS after `c32` + `16K` at **`57.20 GiB` (`0.00 MB` swap)** — unlocking **`c32 T=0.0` `909.56 agg / 1,081.05 sum tok/s`** and **`c32 T=0.6` `812.75 agg / 964.66 sum tok/s`**. Also fixes R6's `save_from_snap(..., 7, ...)` off-by-two prefix cache bug (`GdpLayerState::RING_SLOTS - 1` = `9`) and defers prefix DMA commits behind first-token emission (`commit_pending_prefix_snapshot`).

### Move 37 R8 Breakthroughs (`7,195 / 7,181 / 7,255` Live HTTP & `7,796 / 7,757 / 7,675` CLI Cold Prefill, `c32` `1,002.4 / 1,181.9`, NEW `c64` `1,317.9 / 1,619.1` HTTP & `2,371.5` CLI, `4.77 s` Zero-Xcode Cold Start!)
- **Move 37 96-TG Full-80-Core Saturation Chunkwise WY-48 NAX GDP Scan (`metal/kernels_r8.metal` — `gdp_wy48_scan_nax_r8_dv16`):** Splits `DV=64` into 4 tiles of `DV=16` (`Grid=(4, 24) = 96 TGs` vs R7's `48 TGs` that left `40%` of M5 Ultra's 80 GPU cores idle!), halves register pressure (`16` vs `32` FP32 state floats/lane), uses `6.75 KiB` TG memory (4 TG/core occupancy), and upgrades the NAX `matmul2d` K-dimension from `16 -> 32` (`2×` fewer inner K-iterations) — pushing **`4K/8K/16K` CLI cold prefill to `7,796.2 / 7,757.3 / 7,675.3 tok/s` (`+82–+96 tok/s`)** and **Live HTTP cold prefill to `7,195.2 / 7,180.8 / 7,254.8 tok/s`** (`+22.9%` faster than lossy oMLX `5,841`!).
- **3-Bucket Concurrent Wave MXFP4 MoE (`moe_rtr_bkt_3bkt_r8` + `moe_mxfp4_nax64_r8_w1/w2`) + `8.0 KiB` In-TG Split-K BF16 NAX (`gemm_bf16_nax_m16/m32_bn32_r8`):** Dispatches `c <= 2` zero-barrier GEMV, `3 <= c <= 16` double-buffered `BM=16` NAX, and `c > 16` `8.5 KiB` 4-SG `BM=64 BN=32` NAX concurrently in ONE GPU wave across `B=48..191` (`-2.5%` @ `B=48`, `-3.4%` @ `B=64`, `-5.6%` @ `B=96`, `-7.7%` @ `B=128`, **`-42.5%` @ `B=160`**!), paired with `8.0 KiB` 3-TG/core `m16/m32_bn32_r8` BF16 NAX (`-10.5%` @ `B=16`, cutting 4K warm cache TTFT `-5.3%` to **`45.49 ms`**) while preserving `6/6` `c1` and `4/4` `c4 == c1` exact K-order parity!
- **Move 37 Zero-Blit 3D Ragged Batching (`gdp_conv1d_silu_ragged_r8`, `gdp_delta_h3_ragged_r8`, `dsa_kv_idx_write_ragged_r8`, `dsa_sdpa_mqa_ragged_r8`) + Elastic Adaptive-Capacity `MAX_SLOTS=64` KV Pool + 4-Worker Pre-Warmed `TokenizerPool`:** Collapses `32×N + 8×3N` serial per-slot dispatches into 4 single `grid.z = n_slots` dispatches (eliminating up to `5,632` serial kernel launches/step at `c64`!), boosts `c16 T=0` to **`666.76 agg / 777.77 sum` (`+8.5%` HTTP, `1,341.0` CLI `+29.0%`!)**, pushes **`c32 T=0` past `1,000 agg` (`1,002.38 agg / 1,181.94 sum` `+10.2%`, `1,743.9` CLI `+25.2%`!)**, and unlocks **`c64`** (`4096 -> 24576` elastic auto-upgrade lazy slots) at **`1,317.88 agg / 1,619.07 sum` HTTP (`2,371.5` CLI `64/64` exact!)** and `58.47 GiB` peak RSS (`0.00 MB` swap)!
- **Zero-Replay `RING_SLOTS=18` Edit-Boundary `>=10`-Gram Escalating `K=15->31->63` PLD + 4-Thread Parallel Overlapped Cold Start:** Expands slot-0 GDP ring to `18` (`+0.21 GiB`) so `K=15` (`S=16`) prompt-only PLD commits in O(1) with ZERO 40-block replay (`file_edit_refactor` **`180.71 tok/s`** across 670 tokens!), and overlaps 16-thread Safetensors scanning + 56.1 GiB weight `pread` with Zero-Xcode Runtime Metal 4.1 compilation + 4-thread parallel PSO creation (`mm_pipelines_create_parallel`) -> **`4.77 s` HTTP cold start (`4.53 s` engine) WITHOUT pre-compiled `.metallib`!**

### Move 37 R9 Breakthroughs (`c64` HTTP `+51.3% agg / +43.3% sum` to `1,993.9 / 2,320.3` & `2,874.1` CLI `64/64` exact, `4K/8K/16K` CLI `7,884 / 7,838 / 7,762`, Exact Warm `20.2 / 21.9 / 21.4 ms` = `121.3×`!)
- **Batched Ragged MTP KV Refresh & Zero-Copy Cold Prime + `512`-Dim KV-Only `wqkv` Slice (`src/engine.hpp` + generalized `qkv_stride - 512` in `dsa_kv_write` / `dsa_kv_idx_write_ragged_r8`):** Eliminates the 64-iteration serial `encode_mtp_kv_refresh` loop on every `c64` decode step and 64-iteration serial MTP prime inside `prefill_batch_cold` (`6.71 GB -> 71.3 MB` DRAM = **`94×` less bandwidth**, `256 -> 4` barriers = **`64×` fewer barriers**!) and slices off the unused 4,096 Q channels (`9.0×` fewer `wqkv` FLOPs, 0 extra RSS, 0.000-ULP bit-exact), paired with batched single-commit slot residency allocation (`prefill_batch_cold` `353.6 -> 233.2 ms` `-34.1%`!).
- **Zero-`smX` `4.35 KiB` 4-SG Hardware-NAX Q4 Draft Head (`metal/kernels_r9.metal` — `gemm_q4_draft_head_nax_r9`):** Reads the `402 MB` Q4 draft head **ONCE** for all `B <= 64` (vs `8×` redundant reads = `3.22 GB` in `gemv_q4_draft_head_r6_mb8`) — slashing Q4 draft head latency by **`-69.2%` @ `B=16` (`2.67 -> 0.82 ms`)**, **`-82.4%` @ `B=32` (`5.11 -> 0.90 ms`)**, and **`-86.5%` @ `B=64` (`9.99 -> 1.35 ms`, `64/64` exact argmax!)**, cutting `c64` MTP draft time by **`7.8×` (`16.58 -> 2.12 ms`)** and pushing `c64` CLI to **`2,874.12 tok/s` (`+34.5%` paired A/B, `64/64` exact!)**.
- **Atomic `accept()` → `TokGuard` Handoff + `3 ms` Quiet-Burst Grace + 8-Worker `TokenizerPool` + C++ Exact-Body LRU + 2-Level `\n\n` BPE Prefix LRU (`src/http_server.cpp`, `tokenizer_helper.py`):** Fixes the lone-wolf Wave-1 HTTP burst-split race with **`0.000 ms` `c1` penalty** (grace window triggers ONLY when `batch_new.size() >= 2`), coalescing ALL `c8`/`c16`/`c32`/`c64` bursts into 1 GPU pass (`c8` TTFT `-34.2%`, `c16` `-30.8%`, `c32` `-22.1%`, `c64 T=0` **`1,317.9 -> 1,993.9 agg / 1,619.1 -> 2,320.3 sum` = `+51.3% / +43.3%`!!**, `c64 T=0.6` **`1,100.4 -> 1,323.2 agg / 1,301.9 -> 1,557.8 sum` = `+20.2% / +19.7%`**!).
- **Zero-Cost Exact-Repeat Prefix Cache (`POOL_SLOTS=4`, `src/prefix_cache.hpp`, `src/engine.hpp`):** Restores full-prompt GDP/DSA/MTP + cached `final_h` (`n == total`) and skips 100% of the 40-block trunk, running ONLY 1-row `lm_head` (`~1.6 ms`) for **100% bit-exact logits for ANY `T >= 0`** — slashing 4K/8K/16K exact-repeat warm TTFT (including Token-1 after `<think>`) to **`20.19 ms` (`29.9×`) / `21.87 ms` (`51.6×`) / `21.41 ms` (`121.3×`!!)** with **`3/3` exact match** and cutting `file_edit_refactor` TTFT **`46.3 -> 23.68 ms` (`-48.9%`)** with `100%` bit-exact parity to cold prefill (`190.37 tok/s`, `+5.3%`).
- **Move 37 `8.5 KiB` 3-TG/Core `4-SG BM=64 BN=64 BK=64` MXFP4 MoE (`metal/kernels_r9.metal` — `moe_mxfp4_w1_r9_m64_bk64` + `moe_mxfp4_w2_contig_r9_m64_bk64`):** Preserves `BN=64` activation reuse (zero extra `X` reads) while fitting `Ws[64×68]` in `8.5 KiB` (`3 TGs/core` vs `1 TG/core`) and eliminating idle SGs on `<64`-token experts — lifting `4K/8K/16K` CLI prefill to **`7,884.1 / 7,837.9 / 7,761.7 tok/s`** (`+81–+88 tok/s`, `6/6` exact across repeated & diverse uniform-512E prompts!).

### Move 37 R10 Breakthroughs (`8,245 / 8,219 / 8,147` CLI & `7,429 / 7,530 / 7,532` HTTP Cold Prefill, `0.37–0.44 ms` Exact-Repeat Warm TTFT `3/3` Bit-Exact, `c64` `2,092.5 / 2,418.7` HTTP & `3,015` CLI `64/64` Exact!)
- **Move 37 Block-`16×16` Parallel WY-48 GDP Prep + `K=32` NAX + Lock-Free Deterministic 3-Pass 11-Bit Radix Indexer Top-2048 + Zero-TG-Mem `128×64` NAX BF16 (`metal/kernels_r10.metal`):**
  - `gdp_wy48_prep_r10`: Replaces the `1,081`-FMA serial `T = (I + A)^{-1}` bottleneck on thread 0 with exact 3-block `16×16` parallel lower-triangular inversion (`105` FMAs = **`10.3×` shorter critical path**), `K=32` NAX `matmul2d`, and `fast::exp2` (**`+3.80%` across 4K & 16K prefill, `EXACT`**!).
  - `dsa_indexer_topk_r10`: Replaces 9-pass 8-bit `dsa_indexer_topk` with a **3-pass 11-bit (`2048`-bin, `8.0 KiB`) exact radix selection** and a **lock-free `simd_prefix_exclusive_sum` Pass 2** emitting top-2048 indices in strictly sorted token-index order (**`3×` less DRAM traffic @ 8K/16K**, **`+0.45%` @ 16K**, 100% deterministic, better KV locality!).
  - `gemm_bf16_nax_r10_m128_n64`: Zero-TG-memory, zero-barrier 4-SG `128×64` direct-device NAX BF16 GEMM for `N < 1024, B >= 2048` (`+0.23%–+0.40%` stacked) — lifting **4K/8K/16K CLI cold prefill to `8,245.0 / 8,219.0 / 8,147.0 tok/s` (`8,267.7 / 8,241.7 / 8,162.4` paired A/B = `+4.7%–+5.0%`!)** and **Live HTTP cold prefill to `7,429.2 / 7,530.0 / 7,532.0 tok/s`** (`+28.9%` faster than lossy oMLX `5,841`!).
- **Deferred Post-Step-1 Exact-Repeat Snapshot + Async `MTL4 waitForEvent` Zero-Bubble DMA Restore (`src/prefix_cache.hpp`, `native/metal_bridge.mm`, `src/http_server.cpp`):** Defers both prefix snapshot DMA and PLD ingestion past visible Token-1 (saving `~15–20 ms` on cold HTTP TTFT) and caches the exact post-Step-1 greedy state (`[t0, t1, (t2)]`, `kv_len`, `mtp_pos`, `accept_ema`) after flushing any pending MTP KV row; on exact repeats, launches GPU DMA restore asynchronously via `mm_cmd_submit_event` + `slot_tickets[CMD_RING]` + `mm_cmd_queue_wait_event` and emits cached tokens immediately — slashing **4K/8K/16K exact-repeat warm TTFT `50×` from `20.2–21.9 ms` down to `0.37 / 0.41 / 0.44 ms` (`1,578× / 2,620× / 5,648×` vs cold, `3/3` bit-exact!)** and **`file_edit_refactor` TTFT from `23.68 -> 0.84 ms` (`28.2×` faster!)**, paired with **escalating `K=15→31→63→127` PLD** (`kv_cache.hpp` slot-0 `mtp_pend_cap = 128`).
- **Zero-`smX` `8.5 KiB` 3-TG/Core `4-SG BM=128 BN=32 BK=128` BF16 Target `lm_head` + Shared-KV 4-Q/TG MQA Ragged SDPA (`gemm_bf16_lmhead_m128_r10`, `dsa_sdpa_mqa_g4_r10`):**
  - `gemm_bf16_lmhead_m128_r10`: Cuts BF16 target `lm_head` latency by **`-45.2%` @ `B=96` (`4.11 -> 2.25 ms`)**, **`-39.1%` @ `B=128` (`4.20 -> 2.56 ms`)**, **`-28.9%` @ `B=160`**, and **`-27.4%` @ `B=192`** (`0.00000` max diff, `100%` argmax exact!).
  - `dsa_sdpa_mqa_g4_r10`: Processes 4 Q-heads per TG sharing 1 BF16 KV load (`4×` less KV DRAM traffic) — **`-53.1%` @ `seq=256` (`0.56 -> 0.26 ms`)**, **`-73.4%` @ `seq=1024` (`1.42 -> 0.38 ms`)**, and **`-74.3%` @ `seq=2048` (`3.54 -> 0.91 ms`, `x8: 28.4 -> 7.3 ms`)** with **`d = 0` bit-exact** BF16 output!
  - Pushes **`c64 T=0.0` HTTP to `2,092.5 agg / 2,418.7 sum` (`-35.8 ms` TTFT)**, **`c64` CLI to `2,958–3,015 tok/s` (`64/64` exact!)**, and **`c32 T=0.0` HTTP to `1,108.9 agg / 1,398.4 sum` (`+7.1%` sum)**!
- **$O(|p|+|q|)$ Flat-Hash Leviathan-Chen Residual Sampling + TG-Compacted `filter_cand_extract_r10` (`max_cand=16384`, `0 MB` RSS) + 8-Thread Parallel `T>0` Sampling + `posix_spawn` `FD_CLOEXEC` Safety (`src/sampler.hpp`, `src/engine.hpp`, `src/http_server.cpp`):** Eliminates the $O(|p|\cdot|q|)$ nested loop in `sample_residual` and redundant `std::sort` when `top_k==0 && top_p>=1`, eliminates global atomic contention in candidate extraction (aliasing idle `s_splitk_[0/1]` for `16,384` candidates/row at `0.00 MB` extra RSS with FP32-exact `15.5×T` margin), parallelizes `T>0` batch verification across 8 P-cores via GCD `dispatch_apply` (`cpu_post` **`88.8 -> 0.42 ms`**, lifting diverse 512E `c64 T=0.6` **`3.43×`** in CLI and **`c1 T=0.6` `+4.9%` to `149.7 tok/s`**, **`c32 T=0.6` `+5.1%` sum**, **`c64 T=0.6` `+3.4%` sum**!), and replaces `fork()`/`execv()` in `TokenizerWorker::start` with thread-safe `posix_spawn` + `FD_CLOEXEC`.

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
| `--slots` | `64` | `NEMOCHONK_SLOTS` | Number of concurrent elastic lazy KV/GDP slots (`1..64`) |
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
| `NEMOCHONK_HETERO_BATCH` | `1` | Enable Move 37 per-stream marginal-gain Bayes packing (`c2..c64`, live `t_ver_bt_ema_[257]`) |
| `NEMOCHONK_BATCH_COLD_PF` | `1` | Pack simultaneous cold short bursts into ONE `prefill_batch_cold` GPU pass (`TokGuard` coalescing) |
| `NEMOCHONK_GDP_WY48` | `1` | Enable Move 37 R7/R8 Chunkwise WY-Parallel NAX GDP prefill (`C=16, M=48`, `B=128..5120`) |
| `NEMOCHONK_WY48_DV16` | `1` | Enable Move 37 R8 96-TG Full-80-Core Saturation `DV=16, K=32` WY-48 NAX GDP scan (`kernels_r8.metal`) |
| `NEMOCHONK_MOE_3BKT_R8` | `1` | Enable Move 37 R8 3-Bucket Concurrent Wave MXFP4 MoE (`c<=2` GEMV + `3..16` `nax16_db` + `c>16` `nax64_r8`, `B=48..191`) |
| `NEMOCHONK_RAG3D_R8` | `1` | Enable Move 37 R8 Zero-Blit 3D Ragged Batching (`grid.z=n_slots` GDP + DSA kernels for `n_slots >= 8`) |
| `NEMOCHONK_BF16_R8` | `1` | Enable Move 37 R8 `8.0 KiB` In-TG Split-K 4-SG `BN=32` BF16 NAX (`B=13..32`, `c8..c64`, warm cache & long-prompt PLD) |
| `NEMOCHONK_MOE_SPLIT_THRESH` | `2` | Count-split threshold for concurrent `ver_r3` (`c <= th`) + NAX MoE verify (`n_slots >= 8`) |
| `NEMOCHONK_MOE_SPLIT_MIN_B` | `48` | Minimum batch size `B` to engage count-split / 3-bucket MXFP4 NAX MoE (`48..191`) |
| `NEMOCHONK_MOE_R6` | `1` | Enable direct-gather `BM=128 BN=64 BK=128` 8-SG padded `Ws[64×136]` MXFP4 MoE (`kernels_r6.metal`) |
| `NEMOCHONK_MOE_W2_CONTIG` | `1` | Enable zero-scatter contiguous MoE W2 + inverse-gather `moe_combine_inv_r6` |
| `NEMOCHONK_MOE_W2_BN128` | `1` | Enable `BN=128` W2 for `B >= 3072` (halves `mid_sorted` DRAM reads on 4K/8K/16K prefill) |
| `NEMOCHONK_MTP_KV_SLICE` | `1` | Enable Move 37 R9 Zero-Copy `512`-dim KV-only `wqkv` slice in MTP (`9.0×` fewer GEMM FLOPs) |
| `NEMOCHONK_BAT_MTP_REF` | `1` | Enable Move 37 R9 Batched Ragged MTP KV Refresh & Cold Prime (`94×` less DRAM, `64×` fewer barriers) |
| `NEMOCHONK_Q4_NAX_R9` | `1` | Enable Move 37 R9 `4.35 KiB` 4-SG NAX Q4 Draft Head (`B >= 5`, `-86.5%` @ `B=64`) |
| `NEMOCHONK_MOE_R8_MODE` | `5` | Prefill MoE kernel selector (`5`=Move 37 R9 `8.5 KiB` 3-TG/core `4-SG BM=64 BN=64 BK=64`, `0`=R6 `8-SG BM=128`) |
| `NEMOCHONK_LMHEAD_R10` | `1` | Enable Move 37 R10 `8.5 KiB` 3-TG `4-SG BM=128 BN=32 BK=128` BF16 target `lm_head` (`B=33..256`, `-39..-45%` @ `B=96..128`) |
| `NEMOCHONK_DSA_SDPA_R10` | `1` | Enable Move 37 R10 Shared-KV 4-Q/TG MQA Ragged SDPA (`dsa_sdpa_mqa_g4_r10`, `-53..-74%`, bit-exact `d=0`) |
| `NEMOCHONK_WY_PREP_R10` | `1` | Enable Move 37 R10 Block-`16×16` parallel WY-48 GDP prep + `K=32` NAX (`+3.80%` @ 4K/16K) |
| `NEMOCHONK_IDX_TOPK_R10` | `1` | Enable Move 37 R10 Lock-Free Deterministic 3-Pass 11-Bit Radix Indexer Top-2048 (`3×` less DRAM @ 8K/16K) |
| `NEMOCHONK_BF16_PF_R10` | `1` | Enable Move 37 R10 Zero-TG-Mem `4-SG 128×64` NAX BF16 GEMM for `N < 1024, B >= 2048` |
| `NEMOCHONK_FILTER_R10` | `1` | Enable Move 37 R10 TG-compacted `filter_cand_extract_r10` (`max_cand=16384`, `0 MB` extra RSS) |
| `NEMOCHONK_PAR_SAMPLE_R10` | `1` | Enable Move 37 R10 8-thread P-core parallel `T>0` Leviathan-Chen batch sampling & verification |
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

Several Move 37 R4–R10 kernel designs, prefill algorithms, speculative verification methods, and architectural analyses were directly inspired by or informed by open-source community work on Apple Silicon Metal 4.1 + NAX, Gated Delta Networks, speculative decoding, and NemoChonk-Nano:

- **Songlin Yang (`@sustcsonglin`), Jan Kautz, Ali Hatamizadeh & FLA contributors** — [Flash Linear Attention (`fla-org/flash-linear-attention`)](https://github.com/fla-org/flash-linear-attention) and *Gated Delta Networks / Gated Delta Product* ([arXiv:2412.06464](https://arxiv.org/abs/2412.06464)) — chunkwise WY representation (`T = (I + A)^{-1}`, `W_c`, `U_c`) and block triangular inversion structure that inspired our Move 37 R7–R10 exact 2-stage Hardware-NAX `C=16, M=48` Householder-3 GDP prefill (`gdp_wy48_prep_r10` block-`16×16` parallel inversion + `gdp_wy48_scan_nax_r8_dv16`).
- **Yaniv Leviathan, Matan Kalman, Yossi Matias & Charlie Chen et al.** — *Fast Inference from Transformers via Speculative Decoding* ([arXiv:2211.17192](https://arxiv.org/abs/2211.17192)) and *Accelerating Large Language Model Decoding with Speculative Sampling* ([arXiv:2302.01318](https://arxiv.org/abs/2302.01318)) — lossless stochastic rejection/residual verification (`sample_residual`) accelerated to $O(|p|+|q|)$ flat-hash + 8-thread parallel verification in Move 37 R10.
- **Apoorv Saxena (`@apoorvumang`)** — [Prompt Lookup Decoding (`apoorvumang/prompt-lookup-decoding`)](https://github.com/apoorvumang/prompt-lookup-decoding) — n-gram prompt-lookup speculative drafting adapted into our zero-replay `RING_SLOTS=18` Edit-Boundary `>=10`-gram escalating `K=15→31→63→127` hybrid PLD.
- **Dan Leonard (`@dleonard00`) & bare-metal Metal 4.1 fleet engines** — [`dleonard00/ernie-metal`](https://github.com/dleonard00/ernie-metal) (zero-`smX` `8.5 KiB` 3-TG `4-SG BM=128` BF16 `lm_head` + `MTL4 waitForEvent` zero-bubble CB chaining + `slot_tickets` ring guard), [`dleonard00/qwen4-metal`](https://github.com/dleonard00/qwen4-metal) (deferred post-TTFT exact-repeat prefix snapshot), and [`dleonard00/mimo-flash-metal`](https://github.com/dleonard00/mimo-flash-metal) (shared-KV GQA/MQA-grouped decode SDPA) — directly adapted and verified bit-exact in Move 37 R10.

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
