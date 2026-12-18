# nemochonk-metal

Bare-metal **C++20 / Metal 4.1 (`MTL4CommandBuffer` + Hardware NAX)** inference engine and OpenAI/Anthropic-compatible HTTP server for **[`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** (`95.2B` total / `6.7B` active, hybrid `MistralLarge5` architecture: 40 blocks / 72 sublayers = 32 Gated Delta Product + 8 DeepSeek Sparse Attention + 28 Latent Shortcut MXFP4 512E MoE + 4 Dense FFN + Wide Residual + built-in 1-layer Megatron MTP) on Apple Silicon.

**100% Mathematically Lossless:** Full native **BF16** trunk + native **MXFP4 E2M1 + UE8M0** 512-expert MoE + exact bit-exact greedy (`T=0`) and Leviathan/Chen (`T>0`) speculative tree verification. *(Text-only in this release; Pixtral vision encoder not yet wired.)*

### Headline Verified Results (Apple M5 Ultra 512 GB, Move 37 R4)

- **Active Weights / Token:** `9.322 GB` (`106.3 tok/s` pure AR DRAM roofline at `990.7 GB/s`); `B=4` verify = `11.98 GB` (`12.1 ms` DRAM floor).
- **100% Bit-Exact Lossless:** Native BF16 trunk + native MXFP4 512E MoE + BF16 KV cache — beats lossy 8-bit-trunk oMLX `0.8.6` (`5,841 tok/s` 8K prefill, `139.3 tok/s` sampling decode) **live over HTTP** while keeping 100% lossless native weights.

| Metric | Control 0 (Exact PyTorch Ref) | Move 37 R3 | **Move 37 R4 Winner** | Gain / Status |
| --- | ---: | ---: | ---: | --- |
| **Cold Startup (4 slots, 24K ctx)** | — | `5.82 s` (`5.08 s` load) | **`5.77 s`** (`4.79 s` CLI load) | Aliased scratch `-480 MiB` (`1.99 GiB` CLI) |
| **Memory RSS / Swap Delta** | — | `56.55 GiB` / `0.0 MB` | **`56.56 GiB` / `0.0 MB`** | Stock `wired_limit_mb=0`, `0` IOGPU errors |
| **Greedy Parity (`math_ctrl0`, MTP & Tree)** | Reference | `16/16`, `6/6`, `8/8`, `4/4` | **`16/16` C0, `256/256` Tree, `6/6` c1, `4/4` c4, `8/8 PASS(-1)`** | **100% bit-exact lossless** |
| **`c1 T=0.0` HTTP (6 diverse prompts, 256 tok)** | `0.57 tok/s` | `132.54` med / `167.47` peak | **`135.25 tok/s` med / `171.93 tok/s` peak** (`177.36` CLI `d=3`) | **Beat R3 on all 6/6 prompts (`1.62×` AR roof)** |
| **`c1 T=0.6` HTTP Mean (Lossless Spec)** | — | `134.89 tok/s` | **`147.90 tok/s`** (`148.6` code / `185.3` math / `109.8` sys) | **`+9.6%` vs R3** (`+6.2%` vs lossy oMLX `139.3`) |
| **Thinking / `reasoning_effort` (`low`/`high`/`max`)** | — | `3/3 PASS` | **`163.01 tok/s`** (`171.2 / 170.1 / 147.8 tok/s`, **`3/3 PASS`**) | Exact `400` across all 3 |
| **`c4` Concurrent (`T=0.0`, `--batch-k -1`, 4 streams)** | — | `297.14` e2e / `364.21` sum | **`303.24 tok/s` agg e2e / `371.00 tok/s` sum** (`80.1–125.0`/stream) | **`+2.1%` vs R3 (`4/4` exact)** |
| **`c4` Concurrent (`T=0.6`, 4 streams)** | — | `290.10` e2e / `370.66` sum | **`290.15 tok/s` agg e2e / `358.54 tok/s` sum** | Exact Leviathan/Chen |
| **`4K` Cold Prefill (Live HTTP / CLI)** | `1.7 tok/s` | `5,350.4` (`810.6 ms`) / `6,207` | **`6,052.0 tok/s`** (`716.6 ms`) / **`6,675.8 tok/s` CLI** | **`+13.1%` HTTP vs R3 (`>6,000` target!)** |
| **`4K` Warm Prefix Cache TTFT** | — | `58.1 ms` (`4,313` cached) | **`56.6 ms`** (`4,313` cached, **`12.66×`** vs cold) | Zero-split in-pass snapshot |
| **`8K` Cold Prefill (Live HTTP / CLI)** | — | — | **`6,071.9 tok/s`** (`1,332.0 ms`) / **`6,647.3 tok/s` CLI** | **`+4.0%` HTTP / `+13.8%` CLI vs lossy oMLX `5,841`** |
| **`8K` Warm Prefix Cache TTFT** | — | — | **`57.3 ms`** (`8,064` cached, **`23.26×`** vs cold) | Pre-allocated GPU DMA pool |
| **`16K` Cold Prefill (Live HTTP / CLI)** | — | `5,553.5` (`3,370.7 ms`) / `6,073` | **`6,203.4 tok/s`** (`3,017.5 ms`) / **`6,623.6 tok/s` CLI** | **`+11.7%` HTTP vs R3 (`>6,000` target!)** |
| **`16K` Warm Prefix Cache TTFT** | — | `82.3 ms` (`18,695` cached) | **`62.6 ms`** (`18,695` cached, **`48.23×`** vs cold) | **`-24.0%` warm TTFT vs R3** |
| **`16K` Needle-in-a-Haystack (10/50/90%)** | — | `3/3 PASS` | **`3/3 PASS`** (`AMBER-3194`, `QUARTZ-4827`, `ZIRCON-9052`) | 100% long-context recall |
| **Anthropic `/v1/messages` (Sync & SSE)** | — | `2/2 PASS` | **`2/2 PASS`** (`NS=True, SSE=True`) | Full `thinking` + `text` blocks |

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
| `--slots` | `4` | `NEMOCHONK_SLOTS` | Number of concurrent KV/GDP slots |
| `--max-ctx` | `24576` | `MAX_CTX` | Maximum context length per slot |
| `--mtp-depth` | `3` | `NEMOCHONK_MTP_DEPTH` | Base MTP speculative depth |
| `--batch-k` | `-1` | `NEMOCHONK_BATCH_K` | `0`=Batched AR, `1..3`=Batched K-step MTP, `-1`=Adaptive Ragged K* |
| `--q4-head` / `--no-q4-head` | `true` | — | Use SLC-resident Q4 affine draft LM head |
| `--pld` / `--no-pld` | `true` | — | Enable zero-cost Prompt Lookup Decoding |

### Engine Tuning Environment Variables

| Env Var | Default | Description |
| --- | --- | --- |
| `NEMOCHONK_C1_ADAPT` | `1` | Enable GPU confidence-gated adaptive MTP depth (`d=2..5`) for `c1` |
| `NEMOCHONK_C1_TREE` | `1` | Enable bit-exact 2-branch speculative tree verification (`B=5`) for `c1` |
| `NEMOCHONK_C1_LEAF` | `0` | Enable extra leaf branch exploration |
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

- **Jun Kim (`@jundotkim` / `@jundot`)** — [oMLX `0.8.6` announcement on X](https://x.com/jundotkim/status/2133910274713522586), GitHub [`@jundot`](https://github.com/jundot), [oMLX `v0.8.6` release](https://github.com/jundot/omlx/releases/tag/v0.8.6), and [PR `#6593`](https://github.com/jundot/omlx/pull/6593) — Gram-matrix tiled-token Householder-3 Gated Delta Product prefill and M5 Ultra NemoChonk prefill/MTP benchmarks.
- **`@dsif2012`** — GitHub [`@dsif2012`](https://github.com/dsif2012) and [oMLX PR `#6580`](https://github.com/jundot/omlx/pull/6580) — zero-threadgroup-memory register-resident `execution_simdgroup` NAX Sparse MQA FlashPrefill (`sparse_mqa_nax.py`) and single-pass register-cached Wide Residual norm insights.
- **`@onthehub97`** — GitHub [`@onthehub97`](https://github.com/onthehub97) and [oMLX PR `#6567`](https://github.com/jundot/omlx/pull/6567) — NemoChonk architecture support and Lightning MTP design insights.
- **`@0xbrianh-dev`** — GitHub [`@0xbrianh-dev`](https://github.com/0xbrianh-dev) and [oMLX PR `#6583`](https://github.com/jundot/omlx/pull/6583) — Apple Silicon NAX decode optimizations and fused MXFP4 + clamped ReLU2 kernel ideas.
- **CHIP CAPTAIN (`@Chipthecaptain9`)** — [Wave 3 (`opt5`) lossless Metal kernel fusion post on X](https://x.com/Chipthecaptain9/status/2133850349278552153) — lossless Metal fusion strategy across MXFP4, Hyper-Connections (Wide Residual), Gated Delta Product, and DeepSeek Sparse Attention.
- **Niklas Lenz (`@niklaslenz_ai`) / `@AktorLab` (with `@lasse_ai`) & `tonyd2wild` (`@Tech2Wild`)** — [NemoChonk E32 recipe & MTP acceptance note on X](https://x.com/niklaslenz_ai/status/2133911473172738211) and [`tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark`](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) — empirical `d=3` MTP depth optimality analysis, exact BF16 clamped-ReLU2 rounding sensitivity, and `reasoning_effort` (`low`/`high`/`max`) characterization.

## License

MIT — see [LICENSE](LICENSE).
