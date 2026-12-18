# nemochonk-metal

Bare-metal **C++20 / Metal 4.1 (`MTL4CommandBuffer` + Hardware NAX)** inference engine and OpenAI/Anthropic-compatible HTTP server for **[`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** (`95.2B` total / `6.7B` active, hybrid `MistralLarge5` architecture: 40 blocks / 72 sublayers = 32 Gated Delta Product + 8 DeepSeek Sparse Attention + 28 Latent Shortcut MXFP4 512E MoE + 4 Dense FFN + Wide Residual + built-in 1-layer Megatron MTP) on Apple Silicon.

**100% Mathematically Lossless:** Full native **BF16** trunk + native **MXFP4 E2M1 + UE8M0** 512-expert MoE + exact bit-exact greedy (`T=0`) and Leviathan/Chen (`T>0`) speculative tree verification. *(Text-only in this release; Pixtral vision encoder not yet wired.)*

### Headline Verified Results (Apple M5 Ultra 512 GB, Move 37 R2)

- **Active Weights / Token:** `9.322 GB` (`106.3 tok/s` pure AR DRAM roofline at `990.7 GB/s`); `B=4` verify = `11.98 GB` (`12.1 ms` DRAM floor).

| Metric | Control 0 (Exact PyTorch Ref) | Move 37 R1 | **Move 37 R2 Winner** | Gain / Status |
| --- | ---: | ---: | ---: | --- |
| **Cold Startup (4 slots, 24K ctx)** | — | `8.90 s` | **`5.25 s`** (`4.87 s` load) | **1.70× faster vs R1** |
| **Memory RSS / Swap Delta** | — | `57.91 GiB` / `0 MB` | **`56.53 GiB` cold (`57.90 GiB` post-16K) / `0.0 MB`** | Stock `wired_limit_mb=0` |
| **Greedy Parity (`math_ctrl0`, MTP & Tree)** | Reference | `16/16` exact | **`16/16` C0, `6/6` 256-tok, `8/8 PASS(-1)`, `256/256` tree** | **100% bit-exact lossless** |
| **`c1 T=0.0` (6 diverse prompts, 256 tok)** | `0.57 tok/s` | `135.97` med / `148.90` peak | **`133.78 tok/s` med / `156.91 tok/s` peak** (`146.6` R1 set) | **`235–257×` vs Ref** (`1.48×` AR roof) |
| **`c1 T=0.6` Mean (Lossless Spec)** | — | `121.89 tok/s` | **`119.64 tok/s`** (`55.25%` MTP acc, `3.32` tok/cycle) | Leviathan/Chen lossless |
| **Thinking / `reasoning_effort` (`low`/`high`/`max`)** | — | `183.63 tok/s` | **`177.61 tok/s`** (`167.4 / 174.7 / 163.1 tok/s`, `3/3 PASS`) | Exact `400` across all 3 |
| **`c4` Concurrent (`T=0.0`, `--batch-k 1`, 4 streams)** | — | `290.47` e2e / `331.16` sum | **`301.53 tok/s` agg e2e / `338.80 tok/s` sum** (`79.7–90.7`/stream) | **`529×` vs Ref** (`+3.8%` vs R1) |
| **`c4` Concurrent (`T=0.6`, 4 streams)** | — | `257.97` e2e / `293.47` sum | **`278.91 tok/s` agg e2e / `304.77 tok/s` sum** | **+8.1% vs R1** |
| **`4K` Cold Prefill** | `1.7 tok/s` | `4,331.3 tok/s` (`927 ms`) | **`4,659.5 tok/s`** (`861.9 ms` TTFT) | **`2,740×` vs Ref** (`+7.6%` vs R1) |
| **`4K` Warm Prefix Cache TTFT** | — | `76.5 ms` (`12.12×`) | **`70.2 ms`** (`3,988` cached, **`12.28×`** vs cold) | **-8.2% TTFT vs R1** |
| **`16K` Cold Prefill** | — | `4,220.2 tok/s` | **`4,675.4 tok/s`** (`3.43 s` TTFT) | **+10.8% vs R1** |
| **`16K` Warm Prefix Cache TTFT** | — | `105.3 ms` | **`97.7 ms`** (`16,001` cached, **`35.09×`** vs cold) | **-7.2% TTFT vs R1** |
| **`16K` Needle-in-a-Haystack (10/50/90%)** | — | `3/3 PASS` | **`3/3 PASS`** (`AMBER-3194`, `QUARTZ-4827`, `ZIRCON-9052`) | 100% long-context recall |
| **Anthropic `/v1/messages` (Sync & SSE)** | — | `2/2 PASS` | **`2/2 PASS`** (`391` / `391`) | Full `thinking` + `text` blocks |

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
| `--batch-k` | `1` | `NEMOCHONK_BATCH_K` | `0`=Batched AR, `1..3`=Batched K-step MTP, `-1`=Adaptive Bayes K* |
| `--q4-head` / `--no-q4-head` | `true` | — | Use SLC-resident Q4 affine draft LM head |
| `--pld` / `--no-pld` | `true` | — | Enable zero-cost Prompt Lookup Decoding |

### Engine Tuning Environment Variables

| Env Var | Default | Description |
| --- | --- | --- |
| `NEMOCHONK_C1_ADAPT` | `1` | Enable GPU confidence-gated adaptive MTP depth (`d=2..5`) for `c1` |
| `NEMOCHONK_C1_TREE` | `1` | Enable bit-exact 2-branch speculative tree verification (`B=5`) for `c1` |
| `NEMOCHONK_C1_LEAF` | `0` | Enable extra leaf branch exploration |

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

## License

MIT — see [LICENSE](LICENSE).
