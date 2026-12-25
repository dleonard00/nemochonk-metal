# nemochonk-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A custom bare-metal C++ and Apple Metal 4.1 (Apple's low-level GPU programming interface) inference engine and native HTTP server for Mistral's **`NemoChonk-Nano-95B-A7B-Preview`** (95.2 billion total / 6.7 billion active parameters), specifically optimized for a **single Apple M5 Ultra Mac Studio (512 GB unified memory)**. It runs the model's full native **1,048,576-token (1M)** context window, full native 16-bit brain floating-point (`BF16`) dense trunk, 4-bit microscaling (`MXFP4`) 512-expert Mixture-of-Experts layers, hybrid linear Gated Delta Product and sparse attention layers, and built-in Multi-Token Prediction speculative drafter with **100% mathematically lossless, bit-exact output**. *(Text-only in this release; Pixtral vision is not yet wired.)*

## Performance at a Glance

![NemoChonk-Nano 95B Performance Comparison](docs/performance.svg)

All benchmarks were measured end-to-end over the live HTTP server on a single Apple M5 Ultra Mac Studio (512 GB unified memory) with stock macOS memory settings and zero swap usage. *(For reference, the exact PyTorch baseline runs at 0.57 tokens/s single-user and 1.7 tokens/s on 4K prompt reading.)*

| Workload | Initial Metal Engine | This Engine | Improvement |
| --- | ---: | ---: | --- |
| **Single-User Speed (temperature 0.0)** | 129.3 med / 165.4 peak tokens/s *(PyTorch: 0.57)* | **136.5 median / 177.5 peak tokens/s** | **+5.6% median / +7.3% peak** (**240x** over PyTorch; 100% bit-exact) |
| **Single-User Speed (temperature 0.6)** | 134.9 tokens/s *(128.3 r3)* | **149.7 tokens/s** | **+11% faster** (**+17%** vs r3; lossless sampling) |
| **Thinking Mode (`reasoning_effort`)** | 155.9 tokens/s *(short-reply r3)* | **148.5 tokens/s** | **3/3 effort tiers pass** (`low`/`high`/`max`; parity within run variance) |
| **Code & File Editing / Refactoring** | 129.3 tokens/s *(no prompt-lookup)* | **139.5 / 187.1 tokens/s** | **+7.9% / +45% faster** (0.84 ms refactor latency, 28x faster) |
| **4 Simultaneous Users (temperature 0.0 / 0.6)** | 290.5 / 258.0 tokens/s | **309.4 / 307.5 end-to-end (382.3 / 386.5 combined)** | **+6.5% / +19% e2e**; **4/4 bit-exact** parity |
| **64 Simultaneous Users (temperature 0.0 / 0.6)** | 290.5 *(4-user initial max)* | **2,092.5 / 1,356.6 end-to-end (2,418.7 / 1,610.4 combined)** | **7.2x higher throughput (3,015 raw)** |
| **Long-Prompt Reading (4K / 8K / 16K Cold)** | 5,350.0 / n/a / 4,220.0 tokens/s | **7,429.2 / 7,530.0 / 7,532.0 tokens/s** *(8,147–8,245 raw)* | **+39% at 4K / +78% at 16K; 3/3 recall** |
| **Full Native 1M Context (64K → 1.01M Cold)** | 24,576 token cap | **7,236 → 3,230 tok/s prefill / 147.1 → 35.6 tok/s decode** | **42.7x context (4/4 strict NIAH PASS up to 1,011,283 tok)** |
| **Exact Repeat Prompt Latency (4K–16K / 991K)** | 82.3 ms *(16K)* | **0.37–0.44 ms (4K–16K) / 0.24 s (991K)** | **187x–5,648x (16K) / 1,268x faster at 1M** |
| **Cold Start / Memory Footprint** | 8.90 s | **4.61 s / 56.6 GiB cold RSS (69.0→121.0 GiB phys at 1M, 0 MB swap)** | **1.9x faster start; 64 elastic 1M slots** |

### Verified Full Native 1,048,576 (1M) Context Ladder

Measured live over HTTP (`max_ctx=1,048,576`, `slots=64`, strict verbatim answer-content recall at 50% depth, 0.00 MB swap growth):

| Tier | Actual Prompt Tokens | Recall | Cold Prefill (TTFT) | Post-Prefill Decode | Server RSS / Peak Phys Footprint |
| --- | ---: | :---: | ---: | ---: | ---: |
| **64K** | 64,104 | **PASS** | **7,235.8 tok/s** *(8.86 s)* | **147.1 tok/s** | 57.4 GiB / 121.0 GiB |
| **256K** | 259,208 | **PASS** | **5,898.4 tok/s** *(43.95 s)* | **91.0 tok/s** | 57.4 GiB / 121.0 GiB |
| **512K** | 499,329 | **PASS** | **4,839.3 tok/s** *(103.18 s)* | **68.8 tok/s** | 57.4 GiB / 121.0 GiB |
| **1M** | **1,011,283** | **PASS** | **3,229.8 tok/s** *(313.11 s)* | **35.6 tok/s** | 57.4 GiB / 121.0 GiB *(0.00 MB swap)* |

Back-to-back A/B against the prior 24K server confirmed **zero short-context regression** across every regime: **99.1%** single-user `T=0.0` retention (6/6 bit-exact parity), **98.3%** `T=0.6` retention, **98.9–100.2%** concurrent `c4–c64` retention (`1,525 agg / 1,939 sum tok/s` at `c64` on the verification suite), **99.6–99.9%** cold 4K/16K prefill retention, identical **56.6 GiB** cold RSS, and a **`0.24 s`** warm prefix-cache hit on a **991,431-token** repeat prompt (**1,268x** faster than cold 1M).

## Quality & Accuracy (gBench)

Evaluated live over HTTP on the local `gBench` suite (Dec 2026):

- **Tier 1 Golden Set:** **PASS 14/14** (100%)
- **Tier 2 Evals (`--eval-limit 10`, 8/8 text suites):** **66.8%** raw overall | **71.8%** nuanced adjusted (+5.0)
- **Standout Suites:** `mmlu_redux` **100.0%**, `seal_tools` **88.4%**, `amc_aime` **80.0%**, `multilingual_mmlu` **80.0%**
- **API, Reasoning & Protocol Parity:** Verified **3/3** structured OpenAI `tool_calls` (streaming, non-streaming, and `role: "tool"` round-trip), **3/3** `reasoning_effort` levels (`low`/`high`/`max`, plus `reasoning_effort: "none"` and `chat_template_kwargs.enable_thinking: false` compatibility), Anthropic `/v1/messages` (streaming & non-streaming), OpenAI `/v1/completions`, **3/3** clean HTTP `400` over-context guards (`1.21M` tokens rejected in `0.3–0.4 s`), and 10-second SSE keep-alive heartbeats during multi-minute 1M streaming prefills.

## What This Engine Accomplishes

- **Full Native 1M Context & Over 7,500 Tokens/s Prompt Reading:** Runs NemoChonk-Nano's 40-block hybrid architecture — combining 32 Gated Delta Product linear-attention layers, 8 DeepSeek Sparse Attention layers, and 512-expert Mixture-of-Experts — across its entire native **1,048,576-token** window at **7,236–7,532 tokens/s** (4K–64K) and **3,230 tokens/s** at **1,011,283 tokens** with **4/4 strict-content Needle-in-a-Haystack recall** and **0.00 MB swap**.
- **100% Bit-Exact Lossless Output:** Matches the exact PyTorch reference token-for-token across deterministic single-user generation, speculative tree verification, 4-user and 64-user batches, and exact repeat-prompt caching, with mathematically exact stochastic verification at non-zero temperatures.
- **Sub-Millisecond Short Repeats, 0.24 s 1M Cache Hits & 64-User Scaling:** Answers repeated 4K–16K prompts in **0.37–0.44 ms**, repeated **991K-token** prompts in **0.24 s** (**1,268x** speedup), and scales smoothly to **64 simultaneous users** with zero cold-memory growth (**56.6 GiB** cold RSS, **69.0→121.0 GiB** peak `phys_footprint` under 1M + `c64` stress, **0 MB swap**).
- **Native C++ Server with Zero-Xcode Metal 4.1 Fallback:** Boots in **4.61 seconds** with official Mistral Tekken tokenization, `reasoning_effort` support (`low`/`high`/`max` + `none`/`enable_thinking=false` compatibility), clean HTTP `400` context-length validation, and OpenAI (`/v1/chat/completions`, `/v1/completions`) plus Anthropic (`/v1/messages`) streaming and non-streaming APIs.

## How We Achieved These Improvements

- **Elastic 64-Slot 1M Sparse KV & 32-Bit Radix Indexer:** Each sparse-attention layer manages its own dedicated elastic Metal buffer (growing lazily across `4K → 24K → 64K → 128K → 256K → 512K → 1M` tiers and shrinking idle slots under a soft `64 GiB` budget), keeping cold RSS flat at **56.6 GiB**. Fixing 16-bit tie-break truncation in the 3-pass 11-bit radix top-2048 indexer enables exact 32-bit indexing past 65,536 tokens with zero extra threadgroup memory, while sub-batched NAX prefill caps indexer score scratch at a fixed 768 MiB inside shared scratch space.
- **Parallel Chunkwise Matrix-Accelerated Linear Attention:** Replacing the sequential per-token Householder recurrence in all 32 Gated Delta Product layers with an exact two-stage chunkwise matrix formulation — including block-parallel triangular matrix inversion (a **10.3x** shorter critical path) and 96-group full-80-core scans — propelled cold 16K prompt reading from **4,220** to **7,532 tokens/s** (**8,147 tokens/s** raw) and sustains **3,230 tokens/s** across a full **1.01M-token** prompt.
- **Direct-Gather Mixture-of-Experts & Lock-Free Sparse Attention:** Compact 8.5 KB direct-gather 4-bit Mixture-of-Experts kernels eliminate intermediate memory copies across 512 experts, while the lock-free 3-pass 11-bit radix top-2048 indexer and shared-memory multi-query attention cut sparse-attention latency by **53%–74%**.
- **Zero-Replay Speculative Trees & Batched Multi-Token Prediction:** Keeping a small ring buffer of Gated Delta Product states lets rejected speculative branches roll back in constant time with zero layer replay. Combined with a compact 4-bit draft output head (up to **86.5%** faster at 64 users), batched ragged GPU kernels eliminating over 5,600 serial launches per step, and escalating prompt-lookup decoding up to 127 tokens, both single-user and 64-user speeds surged.
- **Sub-Millisecond Short Cache, Chunked 12 GiB 1M Prefix Cache & Parallel Tokenization:** A 4-slot hot pool handles repeated 4K–16K prompts in **0.37–0.44 ms** (**5,648x** faster than cold 16K), while a separate chunked 12 GiB dynamic long-prefix cache restores **991K-token** contexts in **0.24 s** (**1,268x** faster than cold 1M). On the host side, an 8-worker token-budgeted tokenizer pool, 10-second SSE keep-alives, and 8-thread parallel stochastic verification eliminate CPU and socket bottlenecks from `c64` bursts to full 1M streaming prefills.

## Development Methodology

This engine was built and tuned using **AI coding-agent skills** — reusable Markdown playbooks that guide an AI coding assistant through a disciplined engineering workflow rather than unguided code edits. Specifically, we combined two open-source skills:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Models physical memory-bandwidth ceilings (`9.32 GB` active weights per token -> `106.3 tokens/s` pure single-token ceiling at `990.7 GB/s`), locks bit-exact reference outputs first, gates every kernel change with noise-controlled A/B tests, and qualifies the full HTTP server.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Prompts the workflow to step back once incremental improvements level off and design structural breakthroughs — including constant-time ring-buffer state rollbacks, block-parallel chunkwise linear attention, ragged 3D batched GPU dispatch, and deferred asynchronous exact-repeat restoration.

## Getting Started

### Hardware Requirements

- **Machine:** Single **Apple M5 Ultra Mac Studio (512 GB unified memory, 80-core GPU, 990.7 GB/s memory bandwidth)**.
- **Operating System & Tools:** **macOS 26.2+ / 27+**, Xcode Command Line Tools (C++20 and Metal 4.1 runtime compiler), and [`uv`](https://docs.astral.sh/uv/) for an isolated Python environment. Works on stock macOS memory settings.

### Download Weights

This repository contains engine code only. Download the official native 16-bit + 4-bit checkpoint (which includes the built-in Multi-Token Prediction head, ~56.1 GB on disk) from [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview):

```bash
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --local-dir "$HOME/models/mistralai/NemoChonk-Nano-95B-A7B-Preview"
```

### Build & Run

```bash
# 1. Compile Metal 4.1 shaders and the C++ engine + native HTTP server
make metallib && make all

# 2. Create an isolated Python environment with uv
uv sync

# 3. Start in the background (default port 8112, 1,048,576 native context, 64 elastic slots)
MODEL_DIR="$HOME/models/mistralai/NemoChonk-Nano-95B-A7B-Preview" ./start.sh start

# Check status, inspect health, or stop
./start.sh status
curl -s http://127.0.0.1:8112/health | python3 -m json.tool
./start.sh stop
```

### Quick API Test

**OpenAI Chat Completions (`/v1/chat/completions`):**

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

**Anthropic Messages (`/v1/messages`):**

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

## Credits & Acknowledgements

This engine builds directly on open-source research, kernels, and architectural analyses shared by the Apple Silicon and machine-learning community:

- **Songlin Yang (`@sustcsonglin`), Jan Kautz, Ali Hatamizadeh & FLA Contributors ([`fla-org/flash-linear-attention`](https://github.com/fla-org/flash-linear-attention), [arXiv:2412.06464](https://arxiv.org/abs/2412.06464)):** Chunkwise matrix formulation and block triangular inversion for Gated Delta Networks and Gated Delta Product linear attention.
- **Yaniv Leviathan, Matan Kalman, Yossi Matias ([arXiv:2211.17192](https://arxiv.org/abs/2211.17192)) & Charlie Chen et al. ([arXiv:2302.01318](https://arxiv.org/abs/2302.01318)):** Lossless stochastic speculative decoding and residual resampling.
- **Apoorv Saxena (`@apoorvumang`, [`apoorvumang/prompt-lookup-decoding`](https://github.com/apoorvumang/prompt-lookup-decoding)):** Prompt-lookup n-gram speculative drafting adapted into our zero-replay escalating edit acceleration.
- **Dan Leonard (`@dleonard00`) & Bare-Metal Metal 4.1 Fleet Engines ([`dleonard00/ernie-metal`](https://github.com/dleonard00/ernie-metal), [`dleonard00/qwen4-metal`](https://github.com/dleonard00/qwen4-metal), [`dleonard00/mimo-flash-metal`](https://github.com/dleonard00/mimo-flash-metal)):** Compact 16-bit output-head kernels, zero-bubble Metal 4 command-buffer event chaining, deferred exact-repeat snapshots, and shared-memory multi-query decode attention.
- **`@LazyLocalLLM` (Loaf — [X post](https://x.com/LazyLocalLLM/status/2131403134408991219), [`LazyLocalLLM/glm53-m5-ultra`](https://github.com/LazyLocalLLM/glm53-m5-ultra)):** Direct-gather padded 4-bit Mixture-of-Experts prefill kernel designs.
- **`@u1tra_instinct` (`drowzeys`, [`drowzeys/keys-Apple-M5U-TF-Full-GLM5.3-MLX-4bit`](https://github.com/drowzeys/keys-Apple-M5U-TF-Full-GLM5.3-MLX-4bit)) & `@ashxhart` (Ash Hart) & TensorFold Contributors:** Upstream Apple M5 Ultra Metal Mixture-of-Experts kernel foundations.
- **`@bleugreen` & Jun Kim (`@jundotkim` / `@jundot` — [X post](https://x.com/jundotkim/status/2133910274713522586), [`github.com/jundot`](https://github.com/jundot), [`oMLX` v0.8.6](https://github.com/jundot/omlx/releases/tag/v0.8.6), [PR #6203](https://github.com/jundot/omlx/pull/6203), [PR #6593](https://github.com/jundot/omlx/pull/6593)):** Zero-extra-memory GPU batched Top-K sampling, tiled Householder-3 linear-attention prefill, and M5 Ultra NemoChonk benchmarks.
- **`@dsif2012` ([`github.com/dsif2012`](https://github.com/dsif2012), [`oMLX` PR #6580](https://github.com/jundot/omlx/pull/6580)):** Register-resident sparse multi-query FlashPrefill and Wide Residual normalization insights.
- **`@onthehub97` ([`github.com/onthehub97`](https://github.com/onthehub97), [`oMLX` PR #6567](https://github.com/jundot/omlx/pull/6567)):** NemoChonk architecture support and Multi-Token Prediction design insights.
- **`@0xbrianh-dev` ([`github.com/0xbrianh-dev`](https://github.com/0xbrianh-dev), [`oMLX` PR #6583](https://github.com/jundot/omlx/pull/6583)):** Apple Silicon matrix-accelerated decode optimizations and fused 4-bit Mixture-of-Experts ideas.
- **CHIP CAPTAIN (`@Chipthecaptain9`, [X post](https://x.com/Chipthecaptain9/status/2133850349278552153)):** Lossless Metal kernel fusion strategies across 4-bit Mixture-of-Experts, Wide Residual connections, linear attention, and sparse attention.
- **Niklas Lenz (`@niklaslenz_ai`) / `@AktorLab` (with `@lasse_ai`) & `tonyd2wild` (`@Tech2Wild`) ([X post](https://x.com/niklaslenz_ai/status/2133911473172738211), [`tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark`](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark)):** Empirical Multi-Token Prediction depth analysis, 16-bit activation rounding sensitivity, and `reasoning_effort` characterization.

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) ([the-shop/mitnc](https://github.com/the-shop/mitnc)). Model weights remain subject to their respective upstream licenses.
