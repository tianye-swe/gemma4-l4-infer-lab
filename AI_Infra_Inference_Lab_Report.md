# Empirical Study of LLM Inference Serving Systems: Roofline Analysis, Quantization, Speculative Decoding, and Prefix-Aware Routing

**Course:** AI Infrastructure / LLM Inference Systems Lab  
**Framework:** SGLang `1.0.1` · PyTorch `2.15.0+cu132`  
**Hardware:** Google Colab Tesla T4 (15.3 GB, SM 7.5) and NVIDIA L4 (23.0 GB, SM 8.9 Ada)  
**Models Evaluated:** `LiquidAI/LFM3-1.7B` (FP16/BF16/FP8) and `google/gemma-4-E4B-it` (BF16, with official MTP assistant)  
**Date:** December 25, 2026

---

## Abstract

Modern LLM serving is governed by tight memory-bandwidth, compute-capacity, and KV-cache constraints that shift across hardware generations, model architectures, and concurrency regimes. In this lab report, we present a systematic empirical evaluation of two distinct hybrid architectures—`LiquidAI/LFM3-1.7B` (Mamba/Conv recurrent state plus sliding-window and full attention) and `google/gemma-4-E4B-it` (sliding-window and full attention with multimodal support)—deployed with SGLang `1.0.1` across Tesla T4 and NVIDIA L4 GPUs. Using controlled streaming benchmarks, Prometheus telemetry, PyTorch Profiler traces, and an automated coding evaluation (`LiveCodeBench Lite`), we examine five core inference levers: (1) CUDA Graph batch-size capture limits, (2) native Ada FP8 weight quantization, (3) speculative decoding (both failure analysis on LFM3 and Multi-Token Prediction on Gemma 4), (4) single-GPU dual-worker prefix-aware routing with failover, and (5) end-to-end latency-accuracy tradeoffs. Our experiments confirm theoretical Roofline predictions, explain observed speedups from first principles, and document practical engineering constraints encountered in real serving stacks.

---

## 1. Introduction & Motivation

Serving autoregressive language models differs fundamentally from batch offline evaluation because generation proceeds in two phases with distinct hardware bottlenecks:

- **Prefill phase:** Processes all prompt tokens in parallel, typically compute-bound for long prompts, and dominates **Time To First Token (TTFT)**.
- **Decode phase:** Generates one token per sequence per step, repeatedly streaming model weights from HBM into on-chip SRAM. At low batch sizes, decode is strongly **memory-bandwidth-bound**, governing **Time Per Output Token (TPOT)**.

Rather than relying on theoretical specifications alone, this project tests how real serving optimizations behave inside a production-style engine (SGLang `1.0.1`) under constrained single-GPU budgets (15.3 GB T4 and 23.0 GB L4). Specifically, we investigate:

1. How closely real decode latency tracks theoretical HBM bandwidth, and where CUDA Graph capture limits introduce artificial eager-launch cliffs.
2. How much latency and capacity native FP8 quantization yields on an Ada Lovelace GPU (L4), and why observed speedups diverge from the idealized `2×` factor.
3. Why speculative decoding fails to launch on `LFM3-1.7B` in SGLang `1.0.1`, and how concurrency affects the speedup of Multi-Token Prediction (MTP) on `gemma-4-E4B-it`.
4. Which GPU kernels dominate decode time according to hardware profiling, and how much prefix-aware routing improves cache hit rate and tail TTFT in a multi-worker deployment.
5. Whether a smaller, faster model (`LFM3-1.7B`) or a larger, speculative-decoding-enabled model (`gemma-4-E4B-it` + MTP) achieves better end-to-end performance on real coding tasks.

---

## 2. Experimental Setup

### 2.1 Hardware and Software Environment

| Component | Tesla T4 (Prior Baseline) | NVIDIA L4 (Primary Lab) |
|---|---|---|
| Architecture / Compute Cap | Turing (`sm_75`) | Ada Lovelace (`sm_89`) |
| GPU Memory | 15.3 GB GDDR6 | 23.0 GB GDDR6 |
| Theoretical Memory Bandwidth | ~320 GB/s | ~300 GB/s |
| Peak Dense BF16/FP16 Compute | ~65 TFLOP/s (FP16) | ~121 TFLOP/s (BF16) |
| Native FP8 Tensor Cores | No | Yes (~242 TFLOP/s) |
| Serving Engine | SGLang `1.0.1` | SGLang `1.0.1` + PyTorch `2.15.0+cu132` |
| Host System (L4 Colab) | Colab runtime | 12 vCPUs, 52 GB RAM, 236 GB disk |

### 2.2 Benchmark Harness and Controlled Workload

To isolate engine behavior from prompt- and output-length variance, our infrastructure benchmarks (`bench_roofline.py`, `bench_prefix_cache.py`, `router_demo.py`) use deterministic OpenAI-compatible streaming requests (`temperature=0.0`, `enable_thinking=False`, fixed `max_tokens=128`) with a shared system prompt prefix (~785 tokens in Roofline sweeps; ~1,339–1,692 tokens across 4 turns in multi-turn prefix tests). Server-side metrics—including running queue depth (`pkRun`), waiting queue (`pkWait`), KV usage (`pkKV`), generation throughput (`pkGenTPS`), and RadixCache hit rate (`hit%`)—are polled from SGLang's Prometheus `/metrics` endpoint (`--enable-metrics --enable-cache-report`).

### 2.3 Memory Allocation Ledger

Before examining throughput, Table 1 compares how SGLang partitions GPU memory between model weights, recurrent/sliding-window state pools, and full attention KV caches.

**Table 1: Observed SGLang Memory Ledgers across GPU and Model Configurations.**

| Configuration | GPU | `mem_fraction` | Weights | Recurrent / SWA Pool | Full KV Cache Pool | Operational Notes |
|---|---|---:|---:|---|---|---|
| `LFM3-1.7B` FP16 | T4 | default | 3.52 GB | Mamba: 12,746 slots (3.79 GB) | 200,890 tok (4.22 GB) | `max_bs=8` |
| `LFM3-1.7B` BF16 | L4 | 0.80 | 3.52 GB | Mamba: 22,133 slots (6.59 GB) | 348,778 tok (7.32 GB) | Decode CG `bs=1..32`: 0.32 GB |
| `LFM3-1.7B-FP8` | L4 | 0.80 | **2.35 GB** | Mamba: 24,007 slots (7.14 GB) | **378,336 tok (7.94 GB)** | Decode CG `bs=1..32`: 0.34 GB |
| `LFM3-1.7B-FP8` | L4 | 0.75 | 2.35 GB | Mamba: 22,271 slots (6.63 GB) | 350,972 tok (7.36 GB) | Decode CG `bs=1..128`: 0.91 GB |
| `LFM3-1.7B` ×2 | L4 | 0.40 ×2 | 3.52 GB ×2 | Mamba: 1,044 slots (0.31 GB) | 16,474 tok (0.34 GB) | `max_running_reqs` capped at 208 |
| `gemma-4-E4B-it` BF16 | L4 | 0.85 | 15.32 GB | SWA: 30,973 tok (2.06 GB) | 38,717 tok (1.04 GB) | E4B = Effective 4B (incl. multimodal/PLE); Prefill CG 1.18 GB + Decode CG 0.10 GB |
| `gemma-4-E4B-it` + MTP | L4 | 0.85 | 15.32 + 0.13 GB | SWA: 24,887 tok (1.66 GB) | 31,109 tok (0.84 GB) | Verify CG (`k=4`) 0.54 GB; cap = 48 |

Notably, attempting dual `LFM3-1.7B` instances on the 15.3 GB T4 at `MEM_FRACTION=0.36` failed during initialization due to Mamba cache exhaustion (`max_mamba_cache_size=-3482`). The L4's 23 GB VRAM resolves this constraint while still capping per-worker concurrency to 208 requests (5 Mamba state slots per request).

---

## 3. Methodology

Our experiments follow a structured progression from single-request hardware bounds to multi-worker serving and application-level coding evaluation:

1. **Roofline & CUDA Graph Sensitivity:** Sweep concurrency (`conc = 1, 2, 4, 8, 16, 32`, and up to `128` for FP8) while varying `--cuda-graph-max-bs-decode` (`8` on T4; `16`, `32`, and `128` on L4).
2. **Quantization Evaluation:** Compare `LiquidAI/LFM3-1.7B` (BF16) against `LiquidAI/LFM3-1.7B-FP8` under identical server flags on L4 to isolate weight-bandwidth savings and capacity gains.
3. **Speculative Decoding:** Attempt `DFlash2` on `LFM3-1.7B`, inspect SGLang source overrides upon failure, then benchmark `google/gemma-4-E4B-it` with its official `0.13 GB` MTP draft model (`google/gemma-4-E4B-it-assistant`, `num_steps=3`, `topk=1`, `num_draft_tokens=4`).
4. **Kernel-Level Profiling:** Trigger SGLang's `/start_profile` endpoint (with `--admin-api-key`) across 12 decode steps on `LFM3-1.7B` BF16 for both CUDA Graph ON and OFF, categorizing GPU kernel events from the exported `.trace.json.gz` files.
5. **Prefix-Aware Routing & Failover:** Deploy two `LFM3-1.7B` BF16 workers (`:8001`, `:8002`) behind a lightweight Python router (`router_demo.py`) serving 4 distinct tenant prefixes (6 requests/tenant, `conc=4`). Compare round-robin vs. consistent-hash prefix-aware routing, then terminate Worker 1 mid-traffic to test failover.
6. **Coding & Tool-Calling Evaluation:** Verify structured `tool_calls` using `--tool-call-parser qwen3_coder` (LFM3) and `--tool-call-parser gemma4` (Gemma 4). Measure code correctness using both a 5-task unit-test suite (including a bug-fixing task) and 15 `easy` `stdin` problems from the public `livecodebench/code_generation_lite` (`test6.jsonl`) benchmark.

---

## 4. Results and Analysis

### 4.1 Cross-GPU Roofline and CUDA Graph Knees

![Hardware Roofline and Goodput Pareto](./report_charts/01_roofline_pareto.png)

*Figure 1: (Left) Approximate hardware Roofline model plotting arithmetic intensity vs. effective TFLOP/s against L4 BF16 and FP8 theoretical ceilings. (Right) Goodput Pareto frontier plotting throughput vs. TPOT P50 with a `TPOT ≤ 20 ms` (50 tok/s/user) SLA reference line.*

On the prior Tesla T4 baseline (`LFM3-1.7B` FP16, `max_bs=8`, RadixCache ON), throughput scaled nearly linearly from `55.1 tok/s` (`conc=1`, TPOT `17.23 ms`) to `347.7 tok/s` (`conc=8`, TPOT `19.49 ms`). At `conc=16`, however, batch size exceeded the CUDA Graph capture limit of `8`, forcing fallback to eager kernel launches: TPOT more than doubled to **`43.74 ms`** (closely matching the `42.77 ms` measured with CUDA Graph completely disabled), and aggregate throughput actually fell to `325.2 tok/s`.

**Table 2: Prior Tesla T4 Baseline (`LFM3-1.7B` FP16, CUDA Graph ON `max_bs=8` vs. OFF).**

| conc | CG ON `out_tok/s` | CG ON `TPOT P50` | CG ON `hit%` | CG OFF `out_tok/s` | CG OFF `TPOT P50` | CG TPOT Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 55.1 | 17.23 ms | 62.8% | 25.7 | 36.58 ms | **2.12×** |
| 4 | 185.1 | 18.67 ms | 71.8% | 87.8 | 39.46 ms | **2.11×** |
| 8 | 347.7 | 19.49 ms | 71.8% | 160.6 | 44.03 ms | **2.26×** |
| 16 | 325.2 | **43.74 ms** | 71.8% | 293.0 | 42.77 ms | 0.98× (eager) |

On NVIDIA L4, the exact same phenomenon appeared at `max_bs=16`: `conc=16` stayed fast at **`15.55 ms` TPOT (`967.9 tok/s`)**, while `conc=32` fell back to eager execution (`39.30 ms`, `758.7 tok/s`). Raising `--cuda-graph-max-bs-decode` to `32` immediately recovered the fast path, reducing `conc=32` TPOT **2.25×** (`39.30 → 17.43 ms`) and doubling throughput (**`758.7 → 1,551.1 tok/s`**).

At `conc=1`, effective weight-streaming bandwidth aligns closely with hardware specifications:
- **T4 (FP16):** `3.52 GB / 17.23 ms ≈ 204 GB/s` (**64%** of 320 GB/s theoretical HBM bandwidth)
- **L4 (BF16):** `3.52 GB / 14.48 ms ≈ 243 GB/s` (**81%** of 300 GB/s theoretical HBM bandwidth)

### 4.2 Native FP8 Quantization and High-Concurrency Transition

**Table 3: L4 Comparison of `LFM3-1.7B` BF16 (`max_bs=16/32`) vs. Native FP8 (`max_bs=32`).**

| conc | BF16 `bs=16` TPOT / tok/s | BF16 `bs=32` TPOT / tok/s | FP8 `bs=32` TPOT / tok/s | FP8 Speedup (TPOT) | FP8 `hit%` | FP8 `pkGenTPS` |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 14.48 ms / 67.3 | 14.48 ms / 67.2 | **11.43 ms / 83.4** | **1.27×** | 61.1% | 88.4 |
| 2 | 14.93 ms / 123.4 | 14.94 ms / 127.1 | **11.43 ms / 160.1** | **1.31×** | 97.8% | 176.9 |
| 4 | 15.06 ms / 240.7 | 15.05 ms / 249.1 | **11.58 ms / 311.8** | **1.30×** | 97.8% | 348.5 |
| 8 | 15.23 ms / 497.8 | 15.22 ms / 497.7 | **11.75 ms / 620.6** | **1.30×** | 97.8% | 684.8 |
| 16 | 15.55 ms / 967.9 | 15.65 ms / 956.4 | **12.18 ms / 1,190.3** | **1.28×** | 97.8% | 1,325.5 |
| 32 | 39.30 ms / 758.7 | 17.43 ms / 1,551.1 | **13.31 ms / 1,957.4** | **1.31×** | 81.5% | **2,430.9** |

**Why FP8 achieved ~1.3× instead of 2×:** In the Roofline model (Figure 1, left), reducing weight precision from BF16 to FP8 shifts every concurrency point to the right (higher arithmetic intensity). However, our memory ledger shows that total weights fell from `3.52 GB` to `2.35 GB` (**-33.2%**, rather than `-50%`) because embeddings, norms, and `lm_head` remain in BF16. Under a bandwidth-bound regime, this bounds the idealized speedup to `3.52 / 2.35 ≈ 1.50×`. Accounting for FP8 scaling/dequantization overhead, the measured **`1.27×–1.31×`** gain is consistent with first principles. Note also that visually in Figure 1 (left), the BF16 curve sits slightly left/above FP8 at *equal arithmetic intensity* only because FP8 has a smaller byte denominator (`2.35 GB` vs. `3.52 GB`); at *equal concurrency*, FP8 is strictly faster in both TPOT and throughput (Figure 1, right).

**Table 4: High-Concurrency FP8 Exploration (`LFM3-1.7B-FP8`, `max_bs=128`, L4).**

| conc | reqs | wall_s | rps | out_tok/s | TTFT P50 | TTFT P95 | TPOT P50 | TPOT P95 | hit% | pkRun | pkWait | pkKV | pkGenTPS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32 | 49.008 | 0.65 | 83.6 | 73.2 ms | 76.2 ms | 11.45 ms | 11.53 ms | 63.2% | 1 | 0 | 0% | 88.6 |
| 8 | 32 | 7.142 | 4.48 | 573.5 | 150.9 ms | 718.5 ms | 11.75 ms | 11.80 ms | 97.8% | 8 | 0 | 1% | 685.8 |
| 16 | 32 | 3.432 | 9.32 | 1,193.4 | 172.8 ms | 177.5 ms | 12.12 ms | 12.16 ms | 97.8% | 16 | 0 | 1% | 1,329.4 |
| 32 | 32 | 1.881 | 17.02 | 2,178.0 | 207.5 ms | 209.4 ms | 13.06 ms | 13.08 ms | 97.8% | 32 | 0 | 1% | 2,487.5 |
| **64** | 64 | 2.692 | 23.78 | **3,043.3** | **675.7 ms** | 737.2 ms | **15.62 ms** | 17.52 ms | 81.5% | 64 | **17** | 4% | 4,284.7 |
| **128** | 128 | 3.964 | 32.29 | **4,133.1** | **748.6 ms** | 1,355.6 ms | **24.78 ms** | 26.71 ms | 81.0% | 128 | **37** | **10%** | **6,594.6** |

Table 4 reveals the genuine transition out of the flat memory-bound plateau: queueing begins at **`conc=64`** (`pkWait=17`, TTFT jumps `207.5 → 675.7 ms`), and by **`conc=128`**, TPOT nearly doubles relative to `conc=32` (`13.06 → 24.78 ms`) while peak decode throughput reaches **`6,594.6 tok/s`**. Under a `TPOT ≤ 20 ms` SLA, a single L4 supports `c=32` on BF16 (`1,551.1 tok/s`) and `c=64` on FP8 (`3,043.3 tok/s`).

### 4.3 Speculative Decoding: Source Constraint on LFM3 vs. MTP on Gemma 4

![Gemma 4 E4B MTP Comparison](./report_charts/03_gemma4_mtp_comparison.png)

*Figure 2: (Left) Gemma 4 E4B TPOT reduction and diminishing speedup of MTP speculative decoding from `conc=1` to `conc=16`. (Right) Throughput comparison across LFM3-1.7B (BF16/FP8) and Gemma 4 E4B (with and without MTP) on L4.*

**LFM3-1.7B + DFlash2 (Source-Level Finding):** Although `LiquidAI/LFM3-1.7B-DFlash2` is publicly hosted on Hugging Face, SGLang `1.0.1` explicitly rejects speculative decoding for all LFM3 variants in `sglang/srt/arg_groups/model_overrides/lfm3.py` (lines 22–25):

```python
if cfg.speculative_algorithm is not None:
    raise ValueError("LFM3 does not support speculative decoding yet.")
if cfg.attn_dp_size > 1:
    raise ValueError("LFM3 does not support DP attention yet.")
```

This is an implementation limitation rather than a theoretical impossibility: unlike pure paged KV caches that can discard rejected draft tokens by adjusting sequence indices, LFM3's recurrent `conv_state` buffer requires snapshot/rollback support during partial rejection. The same file (lines 34–46) also forces `SGLANG_FLASHINFER_USE_PAGED=True` because FlashInfer's ragged planner does not yet handle sliding-window attention within prefill chunks.

**Gemma 4 E4B + Official MTP Assistant:** Switching to `google/gemma-4-E4B-it` with its official `0.13 GB` MTP draft model (`google/gemma-4-E4B-it-assistant`) enabled speculative decoding cleanly (`accept len: 2.17–2.27`, `accept rate: 0.39–0.42` on synthetic prose).

**Table 5: `google/gemma-4-E4B-it` BF16 Baseline vs. MTP Assistant on L4.**

| conc | Baseline TPOT / tok/s | MTP TPOT / tok/s | TPOT Speedup | `hit%` | `pkKV` | MTP `pkGenTPS` |
|---:|---:|---:|---:|---:|---:|---:|
| **1** | 39.41 ms / 25.2 | **23.07 ms / 43.0** | **1.71×** | 90.8% | 3% | 47.4 |
| **4** | 40.56 ms / 75.3 | **25.21 ms / 151.6** | **1.61×** | 99.8% | 4% | 157.4 |
| **8** | 41.55 ms / 189.1 | **29.53 ms / 254.9** | **1.41×** | 99.8% | 6% | 265.8 |
| **16** | 42.63 ms / 365.9 | **33.66 ms / 438.6** | **1.27×** | 99.8% | 8% | 379.1 |

As predicted, speculative decoding yields its largest gains at low concurrency (`1.71×` at `conc=1`), where verifying 4 draft tokens reuses the weight read that would otherwise generate a single token. By `conc=16`, the verify batch expands to `16 × 4 = 64` effective tokens per step, moving closer to the compute ceiling and compressing the speedup to **`1.27×`**.

### 4.4 Kernel Profiling and Dual-Instance Routing

![PyTorch Profiler Breakdown and Dual-Worker Router](./report_charts/02_profiler_and_router.png)

*Figure 3: (Left) GPU kernel time share from PyTorch Profiler (`LFM3-1.7B` BF16, 12 steps, `conc=1`). (Right) RadixCache hit rate and TTFT P95 comparison between Round-Robin and Prefix-Aware routing across two LFM3-1.7B workers on a single L4.*

**PyTorch Profiler (Lv.7):** Profiling required passing `--admin-api-key` because SGLang `1.0.1` marks `/start_profile` as `admin_force` in `auth_levels.json`. Across 12 decode steps (~5,040–5,117 GPU events), **`GEMM/Linear` dominated 95.0% (`cg_on`, 168.42 ms / 177.22 ms) to 95.7% (`cg_off`, 167.41 ms / 174.91 ms)** of total GPU kernel time, with the top two BF16 GEMV kernels (`internal::gemvx::kernel`) alone accounting for **87.1%**. Attention (`2.2–2.5%`), Elementwise/RoPE (`1.1–1.2%`), Mamba/Conv (`0.2%`), and Norm (`0.1%`) were negligible at short sequence lengths (`~400–800` tokens). Crucially, total GPU execution time was virtually identical with CUDA Graph ON vs. OFF (`177.2 ms` vs. `174.9 ms`), confirming that CUDA Graph acceleration derives from eliminating host-side CPU launch bubbles rather than changing kernel execution cost. By Amdahl's law, optimizing weight-streaming operations (quantization, batching, or speculative decoding) yields far larger returns in this regime than micro-optimizing norm or activation kernels.

**Dual-Instance Prefix-Aware Routing & Failover (Lv.9):** Two `LFM3-1.7B` BF16 workers (`:8001`, `:8002`, `mem_fraction=0.40` each) served 4 distinct tenant prefixes × 6 requests (`conc=4`).

| Router Strategy | Errors | `wall_s` | RadixCache `hit%` | TTFT P50 | TTFT P95 | Worker Split |
|---|---:|---:|---:|---:|---:|---|
| `round_robin` | 0 | 10.107 s | 70.4% | 123.6 ms | 587.1 ms | `[12, 12]` |
| **`prefix_aware`** | 0 | **9.257 s** | **85.3% (+14.9 pp)** | **115.3 ms** | **365.5 ms (-37.7%)** | `[18, 6]` |

During live failover testing, Worker 1 (`:8001`) was forcibly terminated mid-session. The first subsequent request (`After kill #0`) transparently retried and succeeded on Worker 2 (`:8002`, `TTFT 87.3 ms`, `retried=True`, **0 errors**), and all subsequent requests routed directly to `:8002` (`TTFT 59.7–61.1 ms`, `retried=False`).

### 4.5 Multi-Turn Prefix Cache and Tool Calling

- **T4 `LFM3-1.7B` (4 turns, ON vs. OFF):** RadixCache reduced turn 3/4 TTFT from `0.295 s / 0.354 s` to **`0.073 s / 0.072 s`** (**4.0×–4.9×**, `90.2–93.9%` hit rate).
- **L4 `LFM3-1.7B` BF16 (4 turns, ON):** TTFT dropped from `0.129 s` (turn 1) to **`0.060–0.070 s`** (turns 2–4).
- **L4 `gemma-4-E4B-it` BF16 (4 turns, ON):** TTFT dropped from `0.283 s` (`hit 0.1%`) to **`0.098–0.099 s`** (`hit 98.5%–98.6%`, **2.86×** speedup).
- **Tool Calling:** Both `--tool-call-parser qwen3_coder` (`LFM3-1.7B`) and native `--tool-call-parser gemma4` (`gemma-4-E4B-it`) parsed structured JSON `tool_calls` reliably.

### 4.6 Coding, Bug-Fix, and LiveCodeBench Lite Evaluation

![LiveCodeBench Lite Comparison](./report_charts/04_livecodebench_lite.png)

*Figure 4: LiveCodeBench Lite (`test6.jsonl`, 15 AtCoder `easy` stdin tasks, `max_tokens=1024`, `conc=4`). (Left) Pass@1 accuracy vs. length-truncation rate. (Right) Total end-to-end wall time to complete all 15 problems.*

On the initial 5-task Python unit suite (`max_tokens=384`, `enable_thinking=False`), both `LFM3-1.7B` and `gemma-4-E4B-it` scored **3/5 PASS** (including `find_fix_bug_binary_search`), though Gemma 4 failed `lru_cache_simple` solely due to verbose output hitting the 384-token cap.

Scaling up to **15 real `easy` `stdin` problems** from `livecodebench/code_generation_lite` (`test6.jsonl`, `max_tokens=1024`, `conc=4`) revealed a decisive gap:

| Model | **Pass@1** | Truncated (`length`) | Total Wall Time | Total Output Tokens | Per-Request Speed | Agg TPS |
|---|---:|---:|---:|---:|---:|---:|
| `LiquidAI/LFM3-1.7B` BF16 | `8/15` (**53.3%**) | `8 / 15` | 47.21 s | ~9,763 | `~63–67 tok/s` | 206.8 tok/s |
| **`google/gemma-4-E4B-it` + MTP** | **`14/15` (93.3%)** | **`1 / 15`** | **36.30 s (-23%)** | ~6,862 | **`~53–60.6 tok/s`** | 189.1 tok/s |

Two practical conclusions emerge:
1. **End-to-end "time-to-correct-code" favors Gemma 4 + MTP on both axes:** `LFM3-1.7B` hit `max_tokens=1024` on 8/15 tasks (including emitting Unicode `≤` inside Python syntax), making it both less accurate and slower overall (`47.21 s` vs. `36.30 s`).
2. **Code structure boosts MTP acceptance rates:** Whereas Gemma 4 + MTP ran at `43.0 tok/s` on synthetic prose (`conc=1`), it sustained **`53–60.6 tok/s` per stream** on structured Python code (`conc=4`), reflecting higher predictability for the draft head.

---

## 5. Discussion and Limitations

- **Synthetic vs. Long-Context Profiling:** Our Lv.7 trace profiled `conc=1` at short context (~400–800 tokens), where GEMV overwhelmingly dominates. At high concurrency (`conc=128`) or long context (`16K–64K`), Attention and tensor-core GEMM (`cutlass`/`s16816gemm`) would represent a larger fraction of runtime.
- **Load Skew in Prefix-Aware Routing:** Consistent hashing over 4 tenants produced a `[18, 6]` split across the two workers. At higher traffic, pure hash-based affinity can overload one worker unless paired with load-aware overflow (e.g., shortest-queue fallback).
- **Single-GPU Scope:** All experiments ran on single Colab GPUs without tensor parallelism (TP), pipeline parallelism (PP), or prefill-decode (PD) disaggregation.

---

## 6. Conclusion and Future Work

This study demonstrates how classic Roofline reasoning, source-level diagnostics, and controlled benchmarking work together to guide LLM serving decisions. On NVIDIA L4, tuning CUDA Graph capture limits (`max_bs=32/128`) and enabling native FP8 delivered up to **`6,594.6 tok/s` peak decode throughput** for `LFM3-1.7B`, while PyTorch Profiler traces attributed **95%+** of single-request GPU time to GEMM/Linear kernels. For coding workloads, combining `google/gemma-4-E4B-it` with its lightweight `0.13 GB` MTP assistant achieved **`93.3% Pass@1`** on LiveCodeBench Lite in less total wall time than the smaller `LFM3-1.7B` model.

Natural extensions for future work include: (1) profiling `conc=64/128` and `16K` long-context traces to observe the GEMV→GEMM and Attention shift directly, (2) evaluating FP8 variants of `gemma-4-E4B-it` or `Qwen3.5-9B-FP8-dynamic` inside a multi-turn coding agent harness (`opencode`/`pi`), and (3) adding load-aware spillover to the prefix-aware router.

---

## References & Artifacts

- SGLang `1.0.1` source reference: `sglang/srt/arg_groups/model_overrides/lfm3.py` (lines 22–46), `sglang/srt/utils/auth_levels.json` (line 78)
- LiveCodeBench Lite (`test6.jsonl`): `https://huggingface.co/datasets/livecodebench/code_generation_lite`
- Models: `LiquidAI/LFM3-1.7B`, `LiquidAI/LFM3-1.7B-FP8`, `LiquidAI/LFM3-1.7B-DFlash2`, `google/gemma-4-E4B-it`, `google/gemma-4-E4B-it-assistant`
- Reproducibility artifacts in `/content/`: benchmark scripts (`sglang_utils.py`, `bench_roofline.py`, `bench_prefix_cache.py`, `router_demo.py`, `run_lv4.py`, `run_lv5.py`, `run_high_conc.py`, `run_lv6.py`, `run_lv7_profile.py`, `run_lv9.py`, `run_gemma4.py`, `run_gemma4_mtp.py`, `bench_lcb_lite.py`), raw JSON logs (`/content/results/`), Perfetto traces (`/content/results/profiles/`), and figures (`/content/report_charts/`).
