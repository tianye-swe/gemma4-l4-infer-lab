# Empirical Study of Multimodal LLM Inference Optimization: Memory Pruning, FP8 Quantization, Speculative Decoding, and Mixed Chunked Prefill on Gemma 4 E4B

**Course:** AI Infrastructure / Stanford CS336 Lecture 10 (Inference) Lab  
**Framework:** SGLang `1.0.1` · PyTorch `2.15.0+cu132` · Triton `3.9.0`  
**Hardware:** NVIDIA L4 (23.0 GB GDDR6, Ada Lovelace `sm_89`)  
**Model Evaluated:** `google/gemma-4-E4B-it` (Hybrid SWA + Full KV Attention, Multimodal + PLE Embeddings) and `google/gemma-4-E4B-it-assistant` (`0.13 GB` MTP Draft Model)  
**Date:** December 26, 2026

---

## Abstract

Autoregressive serving of modern multimodal LLMs on memory-constrained single GPUs is governed by competing bottlenecks across HBM capacity, memory bandwidth, compute utilization, and scheduling latency. In this lab report, we conduct a controlled empirical study of `google/gemma-4-E4B-it` deployed with SGLang `1.0.1` on an NVIDIA L4 (23 GB, Ada `sm_89`), following the optimization framework of Stanford CS336 Lecture 10 (*Inference*). We systematically evaluate four foundational levers plus their interaction: (1) multimodal tower pruning via `--language-model-only`, (2) online FP8 weight and KV-cache quantization (`--quantization fp8` and `--kv-cache-dtype fp8_e4m3`), including root-cause diagnosis and a minimal Triton kernel patch for a KV-sharing bug in SGLang `1.0.1`, (3) Multi-Token Prediction (MTP) speculative decoding hyperparameter sweeps (`num_steps ∈ {1, 3, 5}`) and its combination with FP8, and (4) mixed prefill/decode tail-latency control via `--chunked-prefill-size` and `--enable-mixed-chunk`. Together, these optimizations expand KV-cache capacity by **5.0×** (`38,717 → 192,807` full tokens), reduce single-stream decode latency by **2.43×** (`39.41 → 16.25 ms` TPOT), raise peak generation throughput to **`1,932.2 tok/s`** at `conc=64`, cut head-of-line blocking inter-token latency spikes by **45.9×** (`6,586.8 → 143.4 ms`), and preserve full coding accuracy on `LiveCodeBench Lite` (`14/15`–`15/15`, `93.3%`–`100.0%` Pass@1).

---

## 1. Introduction & Motivation

LLM inference exhibits a sharp dichotomy between two execution phases:

- **Prefill phase:** Processes all input prompt tokens in parallel. For long prompts (4K–8K tokens), prefill is **compute-bound** and governs **Time To First Token (TTFT)**.
- **Decode phase:** Emits one token per sequence per forward pass, streaming model weights and KV cache from HBM to on-chip SRAM. At low-to-moderate batch sizes, decode is strongly **memory-bandwidth-bound** and governs **Time Per Output Token (TPOT)**.

Following CS336 Lecture 10, serving optimizations can be grouped into four orthogonal categories:
1. **Deployment pruning:** Removing unused model components (`--language-model-only`) to reclaim VRAM for KV pools.
2. **Lossy compression:** Reducing numerical precision of weights and KV cache (FP8 `e4m3`) to cut both memory footprint and HBM bandwidth traffic—requiring explicit quality verification.
3. **Lossless algorithmic acceleration:** Speculative decoding (MTP) verifies multiple candidate tokens per target weight read, trading spare compute FLOPs for lower latency.
4. **Dynamic workload scheduling:** PagedAttention (`page_size=1`), RadixCache prefix sharing, CUDA Graphs, and mixed chunked prefill mitigate fragmentation, launch overhead, and head-of-line (HoL) blocking.

This study quantifies each lever on `google/gemma-4-E4B-it`—an architecture that combines hybrid sliding-window/full attention, KV-shared layers, multimodal towers, and large Per-Layer Embeddings (PLE)—and identifies concrete kernel and scheduling behaviors inside SGLang `1.0.1` on Ada Lovelace hardware.

---

## 2. Experimental Setup

### 2.1 Hardware and Software Environment

| Component | Specification |
|---|---|
| GPU / Architecture | NVIDIA L4 · Ada Lovelace (`sm_89`) |
| GPU Memory / Bandwidth | 23.0 GB GDDR6 · ~300 GB/s theoretical HBM bandwidth |
| Dense Compute / FP8 | ~121 TFLOP/s (BF16) · ~242 TFLOP/s (native FP8 Tensor Cores) |
| Serving Engine | SGLang `1.0.1` (`page_size=1`, RadixCache ON, `attention_backend=triton`) |
| Runtime Stack | PyTorch `2.15.0+cu132`, Triton `3.9.0`, Python `3.13.18` |
| Model Storage | Local NVMe (`/content/models/gemma-4-E4B-it`, 15 GB safetensors) |

To prevent FUSE random-read stalls observed when `mmap`-loading a 15 GB single-shard checkpoint directly from Google Drive, the Hugging Face snapshot was staged once onto local disk prior to running controlled sweeps.

### 2.2 Controlled Parameters and Workloads

All SGLang server launches shared identical control flags unless explicitly varied by an experiment:

```text
--host 127.0.0.1 --port 8000 --tp-size 1 --mem-fraction-static 0.85 \
--reasoning-parser gemma4 --tool-call-parser gemma4 \
--trust-remote-code --enable-metrics --enable-cache-report
```

Four deterministic OpenAI-compatible benchmarks were executed:
- **Roofline concurrency sweep (`bench_roofline.py`):** Streaming requests (`temperature=0.0`, `enable_thinking=False`, `max_tokens=128`, shared ~813-token prefix) across `conc ∈ {1, 4, 8, 16, 32, 64}`. Telemetry (`pkRun`, `pkWait`, `pkKV`, `pkGenTPS`, `hit%`) was scraped from `/metrics`.
- **Multimodal rejection test (`test_mm_reject.py`):** Base64 1×1 PNG payload verifying `--language-model-only` rejects image inputs.
- **Mixed prefill/decode HoL test (`bench_mixed_prefill.py`):** 12 short decode requests (`conc=4`, `max_tokens=256`) interleaved with 4 unique non-shared long prompts (~4K–5K tokens, `max_tokens=32`) to force genuine prefill computation (bypassing RadixCache).
- **Quality evaluation (`eval_lcb_server.py` / `bench_lcb_lite.py`):** 15 `easy` `stdin` competitive programming problems from `livecodebench/code_generation_lite` (`test6.jsonl`), `max_tokens=1024`, `temperature=0.0`.

### 2.3 Memory Allocation Ledger

**Table 1: SGLang `1.0.1` VRAM Allocation Ledger on NVIDIA L4 (`mem_fraction_static=0.85`).**

| Configuration | Weights (GB) | Draft (GB) | Full KV Pool | SWA KV Pool | Prefill CG | Decode / Verify CG | Avail Free |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 Baseline (MM ON) | 15.32 | — | 38,717 tok (1.04 GB) | 30,973 tok (2.06 GB) | 1.18 GB | 0.10 GB (dec) | 1.02 GB |
| Step 1: BF16 `lm-only` | **14.41** | — | **51,299 tok** (1.36 GB) | **41,039 tok** (2.74 GB) | 1.12 GB | 0.10 GB (dec) | 0.96 GB |
| Step 2A: FP8 Weight | **10.79** | — | **96,403 tok** (2.58 GB) | **77,122 tok** (5.14 GB) | 1.19 GB | 0.08 GB (dec) | 0.92 GB |
| Step 2B: FP8 W+KV (Patched) | **10.79** | — | **192,807 tok** (2.58 GB) | **154,245 tok** (5.14 GB) | 1.25 GB | 0.12 GB (dec) | 0.82 GB |
| Step 3A: MTP `s=1, d=2` | 14.41 | 0.13 | 41,678 tok (1.12 GB) | 33,342 tok (2.22 GB) | 1.12 GB | 0.18 GB (ver) | 2.49 GB |
| Step 3B: MTP `s=3, d=4` | 14.41 | 0.13 | 41,678 tok (1.12 GB) | 33,342 tok (2.22 GB) | 1.15 GB | 0.59 GB (ver) | 2.04 GB |
| Step 3C: MTP `s=5, d=6` | 14.41 | 0.13 | 41,678 tok (1.12 GB) | 33,342 tok (2.22 GB) | 1.18 GB | 1.07 GB (ver) | 1.50 GB |
| Combo: FP8 + MTP `s=3, d=4` | **10.79** | 0.14 | **79,545 tok** (2.12 GB) | **63,636 tok** (4.24 GB) | 1.29 GB | 0.73 GB (ver) | 2.29 GB |

Notably, SGLang enforces a default `swa_full_tokens_ratio=0.8`; because each SWA token occupies ~2.5× the memory of a Full KV token (`66.5 KB/tok` vs. `26.9 KB/tok` in BF16), hybrid SWA dominates total KV-cache footprint.

---

## 3. Methodology

Our experiments progress systematically through the CS336 Lecture 10 hierarchy:
1. **Multimodal Tower Pruning (Step 1):** Enable `--language-model-only` and measure weight savings, KV-pool expansion, text decode parity, and rejection of image requests.
2. **Online FP8 Quantization (Step 2):** Apply `--quantization fp8` (weight-only with dynamic activation scaling, `W8A8`), then add `--kv-cache-dtype fp8_e4m3` (Step 2B). Where Triton fails to compile, inspect the kernel and backend source to isolate the root cause and implement a minimal scale-preserving fix.
3. **Speculative Decoding Sweep (Step 3):** Sweep draft depth `num_steps ∈ {1, 3, 5}` (`num_draft_tokens = num_steps + 1`, `topk=1`) on BF16 `lm-only`, then combine the optimal setting (`s=3`) with FP8 weights (`conc=1..32`) to observe the compute-bound crossover point.
4. **Mixed Prefill/Decode Scheduling (Step 4):** Sweep `--chunked-prefill-size ∈ {512, 2048, 4096, 8192}` under concurrent short decode and long non-shared prefill traffic, then isolate the effect of `--enable-mixed-chunk`.
5. **Accuracy Verification:** Evaluate `LiveCodeBench Lite` (`n=15`) under FP8 weight-only and patched FP8 weight+KV configurations against the BF16 baseline (`14/15 = 93.3%`).

---

## 4. Results and Analysis

### 4.1 Multimodal Tower Pruning and Memory Capacity (`--language-model-only`)

![Gemma 4 E4B VRAM Ledger and KV Pool Capacity](./report_charts_g4/01_g4_vram_ledger.png)

*Figure 1: (Left) Model weight VRAM usage across pruning and FP8 quantization configurations relative to the 23 GB NVIDIA L4 budget. (Right) Allocated Full KV and Sliding-Window Attention (SWA) cache capacities, showing a 5.0× expansion from BF16 baseline to patched FP8 W+KV.*

Dropping the vision and audio encoders via `--language-model-only` reduced static weight memory from **`15.32 GB` to `14.41 GB`** (**`-0.91 GB`, `-5.9%`**). Although modest relative to total checkpoint size, reclaiming `0.91 GB` directly increased both KV pools by **`+32.5%`** (Full: `38,717 → 51,299 tok`; SWA: `30,973 → 41,039 tok`). Decode latency remained unchanged (`conc=1`: `39.41 → 39.67 ms`; `conc=32`: `48.10 → 47.72 ms`), confirming that multimodal towers sit idle in VRAM during text-only decode rather than adding compute overhead. The image rejection check returned **`HTTP 400`** (`"Model only supports text input; received unsupported content type 'image_url'."`).

An important architectural insight emerges from this ledger: even without multimodal towers, `google/gemma-4-E4B-it` occupies **`14.41 GB`** in BF16—far exceeding a dense 4B model (~8 GB). This surplus reflects the model's large **Per-Layer Embeddings (PLE)** and vocabulary tables.

### 4.2 Online FP8 Quantization and First-Principles Speedup Analysis

Enabling `--quantization fp8` reduced weights from `14.41 GB` to **`10.79 GB`** (**`-3.62 GB`, `-25.1%`**) and expanded KV pools to **`96,403` Full / `77,122` SWA tokens** (`+87.9%` over Step 1; `+149.0%` over baseline).

![Gemma 4 E4B Roofline Sweep](./report_charts_g4/02_g4_roofline_tpot_tps.png)

*Figure 2: (Left) Decode latency (`TPOT P50`) across concurrency levels `1–64`, highlighting the crossover point between `FP8 + MTP` and pure `FP8`. (Right) Peak generation throughput (`pkGenTPS`), reaching `1,932.2 tok/s` at `conc=64` with `FP8 W+KV`.*

**Table 2: Roofline Concurrency Sweep (`TPOT P50` in ms / `out_tok/s` / `pkGenTPS`).**

| conc | BF16 `lm-only` (Step 1) | FP8 Weight (Step 2A) | FP8 W+KV Patched (Step 2B) | BF16 MTP `s=3` (Step 3B) | FP8 + MTP `s=3` (Combo) |
|---:|---:|---:|---:|---:|---:|
| 1 | 39.67 ms / 25.0 / 25.3 | 25.39 ms / 39.0 / 39.5 | 25.45 ms / 39.0 / 39.4 | 23.98 ms / 41.1 / 47.3 | **16.25 ms / 59.8 / 70.3** |
| 4 | 40.94 ms / 75.1 / 97.8 | 25.79 ms / 152.4 / 155.3 | 25.99 ms / 104.7 / 154.8 | 25.74 ms / 149.5 / 163.2 | **18.77 ms / 203.7 / 212.6** |
| 8 | 41.76 ms / 188.9 / 191.7 | 26.41 ms / 297.5 / 303.5 | 26.36 ms / 298.2 / 304.0 | 30.93 ms / 248.7 / 254.2 | **22.80 ms / 332.8 / 351.6** |
| 16 | 43.35 ms / 361.9 / 371.4 | 27.77 ms / 561.5 / 579.6 | **27.18 ms / 573.5 / 591.6** | 36.76 ms / 422.7 / 412.2 | 29.07 ms / 518.8 / 473.9 |
| 32 | 47.72 ms / 648.2 / 673.1 | 30.16 ms / 412.0* / 1,071.2 | **29.48 ms / 1,051.3 / 1,087.1** | — | 40.72 ms / 734.2 / 730.6 |
| 64 | — | — | **33.31 ms / 488.9* / 1,932.2** | — | — |

*\*Lower sustained `out_tok/s` at these specific points reflects one-time Triton JIT compilation stalls in TTFT (`~6–12 s`); steady-state decode speed is reflected by `TPOT P50` and `pkGenTPS`.*

**Why FP8 speedup (`1.56×`) exceeds total weight compression (`1.34×`):** Naive HBM bandwidth analysis predicts an upper bound of `W_bf16 / W_fp8 = 14.41 / 10.79 = 1.34×`. Yet measured `conc=1` decode speed improved by **`1.56×`** (`39.67 → 25.39 ms`). This occurs because the unquantized BF16 portion consists largely of **PLE / embedding tables**, which incur only **sparse row lookups** (a few KB per token), whereas the dense linear projection layers—streamed in full on every decode step—were nearly halved in size by FP8 quantization.

### 4.3 Source-Level Diagnosis and Fix for FP8 KV Cache on Ada (`sm_89`)

Enabling `--kv-cache-dtype fp8_e4m3` (Step 2B) successfully allocated **2×** larger KV pools (`192,807` Full / `154,245` SWA tokens, **5.0×** the BF16 baseline), but server startup crashed during Triton prefill compilation:

```text
triton.compiler.errors.CompilationError:
    qk = tl.dot(q, k, out_dtype=tl.float32)
Unsupported rhs dtype fp8e4nv
```

Attempting to switch backends via `--attention-backend flashinfer` failed with an explicit assertion in `model_hook.py`:

```text
AssertionError: Gemma4 only supports attention backends in
('trtllm_mha', 'triton', 'fa4', 'fa3', 'ascend', 'intel_xpu', 'intel_amx', 'aiter'),
got prefill=flashinfer, decode=flashinfer
```

Because `fa3`, `fa4`, and `trtllm_mha` require Hopper/Blackwell (`sm_90+`), **`triton` is the sole viable attention backend on L4 (`sm_89`)**. Inspecting `triton_backend.py` (lines 1994–1996) revealed the root cause: Gemma 4 employs **KV-shared layers** where `save_kv_cache=False`, causing the backend to slice `k` and `v` directly out of the quantized FP8 `k_buffer / v_buffer` and pass them as `K_Extend / V_Extend`. However, the extend loop of `extend_attention.py` (lines 840–920) lacked both dtype upcasting (`fp8e4nv → q.dtype`) and dequantization scaling (`k_scale`, `v_scale`).

Applying a minimal, scale-preserving patch (exported to `extend_attention_gemma4_fp8kv.patch`; zero change to non-FP8 paths) resolved the compilation error immediately. At `conc=64`, patched FP8 W+KV achieved **`33.31 ms` TPOT** and **`1,932.2 tok/s` peak throughput** using only **`6.0%`** of the KV pool.

### 4.4 Speculative Decoding Sweep (`FROZEN_KV_MTP`) and Crossover Point

![Step 3 MTP Ablation](./report_charts_g4/03_g4_mtp_ablation.png)

*Figure 3: (Left) `TPOT P50` across concurrency `1–16` for BF16 `lm-only` MTP sweeps (`s=1, 3, 5`). (Right) Verify CUDA Graph VRAM overhead (bars, left axis) versus observed token acceptance rate (bars, right axis).*

In SGLang `1.0.1`, passing `--speculative-algorithm EAGLE` with `google/gemma-4-E4B-it-assistant` auto-resolves to `FROZEN_KV_MTP` (`0.13–0.14 GB` draft weight).

- **`s=1, d=2`:** High acceptance (`64.4%`) and tiny graph overhead (`0.18 GB`), but limited ceiling; by `conc=16`, verification overhead overtakes gains (`44.45 ms` vs. `43.35 ms` baseline, **`0.98×`**).
- **`s=3, d=4` (sweet spot):** Acceptance rate `39.0%`, `Verify CG = 0.59 GB`, reducing `conc=1` TPOT to `23.98 ms` (`1.65×`) while remaining faster than no-MTP at `conc=16` (`36.76 ms`).
- **`s=5, d=6`:** Acceptance drops to `27.1%` and `Verify CG` nearly doubles to **`1.07 GB`**, yet `conc=1` improves by only `1.33 ms` over `s=3` (`22.65 ms`) and `conc=4` slightly regresses (`25.84 ms` vs. `25.74 ms`).

Combining the best compression (`FP8`) with the best draft depth (`MTP s=3`) drove **`conc=1` TPOT down to `16.25 ms` (`2.43×` vs. BF16 baseline)**. Crucially, Figure 2 reveals a textbook **compute-bound crossover between `conc=8` and `conc=16`**: below `conc=8`, `FP8 + MTP` strictly dominates; at `conc=16` (`29.07` vs. `27.18 ms`) and `conc=32` (`40.72` vs. `29.48 ms`), **pure FP8 outperforms `FP8 + MTP`** because verifying 4 tokens per sequence inflates the effective batch size past the L4's compute roofline.

### 4.5 Mixed Prefill/Decode Scheduling and Chunked Prefill Tuning

![Step 4 Chunked Prefill and LiveCodeBench Lite Pass@1](./report_charts_g4/04_g4_chunked_prefill_and_lcb.png)

*Figure 4: (Left) Short-request maximum inter-token latency (`ITL MAX`) during mixed prefill/decode load across chunk sizes, demonstrating the 45.9× reduction achieved by `--enable-mixed-chunk`. (Right) `LiveCodeBench Lite` Pass@1 accuracy across quantization regimes.*

**Table 3: Mixed Short-Decode (`n=12`, `conc=4`) + Long Non-Shared Prefill (`n=4`, ~4K–5K tok) Results.**

| Configuration | Prefill CG | Short `TPOT P50` | Short `TPOT P95` | Short `ITL MAX` | Long `TTFT P50` | Wall Time |
|---|---:|---:|---:|---:|---:|---:|
| `chunk=512` (mixed OFF) | `0.46 GB` | 42.91 ms | 92.92 ms | 6,586.8 ms | 4,225.9 ms | 20.15 s |
| `chunk=2048` (mixed OFF) | `0.75 GB` | 42.87 ms | 105.08 ms | 5,810.5 ms | 3,842.0 ms | 20.50 s |
| `chunk=4096` (default) | `1.10 GB` | 43.00 ms | 94.06 ms | 5,890.0 ms | 4,121.1 ms | 19.87 s |
| `chunk=8192` | **OOM** | — | — | — | — | OOM (`-320 MiB` during CG capture) |
| **`chunk=512` + `--enable-mixed-chunk`** | **`0.46 GB`** | **42.21 ms** | **87.11 ms** | **`143.4 ms` (↓45.9×)** | 4,314.4 ms (`+2.1%`) | **18.16 s** |

Two key scheduling findings emerge:
1. **`--chunked-prefill-size` directly governs Prefill CUDA Graph VRAM:** Reducing `4096 → 512` saves **`0.64 GB`** (`1.10 → 0.46 GB`), whereas increasing to `8192` triggers `torch.OutOfMemoryError` during graph capture on the 23 GB L4.
2. **Chunking alone does not eliminate HoL blocking:** With SGLang's default `enable_mixed_chunk=False`, the scheduler still ran consecutive prefill chunks ahead of active decode batches, stalling short requests for `5.8–6.6 s`. Enabling **`--enable-mixed-chunk`** interleaved decode tokens with prefill chunks, cutting **`ITL MAX` by 45.9× (`6,586.8 → 143.4 ms`)** while adding only `88.5 ms` (`+2.1%`) to long-request `TTFT P50` and finishing the overall workload **2.0 s faster**.

### 4.6 Quantization Quality Verification (`LiveCodeBench Lite`)

**Table 4: `LiveCodeBench Lite` (`test6.jsonl`, 15 `easy` `stdin` Problems, `max_tokens=1024`).**

| Configuration | Pass@1 | Truncated | Wall Time | Agg. Throughput | Notes |
|---|---:|---:|---:|---:|---|
| BF16 Baseline (prior run) | `14/15` (`93.3%`) | — | — | — | Reference baseline |
| Step 2A: FP8 Weight | **`15/15` (`100.0%`)** | `0` | 54.74 s | 128.5 tok/s | Zero quality degradation |
| Step 2B: FP8 W+KV (Patched) | **`14/15` (`93.3%`)** | `1` | **52.94 s** | **136.8 tok/s** | Sole failure: `abc390_b` hit 1024-tok limit |

These results verify both that online Ada FP8 quantization preserves code-generation fidelity on `gemma-4-E4B-it` and that our `k_scale / v_scale` dequantization patch in `extend_attention.py` is numerically sound.

---

## 5. Engineering Recommendations & Limitations

- **Recommended L4 Deployment Profiles:**
  - *Interactive / Low Concurrency (`conc ≤ 8`):* `--language-model-only --quantization fp8` + `MTP (s=3, d=4)` → **`16.25 ms` TPOT** at `conc=1` (**`2.43×`** vs. baseline).
  - *High Throughput / Long Context (`conc ≥ 16`):* `--language-model-only --quantization fp8 --kv-cache-dtype fp8_e4m3` (patched) + `--chunked-prefill-size 512 --enable-mixed-chunk` → **`1,932.2 tok/s`** peak at `conc=64`, **5.0× KV capacity**, and smooth `ITL MAX ≤ 143 ms`.
- **Limitations:**
  - `LiveCodeBench Lite` evaluation used a 15-problem `easy` subset; subtle quantization regressions on hard reasoning or long-context needle-in-a-haystack tasks remain to be tested.
  - Because `extend_attention_gemma4_fp8kv.patch` is a local Triton workaround, long-term production deployments should track upstream SGLang support for Gemma 4 KV-shared FP8 extend kernels.
  - One-time JIT compilation spikes observed in `conc=32` (Step 2A) and `conc=64` (Step 2B) indicate that production warmup should include representative batch-size tiers.

---

## 6. Conclusion

By applying the four pillars of Stanford CS336 Lecture 10 systematically on a single 23 GB NVIDIA L4, we transformed `google/gemma-4-E4B-it` serving from a memory-tight BF16 baseline (`15.32 GB` weights, `38.7K` full KV tokens, `39.41 ms` TPOT, `6.6 s` mixed-load stalls) into two complementary, production-ready operating points: **`16.25 ms` single-stream latency** via `FP8 + MTP s=3`, and **`5.0×` KV capacity / `1,932.2 tok/s` peak throughput** via patched `FP8 W+KV`, with **`143.4 ms` worst-case ITL** under mixed traffic and **no measurable loss in coding accuracy (`93.3%`–`100.0%` Pass@1)**.

---

## Appendix: Reproducibility & Artifact Index

- **Charts:** `/content/report_charts_g4/` (`01_g4_vram_ledger.png` – `04_g4_chunked_prefill_and_lcb.png`), generated by [generate_g4_report_charts.py](generate_g4_report_charts.py)
- **Experiment Runners:** [run_gemma4_exp.py](run_gemma4_exp.py), [bench_roofline.py](bench_roofline.py), [bench_mixed_prefill.py](bench_mixed_prefill.py), [eval_lcb_server.py](eval_lcb_server.py), [test_mm_reject.py](test_mm_reject.py)
- **Source Patch:** [extend_attention_gemma4_fp8kv.patch](extend_attention_gemma4_fp8kv.patch)
- **Raw Data & Logs:** `/content/results/g4_*.json`, `/content/results/lcb_g4_*.json`, `/content/logs/`
- **Google Drive Backup:** `/content/drive/MyDrive/gemma4_l4_lecture10_backup.zip`
