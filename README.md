# agent-infra

基于 **SGLang + `LiquidAI/LFM3-1.7B`**（可随时切到 `FP8` / `DFlash2` / `google/gemma-4-E4B-it`）学习 **《Inference Engineering》全栈技巧、Agent 推理 Infra 与集群高可用** 的实验仓库。

> 说明：`LFM3-1.7B`（BF16 ~3.5GB）非常适合在 Colab **T4 / L4** 上低成本跑完所有推理实验；若想玩更贴近主流架构的推理特性（多模态、MTP/投机解码）或接 OpenCode 做更复杂的任务，只需切换 `MODEL_PATH=google/gemma-4-E4B-it`（或直接运行 `scripts/serve_gemma_colab.sh`）。

## 目录结构

```text
agent-infra/
├── scripts/
│   ├── colab_bootstrap.py       # 检查 Colab GPU 与依赖版本
│   ├── serve_lfm3_colab.sh      # 默认启动 LFM3-1.7B（自动适配 T4 fp16）
│   ├── serve_gemma_colab.sh     # 备用启动 Gemma 4 E4B（多模态 / Coding Agent / 原生 gemma4 parser）
│   ├── serve_dual_lfm3_colab.sh # 单卡 L4 启动 2 个 LFM3-1.7B worker（8001/8002）
│   ├── router_demo.py           # 轻量路由网关（Round-Robin vs Prefix-Aware + Failover）
│   └── test_openai_api.py       # OpenAI 兼容接口 + 前缀缓存 + tool_call 冒烟测试
├── AI_Infra_Inference_Lab_Report.md            # T4/L4 综合实验报告（LFM3 + Gemma 4 + Profiling + Routing）
├── Gemma4_E4B_Lecture10_Academic_Lab_Report.md   # Gemma 4 E4B × CS336 Lecture 10 深度报告
├── report_charts/                                # 综合报告图表（4 张 PNG）
├── report_charts_g4/                             # Gemma 4 深度报告图表（4 张 PNG）
├── patches/
│   └── extend_attention_gemma4_fp8kv.patch       # 修复 SGLang 1.0.1 Gemma 4 FP8 KV-shared Triton 内核
├── experiments/
│   ├── bench_prefix_cache.py                     # 多轮 Agent 前缀缓存 / TTFT / thinking 模式基准脚本
│   ├── bench_roofline.py                         # 并发扫描 Roofline / SLO 拐点 + /metrics 采样脚本
│   └── l4_lab/                                   # L4 全量实验复现脚本（Lv.4–Lv.9、Gemma 4 FP8/MTP/Mixed Prefill、LiveCodeBench）
├── notes/
│   └── sglang-reading-map.md    # SGLang 5 个核心源码位置与实验清单
├── opencode.json                # OpenCode 配置（含 LFM3-1.7B 与 Gemma 4 E4B）
└── third_party/
    ├── sglang/                  # (gitignored) 官方 SGLang 源码 shallow clone
    └── inference-engineering/   # (gitignored) 《Inference Engineering》本地 Markdown
```

## 快速启动（Colab T4 / L4）

### 1. 创建常驻 Colab 会话
```bash
# 省算力先用 T4（足够跑 LFM3-1.7B）；做 FP8 量化/高并发压测建议用 L4
colab new --gpu L4
```

### 2. 检查环境并安装 SGLang
```bash
colab upload scripts/colab_bootstrap.py /content/colab_bootstrap.py
colab exec "python3 /content/colab_bootstrap.py"
# 如未安装 sglang（LFM3 较新，建议用包含 lfm3.py 的最新 nightly 或源码安装）：
colab install sglang
```

### 3. 启动 SGLang（推荐在 `colab ssh` 里看实时日志）
```bash
colab upload scripts/serve_lfm3_colab.sh /content/serve_lfm3_colab.sh
colab ssh
# 远端执行：
chmod +x /content/serve_lfm3_colab.sh && /content/serve_lfm3_colab.sh
```

### 4. 本地冒烟测试 & Prefix Cache 基准
在另一个本地终端做好端口转发（`127.0.0.1:8000`）后：
```bash
python3 scripts/test_openai_api.py
python3 experiments/bench_prefix_cache.py --turns 4 --enable-thinking false
# 并发扫描找 Roofline 拐点（可选 --out 保存 JSON）
python3 experiments/bench_roofline.py --concurrency 1,2,4,8,16 --out results/lfm3_roofline.json
```

### 5. 用完记得关机省算力
```bash
colab stop
```

## 实战闯关清单（对照《Inference Engineering》）

- [x] **Lv.1 Baseline & 指标**：跑通 `LFM3-1.7B` + `test_openai_api.py`，观察 `TTFT` / `TPOT` / `prompt_tokens` 并修复 `--tool-call-parser qwen3_coder`
- [x] **Lv.2 Prefix Caching（RadixCache）**：对比正常启动 vs `EXTRA_ARGS="--disable-radix-cache"`（T4 上 turn 3/4 TTFT `0.295s/0.354s → 0.073s/0.072s`，4.0×–4.9×）
- [x] **Lv.3 Batching & 显存账本**：记录 T4/L4 显存池分布与并发扫描拐点（L4 FP8 `conc=64` 开始排队、`conc=128` 峰值 `6,594.6 tok/s`）
- [x] **Lv.4 CUDA Graph**：对比开/关 CUDA Graph（T4 `max_bs=8`、L4 `max_bs=16→32`，证明 `conc=32` 从 `39.30ms → 17.43ms`）
- [x] **Lv.5 量化（L4 原生 FP8）**：对比 `LiquidAI/LFM3-1.7B`（3.52 GB）vs `LiquidAI/LFM3-1.7B-FP8`（2.35 GB），实测 `1.27×–1.31×` TPOT 加速
- [x] **Lv.6 投机解码**：定位 `LFM3-1.7B-DFlash2` 在 SGLang 1.0.1 被 `model_overrides/lfm3.py` 拒绝；实测 `gemma-4-E4B-it` + MTP assistant（`conc=1` `1.71×` → `conc=16` `1.27×`）
- [x] **Lv.7 Profiling**：PyTorch Profiler 抓取 12 decode steps（`GEMM/Linear` 占 95%+，前两个 GEMV 占 87.1%）
- [ ] **Lv.8 混合架构源码**：对比读 `third_party/sglang/python/sglang/srt/models/lfm3.py` 与 `gemma4_causal.py`
- [x] **Lv.9 双实例路由 & HA**：单张 L4 跑双 `LFM3-1.7B`（`prefix_aware` vs `round_robin`：`hit% 70.4% → 85.3%`，`TTFT P95 -37.7%`，kill worker 零报错 failover）
- [ ] **Lv.10 PD 分离 & 并行（概念）**：结合第 5、7 章画出多卡集群架构与瓶颈
