# SGLang 源码精读路线（追踪一条请求）

> 本地源码位于 `third_party/sglang/python/sglang/srt/`（已加入 `.gitignore`，不占用 git 空间，也不烧 Colab 算力）。

## 1. 必读 5 个核心位置

1. **API / Tool Call & Reasoning 解析**
   - `entrypoints/openai/` — HTTP 请求转换、chat template、`tool_call_parser`、`reasoning_parser`
   - 重点关注：`gemma4` / `qwen3-thinking` reasoning parser 与 `gemma4` tool call parser 的流式边界处理
2. **Tokenizer 与跨进程收发**
   - `managers/tokenizer_manager.py` — tokenize、ZMQ 发往 Scheduler、异步接回 detokenize
3. **调度主循环**
   - `managers/scheduler.py` — `waiting_queue` / `running_batch`、continuous batching、prefill/decode 调度、preemption
4. **KV Cache 前缀复用核心**
   - `mem_cache/radix_cache.py` — RadixTree 插入、前缀匹配、LRU 淘汰、`lock_ref` 引用计数
5. **GPU 执行与显存池**
   - `model_executor/model_runner.py` — KV pool 显存布局、forward、CUDA Graph、采样

## 2. 建议做的 3 个对照实验

| 实验 | 怎么做 | 观察指标 |
| :--- | :--- | :--- |
| **Prefix Cache 对比** | 正常启动 vs `EXTRA_ARGS="--disable-radix-cache"`，跑 `experiments/bench_prefix_cache.py` | `cached_tokens` 命中率、TTFT |
| **Thinking 开关对比** | `bench_prefix_cache.py --enable-thinking false` vs `true` + `--preserve-thinking` | `prompt_tokens` 增长速度、总延迟 |
| **显存紧张 / 淘汰** | `MEM_FRACTION=0.45` 启动，提高并发 | 排队、eviction、TTFT 抖动 |
| **CUDA Graph 对比** | `EXTRA_ARGS="--disable-decode-cuda-graph --disable-prefill-cuda-graph"` | decode 吞吐与 TPOT |
