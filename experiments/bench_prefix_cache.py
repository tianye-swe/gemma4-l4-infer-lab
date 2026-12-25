"""Minimal multi-turn agent prefix-cache & TTFT benchmark for SGLang.

Usage:
  python3 experiments/bench_prefix_cache.py --turns 4 --enable-thinking false
  python3 experiments/bench_prefix_cache.py --turns 4 --enable-thinking true --preserve-thinking true

Run twice against SGLang started normally vs with EXTRA_ARGS="--disable-radix-cache"
to compare cached_tokens ratio and TTFT.
"""

import argparse
import json
import os
import re
import time
import urllib.request

BASE_URL = os.getenv("BASE_URL", "http://127.0.0.1:8000/v1")
METRICS_URL = os.getenv("METRICS_URL", BASE_URL.removesuffix("/v1") + "/metrics")
MODEL = os.getenv("MODEL_PATH", "LiquidAI/LFM3-1.7B")
API_KEY = os.getenv("API_KEY", "EMPTY")


def read_cached_tokens_metric() -> int | None:
    """Read cumulative sglang:cached_tokens_total from Prometheus /metrics."""
    try:
        with urllib.request.urlopen(METRICS_URL, timeout=5) as resp:
            text = resp.read().decode("utf-8", errors="replace")
        total = 0.0
        found = False
        for line in text.splitlines():
            if line.startswith("sglang:cached_tokens_total"):
                m = re.search(r"([0-9]+(?:\.[0-9]+)?)$", line.strip())
                if m:
                    total += float(m.group(1))
                    found = True
        return int(round(total)) if found else None
    except Exception:
        return None


def stream_chat(payload: dict) -> dict:
    before_cached = read_cached_tokens_metric()
    payload = {**payload, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {API_KEY}",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    ttft = None
    chunks = []
    usage = {}
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            evt = json.loads(data)
            if evt.get("usage"):
                usage = evt["usage"]
            choices = evt.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece and ttft is None:
                    ttft = time.perf_counter() - t0
                if delta.get("content"):
                    chunks.append(delta["content"])
    total = time.perf_counter() - t0
    after_cached = read_cached_tokens_metric()

    pt_details = usage.get("prompt_tokens_details") or {}
    cached_tokens = pt_details.get("cached_tokens", 0)
    source = "usage"
    if before_cached is not None and after_cached is not None:
        cached_tokens = max(0, after_cached - before_cached)
        source = "metrics"

    return {
        "ttft": ttft if ttft is not None else total,
        "total": total,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "cached_tokens": cached_tokens,
        "cache_source": source,
        "completion_tokens": usage.get("completion_tokens", 0),
        "text": "".join(chunks),
    }


def str2bool(v: str) -> bool:
    return v.lower() in {"1", "true", "yes", "on"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--turns", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--system-repeat", type=int, default=80)
    parser.add_argument("--enable-thinking", type=str2bool, default=False)
    parser.add_argument("--preserve-thinking", type=str2bool, default=True)
    args = parser.parse_args()

    system_prompt = (
        "You are a software engineering agent inspecting a large Python repo. "
        + "Repo guideline: keep diffs minimal, run tests, inspect KV cache metrics. " * args.system_repeat
    )
    user_turns = [
        "List 2 hypotheses for why multi-turn agent TTFT spikes under high concurrency.",
        "Pick hypothesis 1 and propose a minimal benchmark.",
        "What metrics should we log from SGLang Prometheus endpoint?",
        "Summarize the next concrete action in 2 bullets.",
        "Suggest one failure-injection test for a 2-worker setup.",
    ]

    messages = [{"role": "system", "content": system_prompt}]
    print(
        f"model={MODEL} turns={args.turns} enable_thinking={args.enable_thinking} "
        f"preserve_thinking={args.preserve_thinking}"
    )
    print(f"{'turn':>4} | {'TTFT(s)':>7} | {'total(s)':>8} | {'prompt':>7} | {'cached':>7} | {'hit%':>6} | {'comp':>5}")
    print("-" * 62)

    source_used = "usage"
    for i in range(args.turns):
        messages.append({"role": "user", "content": user_turns[i % len(user_turns)]})
        res = stream_chat(
            {
                "model": MODEL,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": args.max_tokens,
                "chat_template_kwargs": {
                    "enable_thinking": args.enable_thinking,
                    "preserve_thinking": args.preserve_thinking,
                },
            }
        )
        source_used = res["cache_source"]
        hit = (res["cached_tokens"] / res["prompt_tokens"] * 100.0) if res["prompt_tokens"] else 0.0
        print(
            f"{i + 1:>4} | {res['ttft']:>7.3f} | {res['total']:>8.3f} | "
            f"{res['prompt_tokens']:>7} | {res['cached_tokens']:>7} | {hit:>5.1f}% | {res['completion_tokens']:>5}"
        )
        messages.append({"role": "assistant", "content": res["text"]})

    print(
        f"\n说明（cached 数据来源: {source_used}）：\n"
        "  turn     : 第几轮对话\n"
        "  TTFT(s)  : 首字延迟（发请求 -> 吐出第 1 个字等了多少秒，主要反映 Prefill 快慢）\n"
        "  total(s) : 整条回复生成完的总耗时（秒）\n"
        "  prompt   : 这一轮喂给模型的输入总 token 数（含 system prompt + 历史对话）\n"
        "  cached   : 其中直接复用 KV Cache、跳过重算的 token 数\n"
        "  hit%     : 前缀缓存命中率 = cached / prompt × 100%（越高越好！）\n"
        "  comp     : 模型这一轮新生成的输出 token 数（completion tokens）"
    )


if __name__ == "__main__":
    main()
