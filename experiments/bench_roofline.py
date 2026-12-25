"""Concurrency-sweep Roofline & SLO benchmark for SGLang (pure stdlib).

Measures streaming TTFT, TPOT, output throughput (tok/s), and scrapes SGLang
Prometheus /metrics (running/waiting reqs, token_usage/KV cache, cache hit delta)
to locate memory-bound -> compute-bound / queue-bound / capacity-bound knees.

Examples:
  python3 experiments/bench_roofline.py
  python3 experiments/bench_roofline.py --concurrency 1,2,4,8,16 --requests-per-level 16
  python3 experiments/bench_roofline.py --prompt-repeat 120 --max-tokens 128 --out results/lfm3_roofline.json
  BASE_URL=http://127.0.0.1:8000/v1 MODEL_PATH=google/gemma-4-E4B-it python3 experiments/bench_roofline.py
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import threading
import time
import urllib.request
from pathlib import Path

BASE_URL = os.getenv("BASE_URL", "http://127.0.0.1:8000/v1")
METRICS_URL = os.getenv("METRICS_URL", BASE_URL.removesuffix("/v1") + "/metrics")
MODEL = os.getenv("MODEL_PATH", "LiquidAI/LFM3-1.7B")
API_KEY = os.getenv("API_KEY", "EMPTY")


METRIC_PATTERNS = {
    "running_reqs": ("sglang:num_running_reqs", "max"),
    "waiting_reqs": ("sglang:num_queue_reqs", "max"),
    "kv_usage": ("sglang:token_usage", "max"),
    "gen_throughput": ("sglang:gen_throughput", "max"),
}


def parse_prometheus_value(text: str, prefix: str) -> float | None:
    total = 0.0
    found = False
    for line in text.splitlines():
        if line.startswith("#") or not line.startswith(prefix):
            continue
        m = re.search(r"\s([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)$", line.strip())
        if m:
            total += float(m.group(1))
            found = True
    return total if found else None


def scrape_metrics(url: str) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        with urllib.request.urlopen(url, timeout=3) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except Exception:
        return out

    for key, (prefix, _) in METRIC_PATTERNS.items():
        val = parse_prometheus_value(text, prefix)
        if val is not None:
            out[key] = val
    cached = parse_prometheus_value(text, "sglang:cached_tokens_total")
    if cached is not None:
        out["cached_tokens_total"] = cached
    prompt = parse_prometheus_value(text, "sglang:prompt_tokens_total")
    if prompt is not None:
        out["prompt_tokens_total"] = prompt
    return out


class MetricsSampler:
    """Background thread polling SGLang /metrics during a sweep level."""

    def __init__(self, url: str, interval: float = 0.5) -> None:
        self.url = url
        self.interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict[str, float]] = []

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            snap = scrape_metrics(self.url)
            if snap:
                self.samples.append(snap)
            self._stop.wait(self.interval)

    def stop(self) -> dict[str, float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        agg: dict[str, float] = {}
        for key in ("running_reqs", "waiting_reqs", "kv_usage", "gen_throughput"):
            vals = [s[key] for s in self.samples if key in s]
            if vals:
                agg[f"peak_{key}"] = max(vals)
        return agg


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    k = (len(xs) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return xs[int(k)]
    return xs[f] * (c - k) + xs[c] * (k - f)


def str2bool(v: str) -> bool:
    return v.lower() in {"1", "true", "yes", "on"}


def send_stream_request(
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    enable_thinking: bool,
    timeout: float,
) -> dict:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    ttft = None
    usage = {}
    error = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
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
    except Exception as exc:
        error = str(exc)
    total = time.perf_counter() - t0
    comp = int(usage.get("completion_tokens") or 0)
    prompt = int(usage.get("prompt_tokens") or 0)
    pt_details = usage.get("prompt_tokens_details") or {}
    cached = int(pt_details.get("cached_tokens") or 0)
    ttft_val = ttft if ttft is not None else total
    tpot_ms = ((total - ttft_val) / (comp - 1) * 1000.0) if comp > 1 else 0.0
    return {
        "ok": error is None,
        "error": error,
        "ttft_s": ttft_val,
        "total_s": total,
        "tpot_ms": max(0.0, tpot_ms),
        "prompt_tokens": prompt,
        "cached_tokens": cached,
        "completion_tokens": comp,
    }


def run_level(
    args: argparse.Namespace,
    concurrency: int,
    num_requests: int,
) -> dict:
    base_sys = (
        "You are an inference engineering assistant. Be concise and structured. "
        + "Shared system policy for prefix-cache and roofline profiling. " * args.prompt_repeat
    )
    prompts = [
        "Explain the difference between memory-bound and compute-bound LLM decode in 4 bullet points.",
        "List 3 metrics to watch in SGLang Prometheus to diagnose KV cache pressure.",
        "Why does speculative decoding speed up small batches but hurt large batches?",
        "Summarize how RadixAttention reuses KV cache across multi-turn agent calls.",
    ]

    before = scrape_metrics(args.metrics_url)
    sampler = MetricsSampler(args.metrics_url, interval=0.3)
    sampler.start()

    t0 = time.perf_counter()
    results: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = []
        for i in range(num_requests):
            sys_prompt = base_sys if args.shared_prefix else f"[req-{i}] " + base_sys
            user_prompt = prompts[i % len(prompts)]
            if args.unique_suffix:
                user_prompt = f"(id={concurrency}-{i}) {user_prompt}"
            futs.append(
                pool.submit(
                    send_stream_request,
                    args.base_url,
                    args.api_key,
                    args.model,
                    sys_prompt,
                    user_prompt,
                    args.max_tokens,
                    args.enable_thinking,
                    args.timeout,
                )
            )
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())

    wall_s = time.perf_counter() - t0
    peak_metrics = sampler.stop()
    after = scrape_metrics(args.metrics_url)

    ok_res = [r for r in results if r["ok"]]
    err_count = len(results) - len(ok_res)
    ttfts = [r["ttft_s"] for r in ok_res]
    tpots = [r["tpot_ms"] for r in ok_res if r["completion_tokens"] > 1]
    total_comp = sum(r["completion_tokens"] for r in ok_res)
    total_prompt = sum(r["prompt_tokens"] for r in ok_res)
    total_cached_usage = sum(r["cached_tokens"] for r in ok_res)

    cache_hit_pct = (total_cached_usage / total_prompt * 100.0) if total_prompt else 0.0
    if "cached_tokens_total" in before and "cached_tokens_total" in after:
        dcached = max(0.0, after["cached_tokens_total"] - before["cached_tokens_total"])
        dprompt = max(0.0, after.get("prompt_tokens_total", 0.0) - before.get("prompt_tokens_total", 0.0))
        denom = dprompt if dprompt > 0 else float(total_prompt)
        if denom > 0:
            cache_hit_pct = dcached / denom * 100.0

    return {
        "concurrency": concurrency,
        "requests": num_requests,
        "errors": err_count,
        "wall_s": round(wall_s, 3),
        "rps": round(len(ok_res) / wall_s, 2) if wall_s > 0 else 0.0,
        "out_tok_s": round(total_comp / wall_s, 1) if wall_s > 0 else 0.0,
        "ttft_p50_ms": round(percentile(ttfts, 0.50) * 1000.0, 1),
        "ttft_p95_ms": round(percentile(ttfts, 0.95) * 1000.0, 1),
        "tpot_p50_ms": round(percentile(tpots, 0.50), 2),
        "tpot_p95_ms": round(percentile(tpots, 0.95), 2),
        "cache_hit_pct": round(cache_hit_pct, 1),
        "peak_running": peak_metrics.get("peak_running_reqs"),
        "peak_waiting": peak_metrics.get("peak_waiting_reqs"),
        "peak_kv_usage": peak_metrics.get("peak_kv_usage"),
        "peak_gen_tps_metric": peak_metrics.get("peak_gen_throughput"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SGLang concurrency-sweep roofline & SLO benchmark")
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument("--metrics-url", default=METRICS_URL)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--api-key", default=API_KEY)
    parser.add_argument("--concurrency", default="1,2,4,8,16", help="Comma-separated concurrency levels")
    parser.add_argument("--requests-per-level", type=int, default=0, help="0 = max(8, concurrency*2)")
    parser.add_argument("--prompt-repeat", type=int, default=60, help="Repeats of shared system prompt")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--shared-prefix", type=str2bool, default=True)
    parser.add_argument("--unique-suffix", type=str2bool, default=True)
    parser.add_argument("--enable-thinking", type=str2bool, default=False)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--out", default="", help="Optional JSON output path")
    args = parser.parse_args()

    levels = [int(x.strip()) for x in args.concurrency.split(",") if x.strip()]
    if args.warmup > 0:
        print(f"Warming up ({args.warmup} req)...")
        for i in range(args.warmup):
            send_stream_request(
                args.base_url,
                args.api_key,
                args.model,
                "You are a concise assistant.",
                f"Warmup {i}: say ok.",
                16,
                args.enable_thinking,
                args.timeout,
            )

    print(
        f"model={args.model} base_url={args.base_url} levels={levels} "
        f"prompt_repeat={args.prompt_repeat} max_tokens={args.max_tokens} "
        f"shared_prefix={args.shared_prefix} enable_thinking={args.enable_thinking}\n"
    )
    header = (
        f"{'conc':>4} | {'reqs':>4} | {'err':>3} | {'tok/s':>7} | "
        f"{'TTFT50':>7} | {'TTFT95':>7} | {'TPOT50':>7} | {'TPOT95':>7} | "
        f"{'hit%':>6} | {'pkRun':>5} | {'pkWait':>6} | {'pkKV':>5}"
    )
    print(header)
    print("-" * len(header))

    rows: list[dict] = []
    for c in levels:
        nreq = args.requests_per_level if args.requests_per_level > 0 else max(8, c * 2)
        row = run_level(args, c, nreq)
        rows.append(row)
        pk_run = f"{row['peak_running']:.0f}" if row["peak_running"] is not None else "-"
        pk_wait = f"{row['peak_waiting']:.0f}" if row["peak_waiting"] is not None else "-"
        pk_kv = f"{row['peak_kv_usage'] * 100:.0f}%" if row["peak_kv_usage"] is not None else "-"
        print(
            f"{row['concurrency']:>4} | {row['requests']:>4} | {row['errors']:>3} | "
            f"{row['out_tok_s']:>7.1f} | {row['ttft_p50_ms']:>6.0f}m | {row['ttft_p95_ms']:>6.0f}m | "
            f"{row['tpot_p50_ms']:>6.1f}m | {row['tpot_p95_ms']:>6.1f}m | "
            f"{row['cache_hit_pct']:>5.1f}% | {pk_run:>5} | {pk_wait:>6} | {pk_kv:>5}"
        )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "model": args.model,
                    "base_url": args.base_url,
                    "config": {
                        "prompt_repeat": args.prompt_repeat,
                        "max_tokens": args.max_tokens,
                        "shared_prefix": args.shared_prefix,
                        "enable_thinking": args.enable_thinking,
                    },
                    "rows": rows,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nSaved report -> {out_path}")

    print(
        "\nRoofline 读图指南：\n"
        "  - tok/s 随 conc 线性涨、TPOT 基本不变 => memory-bound（适合 FP8 / 投机解码 / MoE）\n"
        "  - tok/s 撞顶不再涨、TTFT95/TPOT95 陡升 => compute-bound（适合 FlashAttention / Chunked Prefill / TP）\n"
        "  - pkWait > 0 或 pkKV 接近 100%       => queue-bound / KV capacity-bound（显存淘汰/排队）\n"
        "  - tok/s 很低且 GPU 没吃满             => CPU/launch-bound（对比 --disable-cuda-graph）"
    )


if __name__ == "__main__":
    main()
