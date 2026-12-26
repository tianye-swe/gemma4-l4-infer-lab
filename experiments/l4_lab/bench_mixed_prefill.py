#!/usr/bin/env python3
"""Mixed Prefill/Decode Head-of-Line (HoL) Blocking Benchmark for Step 4 (Chunked Prefill).

Launches a background stream of short decode requests (conc=4, max_tokens=256)
while concurrently injecting N long-prompt requests (~4K-6K tokens, non-shared prefix
so RadixCache cannot skip prefill). Reports short-request TPOT P50/P95/P99 and
long-request TTFT P50/P95.
"""
import argparse
import concurrent.futures
import json
import math
import os
import random
import statistics
import time
import urllib.request
import uuid
from typing import Any, Dict, List


def percentile(vals: List[float], p: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] * (c - k) + s[c] * (k - f)


def make_unique_prompt(repeats: int, tag: str) -> str:
    # Unique prefix per request ensures RadixCache does NOT skip prefill.
    uid = f"[RUN:{tag}:{uuid.uuid4().hex[:12]}] "
    words = [
        "alpha", "beta", "gamma", "delta", "kernel", "tensor", "memory",
        "cache", "token", "layer", "stream", "batch", "graph", "latency",
        "roofline", "bandwidth", "prefill", "decode", "chunk", "window",
    ]
    rng = random.Random(uid)
    lines = []
    for i in range(repeats):
        sample = " ".join(rng.choices(words, k=8))
        lines.append(f"Row {i}: {sample}.")
    return uid + "\n".join(lines) + "\nSummarize the sequence briefly."


def send_stream(base_url: str, model: str, prompt: str, max_tokens: int, timeout: int = 180) -> Dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_t = None
    last_t = None
    chunks = 0
    itls: List[float] = []
    usage = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content"):
                now = time.perf_counter()
                if first_t is None:
                    first_t = now
                else:
                    itls.append((now - last_t) * 1000.0)
                last_t = now
                chunks += 1
    t1 = time.perf_counter()
    ttft_ms = (first_t - t0) * 1000.0 if first_t else float("nan")
    tpot_ms = ((last_t - first_t) / max(chunks - 1, 1)) * 1000.0 if (first_t and chunks > 1) else float("nan")
    return {
        "ttft_ms": round(ttft_ms, 2),
        "tpot_ms": round(tpot_ms, 2),
        "itls_ms": [round(x, 2) for x in itls],
        "total_ms": round((t1 - t0) * 1000.0, 2),
        "chunks": chunks,
        "prompt_tokens": (usage or {}).get("prompt_tokens", 0),
        "completion_tokens": (usage or {}).get("completion_tokens", 0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--short-conc", type=int, default=4)
    ap.add_argument("--short-reqs", type=int, default=12)
    ap.add_argument("--short-repeat", type=int, default=5)
    ap.add_argument("--short-max-tokens", type=int, default=256)
    ap.add_argument("--long-reqs", type=int, default=4)
    ap.add_argument("--long-repeat", type=int, default=400)
    ap.add_argument("--long-max-tokens", type=int, default=32)
    ap.add_argument("--long-delay-s", type=float, default=1.0)
    ap.add_argument("--label", default="")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    # Warmup
    send_stream(args.base_url, args.model, "Warmup: say OK.", 16)

    short_prompts = [make_unique_prompt(args.short_repeat, f"short-{i}") for i in range(args.short_reqs)]
    long_prompts = [make_unique_prompt(args.long_repeat, f"long-{i}") for i in range(args.long_reqs)]

    t_start = time.perf_counter()
    short_futs = []
    long_futs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.short_conc + args.long_reqs) as ex:
        # Submit short decode stream
        short_pool_futs = [
            ex.submit(send_stream, args.base_url, args.model, p, args.short_max_tokens)
            for p in short_prompts[:args.short_conc]
        ]
        # Let short requests enter decode phase before injecting long prefills
        time.sleep(args.long_delay_s)
        for p in long_prompts:
            long_futs.append(ex.submit(send_stream, args.base_url, args.model, p, args.long_max_tokens))
        # Also submit remaining short requests
        for p in short_prompts[args.short_conc:]:
            short_futs.append(ex.submit(send_stream, args.base_url, args.model, p, args.short_max_tokens))

        short_results = [f.result() for f in (short_pool_futs + short_futs)]
        long_results = [f.result() for f in long_futs]
    wall_s = time.perf_counter() - t_start

    all_itls = [x for r in short_results for x in r["itls_ms"]]
    short_tpots = [r["tpot_ms"] for r in short_results if not math.isnan(r["tpot_ms"])]
    short_ttfts = [r["ttft_ms"] for r in short_results if not math.isnan(r["ttft_ms"])]
    long_ttfts = [r["ttft_ms"] for r in long_results if not math.isnan(r["ttft_ms"])]

    summary = {
        "label": args.label,
        "model": args.model,
        "wall_s": round(wall_s, 2),
        "short_reqs": len(short_results),
        "long_reqs": len(long_results),
        "short_tpot_p50_ms": round(percentile(short_tpots, 50), 2),
        "short_tpot_p95_ms": round(percentile(short_tpots, 95), 2),
        "short_tpot_p99_ms": round(percentile(short_tpots, 99), 2),
        "short_itl_p50_ms": round(percentile(all_itls, 50), 2),
        "short_itl_p95_ms": round(percentile(all_itls, 95), 2),
        "short_itl_p99_ms": round(percentile(all_itls, 99), 2),
        "short_itl_max_ms": round(max(all_itls), 2) if all_itls else 0.0,
        "short_ttft_p50_ms": round(percentile(short_ttfts, 50), 1),
        "short_ttft_p95_ms": round(percentile(short_ttfts, 95), 1),
        "long_ttft_p50_ms": round(percentile(long_ttfts, 50), 1),
        "long_ttft_p95_ms": round(percentile(long_ttfts, 95), 1),
        "short_mean_len_chars": round(statistics.mean([len(p) for p in short_prompts]), 1),
        "long_mean_len_chars": round(statistics.mean([len(p) for p in long_prompts]), 1),
    }

    print(f"\n=== Mixed Prefill/Decode [{args.label}] ===")
    print(f"Wall: {summary['wall_s']}s | Short({len(short_results)}): TPOT P50={summary['short_tpot_p50_ms']}ms P95={summary['short_tpot_p95_ms']}ms P99={summary['short_tpot_p99_ms']}ms")
    print(f"Short ITL: P50={summary['short_itl_p50_ms']}ms P95={summary['short_itl_p95_ms']}ms P99={summary['short_itl_p99_ms']}ms MAX={summary['short_itl_max_ms']}ms")
    print(f"Long({len(long_results)}): TTFT P50={summary['long_ttft_p50_ms']}ms P95={summary['long_ttft_p95_ms']}ms")

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump({"summary": summary, "short_results": short_results, "long_results": long_results}, f, indent=2)
        print(f"Saved: {args.out_json}")


if __name__ == "__main__":
    main()
