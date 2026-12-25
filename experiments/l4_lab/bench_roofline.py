#!/usr/bin/env python3
"""Concurrency / Roofline benchmark for SGLang OpenAI-compatible server.

Measures: conc, reqs, wall_s, rps, out_tok/s, TTFT P50/P95, TPOT P50/P95,
RadixCache hit%, peak running/waiting reqs, peak KV usage, peak gen throughput.
"""
import argparse
import concurrent.futures
import json
import math
import statistics
import threading
import time
import urllib.request
from typing import Any, Dict, List, Optional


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


def parse_prom_metrics(text: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        key = parts[0].split("{", 1)[0]
        try:
            val = float(parts[1])
        except ValueError:
            continue
        # For counters/gauges across labels, keep max or sum conservatively
        if key in out:
            out[key] = max(out[key], val)
        else:
            out[key] = val
    return out


class MetricsPoller:
    def __init__(self, metrics_url: str, interval: float = 0.25):
        self.metrics_url = metrics_url
        self.interval = interval
        self.stop_event = threading.Event()
        self.peak_running = 0.0
        self.peak_waiting = 0.0
        self.peak_kv = 0.0
        self.peak_gen_tps = 0.0
        self.last_hit_rate = float("nan")
        self.thread: Optional[threading.Thread] = None

    def _scrape_once(self) -> None:
        try:
            with urllib.request.urlopen(self.metrics_url, timeout=3) as resp:
                text = resp.read().decode("utf-8", errors="replace")
            m = parse_prom_metrics(text)
            self.peak_running = max(self.peak_running, m.get("sglang:num_running_reqs", 0.0))
            self.peak_waiting = max(self.peak_waiting, m.get("sglang:num_queue_reqs", 0.0))
            kv = m.get("sglang:token_usage", m.get("vllm:kv_cache_usage_perc", 0.0))
            self.peak_kv = max(self.peak_kv, kv)
            gen_tps = m.get("sglang:gen_throughput", 0.0)
            self.peak_gen_tps = max(self.peak_gen_tps, gen_tps)
            if "sglang:cache_hit_rate" in m:
                self.last_hit_rate = m["sglang:cache_hit_rate"]
        except Exception:
            pass

    def _run(self) -> None:
        while not self.stop_event.is_set():
            self._scrape_once()
            self.stop_event.wait(self.interval)

    def start(self) -> None:
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=2)
        self._scrape_once()


def build_shared_prefix(target_chars: int = 4200) -> str:
    base = (
        "You are a concise, precise AI systems assistant. "
        "Follow structured reasoning rules, cite exact measurements when available, "
        "and avoid unnecessary preamble.\n"
    )
    clause = (
        "Policy rule: validate inputs, preserve numerical precision, report latency in ms, "
        "and keep outputs deterministic at temperature 0.\n"
    )
    reps = max(1, (target_chars - len(base)) // len(clause))
    return base + clause * reps


def send_one(
    url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    enable_thinking: bool,
    timeout: int = 180,
) -> Dict[str, Any]:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_tok_t: Optional[float] = None
    chunks = 0
    prompt_tokens = 0
    cached_tokens = 0
    completion_tokens = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    chunks += 1
            usage = obj.get("usage")
            if usage:
                prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                completion_tokens = usage.get("completion_tokens", completion_tokens)
                ptd = usage.get("prompt_tokens_details") or {}
                cached_tokens = ptd.get("cached_tokens", cached_tokens)
    t1 = time.perf_counter()
    out_toks = completion_tokens if completion_tokens > 0 else chunks
    ttft_ms = (first_tok_t - t0) * 1000.0 if first_tok_t is not None else float("nan")
    tpot_ms = (
        ((t1 - first_tok_t) / max(out_toks - 1, 1)) * 1000.0
        if first_tok_t is not None and out_toks > 1
        else float("nan")
    )
    return {
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "total_s": t1 - t0,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": out_toks,
    }


def run_level(
    base_url: str,
    model: str,
    conc: int,
    reqs: int,
    max_tokens: int,
    shared_prefix: bool,
    enable_thinking: bool,
    prefix_chars: int,
) -> Dict[str, Any]:
    url = f"{base_url}/v1/chat/completions"
    metrics_url = f"{base_url}/metrics"
    sys_prompt = build_shared_prefix(prefix_chars) if shared_prefix else ""

    # Warmup 1 request to populate/stabilize CUDA graphs (not RadixCache if off)
    poller = MetricsPoller(metrics_url)
    poller.start()
    t_start = time.perf_counter()

    def _task(idx: int) -> Dict[str, Any]:
        sp = sys_prompt if shared_prefix else f"Unique agent context id={conc}-{idx}-{time.time_ns()}. "
        user = (
            f"Request {idx}: Write a concise technical explanation of GPU memory bandwidth "
            f"vs compute-bound decoding in numbered points."
        )
        return send_one(url, model, sp, user, max_tokens, enable_thinking)

    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
        results = list(ex.map(_task, range(reqs)))
    wall_s = time.perf_counter() - t_start
    poller.stop()

    ttfts = [r["ttft_ms"] for r in results if not math.isnan(r["ttft_ms"])]
    tpots = [r["tpot_ms"] for r in results if not math.isnan(r["tpot_ms"])]
    total_out = sum(r["completion_tokens"] for r in results)
    total_prompt = sum(r["prompt_tokens"] for r in results)
    total_cached = sum(r["cached_tokens"] for r in results)
    hit_pct = (
        (total_cached / total_prompt * 100.0)
        if total_prompt > 0
        else (poller.last_hit_rate * 100.0 if not math.isnan(poller.last_hit_rate) else 0.0)
    )

    return {
        "conc": conc,
        "reqs": reqs,
        "wall_s": round(wall_s, 3),
        "rps": round(reqs / wall_s, 2),
        "out_tok_s": round(total_out / wall_s, 1),
        "ttft_p50_ms": round(percentile(ttfts, 50), 1),
        "ttft_p95_ms": round(percentile(ttfts, 95), 1),
        "tpot_p50_ms": round(percentile(tpots, 50), 2),
        "tpot_p95_ms": round(percentile(tpots, 95), 2),
        "hit_pct": round(hit_pct, 1),
        "pk_run": int(round(poller.peak_running)),
        "pk_wait": int(round(poller.peak_waiting)),
        "pk_kv_pct": round(poller.peak_kv * 100.0, 1),
        "pk_gen_tps": round(poller.peak_gen_tps, 1),
        "mean_prompt_tokens": round(statistics.mean([r["prompt_tokens"] for r in results]), 1) if results else 0.0,
        "mean_comp_tokens": round(statistics.mean([r["completion_tokens"] for r in results]), 1) if results else 0.0,
    }


def print_table(rows: List[Dict[str, Any]]) -> None:
    hdr = (
        f"{'conc':>4} {'reqs':>4} {'wall_s':>7} {'rps':>6} {'out_tok/s':>9} "
        f"{'TTFT P50':>9} {'TTFT P95':>9} {'TPOT P50':>9} {'TPOT P95':>9} "
        f"{'hit%':>6} {'pkRun':>5} {'pkWait':>6} {'pkKV':>6} {'pkGenTPS':>8}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r['conc']:>4} {r['reqs']:>4} {r['wall_s']:>7.3f} {r['rps']:>6.2f} {r['out_tok_s']:>9.1f} "
            f"{r['ttft_p50_ms']:>7.1f}ms {r['ttft_p95_ms']:>7.1f}ms "
            f"{r['tpot_p50_ms']:>7.2f}ms {r['tpot_p95_ms']:>7.2f}ms "
            f"{r['hit_pct']:>5.1f}% {r['pk_run']:>5} {r['pk_wait']:>6} {r['pk_kv_pct']:>5.1f}% {r['pk_gen_tps']:>8.1f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--concs", default="1,2,4,8,16,32")
    ap.add_argument("--reqs", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--prefix-chars", type=int, default=4200)
    ap.add_argument("--no-shared-prefix", action="store_true")
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    concs = [int(x.strip()) for x in args.concs.split(",") if x.strip()]
    base_url = args.base_url.rstrip("/")

    if args.warmup > 0:
        sys_p = build_shared_prefix(args.prefix_chars) if not args.no_shared_prefix else ""
        for i in range(args.warmup):
            send_one(
                f"{base_url}/v1/chat/completions",
                args.model,
                sys_p,
                f"Warmup request {i}: respond with OK.",
                min(16, args.max_tokens),
                args.enable_thinking,
            )

    rows = []
    for c in concs:
        r = max(args.reqs, c)
        row = run_level(
            base_url=base_url,
            model=args.model,
            conc=c,
            reqs=r,
            max_tokens=args.max_tokens,
            shared_prefix=not args.no_shared_prefix,
            enable_thinking=args.enable_thinking,
            prefix_chars=args.prefix_chars,
        )
        rows.append(row)

    if args.label:
        print(f"\n=== {args.label} ===")
    print_table(rows)

    if args.out_json:
        import os
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump({"label": args.label, "model": args.model, "rows": rows}, f, indent=2)
        print(f"Saved: {args.out_json}")


if __name__ == "__main__":
    main()
