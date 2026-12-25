#!/usr/bin/env python3
"""Minimal zero-dependency Prefix-Aware vs Round-Robin Router with live failover.

Benchmarks two local SGLang workers (default: 8001, 8002) using distinct long
tenant prefixes to show cache affinity benefit (hit% & TTFT), then demonstrates
automatic failover when one worker is killed.
"""
import argparse
import concurrent.futures
import hashlib
import itertools
import json
import math
import threading
import time
import urllib.error
import urllib.request
from typing import Dict, List, Tuple


class SimpleRouter:
    def __init__(self, workers: List[str], mode: str = "prefix_aware"):
        self.workers = [w.rstrip("/") for w in workers]
        self.mode = mode
        self._rr = itertools.cycle(range(len(self.workers)))
        self._lock = threading.Lock()
        self.healthy = [True] * len(self.workers)
        self.requests_per_worker = [0] * len(self.workers)
        self.failover_events = 0

    def _pick_index(self, prefix_key: str) -> int:
        with self._lock:
            alive = [i for i, ok in enumerate(self.healthy) if ok]
            if not alive:
                # Reset and try all if all marked dead
                self.healthy = [True] * len(self.workers)
                alive = list(range(len(self.workers)))
            if self.mode == "round_robin":
                for _ in range(len(self.workers)):
                    idx = next(self._rr)
                    if idx in alive:
                        return idx
                return alive[0]
            # prefix_aware: consistent hash modulo alive workers (prefer primary hash if alive)
            h = int(hashlib.blake2b(prefix_key.encode("utf-8"), digest_size=8).hexdigest(), 16)
            pref = h % len(self.workers)
            if self.healthy[pref]:
                return pref
            return alive[h % len(alive)]

    def send_chat(
        self,
        model: str,
        system_prompt: str,
        user_msg: str,
        max_tokens: int = 64,
        timeout: int = 60,
    ) -> Dict:
        prefix_key = system_prompt[:256]
        tried = set()
        last_err = None
        for attempt in range(len(self.workers)):
            idx = self._pick_index(prefix_key)
            if idx in tried:
                # Pick first untried worker
                candidates = [i for i in range(len(self.workers)) if i not in tried]
                if not candidates:
                    break
                idx = candidates[0]
            tried.add(idx)
            worker = self.workers[idx]
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_msg},
                ],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"enable_thinking": False},
            }
            req = urllib.request.Request(
                f"{worker}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            t0 = time.perf_counter()
            first_t = None
            prompt_tok = 0
            cached_tok = 0
            comp_tok = 0
            try:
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
                                if first_t is None:
                                    first_t = time.perf_counter()
                        usage = obj.get("usage")
                        if usage:
                            prompt_tok = usage.get("prompt_tokens", prompt_tok)
                            comp_tok = usage.get("completion_tokens", comp_tok)
                            ptd = usage.get("prompt_tokens_details") or {}
                            cached_tok = ptd.get("cached_tokens", cached_tok)
                t1 = time.perf_counter()
                with self._lock:
                    self.requests_per_worker[idx] += 1
                    if attempt > 0:
                        self.failover_events += 1
                return {
                    "ok": True,
                    "worker": worker,
                    "worker_idx": idx,
                    "ttft_ms": (first_t - t0) * 1000.0 if first_t else float("nan"),
                    "total_ms": (t1 - t0) * 1000.0,
                    "prompt_tokens": prompt_tok,
                    "cached_tokens": cached_tok,
                    "hit_pct": (cached_tok / prompt_tok * 100.0) if prompt_tok else 0.0,
                    "comp_tokens": comp_tok,
                    "retried": attempt > 0,
                }
            except Exception as e:
                last_err = e
                with self._lock:
                    self.healthy[idx] = False
        return {"ok": False, "error": str(last_err)}


def make_tenant_prompt(tenant_id: str, chars: int = 5000) -> str:
    head = f"You are dedicated Agent Tenant-{tenant_id}. Maintain strict isolation.\n"
    body = (
        f"[Tenant {tenant_id} policy] Verify tool schema, keep responses concise, "
        f"return factual summaries grounded in tenant-{tenant_id} memory.\n"
    )
    return head + body * max(1, (chars - len(head)) // len(body))


def run_benchmark(workers: List[str], model: str, mode: str, n_tenants: int, reqs_per_tenant: int, conc: int):
    router = SimpleRouter(workers, mode=mode)
    tenants = [f"T{i}" for i in range(n_tenants)]
    tenant_prompts = {t: make_tenant_prompt(t) for t in tenants}

    # Flush-free warmup: hit each worker? No, let real traffic show cold+warm clearly
    jobs: List[Tuple[str, int]] = []
    for r in range(reqs_per_tenant):
        for t in tenants:
            jobs.append((t, r))

    t0 = time.perf_counter()
    def _do(job):
        t, r = job
        return router.send_chat(model, tenant_prompts[t], f"Status check #{r} for {t}: summarize in 2 lines.", max_tokens=48)

    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
        results = list(ex.map(_do, jobs))
    wall_s = time.perf_counter() - t0

    ok_res = [r for r in results if r.get("ok")]
    ttfts = sorted(r["ttft_ms"] for r in ok_res if not math.isnan(r["ttft_ms"]))
    total_prompt = sum(r["prompt_tokens"] for r in ok_res)
    total_cached = sum(r["cached_tokens"] for r in ok_res)
    hit_pct = (total_cached / total_prompt * 100.0) if total_prompt else 0.0
    p50 = ttfts[len(ttfts) // 2] if ttfts else float("nan")
    p95 = ttfts[min(len(ttfts) - 1, int(len(ttfts) * 0.95))] if ttfts else float("nan")
    summary = {
        "mode": mode,
        "reqs": len(ok_res),
        "errors": len(results) - len(ok_res),
        "wall_s": round(wall_s, 3),
        "hit_pct": round(hit_pct, 1),
        "ttft_p50_ms": round(p50, 1),
        "ttft_p95_ms": round(p95, 1),
        "worker_counts": router.requests_per_worker,
        "failover_events": router.failover_events,
    }
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", default="http://127.0.0.1:8001,http://127.0.0.1:8002")
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["round_robin", "prefix_aware", "both"], default="both")
    ap.add_argument("--tenants", type=int, default=4)
    ap.add_argument("--reqs-per-tenant", type=int, default=6)
    ap.add_argument("--conc", type=int, default=4)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    workers = [w.strip() for w in args.workers.split(",") if w.strip()]
    modes = ["round_robin", "prefix_aware"] if args.mode == "both" else [args.mode]
    out = {}
    for m in modes:
        print(f"\n=== Router Mode: {m} ===")
        out[m] = run_benchmark(workers, args.model, m, args.tenants, args.reqs_per_tenant, args.conc)

    if args.out_json:
        import os
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
