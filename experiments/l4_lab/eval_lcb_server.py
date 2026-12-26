#!/usr/bin/env python3
"""Parameterized LiveCodeBench Lite (test6.jsonl, easy stdin) evaluator for Gemma 4 E4B."""
import argparse
import concurrent.futures
import json
import os
import sys
import time

sys.path.insert(0, "/content")
from bench_lcb_lite import load_problems, call_one
from sglang_utils import start_sglang, stop_sglang

OUT_DIR = "/content/results"
LOG_DIR = "/content/logs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", default="/content/models/gemma-4-E4B-it")
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--conc", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    probs = load_problems(n=args.n, difficulty="easy")
    print(f"Loaded {len(probs)} easy stdin problems from /content/lcb_test6.jsonl")

    extra_args = list(args.extra)
    if extra_args and extra_args[0] == "--":
        extra_args = extra_args[1:]
    flags = [
        "--tp-size", "1",
        "--mem-fraction-static", "0.85",
        "--reasoning-parser", "gemma4",
        "--tool-call-parser", "gemma4",
    ] + extra_args

    port = 8000
    base_url = f"http://127.0.0.1:{port}"
    log_path = f"{LOG_DIR}/lcb_{args.tag}.log"
    proc = start_sglang(args.model, port, flags, log_path, timeout=480)
    try:
        # Warmup
        call_one(base_url, args.model, probs[0], max_tokens=64)
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.conc) as ex:
            rows = list(ex.map(lambda p: call_one(base_url, args.model, p, max_tokens=args.max_tokens), probs))
        wall_s = time.perf_counter() - t0
        passed = sum(1 for r in rows if r["passed"])
        trunc = sum(1 for r in rows if r["finish_reason"] == "length")
        total_tok = sum(r["completion_tokens"] for r in rows)
        summary = {
            "tag": args.tag,
            "model": args.model,
            "n_problems": len(probs),
            "passed": passed,
            "pass_rate_pct": round(passed / len(probs) * 100.0, 1),
            "truncated": trunc,
            "wall_s": round(wall_s, 2),
            "total_comp_tokens": total_tok,
            "agg_tps": round(total_tok / wall_s, 1) if wall_s > 0 else 0.0,
            "rows": rows,
        }
        print(f"\n=== LiveCodeBench Lite [{args.tag}] ===")
        print(f"Pass@1: {passed}/{len(probs)} ({summary['pass_rate_pct']}%) | truncated: {trunc} | wall: {wall_s:.2f}s | agg_tps: {summary['agg_tps']} tok/s")
        for r in rows:
            print(f"  [{'PASS' if r['passed'] else 'FAIL'}] {r['question_id']} ({r['title'][:28]}): {r['reason']} | {r['completion_tokens']} tok | {r['tps']} tok/s")
        out_path = f"{OUT_DIR}/lcb_{args.tag}.json"
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved: {out_path}")
    finally:
        stop_sglang(proc)


if __name__ == "__main__":
    main()
