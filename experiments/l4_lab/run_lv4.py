#!/usr/bin/env python3
"""Lv.4: LFM3-1.7B BF16 Roofline sweep on L4 with max-bs-decode 16 and 32."""
import json
import os
import subprocess
from sglang_utils import parse_vram_ledger, start_sglang, stop_sglang

MODEL = "LiquidAI/LFM3-1.7B"
PORT = 8000
BASE_URL = f"http://127.0.0.1:{PORT}"
OUT_DIR = "/content/results"
LOG_DIR = "/content/logs"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)


def run_cmd(cmd):
    print(">>", " ".join(cmd))
    subprocess.run(cmd, check=True)


def run_config(max_bs: int, run_prefix_bench: bool = False):
    tag = f"l4_lfm3_bf16_bs{max_bs}"
    log_path = f"{LOG_DIR}/{tag}.log"
    extra = [
        "--dtype", "bfloat16",
        "--cuda-graph-max-bs-decode", str(max_bs),
        "--mem-fraction-static", "0.80",
    ]
    proc = start_sglang(MODEL, PORT, extra, log_path, timeout=420)
    try:
        ledger = parse_vram_ledger(log_path)
        print(f"\n--- VRAM Ledger [{tag}] ---")
        print(ledger.get("lines", "(no match)"))
        with open(f"{OUT_DIR}/{tag}_ledger.json", "w") as f:
            json.dump(ledger, f, indent=2)

        run_cmd([
            "python3", "/content/bench_roofline.py",
            "--base-url", BASE_URL,
            "--model", MODEL,
            "--concs", "1,2,4,8,16,32",
            "--reqs", "16",
            "--max-tokens", "128",
            "--label", f"L4 {MODEL} BF16 max_bs={max_bs} RadixCache ON",
            "--out-json", f"{OUT_DIR}/{tag}_roofline.json",
        ])

        if run_prefix_bench:
            print(f"\n--- Multi-turn Prefix Cache ON [{tag}] ---")
            run_cmd([
                "python3", "/content/bench_prefix_cache.py",
                "--base-url", BASE_URL,
                "--model", MODEL,
                "--turns", "4",
                "--out-json", f"{OUT_DIR}/{tag}_prefix_on.json",
            ])
    finally:
        stop_sglang(proc)


if __name__ == "__main__":
    run_config(16, run_prefix_bench=False)
    run_config(32, run_prefix_bench=True)
    print("\nLv.4 COMPLETE!")
