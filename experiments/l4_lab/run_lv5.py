#!/usr/bin/env python3
"""Lv.5: Native FP8 quantization comparison on L4 (LiquidAI/LFM3-1.7B-FP8)."""
import json
import os
import subprocess
from sglang_utils import parse_vram_ledger, start_sglang, stop_sglang

MODEL = "LiquidAI/LFM3-1.7B-FP8"
PORT = 8000
BASE_URL = f"http://127.0.0.1:{PORT}"
OUT_DIR = "/content/results"
LOG_DIR = "/content/logs"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)


def run_cmd(cmd):
    print(">>", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    tag = "l4_lfm3_fp8_bs32"
    log_path = f"{LOG_DIR}/{tag}.log"
    extra = [
        "--cuda-graph-max-bs-decode", "32",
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
            "--label", f"L4 {MODEL} (Native FP8) max_bs=32 RadixCache ON",
            "--out-json", f"{OUT_DIR}/{tag}_roofline.json",
        ])
    finally:
        stop_sglang(proc)
    print("\nLv.5 COMPLETE!")


if __name__ == "__main__":
    main()
