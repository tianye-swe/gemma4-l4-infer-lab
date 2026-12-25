#!/usr/bin/env python3
"""Phase 2B (Lv.6): Speculative decoding on L4 — Gemma 4 E4B + official assistant MTP."""
import json
import os
import subprocess
from sglang_utils import parse_vram_ledger, start_sglang, stop_sglang

MODEL = "google/gemma-4-E4B-it"
DRAFT_MODEL = "google/gemma-4-E4B-it-assistant"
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
    tag = "l4_gemma4_e4b_mtp"
    log_path = f"{LOG_DIR}/{tag}.log"
    extra = [
        "--dtype", "bfloat16",
        "--cuda-graph-max-bs-decode", "16",
        "--mem-fraction-static", "0.85",
        "--speculative-algorithm", "EAGLE",
        "--speculative-draft-model-path", DRAFT_MODEL,
        "--speculative-num-steps", "3",
        "--speculative-eagle-topk", "1",
        "--speculative-num-draft-tokens", "4",
    ]
    proc = start_sglang(MODEL, PORT, extra, log_path, timeout=600)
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
            "--concs", "1,4,8,16",
            "--reqs", "16",
            "--max-tokens", "128",
            "--label", f"L4 {MODEL} + MTP Assistant Speculative Decoding",
            "--out-json", f"{OUT_DIR}/{tag}_roofline.json",
        ])
    finally:
        stop_sglang(proc)
    print("\nGemma 4 E4B MTP COMPLETE!")


if __name__ == "__main__":
    main()
