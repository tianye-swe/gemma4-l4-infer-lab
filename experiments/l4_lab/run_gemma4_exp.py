#!/usr/bin/env python3
"""Controlled Gemma 4 E4B Lecture 10 experiment runner (NVIDIA L4, 23 GB)."""
import argparse
import json
import os
import re
import subprocess
import sys
from typing import Dict, List

sys.path.insert(0, "/content")
from sglang_utils import start_sglang, stop_sglang

MODEL = "google/gemma-4-E4B-it"
PORT = 8000
BASE_URL = f"http://127.0.0.1:{PORT}"
OUT_DIR = "/content/results"
LOG_DIR = "/content/logs"


def parse_gemma4_ledger(log_path: str) -> Dict[str, object]:
    """Parse full memory ledger and speculative decode acceptance stats from SGLang log."""
    raw_lines: List[str] = []
    info: Dict[str, object] = {}
    if not os.path.exists(log_path):
        return info

    rx = re.compile(
        r"Load weight (begin|end)|Full KV Cache is allocated|SWA KV Cache is allocated|"
        r"KV Cache is allocated|Memory pool end|Capture target .*CUDA graph|"
        r"max_total_num_tokens|accept length|accept rate|speculative_algorithm|"
        r"SGLANG_FP8_IGNORED_LAYERS|ignored_layers|quantization",
        re.IGNORECASE,
    )
    accept_lens: List[float] = []
    accept_rates: List[float] = []
    with open(log_path, "r", errors="replace") as f:
        for line in f:
            s = line.strip()
            if rx.search(s):
                raw_lines.append(s)
            m = re.search(r"Load weight end.*?type=([^,]+).*?mem usage=([\d.]+)\s*GB", s)
            if m:
                if "Assistant" in m.group(1):
                    info["draft_weight_gb"] = float(m.group(2))
                    info["draft_type"] = m.group(1)
                else:
                    info["weight_gb"] = float(m.group(2))
                    info["model_type"] = m.group(1)
            m = re.search(r"Full KV Cache is allocated\.\s*dtype:\s*([^,]+),\s*#tokens:\s*(\d+),\s*K size:\s*([\d.]+)\s*GB,\s*V size:\s*([\d.]+)\s*GB", s)
            if m:
                info["full_kv_dtype"] = m.group(1)
                info["full_kv_tokens"] = int(m.group(2))
                info["full_kv_gb"] = round(float(m.group(3)) + float(m.group(4)), 2)
            m = re.search(r"SWA KV Cache is allocated\.\s*dtype:\s*([^,]+),\s*#tokens:\s*(\d+),\s*K size:\s*([\d.]+)\s*GB,\s*V size:\s*([\d.]+)\s*GB", s)
            if m:
                info["swa_kv_dtype"] = m.group(1)
                info["swa_kv_tokens"] = int(m.group(2))
                info["swa_kv_gb"] = round(float(m.group(3)) + float(m.group(4)), 2)
            m = re.search(r"Capture target prefill CUDA graph end.*?mem usage=([\d.]+)\s*GB", s)
            if m:
                info["prefill_cg_gb"] = float(m.group(1))
            m = re.search(r"Capture target decode CUDA graph end.*?mem usage=([\d.]+)\s*GB", s)
            if m:
                info["decode_cg_gb"] = float(m.group(1))
            m = re.search(r"Capture target verify CUDA graph end.*?mem usage=([\d.]+)\s*GB", s)
            if m:
                info["verify_cg_gb"] = float(m.group(1))
            m = re.search(r"max_total_num_tokens=(\d+).*?available_gpu_mem=([\d.]+)\s*GB", s)
            if m:
                info["max_total_num_tokens"] = int(m.group(1))
                info["avail_gpu_mem_gb"] = float(m.group(2))
            m = re.search(r"accept\s*length[:=]\s*([\d.]+)", s, re.IGNORECASE)
            if m:
                accept_lens.append(float(m.group(1)))
            m = re.search(r"accept\s*rate[:=]\s*([\d.]+)", s, re.IGNORECASE)
            if m:
                accept_rates.append(float(m.group(1)))
    if accept_lens:
        info["accept_len_mean"] = round(sum(accept_lens) / len(accept_lens), 3)
        info["accept_len_samples"] = accept_lens[-5:]
    if accept_rates:
        info["accept_rate_mean"] = round(sum(accept_rates) / len(accept_rates), 3)
        info["accept_rate_samples"] = accept_rates[-5:]
    info["lines"] = "\n".join(raw_lines[-30:])
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--concs", default="1,4,8,16,32")
    ap.add_argument("--reqs", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--skip-roofline", action="store_true")
    ap.add_argument("--test-mm-reject", action="store_true")
    ap.add_argument("--run-mixed", action="store_true")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = f"{LOG_DIR}/{args.tag}.log"

    base_flags = [
        "--tp-size", "1",
        "--mem-fraction-static", "0.85",
        "--reasoning-parser", "gemma4",
        "--tool-call-parser", "gemma4",
    ]
    extra_args = list(args.extra)
    if extra_args and extra_args[0] == "--":
        extra_args = extra_args[1:]
    # Allow overriding mem-fraction-static cleanly
    if "--mem-fraction-static" in extra_args:
        i = base_flags.index("--mem-fraction-static")
        del base_flags[i:i + 2]
    all_flags = base_flags + extra_args

    proc = start_sglang(args.model, PORT, all_flags, log_path, timeout=args.timeout)
    try:
        ledger = parse_gemma4_ledger(log_path)
        print(f"\n=== VRAM Ledger [{args.tag}] ===")
        for k, v in ledger.items():
            if k != "lines":
                print(f"  {k}: {v}")

        if args.test_mm_reject:
            print(f"\n=== Multimodal Reject Check [{args.tag}] ===")
            rc = subprocess.call(["python3", "/content/test_mm_reject.py", BASE_URL, args.model])
            ledger["mm_reject_ok"] = (rc == 0)

        if not args.skip_roofline:
            roof_out = f"{OUT_DIR}/{args.tag}_roofline.json"
            subprocess.run([
                "python3", "/content/bench_roofline.py",
                "--base-url", BASE_URL,
                "--model", args.model,
                "--concs", args.concs,
                "--reqs", str(args.reqs),
                "--max-tokens", str(args.max_tokens),
                "--label", args.tag,
                "--out-json", roof_out,
            ], check=True)

        if args.run_mixed:
            mix_out = f"{OUT_DIR}/{args.tag}_mixed.json"
            subprocess.run([
                "python3", "/content/bench_mixed_prefill.py",
                "--base-url", BASE_URL,
                "--model", args.model,
                "--label", args.tag,
                "--out-json", mix_out,
            ], check=True)

        # Re-parse log after requests to capture speculative decode accept len/rate
        ledger_after = parse_gemma4_ledger(log_path)
        for k in ("accept_len_mean", "accept_len_samples", "accept_rate_mean", "accept_rate_samples"):
            if k in ledger_after:
                ledger[k] = ledger_after[k]
                print(f"  {k}: {ledger[k]}")

        with open(f"{OUT_DIR}/{args.tag}_ledger.json", "w") as f:
            json.dump(ledger, f, indent=2)
    finally:
        stop_sglang(proc)
    print(f"\n[{args.tag}] COMPLETE!")


if __name__ == "__main__":
    main()
