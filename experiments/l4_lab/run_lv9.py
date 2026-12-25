#!/usr/bin/env python3
"""Lv.9: Dual-instance LFM3-1.7B on single L4 (Round-Robin vs Prefix-Aware + Live Failover)."""
import json
import os
import signal
import subprocess
import time
from sglang_utils import parse_vram_ledger, start_sglang, stop_sglang
from router_demo import SimpleRouter, make_tenant_prompt

MODEL = "LiquidAI/LFM3-1.7B"
PORT1, PORT2 = 8001, 8002
W1, W2 = f"http://127.0.0.1:{PORT1}", f"http://127.0.0.1:{PORT2}"
OUT_DIR = "/content/results"
LOG_DIR = "/content/logs"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)


def run_cmd(cmd):
    print(">>", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    extra_base = [
        "--dtype", "bfloat16",
        "--mem-fraction-static", "0.40",
        "--cuda-graph-max-bs-decode", "16",
    ]
    p1 = start_sglang(MODEL, PORT1, extra_base, f"{LOG_DIR}/dual_w1.log", timeout=420)
    p2 = None
    try:
        p2 = start_sglang(MODEL, PORT2, extra_base, f"{LOG_DIR}/dual_w2.log", timeout=420)
        print("\n--- Dual Worker VRAM Ledgers ---")
        print("W1:\n", parse_vram_ledger(f"{LOG_DIR}/dual_w1.log").get("lines", ""))
        print("W2:\n", parse_vram_ledger(f"{LOG_DIR}/dual_w2.log").get("lines", ""))

        run_cmd([
            "python3", "/content/router_demo.py",
            "--workers", f"{W1},{W2}",
            "--model", MODEL,
            "--mode", "both",
            "--tenants", "4",
            "--reqs-per-tenant", "6",
            "--conc", "4",
            "--out-json", f"{OUT_DIR}/l4_lv9_router.json",
        ])

        # Live Failover verification: kill worker 1 and send requests through Prefix-Aware router
        print("\n=== Live Failover Test: killing Worker 1 (:8001) ===")
        router = SimpleRouter([W1, W2], mode="prefix_aware")
        prompt_t0 = make_tenant_prompt("T0")
        before = router.send_chat(MODEL, prompt_t0, "Before kill: ping.", max_tokens=24)
        print("Before kill:", {k: before.get(k) for k in ("ok", "worker", "ttft_ms", "retried")})

        stop_sglang(p1)
        p1 = None
        time.sleep(1.5)

        after_results = []
        for i in range(4):
            r = router.send_chat(MODEL, prompt_t0, f"After kill #{i}: confirm healthy.", max_tokens=24)
            after_results.append({k: r.get(k) for k in ("ok", "worker", "ttft_ms", "retried")})
            print(f"After kill #{i}:", after_results[-1])

        failover_report = {
            "before_kill": {k: before.get(k) for k in ("ok", "worker", "ttft_ms", "retried")},
            "after_kill": after_results,
            "failover_events": router.failover_events,
            "all_succeeded": all(r["ok"] for r in after_results),
        }
        with open(f"{OUT_DIR}/l4_lv9_failover.json", "w") as f:
            json.dump(failover_report, f, indent=2)
    finally:
        stop_sglang(p1)
        stop_sglang(p2)
    print("\nLv.9 COMPLETE!")


if __name__ == "__main__":
    main()
