#!/usr/bin/env python3
"""Lv.7: PyTorch Profiler trace capture & kernel breakdown on L4 (LFM3-1.7B).

Compares CUDA Graph ON (max_bs=16) vs CUDA Graph OFF by calling SGLang's
/start_profile and /stop_profile endpoints during a short Prefill+Decode workload,
then summarizes the top GPU operator categories from the generated .trace.json.gz / .json.
"""
import glob
import gzip
import json
import os
import time
import urllib.request
from collections import defaultdict
from sglang_utils import start_sglang, stop_sglang
from bench_roofline import send_one, build_shared_prefix

MODEL = "LiquidAI/LFM3-1.7B"
PORT = 8000
BASE_URL = f"http://127.0.0.1:{PORT}"
OUT_DIR = "/content/results/profiles"
LOG_DIR = "/content/logs"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)


def post_json(url: str, payload: dict, admin_key: str = "") -> None:
    headers = {"Content-Type": "application/json"}
    if admin_key:
        headers["Authorization"] = f"Bearer {admin_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        resp.read()


def categorize_kernel(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ["conv", "mamba", "ssm", "short_conv", "causal_conv"]):
        return "Mamba/Conv"
    if any(k in n for k in ["flash", "attn", "attention", "paged", "fmha", "fa2", "fa3", "prefill", "decode_with_kv"]):
        return "Attention"
    if any(k in n for k in ["gemm", "matmul", "cutlass", "cublas", "mm_", "linear", "nvjet"]):
        return "GEMM/Linear"
    if any(k in n for k in ["norm", "rms", "layernorm"]):
        return "Norm"
    if any(k in n for k in ["silu", "gelu", "swiglu", "act", "mul", "add", "rope", "rotary"]):
        return "Elementwise/RoPE"
    if "memcpy" in n or "memset" in n:
        return "MemCpy/MemSet"
    return "Other"


def summarize_trace(trace_path: str) -> dict:
    opener = gzip.open if trace_path.endswith(".gz") else open
    with opener(trace_path, "rt", errors="replace") as f:
        data = json.load(f)
    events = data.get("traceEvents", [])
    cat_us = defaultdict(float)
    kern_us = defaultdict(float)
    gpu_count = 0
    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat", "")).lower()
        if "kernel" in cat or "gpu_memcpy" in cat or "gpu_memset" in cat:
            dur = float(ev.get("dur", 0.0))
            name = ev.get("name", "")
            gpu_count += 1
            cat_us[categorize_kernel(name)] += dur
            kern_us[name] += dur
    total_us = sum(cat_us.values()) or 1.0
    breakdown = [
        {"category": k, "total_ms": round(v / 1000.0, 3), "pct": round(v / total_us * 100.0, 1)}
        for k, v in sorted(cat_us.items(), key=lambda x: -x[1])
    ]
    top_kernels = [
        {"name": k[:90], "total_ms": round(v / 1000.0, 3), "pct": round(v / total_us * 100.0, 1)}
        for k, v in sorted(kern_us.items(), key=lambda x: -x[1])[:10]
    ]
    return {
        "trace_file": os.path.basename(trace_path),
        "gpu_events": gpu_count,
        "total_gpu_ms": round(total_us / 1000.0, 3),
        "breakdown": breakdown,
        "top_kernels": top_kernels,
    }


def profile_mode(tag: str, disable_cg: bool):
    admin_key = "sglang-prof"
    prof_dir = os.path.join(OUT_DIR, tag)
    os.makedirs(prof_dir, exist_ok=True)
    os.environ["SGLANG_TORCH_PROFILER_DIR"] = prof_dir
    extra = [
        "--dtype", "bfloat16",
        "--mem-fraction-static", "0.75",
        "--admin-api-key", admin_key,
    ]
    if disable_cg:
        extra.extend(["--disable-decode-cuda-graph", "--disable-prefill-cuda-graph"])
    else:
        extra.extend(["--cuda-graph-max-bs-decode", "16"])
    log_path = f"{LOG_DIR}/lv7_{tag}.log"
    proc = start_sglang(MODEL, PORT, extra, log_path, timeout=420)
    try:
        sys_p = build_shared_prefix(2000)
        # Warmup
        send_one(f"{BASE_URL}/v1/chat/completions", MODEL, sys_p, "Warmup ping.", 16, False)
        post_json(f"{BASE_URL}/start_profile", {
            "output_dir": prof_dir,
            "activities": ["CPU", "GPU"],
            "num_steps": 12,
        }, admin_key=admin_key)
        t0 = time.perf_counter()
        send_one(f"{BASE_URL}/v1/chat/completions", MODEL, sys_p, "Explain GPU roofs in 3 bullets.", 48, False)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        try:
            post_json(f"{BASE_URL}/stop_profile", {}, admin_key=admin_key)
        except Exception:
            # Auto-stopped after num_steps
            pass
        time.sleep(2.0)

        traces = sorted(
            glob.glob(os.path.join(prof_dir, "*.trace.json*")),
            key=os.path.getmtime,
        )
        print(f"\n=== Lv.7 Trace [{tag}] wall={wall_ms:.1f}ms, files={len(traces)} ===")
        if traces:
            summary = summarize_trace(traces[-1])
            summary["wall_ms"] = round(wall_ms, 1)
            print(json.dumps(summary, indent=2))
            with open(os.path.join(OUT_DIR, f"{tag}_summary.json"), "w") as f:
                json.dump(summary, f, indent=2)
        else:
            print("No trace files generated in", prof_dir)
    finally:
        stop_sglang(proc)


if __name__ == "__main__":
    import sys
    modes = sys.argv[1:] or ["cg_on", "cg_off"]
    if "summarize" in modes:
        for tag in ("cg_on", "cg_off"):
            prof_dir = os.path.join(OUT_DIR, tag)
            traces = sorted(glob.glob(os.path.join(prof_dir, "*.trace.json*")), key=os.path.getmtime)
            if traces:
                summary = summarize_trace(traces[-1])
                print(f"\n=== Summary [{tag}] ===")
                print(json.dumps(summary, indent=2))
                with open(os.path.join(OUT_DIR, f"{tag}_summary.json"), "w") as f:
                    json.dump(summary, f, indent=2)
    else:
        if "cg_on" in modes:
            profile_mode("cg_on", disable_cg=False)
        if "cg_off" in modes:
            profile_mode("cg_off", disable_cg=True)
    print("\nLv.7 COMPLETE!")
