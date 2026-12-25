#!/usr/bin/env python3
"""Phase 2A: google/gemma-4-E4B-it baseline on L4 (Roofline + Prefix Cache + Coding/BugFix/ToolCall)."""
import json
import os
import re
import signal
import subprocess
import time
import urllib.request
from sglang_utils import parse_vram_ledger, start_sglang, stop_sglang

MODEL = "google/gemma-4-E4B-it"
PORT = 8000
BASE_URL = f"http://127.0.0.1:{PORT}"
URL = f"{BASE_URL}/v1/chat/completions"
OUT_DIR = "/content/results"
LOG_DIR = "/content/logs"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

TASKS = [
    {
        "name": "two_sum",
        "prompt": "Write a Python function `two_sum(nums, target)` that returns a tuple of indices (i, j) with i < j such that nums[i] + nums[j] == target. Return only Python code inside a ```python block.",
        "tests": [
            "assert two_sum([2, 7, 11, 15], 9) == (0, 1)",
            "assert two_sum([3, 2, 4], 6) == (1, 2)",
            "assert two_sum([-1, 0, 1, 2], 1) == (0, 3)",
        ],
    },
    {
        "name": "merge_intervals",
        "prompt": "Write a Python function `merge_intervals(intervals)` that merges overlapping [start, end] intervals and returns a sorted list of lists. Return only Python code inside a ```python block.",
        "tests": [
            "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]",
            "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]",
            "assert merge_intervals([]) == []",
        ],
    },
    {
        "name": "lru_cache_simple",
        "prompt": "Write a Python class `MiniLRU(capacity)` with `get(key)` (returns -1 if missing) and `put(key, value)` using OrderedDict or standard Python. Return only Python code inside a ```python block.",
        "tests": [
            "c = MiniLRU(2); c.put(1,1); c.put(2,2); assert c.get(1)==1; c.put(3,3); assert c.get(2)==-1; assert c.get(3)==3",
        ],
    },
    {
        "name": "valid_parentheses",
        "prompt": "Write a Python function `is_valid_parens(s)` checking balanced (), {}, []. Return only Python code inside a ```python block.",
        "tests": [
            "assert is_valid_parens('()[]{}') is True",
            "assert is_valid_parens('(]') is False",
            "assert is_valid_parens('([{}])') is True",
        ],
    },
    {
        "name": "find_fix_bug_binary_search",
        "prompt": (
            "Find and fix the bugs in this Python function `binary_search(arr, target)` which should "
            "return the index of `target` in a sorted list `arr`, or -1 if not found. "
            "Return only the fixed Python code inside a ```python block.\n\n"
            "```python\n"
            "def binary_search(arr, target):\n"
            "    lo, hi = 0, len(arr)\n"
            "    while lo < hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if arr[mid] == target:\n"
            "            return mid\n"
            "        elif arr[mid] < target:\n"
            "            lo = mid\n"
            "        else:\n"
            "            hi = mid\n"
            "    return -1\n"
            "```"
        ),
        "tests": [
            "assert binary_search([], 5) == -1",
            "assert binary_search([1], 1) == 0",
            "assert binary_search([1], 2) == -1",
            "assert binary_search([1, 3, 5, 7, 9], 9) == 4",
            "assert binary_search([1, 3, 5, 7, 9], 1) == 0",
            "assert binary_search([1, 3, 5, 7, 9], 4) == -1",
        ],
    },
]


def extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S)
    return m.group(1).strip() if m else text.strip()


def call_chat(messages, tools=None, max_tokens=384):
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if tools:
        payload["tools"] = tools
    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data, (time.perf_counter() - t0) * 1000.0


def run_cmd(cmd):
    print(">>", " ".join(cmd))
    subprocess.run(cmd, check=True)


def run_coding():
    task_results = []
    passed = 0
    for t in TASKS:
        resp, ms = call_chat([{"role": "user", "content": t["prompt"]}], max_tokens=384)
        msg = resp["choices"][0]["message"]
        code = extract_code(msg.get("content") or "")
        comp_tok = (resp.get("usage") or {}).get("completion_tokens", 0)
        ok = False
        err = ""
        ns = {}
        try:
            def _alarm(signum, frame):
                raise TimeoutError("infinite loop (>2s)")
            old = signal.signal(signal.SIGALRM, _alarm)
            signal.alarm(2)
            try:
                exec(code, ns, ns)
                for assertion in t["tests"]:
                    exec(assertion, ns, ns)
                ok = True
                passed += 1
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old)
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        row = {
            "task": t["name"],
            "passed": ok,
            "error": err,
            "latency_ms": round(ms, 1),
            "completion_tokens": comp_tok,
            "tps": round(comp_tok / (ms / 1000.0), 1) if ms > 0 else 0.0,
        }
        task_results.append(row)
        print(f"[{'PASS' if ok else 'FAIL'}] {t['name']}: {row['latency_ms']}ms | {comp_tok} tok | {row['tps']} tok/s {err}")

    tools = [{
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the repository",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }]
    tc_resp, tc_ms = call_chat(
        [{"role": "user", "content": "Read the file src/server.py to inspect the bug."}],
        tools=tools,
        max_tokens=128,
    )
    tc_msg = tc_resp["choices"][0]["message"]
    tc_ok = bool(tc_msg.get("tool_calls"))
    out = {
        "model": MODEL,
        "coding_passed": passed,
        "coding_total": len(TASKS),
        "tasks": task_results,
        "tool_call_ok": tc_ok,
        "tool_calls": tc_msg.get("tool_calls"),
        "tool_call_latency_ms": round(tc_ms, 1),
    }
    print(f"\nGemma 4 Coding score: {passed}/{len(TASKS)} | Tool call parsed: {tc_ok}")
    with open(f"{OUT_DIR}/l4_gemma4_coding.json", "w") as f:
        json.dump(out, f, indent=2)


def main():
    tag = "l4_gemma4_e4b_bf16"
    log_path = f"{LOG_DIR}/{tag}.log"
    extra = [
        "--dtype", "bfloat16",
        "--cuda-graph-max-bs-decode", "32",
        "--mem-fraction-static", "0.85",
        "--tool-call-parser", "gemma4",
        "--reasoning-parser", "gemma4",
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
            "--concs", "1,2,4,8,16,32",
            "--reqs", "16",
            "--max-tokens", "128",
            "--label", f"L4 {MODEL} BF16 max_bs=32 RadixCache ON",
            "--out-json", f"{OUT_DIR}/{tag}_roofline.json",
        ])

        print(f"\n--- Multi-turn Prefix Cache ON [{tag}] ---")
        run_cmd([
            "python3", "/content/bench_prefix_cache.py",
            "--base-url", BASE_URL,
            "--model", MODEL,
            "--turns", "4",
            "--out-json", f"{OUT_DIR}/{tag}_prefix_on.json",
        ])

        print(f"\n--- Coding + Find Bug + Tool Call [{tag}] ---")
        run_coding()
    finally:
        stop_sglang(proc)
    print("\nGemma 4 E4B baseline COMPLETE!")


if __name__ == "__main__":
    main()
