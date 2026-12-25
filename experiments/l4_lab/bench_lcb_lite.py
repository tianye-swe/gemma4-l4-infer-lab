#!/usr/bin/env python3
"""LiveCodeBench Lite (test6.jsonl, easy stdin subset) comparison: LFM3-1.7B vs Gemma 4 E4B (+MTP)."""
import concurrent.futures
import json
import os
import re
import subprocess
import time
import urllib.request
from sglang_utils import start_sglang, stop_sglang

DATASET_PATH = "/content/lcb_test6.jsonl"
OUT_DIR = "/content/results"
LOG_DIR = "/content/logs"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)


def load_problems(n: int = 15, difficulty: str = "easy"):
    probs = []
    with open(DATASET_PATH) as f:
        for line in f:
            r = json.loads(line)
            if r.get("difficulty") != difficulty:
                continue
            tcs = json.loads(r.get("public_test_cases") or "[]")
            if not tcs or tcs[0].get("testtype") != "stdin":
                continue
            probs.append({
                "question_id": r.get("question_id"),
                "title": r.get("question_title", ""),
                "content": r.get("question_content", ""),
                "test_cases": tcs,
            })
            if len(probs) >= n:
                break
    return probs


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", text, re.S)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def grade_stdin(code: str, test_cases: list, timeout_s: int = 3):
    if not code:
        return False, "empty_code"
    for idx, tc in enumerate(test_cases):
        inp = tc.get("input", "")
        exp = (tc.get("output") or "").strip()
        try:
            res = subprocess.run(
                ["python3", "-c", code],
                input=inp,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            if res.returncode != 0:
                err_line = (res.stderr or "").strip().splitlines()
                return False, f"runtime_error(tc{idx}): {err_line[-1] if err_line else 'rc=' + str(res.returncode)}"
            got = res.stdout.strip()
            if got != exp:
                return False, f"wrong_answer(tc{idx})"
        except subprocess.TimeoutExpired:
            return False, f"timeout(tc{idx})"
    return True, "ok"


def call_one(base_url: str, model: str, prob: dict, max_tokens: int = 1024):
    prompt = (
        "Solve the following competitive programming problem in Python 3. "
        "Read input from standard input (sys.stdin) and print the answer to standard output. "
        "Return ONLY the final executable Python code inside a single ```python ... ``` block.\n\n"
        f"{prob['content']}"
    )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    ms = (time.perf_counter() - t0) * 1000.0
    msg = data["choices"][0]["message"]
    finish = data["choices"][0].get("finish_reason", "")
    comp_tok = (data.get("usage") or {}).get("completion_tokens", 0)
    code = extract_code(msg.get("content") or "")
    ok, reason = grade_stdin(code, prob["test_cases"])
    return {
        "question_id": prob["question_id"],
        "title": prob["title"],
        "passed": ok,
        "reason": reason,
        "finish_reason": finish,
        "latency_ms": round(ms, 1),
        "completion_tokens": comp_tok,
        "tps": round(comp_tok / (ms / 1000.0), 1) if ms > 0 else 0.0,
    }


def eval_model(tag: str, model: str, extra_args: list, probs: list, conc: int = 4):
    port = 8000
    base_url = f"http://127.0.0.1:{port}"
    log_path = f"{LOG_DIR}/lcb_{tag}.log"
    proc = start_sglang(model, port, extra_args, log_path, timeout=480)
    try:
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
            rows = list(ex.map(lambda p: call_one(base_url, model, p, max_tokens=1024), probs))
        wall_s = time.perf_counter() - t0
        passed = sum(1 for r in rows if r["passed"])
        trunc = sum(1 for r in rows if r["finish_reason"] == "length")
        total_tok = sum(r["completion_tokens"] for r in rows)
        summary = {
            "tag": tag,
            "model": model,
            "n_problems": len(probs),
            "passed": passed,
            "pass_rate_pct": round(passed / len(probs) * 100.0, 1),
            "truncated": trunc,
            "wall_s": round(wall_s, 2),
            "total_comp_tokens": total_tok,
            "agg_tps": round(total_tok / wall_s, 1) if wall_s > 0 else 0.0,
            "rows": rows,
        }
        print(f"\n=== LiveCodeBench Lite [{tag}] ===")
        print(f"Pass@1: {passed}/{len(probs)} ({summary['pass_rate_pct']}%) | truncated: {trunc} | wall: {wall_s:.2f}s | agg_tps: {summary['agg_tps']} tok/s")
        for r in rows:
            print(f"  [{'PASS' if r['passed'] else 'FAIL'}] {r['question_id']} ({r['title'][:28]}): {r['reason']} | {r['completion_tokens']} tok | {r['tps']} tok/s")
        return summary
    finally:
        stop_sglang(proc)


def main():
    probs = load_problems(n=15, difficulty="easy")
    print(f"Loaded {len(probs)} easy stdin problems from {DATASET_PATH}")
    out = {}
    out["lfm3_1.7b_bf16"] = eval_model(
        "lfm3_1.7b_bf16",
        "LiquidAI/LFM3-1.7B",
        ["--dtype", "bfloat16", "--cuda-graph-max-bs-decode", "16", "--mem-fraction-static", "0.75"],
        probs,
        conc=4,
    )
    out["gemma4_e4b_mtp"] = eval_model(
        "gemma4_e4b_mtp",
        "google/gemma-4-E4B-it",
        [
            "--dtype", "bfloat16",
            "--cuda-graph-max-bs-decode", "16",
            "--mem-fraction-static", "0.85",
            "--speculative-algorithm", "EAGLE",
            "--speculative-draft-model-path", "google/gemma-4-E4B-it-assistant",
            "--speculative-num-steps", "3",
            "--speculative-eagle-topk", "1",
            "--speculative-num-draft-tokens", "4",
        ],
        probs,
        conc=4,
    )
    with open(f"{OUT_DIR}/l4_lcb_lite_comparison.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nLiveCodeBench Lite comparison COMPLETE!")


if __name__ == "__main__":
    main()
