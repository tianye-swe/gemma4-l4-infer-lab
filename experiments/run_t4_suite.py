"""Run Experiments 1, 2, and 3 sequentially on a single Colab T4/L4 VM.

Exp 1: CUDA Graph ablation (--cuda-graph-max-bs 16 vs --disable-cuda-graph)
Exp 2: Tool call parser verification + --disable-radix-cache prefix-cache ablation
Exp 3: Dual-instance routing (round-robin vs prefix-aware) + live failover
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

OUT_DIR = Path("/content/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL = os.getenv("MODEL_PATH", "LiquidAI/LFM3-1.7B")


def stop_all() -> None:
    os.system("pkill -f 'router_demo.py' || true")
    os.system("pkill -f 'sglang.launch_server' || true")
    os.system("pkill -f 'sglang::' || true")
    time.sleep(3)


def wait_health(url: str, proc: subprocess.Popen | None = None, timeout: int = 210) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            print(f"EXITED EARLY ({url}) rc={proc.returncode}", flush=True)
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    print(f"TIMEOUT waiting for {url}", flush=True)
    return False


def start_single(env_extra: dict[str, str], log_path: str) -> subprocess.Popen | None:
    env = os.environ.copy()
    env.update(env_extra)
    log = open(log_path, "w")
    proc = subprocess.Popen(
        ["bash", "/content/serve_lfm3_colab.sh"],
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    if not wait_health("http://127.0.0.1:8000/health", proc=proc):
        log.flush()
        print(subprocess.getoutput(f"tail -n 30 {log_path}"), flush=True)
        return None
    return proc


def run_cmd(cmd: str) -> None:
    print(f"\n>>> {cmd}", flush=True)
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(f"RC: {p.returncode}", flush=True)
    if p.stdout:
        print(p.stdout, flush=True)
    if p.stderr:
        print("STDERR:", p.stderr[-1200:], flush=True)


def scrape_cached_total(metrics_url: str) -> int:
    try:
        with urllib.request.urlopen(metrics_url, timeout=3) as r:
            text = r.read().decode("utf-8", errors="replace")
        total = 0.0
        for line in text.splitlines():
            if line.startswith("sglang:cached_tokens_total"):
                m = re.search(r"\s([0-9]+(?:\.[0-9]+)?)$", line.strip())
                if m:
                    total += float(m.group(1))
        return int(round(total))
    except Exception:
        return 0


def post_chat_stream(url: str, messages: list[dict], max_tokens: int = 64) -> dict:
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft = None
    usage = {}
    backend = ""
    with urllib.request.urlopen(req, timeout=120) as resp:
        backend = resp.headers.get("X-Router-Backend", "")
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            evt = json.loads(data)
            if evt.get("usage"):
                usage = evt["usage"]
            choices = evt.get("choices") or []
            if choices and ttft is None:
                delta = choices[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    ttft = time.perf_counter() - t0
    total = time.perf_counter() - t0
    return {
        "ttft_ms": round((ttft if ttft is not None else total) * 1000.0, 1),
        "total_ms": round(total * 1000.0, 1),
        "prompt": int(usage.get("prompt_tokens") or 0),
        "backend": backend,
    }


def run_routing_strategy(strategy: str) -> dict:
    log = open(f"/content/router_{strategy}.log", "w")
    rproc = subprocess.Popen(
        [
            "python3",
            "/content/router_demo.py",
            "--strategy",
            strategy,
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
            "--backends",
            "http://127.0.0.1:8001,http://127.0.0.1:8002",
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    time.sleep(1.5)
    try:
        sys_a = "SESSION_ALPHA: You are a backend systems engineer. " + "Rule A: check radix cache hit rate. " * 70
        sys_b = "SESSION_BETA: You are a frontend performance engineer. " + "Rule B: check LCP and streaming TTFT. " * 70
        # Interleave requests between 2 distinct long-prefix sessions
        seq = [
            ("A", sys_a, "Point 1: explain KV cache."),
            ("B", sys_b, "Point 1: explain SSE streaming."),
            ("A", sys_a, "Point 2: explain TTFT."),
            ("B", sys_b, "Point 2: explain TPOT."),
            ("A", sys_a, "Point 3: explain CUDA graph."),
            ("B", sys_b, "Point 3: explain batching."),
            ("A", sys_a, "Point 4: explain failover."),
            ("B", sys_b, "Point 4: explain routing."),
        ]
        # Reset delta baseline via cumulative /metrics counters
        before_cached = scrape_cached_total("http://127.0.0.1:8001/metrics") + scrape_cached_total(
            "http://127.0.0.1:8002/metrics"
        )
        rows = []
        total_prompt = 0
        for label, sp, up in seq:
            res = post_chat_stream(
                "http://127.0.0.1:8000/v1",
                [{"role": "system", "content": sp}, {"role": "user", "content": up}],
                max_tokens=48,
            )
            res["session"] = label
            rows.append(res)
            total_prompt += res["prompt"]
        after_cached = scrape_cached_total("http://127.0.0.1:8001/metrics") + scrape_cached_total(
            "http://127.0.0.1:8002/metrics"
        )
        delta_cached = max(0, after_cached - before_cached)
        with urllib.request.urlopen("http://127.0.0.1:8000/router/stats", timeout=3) as r:
            stats = json.loads(r.read().decode("utf-8"))
        avg_ttft = sum(x["ttft_ms"] for x in rows) / len(rows)
        hit_pct = (delta_cached / total_prompt * 100.0) if total_prompt else 0.0
        print(
            f"[{strategy}] avg_TTFT={avg_ttft:.1f}ms total_prompt={total_prompt} "
            f"delta_cached={delta_cached} hit%={hit_pct:.1f}% stats={stats['per_backend']}",
            flush=True,
        )
        for x in rows:
            print(f"   sess={x['session']} -> {x['backend']} TTFT={x['ttft_ms']}ms prompt={x['prompt']}", flush=True)
        return {
            "strategy": strategy,
            "avg_ttft_ms": round(avg_ttft, 1),
            "total_prompt": total_prompt,
            "delta_cached": delta_cached,
            "hit_pct": round(hit_pct, 1),
            "stats": stats,
            "rows": rows,
        }
    finally:
        rproc.terminate()
        try:
            rproc.wait(timeout=3)
        except Exception:
            rproc.kill()
        log.close()


def main() -> None:
    # EXP 1A: --cuda-graph-max-bs-decode 16
    print("\n================ EXP 1A: CUDA Graph max-bs-decode=16 ================", flush=True)
    stop_all()
    if start_single({"MEM_FRACTION": "0.72", "EXTRA_ARGS": "--cuda-graph-max-bs-decode 16"}, "/content/sglang_cg16.log"):
        print(subprocess.getoutput("grep -E 'Capture target|Capturing batches' /content/sglang_cg16.log | tail -n 5"), flush=True)
        run_cmd(
            "python3 /content/bench_roofline.py --concurrency 1,4,8,16 "
            "--requests-per-level 16 --max-tokens 128 --out /content/results/exp1_cg16.json"
        )

    # EXP 1B + EXP 2: no CUDA Graph + --disable-radix-cache + explicit --tool-call-parser qwen3_coder
    print("\n================ EXP 1B + EXP 2: no CUDA Graph & no RadixCache & tool_call check ================", flush=True)
    stop_all()
    if start_single(
        {
            "MEM_FRACTION": "0.72",
            "TOOL_CALL_PARSER": "qwen3_coder",
            "EXTRA_ARGS": "--disable-decode-cuda-graph --disable-prefill-cuda-graph --disable-radix-cache",
        },
        "/content/sglang_nocg_noradix.log",
    ):
        run_cmd("python3 /content/test_openai_api.py")
        run_cmd("python3 /content/bench_prefix_cache.py --turns 4 --enable-thinking false")
        run_cmd(
            "python3 /content/bench_roofline.py --concurrency 1,4,8,16 "
            "--requests-per-level 16 --max-tokens 128 --out /content/results/exp1_nocg_noradix.json"
        )

    # EXP 3: Dual-instance routing + live failover (on single T4)
    print("\n================ EXP 3: Dual-Instance Routing & Failover ================", flush=True)
    stop_all()
    env_w1 = os.environ.copy()
    env_w1.update({"PORT": "8001", "MEM_FRACTION": "0.36", "EXTRA_ARGS": "--disable-decode-cuda-graph --disable-prefill-cuda-graph"})
    env_w2 = os.environ.copy()
    env_w2.update({"PORT": "8002", "MEM_FRACTION": "0.36", "EXTRA_ARGS": "--disable-decode-cuda-graph --disable-prefill-cuda-graph"})
    log1 = open("/content/worker1.log", "w")
    log2 = open("/content/worker2.log", "w")
    w1 = subprocess.Popen(["bash", "/content/serve_lfm3_colab.sh"], env=env_w1, stdout=log1, stderr=subprocess.STDOUT, start_new_session=True)
    w2 = subprocess.Popen(["bash", "/content/serve_lfm3_colab.sh"], env=env_w2, stdout=log2, stderr=subprocess.STDOUT, start_new_session=True)
    ok1 = wait_health("http://127.0.0.1:8001/health", proc=w1, timeout=180)
    ok2 = wait_health("http://127.0.0.1:8002/health", proc=w2, timeout=180)
    if not (ok1 and ok2):
        print("DUAL START FAILED:", ok1, ok2, flush=True)
        print(subprocess.getoutput("tail -n 20 /content/worker1.log"), flush=True)
        print(subprocess.getoutput("tail -n 20 /content/worker2.log"), flush=True)
        return

    rr = run_routing_strategy("round-robin")
    pa = run_routing_strategy("prefix-aware")

    # Failover test: kill worker-2 while router stays up
    print("\n--- Failover test: killing worker-2 (port 8002) ---", flush=True)
    rlog = open("/content/router_failover.log", "w")
    rproc = subprocess.Popen(
        [
            "python3",
            "/content/router_demo.py",
            "--strategy",
            "prefix-aware",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
            "--backends",
            "http://127.0.0.1:8001,http://127.0.0.1:8002",
        ],
        stdout=rlog,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    time.sleep(1.5)
    os.system("pkill -f 'port 8002' || true")
    time.sleep(2)
    failover_results = []
    for i in range(4):
        res = post_chat_stream(
            "http://127.0.0.1:8000/v1",
            [{"role": "system", "content": f"Failover test {i}"}, {"role": "user", "content": "Say ok in 3 words."}],
            max_tokens=16,
        )
        failover_results.append(res)
    with urllib.request.urlopen("http://127.0.0.1:8000/router/stats", timeout=3) as r:
        fo_stats = json.loads(r.read().decode("utf-8"))
    print("Failover stats:", json.dumps(fo_stats, indent=2), flush=True)
    rproc.terminate()
    rlog.close()

    (OUT_DIR / "exp3_routing_failover.json").write_text(
        json.dumps({"round_robin": rr, "prefix_aware": pa, "failover": fo_stats, "failover_reqs": failover_results}, indent=2),
        encoding="utf-8",
    )
    print("\nALL EXPERIMENTS COMPLETE -> /content/results/", flush=True)
    stop_all()


if __name__ == "__main__":
    main()
