#!/usr/bin/env python3
"""Helper utilities to launch/stop SGLang servers and parse VRAM ledger logs."""
import os
import re
import signal
import subprocess
import time
import urllib.request
from typing import Dict, List, Optional


def wait_for_health(base_url: str, timeout: int = 300, poll: float = 2.0, proc: Optional[subprocess.Popen] = None) -> None:
    t0 = time.time()
    url = f"{base_url.rstrip('/')}/health"
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"SGLang process exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(poll)
    raise TimeoutError(f"Server at {base_url} did not become healthy within {timeout}s")


def start_sglang(
    model: str,
    port: int,
    extra_args: List[str],
    log_path: str,
    timeout: int = 300,
) -> subprocess.Popen:
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    cmd = [
        "python3", "-m", "sglang.launch_server",
        "--model-path", model,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--trust-remote-code",
        "--enable-metrics",
        "--enable-cache-report",
    ] + extra_args
    print("Launching:", " ".join(cmd))
    log_f = open(log_path, "w")
    proc = subprocess.Popen(
        cmd,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )
    proc._log_file = log_f  # type: ignore[attr-defined]
    try:
        wait_for_health(f"http://127.0.0.1:{port}", timeout=timeout, proc=proc)
    except Exception:
        stop_sglang(proc)
        raise
    print(f"Server healthy on port {port} (pid={proc.pid}, log={log_path})")
    return proc


def stop_sglang(proc: Optional[subprocess.Popen], wait_s: int = 10) -> None:
    if proc is None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=wait_s)
    except ProcessLookupError:
        pass
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
    finally:
        lf = getattr(proc, "_log_file", None)
        if lf:
            try:
                lf.close()
            except Exception:
                pass


def parse_vram_ledger(log_path: str) -> Dict[str, str]:
    """Extract key memory lines (weights, Mamba cache, KV cache, CUDA graph) from SGLang log."""
    interesting = []
    patterns = [
        r"Load weight end.*",
        r"KV Cache is allocated.*",
        r"max_mamba_cache_size.*",
        r"mamba cache.*",
        r"Capture cuda graph.*",
        r"max_total_num_tokens.*",
        r"avail mem.*",
        r"token_to_kv_pool.*",
    ]
    rx = re.compile("|".join(patterns), re.IGNORECASE)
    if not os.path.exists(log_path):
        return {}
    with open(log_path, "r", errors="replace") as f:
        for line in f:
            s = line.strip()
            if rx.search(s):
                interesting.append(s)
    return {"lines": "\n".join(interesting[-20:])}


if __name__ == "__main__":
    print("sglang_utils ready")
