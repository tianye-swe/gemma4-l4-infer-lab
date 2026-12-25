#!/usr/bin/env python3
"""Multi-turn Prefix Cache benchmark for SGLang."""
import argparse
import json
import time
import urllib.request
from typing import Dict, List


def build_system_prompt(chars: int = 5800) -> str:
    header = "You are a helpful AI infrastructure engineering assistant.\n"
    line = (
        "Tool spec: query_metrics(service, window, percentile) returns Prometheus time-series; "
        "always cite exact latency and cache hit ratios.\n"
    )
    return header + line * max(1, (chars - len(header)) // len(line))


def send_turn(base_url: str, model: str, messages: List[Dict[str, str]], max_tokens: int, enable_thinking: bool):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_t = None
    content_parts = []
    prompt_tok = 0
    cached_tok = 0
    comp_tok = 0
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content")
                if txt:
                    if first_t is None:
                        first_t = time.perf_counter()
                    if delta.get("content"):
                        content_parts.append(delta["content"])
            usage = obj.get("usage")
            if usage:
                prompt_tok = usage.get("prompt_tokens", prompt_tok)
                comp_tok = usage.get("completion_tokens", comp_tok)
                ptd = usage.get("prompt_tokens_details") or {}
                cached_tok = ptd.get("cached_tokens", cached_tok)
    t1 = time.perf_counter()
    return {
        "ttft_s": (first_t - t0) if first_t else float("nan"),
        "total_s": t1 - t0,
        "prompt": prompt_tok,
        "cached": cached_tok,
        "hit_pct": (cached_tok / prompt_tok * 100.0) if prompt_tok else 0.0,
        "comp": comp_tok,
        "reply": "".join(content_parts),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    questions = [
        "Explain TTFT vs TPOT in 2 short sentences.",
        "Why does KV cache usage grow linearly with sequence length?",
        "How does RadixAttention reuse prefix tokens across turns?",
        "When does decode transition from memory-bound to compute-bound?",
    ]
    messages = [{"role": "system", "content": build_system_prompt()}]
    rows = []
    for i in range(args.turns):
        q = questions[i % len(questions)]
        messages.append({"role": "user", "content": q})
        res = send_turn(args.base_url, args.model, messages, args.max_tokens, args.enable_thinking)
        messages.append({"role": "assistant", "content": res["reply"]})
        rows.append({k: v for k, v in res.items() if k != "reply"})
        print(
            f"turn {i+1}: TTFT {res['ttft_s']:.3f}s | total {res['total_s']:.3f}s | "
            f"prompt {res['prompt']} | cached {res['cached']} | hit {res['hit_pct']:.1f}% | comp {res['comp']}"
        )

    if args.out_json:
        import os
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
