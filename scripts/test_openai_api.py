"""Smoke test for SGLang OpenAI-compatible server (default: LiquidAI/LFM3-1.7B, backup: google/gemma-4-E4B-it)."""

import json
import os
import time
import urllib.request

BASE_URL = os.getenv("BASE_URL", "http://127.0.0.1:8000/v1")
MODEL = os.getenv("MODEL_PATH", "LiquidAI/LFM3-1.7B")
API_KEY = os.getenv("API_KEY", "EMPTY")


def post_chat(payload: dict) -> tuple[dict, float]:
    url = f"{BASE_URL}/chat/completions"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {API_KEY}",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    return body, dt


def print_usage(label: str, body: dict, dt: float) -> None:
    usage = body.get("usage", {})
    pt_details = usage.get("prompt_tokens_details") or {}
    cached = pt_details.get("cached_tokens", 0)
    print(
        f"[{label}] {dt:.2f}s | prompt={usage.get('prompt_tokens')} "
        f"cached={cached} completion={usage.get('completion_tokens')}"
    )


def main() -> None:
    system_prompt = (
        "You are a concise coding agent. Follow tool schemas strictly. "
        + "Context padding for prefix-cache check. " * 40
    )

    print("1) Plain chat (non-thinking mode)")
    body1, dt1 = post_chat(
        {
            "model": MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "Reply with one short sentence: what is RadixAttention?"},
            ],
            "temperature": 0.0,
            "max_tokens": 128,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    )
    print_usage("turn-1", body1, dt1)
    print("   reply:", body1["choices"][0]["message"].get("content", "").strip()[:200])

    print("\n2) Repeated prefix check (should hit RadixCache)")
    body2, dt2 = post_chat(
        {
            "model": MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "Now explain continuous batching in one sentence."},
            ],
            "temperature": 0.0,
            "max_tokens": 128,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    )
    print_usage("turn-2", body2, dt2)
    print("   reply:", body2["choices"][0]["message"].get("content", "").strip()[:200])

    print("\n3) Tool calling check")
    body3, dt3 = post_chat(
        {
            "model": MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "Check the weather in Shanghai in Celsius."},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get current weather for a city.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "city": {"type": "string"},
                                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                            },
                            "required": ["city"],
                        },
                    },
                }
            ],
            "temperature": 0.0,
            "max_tokens": 256,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    )
    print_usage("tool-call", body3, dt3)
    msg = body3["choices"][0]["message"]
    print("   tool_calls:", msg.get("tool_calls"))
    print("   content:", (msg.get("content") or "").strip()[:200])


if __name__ == "__main__":
    main()
