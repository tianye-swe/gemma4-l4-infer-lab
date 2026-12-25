"""Lightweight HTTP router for SGLang dual-instance experiments (pure stdlib).

Supports:
  - round-robin vs prefix-aware routing (hashes system/first-turn prefix)
  - SSE streaming pass-through (preserves accurate TTFT)
  - automatic failover to healthy replicas on connection / 5xx errors
  - /router/stats JSON endpoint for observing distribution and failovers

Examples:
  python3 scripts/router_demo.py --strategy round-robin --backends http://127.0.0.1:8001,http://127.0.0.1:8002
  python3 scripts/router_demo.py --strategy prefix-aware --backends http://127.0.0.1:8001,http://127.0.0.1:8002
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class RouterState:
    def __init__(self, backends: list[str], strategy: str, prefix_chars: int) -> None:
        self.backends = [b.rstrip("/") for b in backends]
        self.strategy = strategy
        self.prefix_chars = prefix_chars
        self._lock = threading.Lock()
        self._rr_idx = 0
        self.stats = {
            "strategy": strategy,
            "requests": 0,
            "failovers": 0,
            "per_backend": {b: 0 for b in self.backends},
            "errors_per_backend": {b: 0 for b in self.backends},
        }

    def _extract_prefix_key(self, body: bytes) -> str:
        try:
            data = json.loads(body.decode("utf-8"))
        except Exception:
            return ""
        msgs = data.get("messages")
        if isinstance(msgs, list) and msgs:
            parts = []
            for m in msgs[:2]:
                if isinstance(m, dict):
                    content = m.get("content", "")
                    if isinstance(content, str):
                        parts.append(f"{m.get('role', '')}:{content}")
                    else:
                        parts.append(f"{m.get('role', '')}:{json.dumps(content, sort_keys=True)}")
            return "|".join(parts)[: self.prefix_chars]
        prompt = data.get("prompt")
        if isinstance(prompt, str):
            return prompt[: self.prefix_chars]
        return ""

    def ordered_backends(self, body: bytes) -> list[str]:
        n = len(self.backends)
        if n == 0:
            return []
        if self.strategy == "prefix-aware":
            key = self._extract_prefix_key(body)
            if key:
                digest = hashlib.blake2b(key.encode("utf-8"), digest_size=4).digest()
                start = int.from_bytes(digest, "big") % n
                return [self.backends[(start + i) % n] for i in range(n)]
        with self._lock:
            start = self._rr_idx % n
            self._rr_idx += 1
        return [self.backends[(start + i) % n] for i in range(n)]

    def record_success(self, backend: str, did_failover: bool) -> None:
        with self._lock:
            self.stats["requests"] += 1
            self.stats["per_backend"][backend] += 1
            if did_failover:
                self.stats["failovers"] += 1

    def record_error(self, backend: str) -> None:
        with self._lock:
            self.stats["errors_per_backend"][backend] += 1

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "strategy": self.stats["strategy"],
                "requests": self.stats["requests"],
                "failovers": self.stats["failovers"],
                "per_backend": dict(self.stats["per_backend"]),
                "errors_per_backend": dict(self.stats["errors_per_backend"]),
            }


def make_handler(state: RouterState, timeout: float):
    class ProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            return

        def _handle_stats(self) -> None:
            payload = json.dumps(state.snapshot(), indent=2).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def _proxy(self, method: str) -> None:
            if self.path == "/router/stats":
                self._handle_stats()
                return

            content_length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(content_length) if content_length > 0 else b""
            candidates = state.ordered_backends(body)

            fwd_headers = {
                k: v
                for k, v in self.headers.items()
                if k.lower() not in {"host", "connection", "transfer-encoding"}
            }
            fwd_headers["Connection"] = "close"

            last_err = None
            for idx, backend in enumerate(candidates):
                parsed = urllib.parse.urlparse(backend)
                conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
                port = parsed.port or (443 if parsed.scheme == "https" else 80)
                conn = None
                try:
                    conn = conn_cls(parsed.hostname, port, timeout=timeout)
                    conn.request(method, self.path, body=body if body else None, headers=fwd_headers)
                    resp = conn.getresponse()
                    if resp.status >= 500 and idx < len(candidates) - 1:
                        state.record_error(backend)
                        resp.read()
                        continue

                    self.send_response(resp.status, resp.reason)
                    for k, v in resp.getheaders():
                        if k.lower() in {"transfer-encoding", "connection"}:
                            continue
                        self.send_header(k, v)
                    self.send_header("X-Router-Backend", backend)
                    self.send_header("X-Router-Strategy", state.strategy)
                    self.send_header("Connection", "close")
                    self.end_headers()

                    while True:
                        chunk = resp.read(4096)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()

                    state.record_success(backend, did_failover=(idx > 0))
                    return
                except Exception as exc:
                    last_err = exc
                    state.record_error(backend)
                finally:
                    if conn is not None:
                        conn.close()

            err_body = json.dumps({"error": f"All backends failed: {last_err}"}).encode("utf-8")
            self.send_response(502)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err_body)))
            self.end_headers()
            self.wfile.write(err_body)

        def do_GET(self) -> None:
            self._proxy("GET")

        def do_POST(self) -> None:
            self._proxy("POST")

    return ProxyHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Round-Robin / Prefix-Aware router for SGLang replicas")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--backends",
        default="http://127.0.0.1:8001,http://127.0.0.1:8002",
        help="Comma-separated backend URLs",
    )
    parser.add_argument("--strategy", choices=["round-robin", "prefix-aware"], default="prefix-aware")
    parser.add_argument("--prefix-chars", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()

    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    state = RouterState(backends, args.strategy, args.prefix_chars)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state, args.timeout))
    print(f"Router listening on http://{args.host}:{args.port}")
    print(f"  strategy={args.strategy} backends={backends}")
    print(f"  stats:   http://{args.host}:{args.port}/router/stats")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down router...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
