#!/usr/bin/env python3
"""
scripts/line_webhook_server.py (P139)
Lightweight standalone HTTP server for LINE Messaging API Webhook (`/line/webhook`).
Pair with `cloudflared tunnel --url http://127.0.0.1:8788` so LINE can reach your local PC securely.
"""
from __future__ import annotations

import json
import os
import socket
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scripts.line_biometrics_reminder import _load_dotenv_if_present
from notifications.line_bot_handler import process_line_webhook_payload


class LineWebhookHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path.rstrip("/") in ("", "/health", "/line/webhook"):
            body = json.dumps({"ok": True, "service": "line_webhook_p139"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        if self.path.split("?", 1)[0].rstrip("/") != "/line/webhook":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(min(length, 1_048_576))
        sig = str(self.headers.get("X-Line-Signature") or "")
        code, resp_obj = process_line_webhook_payload(raw, sig, root=BASE_DIR)
        out = json.dumps(resp_obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, format: str, *args) -> None:
        print(f"[LINE_WEBHOOK] {self.address_string()} - {format % args}", flush=True)


class ExclusiveThreadingHTTPServer(ThreadingHTTPServer):
    """Refuse to share the port: on Windows SO_REUSEADDR lets duplicate listeners bind the same port."""

    allow_reuse_address = False

    def server_bind(self) -> None:
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def main() -> int:
    _load_dotenv_if_present(BASE_DIR)
    host = os.getenv("LINE_WEBHOOK_HOST", "127.0.0.1")
    port = int(os.getenv("LINE_WEBHOOK_PORT", "8788") or "8788")
    try:
        srv = ExclusiveThreadingHTTPServer((host, port), LineWebhookHandler)
    except OSError as exc:
        print(f"[LINE_WEBHOOK] Port {host}:{port} already in use ({exc}); another instance is serving. Exiting.", flush=True)
        return 0
    print(f"[LINE_WEBHOOK] Listening on http://{host}:{port}/line/webhook", flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
