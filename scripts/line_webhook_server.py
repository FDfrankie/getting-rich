#!/usr/bin/env python3
"""
scripts/line_webhook_server.py (P139, hardened P226)
Lightweight standalone HTTP server for LINE Messaging API Webhook (`/line/webhook`).
Pair with `cloudflared tunnel --url http://127.0.0.1:8788` so LINE can reach your local PC securely.
"""
from __future__ import annotations
import logging
_logger = logging.getLogger(__name__)

import json
import math
import os
import socket
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from data_persistence.env_loader import load_quant_dotenv
from notifications.line_bot_handler import process_line_webhook_payload
from worldquant_brain.labs_recipe_transpiler import get_labs_bridge_status, ingest_labs_payload

MAX_BODY_BYTES = 1_048_576
_PROXY_FORWARD_HEADERS = ("CF-Connecting-IP", "X-Forwarded-For", "X-Real-IP", "Forwarded")
_DEFAULT_CORS_ORIGIN = "https://platform.worldquantbrain.com"


def _sanitize_json_obj(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(v) for v in obj]
    return obj


def _parse_content_length(header_val: str | None) -> tuple[int | None, str | None]:
    raw_val = (header_val or "0").strip()
    try:
        length = int(raw_val)
    except ValueError:
        return None, "invalid_content_length"
    if length < 0:
        return None, "invalid_content_length"
    if length > MAX_BODY_BYTES:
        return None, "payload_too_large"
    return length, None


def _parse_content_length_headers(headers: Any) -> tuple[int | None, str | None]:
    _body_guard = "P658_WEBHOOK_BODY_AND_CL_GUARD"
    _ = _body_guard
    if headers is None:
        return 0, None
    if hasattr(headers, "get_all"):
        all_vals = [str(v or "").strip() for v in (headers.get_all("Content-Length") or []) if str(v or "").strip() != ""]
        if len(all_vals) > 1 and len(set(all_vals)) > 1:
            return None, "ambiguous_content_length"
        first_val = all_vals[0] if all_vals else None
    else:
        first_val = headers.get("Content-Length")
    return _parse_content_length(first_val)


def _read_exact_body(rfile: Any, length: int) -> tuple[bytes, str | None, int]:
    if length <= 0:
        return b"", None, 200
    try:
        raw = rfile.read(length)
    except (TimeoutError, socket.timeout):
        return b"", "request_timeout", 408
    except OSError:
        return b"", "body_read_error", 400
    if not isinstance(raw, (bytes, bytearray)) or len(raw) < length:
        return b"", "incomplete_body", 400
    return bytes(raw), None, 200


def _parse_port(raw_port: str | None, default: int = 8788) -> int:
    try:
        port = int((raw_port or str(default)).strip())
        if 1 <= port <= 65535:
            return port
    except ValueError as _exc_l62:
        _logger.debug("Suppressed %s at line_webhook_server.py:62: %s", type(_exc_l62).__name__, _exc_l62)
    return default


class LineWebhookHandler(BaseHTTPRequestHandler):
    timeout = 15.0

    def setup(self) -> None:
        super().setup()
        if getattr(self, "connection", None) is not None:
            self.connection.settimeout(15.0)

    def _is_loopback(self) -> bool:
        ip = str((self.client_address or ("",))[0] or "")
        if ip not in ("127.0.0.1", "::1", "::ffff:127.0.0.1", "localhost"):
            return False
        hdrs = getattr(self, "headers", None)
        if hdrs:
            for h in _PROXY_FORWARD_HEADERS:
                if hdrs.get(h):
                    return False
        return True

    def _resolve_cors_origin(self) -> str:
        hdrs = getattr(self, "headers", None)
        origin = str((hdrs.get("Origin") if hdrs else "") or "").strip()
        if origin == _DEFAULT_CORS_ORIGIN:
            return origin
        try:
            parsed = urlparse(origin)
            if parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost") and parsed.port is not None and not parsed.path and not parsed.query:
                return origin
        except Exception as _srm_exc:
            _logger.debug("Suppressed %s at line_webhook_server.py:%d: %s", type(_srm_exc).__name__, 95, _srm_exc)
        return _DEFAULT_CORS_ORIGIN

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", self._resolve_cors_origin())
        self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Private-Network", "true")

    def _send_json(self, code: int, obj: dict[str, Any], *, cors: bool = False) -> None:
        out = json.dumps(_sanitize_json_obj(obj), ensure_ascii=False, allow_nan=False, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(out)))
        if cors:
            self._send_cors_headers()
        self.end_headers()
        try:
            self.wfile.write(out)
        except (BrokenPipeError, ConnectionResetError, OSError) as _exc_l116:
            _logger.debug("Suppressed %s at line_webhook_server.py:116: %s", type(_exc_l116).__name__, _exc_l116)

    def do_OPTIONS(self) -> None:
        clean_path = self.path.split("?", 1)[0].rstrip("/")
        if clean_path in ("/labs_ingest", "/labs_ingest/status"):
            self.send_response(204)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(404)
        self.end_headers()

    def do_GET(self) -> None:
        clean_path = self.path.split("?", 1)[0].rstrip("/")
        if clean_path in ("", "/health", "/line/webhook"):
            self._send_json(200, {"ok": True, "service": "line_webhook_p139"})
            return
        if clean_path == "/labs_ingest/status":
            if not self._is_loopback():
                self._send_json(403, {"ok": False, "error": "loopback_only"}, cors=True)
                return
            try:
                self._send_json(200, get_labs_bridge_status(BASE_DIR), cors=True)
            except Exception as _lab_exc:
                print(f"[LINE_WEBHOOK_ERR] /labs_ingest/status: {_lab_exc}", flush=True)
                self._send_json(500, {"ok": False, "error": f"labs_status_error:{type(_lab_exc).__name__}"}, cors=True)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        clean_path = self.path.split("?", 1)[0].rstrip("/")
        te = str(self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te and not self.headers.get("Content-Length"):
            self._send_json(411, {"ok": False, "error": "length_required"}, cors=(clean_path == "/labs_ingest"))
            return
        if clean_path == "/labs_ingest":
            if not self._is_loopback():
                self._send_json(403, {"ok": False, "error": "loopback_only"}, cors=True)
                return
            length, err = _parse_content_length_headers(self.headers)
            if err in ("invalid_content_length", "ambiguous_content_length"):
                self._send_json(400, {"ok": False, "error": err}, cors=True)
                return
            if err == "payload_too_large" or length is None:
                self._send_json(413, {"ok": False, "error": "payload_too_large"}, cors=True)
                return
            raw, read_err, read_code = _read_exact_body(self.rfile, length)
            if read_err is not None:
                self._send_json(read_code, {"ok": False, "error": read_err}, cors=True)
                return
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
                if not isinstance(body, dict):
                    raise ValueError("json_object_required")
                resp = ingest_labs_payload(body, root=BASE_DIR)
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": f"bad_payload:{type(exc).__name__}"}, cors=True)
                return
            self._send_json(200, resp, cors=True)
            return
        if clean_path != "/line/webhook":
            self.send_response(404)
            self.end_headers()
            return
        length, err = _parse_content_length_headers(self.headers)
        if err in ("invalid_content_length", "ambiguous_content_length"):
            self._send_json(400, {"ok": False, "error": err})
            return
        if err == "payload_too_large" or length is None:
            self._send_json(413, {"ok": False, "error": "payload_too_large"})
            return
        raw, read_err, read_code = _read_exact_body(self.rfile, length)
        if read_err is not None:
            self._send_json(read_code, {"ok": False, "error": read_err})
            return
        sig = str(self.headers.get("X-Line-Signature") or "")
        try:
            code, resp_obj = process_line_webhook_payload(raw, sig, root=BASE_DIR)
        except Exception as exc:
            import logging as _wh_log
            _wh_log.getLogger(__name__).exception("process_line_webhook_payload failed")
            self._send_json(500, {"ok": False, "error": f"internal_error:{type(exc).__name__}"})
            return
        self._send_json(code, resp_obj)

    def log_message(self, format: str, *args) -> None:
        print(f"[LINE_WEBHOOK] {self.address_string()} - {format % args}", flush=True)


class ExclusiveThreadingHTTPServer(ThreadingHTTPServer):
    """Refuse to share the port: on Windows SO_REUSEADDR lets duplicate listeners bind the same port."""

    allow_reuse_address = False
    daemon_threads = True

    def server_bind(self) -> None:
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def _probe_local_health(host: str, port: int, timeout_s: float = 1.5) -> bool:
    import urllib.request
    _ipv6_guard = "P658_WEBHOOK_IPV6_HEALTH_PROBE"
    _ = _ipv6_guard
    probe_host = "127.0.0.1" if str(host or "").strip() in ("", "0.0.0.0", "::") else str(host).strip()
    if ":" in probe_host and not (probe_host.startswith("[") and probe_host.endswith("]")):
        url_host = f"[{probe_host}]"
    else:
        url_host = probe_host
    try:
        eff_timeout = float(timeout_s)
        if not math.isfinite(eff_timeout) or eff_timeout <= 0.0:
            eff_timeout = 1.5
    except (TypeError, ValueError):
        eff_timeout = 1.5
    try:
        with urllib.request.urlopen(f"http://{url_host}:{port}/health", timeout=eff_timeout) as resp:
            return 200 <= int(getattr(resp, "status", 200)) < 300
    except Exception:
        return False


def _bind_server_with_retry(
    host: str,
    port: int,
    *,
    server_factory=ExclusiveThreadingHTTPServer,
    handler_cls=LineWebhookHandler,
    health_probe=_probe_local_health,
    max_wait_s: float = 20.0,
    retry_interval_s: float = 1.0,
    sleep_fn=None,
):
    import time
    _p373_m = "P373_WEBHOOK_BIND_RETRY_HEALTH_CHECK"
    _ = _p373_m
    sleeper = sleep_fn or time.sleep
    deadline = time.monotonic() + max(0.0, float(max_wait_s))
    last_exc: OSError | None = None
    while True:
        try:
            return server_factory((host, port), handler_cls)
        except OSError as exc:
            last_exc = exc
            if health_probe(host, port):
                print(f"[LINE_WEBHOOK] Port {host}:{port} already served by healthy instance ({exc}); exiting.", flush=True)
                return None
            if time.monotonic() >= deadline:
                raise last_exc
            sleeper(max(0.01, float(retry_interval_s)))


def main() -> int:
    load_quant_dotenv(BASE_DIR, override=False)
    host = os.getenv("LINE_WEBHOOK_HOST", "127.0.0.1")
    port = _parse_port(os.getenv("LINE_WEBHOOK_PORT"), default=8788)
    try:
        srv = _bind_server_with_retry(host, port, max_wait_s=20.0, retry_interval_s=1.0)
    except OSError as exc:
        print(f"[LINE_WEBHOOK] Failed to bind {host}:{port} after retry ({exc}).", file=sys.stderr, flush=True)
        return 1
    if srv is None:
        return 0
    print(f"[LINE_WEBHOOK] Listening on http://{host}:{port}/line/webhook", flush=True)
    with srv:
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            print("[LINE_WEBHOOK] Shutdown requested.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
