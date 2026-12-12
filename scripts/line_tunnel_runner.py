#!/usr/bin/env python3
"""
scripts/line_tunnel_runner.py
Runs a single-instance Cloudflare Quick Tunnel for scripts/line_webhook_server.py
and automatically updates + verifies the LINE Messaging API webhook endpoint.
"""
from __future__ import annotations

import atexit
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scripts.line_biometrics_reminder import _load_dotenv_if_present
from scripts.line_webhook_server import ExclusiveThreadingHTTPServer, _parse_port

_TRYCLOUDFLARE_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
_DEFAULT_CLOUDFLARED_PATHS = (
    r"C:\Program Files (x86)\cloudflared\cloudflared.exe",
    r"C:\Program Files\cloudflared\cloudflared.exe",
)

_STATE_LOCK = threading.Lock()
_TUNNEL_STATE: dict = {
    "ok": False,
    "tunnel_url": "",
    "webhook_endpoint": "",
    "webhook_active": None,
    "verified": False,
    "last_error": "",
    "updated_at_epoch": 0.0,
}


def resolve_cloudflared_bin() -> str | None:
    """Locate the cloudflared executable across PATH and standard Windows install paths."""
    found = shutil.which("cloudflared")
    if found:
        return found
    candidates = list(_DEFAULT_CLOUDFLARED_PATHS)
    local_app = os.getenv("LOCALAPPDATA", "").strip()
    if local_app:
        candidates.append(str(Path(local_app) / "Microsoft" / "WinGet" / "Links" / "cloudflared.exe"))
    for path_str in candidates:
        if Path(path_str).is_file():
            return path_str
    return None


def extract_trycloudflare_url(text: str) -> str | None:
    """Extract the public https://*.trycloudflare.com origin from cloudflared output."""
    match = _TRYCLOUDFLARE_RE.search(str(text or ""))
    return match.group(0) if match else None


def _line_api(url: str, token: str, *, method: str = "GET", payload: dict | None = None) -> dict:
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Authorization": f"Bearer {token}"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=15) as resp:
        raw = resp.read().decode("utf-8", errors="replace").strip()
        return json.loads(raw) if raw else {"ok": True}


def _wait_local_webhook(host: str, port: int, timeout_s: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=2.0) as resp:
                if 200 <= int(getattr(resp, "status", 200)) < 300:
                    return True
        except Exception:
            time.sleep(1.0)
    return False


def sync_line_webhook_endpoint(
    webhook_url: str,
    token: str,
    *,
    retries: int = 12,
    retry_delay: float = 5.0,
    api_fn=_line_api,
) -> dict:
    """Register webhook_url on LINE Messaging API and verify reachability via LINE's test endpoint."""
    if not token:
        return {"ok": False, "endpoint": webhook_url, "verified": False, "error": "missing LINE_CHANNEL_ACCESS_TOKEN"}
    last_err = ""
    for attempt in range(max(1, retries)):
        if attempt > 0:
            time.sleep(retry_delay)
        try:
            api_fn(
                "https://api.line.me/v2/bot/channel/webhook/endpoint",
                token,
                method="PUT",
                payload={"endpoint": webhook_url},
            )
            test_res = api_fn(
                "https://api.line.me/v2/bot/channel/webhook/test",
                token,
                method="POST",
                payload={"endpoint": webhook_url},
            )
            info = api_fn(
                "https://api.line.me/v2/bot/channel/webhook/endpoint",
                token,
                method="GET",
            )
            verified = bool(test_res.get("success"))
            if verified:
                return {
                    "ok": True,
                    "endpoint": info.get("endpoint") or webhook_url,
                    "webhook_active": bool(info.get("active", False)),
                    "verified": True,
                    "test_result": test_res,
                }
            last_err = f"webhook test returned {test_res}"
        except (urllib.error.URLError, urllib.error.HTTPError, OSError, ValueError) as exc:
            last_err = str(exc)
    return {"ok": False, "endpoint": webhook_url, "verified": False, "error": last_err}


def _persist_state(state_dir: Path, payload: dict) -> None:
    try:
        state_dir.mkdir(parents=True, exist_ok=True)
        target = state_dir / "line_tunnel_state.json"
        tmp = state_dir / f"line_tunnel_state.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, target)
    except Exception:
        pass


class _TunnelHealthHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path.split("?", 1)[0].rstrip("/") in ("", "/health"):
            with _STATE_LOCK:
                body = json.dumps(_TUNNEL_STATE, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, format: str, *args) -> None:
        return


def _probe_public_health(tunnel_url: str, timeout_s: float = 10.0) -> tuple[bool, str]:
    """P217_PUBLIC_HEALTH_WATCHDOG: Verify end-to-end reachability via public Cloudflare URL."""
    url = str(tunnel_url or "").strip().rstrip("/")
    if not url:
        return False, "empty_tunnel_url"
    req = urllib.request.Request(
        f"{url}/health",
        headers={"User-Agent": "AntigravityQuant-TunnelProbe/1.0"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status = int(getattr(resp, "status", 0))
            body = resp.read().decode("utf-8", errors="replace")
            if 200 <= status < 300 and '"ok": true' in body.lower():
                return True, ""
            return False, f"http_{status}"
    except Exception as exc:
        return False, str(exc)[:180]


def _terminate_child(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def main() -> int:
    _load_dotenv_if_present(BASE_DIR)
    cf_bin = resolve_cloudflared_bin()
    if not cf_bin:
        print("[LINE_TUNNEL] ERROR: cloudflared.exe not found", file=sys.stderr, flush=True)
        return 1

    host = os.getenv("LINE_WEBHOOK_HOST", "127.0.0.1").strip() or "127.0.0.1"
    webhook_port = _parse_port(os.getenv("LINE_WEBHOOK_PORT"), default=8788)
    status_port = _parse_port(os.getenv("LINE_TUNNEL_STATUS_PORT"), default=8789)
    default_state_dir = r"C:\quant_envs\state" if os.name == "nt" else str(Path.home() / ".quant_envs" / "state")
    state_dir = Path((os.getenv("QUANT_LOCAL_STATE_DIR") or "").strip() or default_state_dir)

    try:
        srv = ExclusiveThreadingHTTPServer(("127.0.0.1", status_port), _TunnelHealthHandler)
    except OSError as exc:
        print(f"[LINE_TUNNEL] Status port 127.0.0.1:{status_port} already in use ({exc}); exiting.", flush=True)
        return 0

    threading.Thread(target=srv.serve_forever, daemon=True).start()

    stop_event = threading.Event()
    current_child: list[subprocess.Popen | None] = [None]

    def _cleanup(*_args) -> None:
        stop_event.set()
        _terminate_child(current_child[0])

    atexit.register(_cleanup)
    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            signal.signal(sig, lambda *_a: _cleanup())

    try:
        probe_interval = max(30.0, float(os.getenv("LINE_TUNNEL_PROBE_INTERVAL_SEC", "120") or "120"))
    except ValueError:
        probe_interval = 120.0
    try:
        max_probe_fails = max(2, int(os.getenv("LINE_TUNNEL_PROBE_MAX_FAILS", "3") or "3"))
    except ValueError:
        max_probe_fails = 3

    def _public_liveness_loop() -> None:
        consec_fails = 0
        while not stop_event.wait(probe_interval):
            child = current_child[0]
            if child is None or child.poll() is not None:
                consec_fails = 0
                continue
            with _STATE_LOCK:
                cur_url = str(_TUNNEL_STATE.get("tunnel_url") or "")
                cur_ok = bool(_TUNNEL_STATE.get("ok"))
                updated_ep = float(_TUNNEL_STATE.get("updated_at_epoch") or 0.0)
            age_s = time.time() - updated_ep if updated_ep > 0 else 0.0
            if not cur_ok:
                if updated_ep > 0 and age_s >= 90.0:
                    print("[LINE_TUNNEL] P217: tunnel unverified >90s; recycling cloudflared...", flush=True)
                    _terminate_child(child)
                    consec_fails = 0
                continue
            ok_pub, err_pub = _probe_public_health(cur_url, timeout_s=10.0)
            if ok_pub:
                consec_fails = 0
                continue
            consec_fails += 1
            print(
                f"[LINE_TUNNEL] P217 public probe failed ({consec_fails}/{max_probe_fails}): {err_pub}",
                flush=True,
            )
            if consec_fails >= max_probe_fails:
                with _STATE_LOCK:
                    _TUNNEL_STATE["ok"] = False
                    _TUNNEL_STATE["verified"] = False
                    _TUNNEL_STATE["last_error"] = f"public_probe_failed: {err_pub}"
                    _TUNNEL_STATE["updated_at_epoch"] = time.time()
                    snap = dict(_TUNNEL_STATE)
                _persist_state(state_dir, snap)
                print("[LINE_TUNNEL] P217: recycling dead Cloudflare Quick Tunnel...", flush=True)
                _terminate_child(child)
                consec_fails = 0

    threading.Thread(target=_public_liveness_loop, daemon=True, name="line-tunnel-liveness").start()

    backoff = 5.0
    while not stop_event.is_set():
        token = os.getenv("LINE_CHANNEL_ACCESS_TOKEN", "").strip()
        cmd = [
            cf_bin,
            "tunnel",
            "--no-autoupdate",
            "--url",
            f"http://{host}:{webhook_port}",
        ]
        print(f"[LINE_TUNNEL] Starting: {' '.join(cmd)}", flush=True)
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags,
        )
        current_child[0] = proc
        synced_url = ""
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.rstrip("\r\n")
            if line:
                print(f"[cloudflared] {line}", flush=True)
            url = extract_trycloudflare_url(line)
            if url and url != synced_url:
                synced_url = url
                webhook_url = f"{url}/line/webhook"
                _load_dotenv_if_present(BASE_DIR)
                token = os.getenv("LINE_CHANNEL_ACCESS_TOKEN", "").strip()
                _wait_local_webhook(host, webhook_port, timeout_s=15.0)
                # Wait for quick tunnel DNS propagation before hitting LINE's endpoint API.
                time.sleep(8.0)
                res = sync_line_webhook_endpoint(webhook_url, token)
                with _STATE_LOCK:
                    _TUNNEL_STATE.update(
                        {
                            "ok": bool(res.get("ok")),
                            "tunnel_url": url,
                            "webhook_endpoint": webhook_url,
                            "webhook_active": res.get("webhook_active"),
                            "verified": bool(res.get("verified")),
                            "last_error": str(res.get("error") or ""),
                            "updated_at_epoch": time.time(),
                        }
                    )
                    snapshot = dict(_TUNNEL_STATE)
                _persist_state(state_dir, snapshot)
                print(f"[LINE_TUNNEL] Sync result: {json.dumps(snapshot, ensure_ascii=False)}", flush=True)
                if res.get("ok"):
                    backoff = 5.0
            if stop_event.is_set():
                break
        proc.wait()
        current_child[0] = None
        if stop_event.is_set():
            break
        with _STATE_LOCK:
            _TUNNEL_STATE["ok"] = False
            _TUNNEL_STATE["last_error"] = f"cloudflared exited with code {proc.returncode}"
            _TUNNEL_STATE["updated_at_epoch"] = time.time()
            exit_snap = dict(_TUNNEL_STATE)
        _persist_state(state_dir, exit_snap)
        print(f"[LINE_TUNNEL] cloudflared exited ({proc.returncode}); restarting in {backoff:.0f}s", flush=True)
        stop_event.wait(backoff)
        backoff = min(60.0, backoff * 2.0)

    srv.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
