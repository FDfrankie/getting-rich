#!/usr/bin/env python3
"""
Antigravity Quant — Unified LINE Operations CLI (P275 SSOT)
=============================================================
Consolidates LINE biometrics reminder, 3x3 rich-menu provisioning, and
Cloudflare Quick Tunnel webhook synchronization into one canonical CLI:

  python -B scripts/line_ops_cli.py biometrics --check
  python -B scripts/line_ops_cli.py rich-menu
  python -B scripts/line_ops_cli.py tunnel
"""
from __future__ import annotations
import logging
_logger = logging.getLogger(__name__)

import argparse
import atexit
import json
import os
from pathlib import Path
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

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from data_persistence.env_loader import load_quant_dotenv
from quant_core.io_utils import atomic_write_json
from scripts.line_webhook_server import ExclusiveThreadingHTTPServer, _parse_port

_COL_W = (833, 834, 833)
_COL_X = (0, 833, 1667)
_ROW_H = (562, 562, 562)
_ROW_Y = (0, 562, 1124)

BUTTON_CELLS: list[tuple[int, int, tuple[int, int, int], str, str, str]] = [
    (0, 0, (46, 204, 113), "Persona 驗證", "Auto Poll / Reauth", "Persona 驗證"),
    (1, 0, (52, 152, 219), "即時狀態", "Live Status / Queue", "即時狀態"),
    (2, 0, (243, 156, 18), "收益報表", "BRAIN / Crypto PnL", "收益報表"),
    (0, 1, (26, 188, 156), "套用全部補包並重啟", "Apply All + Restart", "套用全部補包並重啟"),
    (1, 1, (99, 102, 241), "服務體檢", "4-Service Health", "服務體檢"),
    (2, 1, (155, 89, 182), "平滑重啟", "Safe Miner Restart", "平滑重啟"),
    (0, 2, (16, 185, 129), "任務清單", "OWNER_INBOX Queue", "任務清單"),
    (1, 2, (245, 158, 11), "領取通知", "Free Reply Inbox", "領取通知"),
    (2, 2, (56, 189, 248), "測試與推送", "Pytest + Git Push", "測試與推送"),
]

_P369_MENU_MARKER = "P369_APPLY_ALL_AND_RESTART_MENU"
RICH_MENU_SPEC = {
    "size": {"width": 2500, "height": 1686},
    "selected": True,
    "name": "QuantOps_P369",
    "chatBarText": "量化控制台",
    "areas": [
        {
            "bounds": {
                "x": _COL_X[col],
                "y": _ROW_Y[row],
                "width": _COL_W[col],
                "height": _ROW_H[row],
            },
            "action": {"type": "message", "text": send_text},
        }
        for col, row, _accent, _title, _sub, send_text in BUTTON_CELLS
    ],
}


def _load_rich_menu_fonts():
    from PIL import ImageFont

    for font_path in (
        r"C:\Windows\Fonts\msjhbd.ttc",
        r"C:\Windows\Fonts\msjh.ttc",
        r"C:\Windows\Fonts\kaiu.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(font_path).is_file():
            try:
                return ImageFont.truetype(font_path, 64), ImageFont.truetype(font_path, 36)
            except Exception:
                continue
    try:
        return ImageFont.load_default(size=56), ImageFont.load_default(size=32)
    except TypeError:
        default = ImageFont.load_default()
        return default, default


def render_rich_menu_png(out_path: Path) -> Path:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (2500, 1686), (14, 18, 28))
    draw = ImageDraw.Draw(img)
    title_font, sub_font = _load_rich_menu_fonts()
    for col, row, accent, title, sub, _send_text in BUTTON_CELLS:
        x0 = _COL_X[col] + 16
        y0 = _ROW_Y[row] + 14
        x1 = _COL_X[col] + _COL_W[col] - 16
        y1 = _ROW_Y[row] + _ROW_H[row] - 14
        draw.rounded_rectangle([x0, y0, x1, y1], radius=30, fill=(24, 31, 46), outline=(54, 67, 92), width=4)
        draw.rounded_rectangle([x0 + 28, y0 + 18, x1 - 28, y0 + 30], radius=6, fill=accent)
        cx = (x0 + x1) // 2
        cy = y0 + 175
        draw.ellipse([cx - 56, cy - 56, cx + 56, cy + 56], outline=accent, width=10)
        draw.ellipse([cx - 16, cy - 16, cx + 16, cy + 16], fill=accent)
        draw.text((cx, y0 + 320), title, fill=(243, 246, 251), font=title_font, anchor="mm")
        draw.text((cx, y0 + 408), sub, fill=(148, 163, 184), font=sub_font, anchor="mm")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")
    return out_path


def _rich_menu_api(
    url: str,
    token: str,
    *,
    method: str = "POST",
    data: bytes | None = None,
    content_type: str = "application/json",
) -> dict:
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Authorization": f"Bearer {token}", "Content-Type": content_type},
        method=method,
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        raw = r.read().decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip() else {"ok": True}


def run_rich_menu() -> int:
    load_quant_dotenv(BASE_DIR, override=False)
    token = os.getenv("LINE_CHANNEL_ACCESS_TOKEN", "").strip()
    if not token:
        print("ERROR: LINE_CHANNEL_ACCESS_TOKEN not set in .env", file=sys.stderr)
        return 1
    png_path = render_rich_menu_png(BASE_DIR / "_staging" / "rich_menu_p259.png")
    try:
        created = _rich_menu_api(
            "https://api.line.me/v2/bot/richmenu",
            token,
            data=json.dumps(RICH_MENU_SPEC, ensure_ascii=False).encode("utf-8"),
        )
        rm_id = created["richMenuId"]
        _rich_menu_api(
            f"https://api-data.line.me/v2/bot/richmenu/{rm_id}/content",
            token,
            data=png_path.read_bytes(),
            content_type="image/png",
        )
        _rich_menu_api(f"https://api.line.me/v2/bot/user/all/richmenu/{rm_id}", token, data=b"")
    finally:
        try:
            png_path.unlink(missing_ok=True)
        except OSError as _exc_l168:
            _logger.debug("Suppressed %s at line_ops_cli.py:168: %s", type(_exc_l168).__name__, _exc_l168)
    try:
        existing = _rich_menu_api("https://api.line.me/v2/bot/richmenu/list", token, method="GET").get("richmenus") or []
        for old_rm in existing:
            old_id = str(old_rm.get("richMenuId") or "")
            if old_id and old_id != rm_id and str(old_rm.get("name") or "").startswith("QuantOps_"):
                _rich_menu_api(f"https://api.line.me/v2/bot/richmenu/{old_id}", token, method="DELETE")
    except Exception as _srm_exc:
        _logger.debug("Suppressed %s at line_ops_cli.py:%d: %s", type(_srm_exc).__name__, 176, _srm_exc)
    print(json.dumps({"ok": True, "richMenuId": rm_id, "name": RICH_MENU_SPEC["name"]}, indent=2))
    return 0


def run_biometrics(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LINE 4h BRAIN Biometrics Mobile Login Reminder")
    parser.add_argument("--check", action="store_true", help="Check BRAIN auth state and send reminder if due")
    parser.add_argument("--test", action="store_true", help="Send a one-off test LINE message now")
    parser.add_argument("--force", action="store_true", help="Bypass quiet hours / cooldown / interval")
    parser.add_argument("--dry-run", action="store_true", help="Evaluate without sending HTTP request")
    args = parser.parse_args(argv)

    load_quant_dotenv(BASE_DIR, override=False)

    from notifications.line_notifier import (
        DEFAULT_BRAIN_LOGIN_URL,
        check_and_remind_brain_biometrics,
        send_line_push_message,
    )

    if args.test:
        msg = (
            "[Antigravity Quant] LINE 4小時 BRAIN 登入提醒測試成功！\n"
            f"手機登入捷徑：{DEFAULT_BRAIN_LOGIN_URL}"
        )
        res = {"dry_run": True, "message": msg} if args.dry_run else send_line_push_message(msg)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if (args.dry_run or res.get("ok")) else 1

    res = check_and_remind_brain_biometrics(force=bool(args.force), dry_run=bool(args.dry_run))
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


_TRYCLOUDFLARE_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
_PINGGY_URL_RE = re.compile(r"https://[a-zA-Z0-9.-]+\.(?:free\.pinggy\.net|pinggy-free\.link|pinggy\.link|pinggy\.net)")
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
    match = _TRYCLOUDFLARE_RE.search(str(text or ""))
    return match.group(0) if match else None


def extract_tunnel_url(text: str, provider: str = "cloudflared") -> str | None:
    if provider == "pinggy":
        match = _PINGGY_URL_RE.search(str(text or ""))
        if match:
            return match.group(0)
        return None
    return extract_trycloudflare_url(text)


def _ensure_tunnel_ssh_key(state_dir: Path) -> Path | None:
    state_dir.mkdir(parents=True, exist_ok=True)
    key_path = state_dir / "line_tunnel_ed25519"
    if key_path.is_file():
        return key_path
    ssh_keygen = shutil.which("ssh-keygen") or r"C:\Windows\System32\OpenSSH\ssh-keygen.exe"
    if not Path(ssh_keygen).is_file() and not shutil.which(str(ssh_keygen)):
        return None
    try:
        subprocess.run(
            [str(ssh_keygen), "-t", "ed25519", "-N", "", "-f", str(key_path), "-q"],
            check=True,
            capture_output=True,
            timeout=10,
        )
        return key_path if key_path.is_file() else None
    except Exception:
        return None


def _resolve_ssh_bin() -> str | None:
    found = shutil.which("ssh")
    if found:
        return found
    win_ssh = r"C:\Windows\System32\OpenSSH\ssh.exe"
    return win_ssh if Path(win_ssh).is_file() else None


def _check_public_dns_ready(tunnel_url: str, timeout_s: float = 5.0) -> bool:
    host = str(tunnel_url or "").strip().replace("https://", "").replace("http://", "").split("/", 1)[0]
    if not host:
        return False
    if not host.endswith(".trycloudflare.com"):
        return True
    req = urllib.request.Request(
        f"https://cloudflare-dns.com/dns-query?name={host}&type=A",
        headers={"Accept": "application/dns-json"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            return int(data.get("Status", 3)) == 0 and bool(data.get("Answer"))
    except Exception:
        return False


def _line_api(url: str, token: str, *, method: str = "GET", payload: dict | None = None) -> dict:
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Authorization": f"Bearer {token}"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=15) as resp:
        raw = resp.read().decode("utf-8", errors="replace").strip()
        return json.loads(raw) if raw else {"ok": True}


def _wait_local_webhook(
    host: str,
    port: int,
    timeout_s: float = 15.0,
    stop_event: threading.Event | None = None,
) -> bool:
    probe_host = "127.0.0.1" if str(host or "").strip() in ("", "0.0.0.0", "::") else str(host).strip()
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if stop_event is not None and stop_event.is_set():
            return False
        try:
            with urllib.request.urlopen(f"http://{probe_host}:{port}/health", timeout=2.0) as resp:
                if 200 <= int(getattr(resp, "status", 200)) < 300:
                    return True
        except Exception:
            if stop_event is not None:
                if stop_event.wait(1.0):
                    return False
            else:
                time.sleep(1.0)
    return False


def sync_line_webhook_endpoint(
    webhook_url: str,
    token: str,
    *,
    retries: int = 12,
    retry_delay: float = 5.0,
    api_fn=_line_api,
    stop_event: threading.Event | None = None,
) -> dict:
    if not token:
        return {"ok": False, "endpoint": webhook_url, "verified": False, "error": "missing LINE_CHANNEL_ACCESS_TOKEN"}
    last_err = ""
    for attempt in range(max(1, retries)):
        if attempt > 0:
            if stop_event is not None:
                if stop_event.wait(retry_delay):
                    return {"ok": False, "endpoint": webhook_url, "verified": False, "error": "stopped"}
            else:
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
        atomic_write_json(state_dir / "line_tunnel_state.json", payload, indent=2, ensure_ascii=False)
    except Exception as _srm_exc:
        _logger.debug("Suppressed %s at line_ops_cli.py:%d: %s", type(_srm_exc).__name__, 396, _srm_exc)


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
            if 200 <= status < 300:
                try:
                    parsed = json.loads(body) if body.strip() else {}
                    if isinstance(parsed, dict) and bool(parsed.get("ok")):
                        return True, ""
                except ValueError:
                    if '"ok":true' in body.lower().replace(" ", ""):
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
        except Exception as _srm_exc:
            _logger.debug("Suppressed %s at line_ops_cli.py:%d: %s", type(_srm_exc).__name__, 453, _srm_exc)


def run_tunnel() -> int:
    load_quant_dotenv(BASE_DIR, override=False)
    cf_bin = resolve_cloudflared_bin()
    ssh_bin = _resolve_ssh_bin()
    if not cf_bin and not ssh_bin:
        print("[LINE_TUNNEL] ERROR: neither cloudflared.exe nor ssh.exe found", file=sys.stderr, flush=True)
        return 1

    host = os.getenv("LINE_WEBHOOK_HOST", "127.0.0.1").strip() or "127.0.0.1"
    webhook_port = _parse_port(os.getenv("LINE_WEBHOOK_PORT"), default=8788)
    status_port = _parse_port(os.getenv("LINE_TUNNEL_STATUS_PORT"), default=8789)
    default_state_dir = r"C:\quant_envs\state" if os.name == "nt" else str(Path.home() / ".quant_envs" / "state")
    state_dir = Path((os.getenv("QUANT_LOCAL_STATE_DIR") or "").strip() or default_state_dir)
    pref_provider = (os.getenv("LINE_TUNNEL_PROVIDER") or "auto").strip().lower()

    def _probe_status_health(port_num: int) -> bool:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port_num}/health", timeout=1.5) as resp:
                return 200 <= int(getattr(resp, "status", 200)) < 300
        except Exception:
            return False

    def _bind_tunnel_status_with_retry(port_num: int, max_wait_s: float = 20.0):
        _p373_t = "P373_TUNNEL_FAST_SYNC_AND_BIND_RETRY"
        _ = _p373_t
        deadline = time.monotonic() + max_wait_s
        while True:
            try:
                return ExclusiveThreadingHTTPServer(("127.0.0.1", port_num), _TunnelHealthHandler)
            except OSError as exc:
                if _probe_status_health(port_num):
                    print(f"[LINE_TUNNEL] Status port 127.0.0.1:{port_num} already served by healthy tunnel ({exc}); exiting.", flush=True)
                    return None
                if time.monotonic() >= deadline:
                    raise exc
                time.sleep(1.0)

    try:
        srv = _bind_tunnel_status_with_retry(status_port, max_wait_s=20.0)
    except OSError as exc:
        print(f"[LINE_TUNNEL] Failed to bind status port 127.0.0.1:{status_port} after retry ({exc}).", file=sys.stderr, flush=True)
        return 1
    if srv is None:
        return 0

    threading.Thread(target=srv.serve_forever, daemon=True).start()

    stop_event = threading.Event()
    current_child: list[subprocess.Popen | None] = [None]

    def _cleanup(*_args) -> None:
        stop_event.set()
        _terminate_child(current_child[0])

    atexit.register(_cleanup)
    if threading.current_thread() is threading.main_thread():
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

    provider_state = {
        "provider": "pinggy" if (pref_provider == "pinggy" or not cf_bin) else "cloudflared",
        "cf_dns_fail_streak": 0,
        "cf_exit_fail_streak": 0,
        "pinggy_runs_since_cf_retry": 0,
        "force_switch": False,
    }

    spawn_epoch_box: list[float] = [0.0]

    def _public_liveness_loop() -> None:
        consec_fails = 0
        unverified_since = 0.0
        while True:
            with _STATE_LOCK:
                cur_ok_pre = bool(_TUNNEL_STATE.get("ok"))
            wait_sec = probe_interval if cur_ok_pre else 15.0
            if stop_event.wait(wait_sec):
                break
            child = current_child[0]
            if child is None or child.poll() is not None:
                consec_fails = 0
                continue
            with _STATE_LOCK:
                cur_url = str(_TUNNEL_STATE.get("tunnel_url") or "")
                cur_ok = bool(_TUNNEL_STATE.get("ok"))
                updated_ep = float(_TUNNEL_STATE.get("updated_at_epoch") or 0.0)
            if not cur_ok:
                if unverified_since <= 0.0:
                    unverified_since = spawn_epoch_box[0] if spawn_epoch_box[0] > 0 else time.time()
                age_s = time.time() - unverified_since
                if age_s >= 150.0:
                    print("[LINE_TUNNEL] Tunnel unverified >150s; recycling tunnel process...", flush=True)
                    _terminate_child(child)
                    consec_fails = 0
                    unverified_since = 0.0
                continue
            unverified_since = 0.0
            ok_pub, err_pub = _probe_public_health(cur_url, timeout_s=10.0)
            if ok_pub:
                consec_fails = 0
                continue
            consec_fails += 1
            print(f"[LINE_TUNNEL] Public probe failed ({consec_fails}/{max_probe_fails}): {err_pub}", flush=True)
            if consec_fails >= max_probe_fails:
                with _STATE_LOCK:
                    _TUNNEL_STATE["ok"] = False
                    _TUNNEL_STATE["verified"] = False
                    _TUNNEL_STATE["last_error"] = f"public_probe_failed: {err_pub}"
                    _TUNNEL_STATE["updated_at_epoch"] = time.time()
                    snap = dict(_TUNNEL_STATE)
                _persist_state(state_dir, snap)
                print("[LINE_TUNNEL] Recycling unresponsive tunnel...", flush=True)
                try:
                    from notifications.line_notifier import record_pending_line_notice
                    record_pending_line_notice(state_dir, f"LINE 隧道無回應已自動重啟 ({provider_state.get('provider', '?')})", category="tunnel_recycle")
                except Exception as _tn_exc:
                    print(f"[LINE_TUNNEL] pending notice skipped: {_tn_exc}", flush=True)
                _terminate_child(child)
                consec_fails = 0

    threading.Thread(target=_public_liveness_loop, daemon=True, name="line-tunnel-liveness").start()

    backoff = 5.0
    while not stop_event.is_set():
        cur_provider = provider_state["provider"]
        if cur_provider == "pinggy":
            key_path = _ensure_tunnel_ssh_key(state_dir)
            if not ssh_bin or not key_path:
                if cf_bin:
                    cur_provider = "cloudflared"
                    provider_state["provider"] = "cloudflared"
                else:
                    print("[LINE_TUNNEL] ERROR: Pinggy fallback requires ssh + ssh-keygen.", file=sys.stderr, flush=True)
                    break
        if cur_provider == "pinggy":
            cmd = [
                str(ssh_bin),
                "-T",
                "-i",
                str(key_path),
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=no",
                "-o",
                "ServerAliveInterval=30",
                "-o",
                "ServerAliveCountMax=3",
                "-p",
                "443",
                f"-R0:{host}:{webhook_port}",
                "a.pinggy.io",
            ]
        else:
            cmd = [str(cf_bin), "tunnel", "--no-autoupdate", "--url", f"http://{host}:{webhook_port}"]

        print(f"[LINE_TUNNEL] Starting ({cur_provider}): {' '.join(cmd)}", flush=True)
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags,
        )
        current_child[0] = proc
        spawn_epoch_box[0] = time.time()
        proc_stop = threading.Event()
        provider_state["force_switch"] = False
        synced_url = ""
        saw_cf_429 = False

        def _sync_worker(target_url: str, active_prov: str, proc_ref: subprocess.Popen, p_stop: threading.Event) -> None:
            webhook_url = f"{target_url}/line/webhook"
            with _STATE_LOCK:
                _TUNNEL_STATE.update(
                    {
                        "ok": False,
                        "provider": active_prov,
                        "tunnel_url": target_url,
                        "webhook_endpoint": webhook_url,
                        "verified": False,
                        "last_error": "waiting_for_dns_and_sync",
                        "updated_at_epoch": time.time(),
                    }
                )
                init_snap = dict(_TUNNEL_STATE)
            _persist_state(state_dir, init_snap)

            _wait_local_webhook(host, webhook_port, timeout_s=45.0, stop_event=p_stop)
            if p_stop.is_set() or stop_event.is_set():
                return

            if active_prov == "cloudflared":
                dns_ready = False
                dns_wait_deadline = time.monotonic() + 28.0
                if p_stop.wait(6.0):
                    return
                while time.monotonic() < dns_wait_deadline and not p_stop.is_set() and not stop_event.is_set():
                    if _check_public_dns_ready(target_url, timeout_s=5.0):
                        dns_ready = True
                        break
                    if p_stop.wait(5.0):
                        return
                if not dns_ready and pref_provider == "auto" and ssh_bin and not p_stop.is_set() and not stop_event.is_set():
                    print(
                        f"[LINE_TUNNEL] cloudflared DNS remained NXDOMAIN after 28s ({target_url}); switching to Pinggy HTTPS fallback...",
                        flush=True,
                    )
                    provider_state["cf_dns_fail_streak"] += 1
                    provider_state["provider"] = "pinggy"
                    provider_state["pinggy_runs_since_cf_retry"] = 0
                    provider_state["force_switch"] = True
                    with _STATE_LOCK:
                        _TUNNEL_STATE.update(
                            {
                                "ok": False,
                                "provider": active_prov,
                                "last_error": "trycloudflare_dns_nxdomain_switching_to_pinggy",
                                "updated_at_epoch": time.time(),
                            }
                        )
                        fail_snap = dict(_TUNNEL_STATE)
                    _persist_state(state_dir, fail_snap)
                    _terminate_child(proc_ref)
                    return
            else:
                if p_stop.wait(2.5):
                    return

            sync_fail_count = 0
            while not p_stop.is_set() and not stop_event.is_set() and proc_ref.poll() is None:
                load_quant_dotenv(BASE_DIR, override=True)
                tok = os.getenv("LINE_CHANNEL_ACCESS_TOKEN", "").strip()
                res = sync_line_webhook_endpoint(webhook_url, tok, retries=8, retry_delay=4.0, stop_event=p_stop)
                with _STATE_LOCK:
                    _TUNNEL_STATE.update(
                        {
                            "ok": bool(res.get("ok")),
                            "provider": active_prov,
                            "tunnel_url": target_url,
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
                    if active_prov == "cloudflared":
                        provider_state["cf_dns_fail_streak"] = 0
                    break
                sync_fail_count += 1
                if active_prov == "cloudflared" and sync_fail_count >= 2:
                    print("[LINE_TUNNEL] Sync failed; recycling cloudflared immediately...", flush=True)
                    _terminate_child(proc_ref)
                    break
                if p_stop.wait(20.0):
                    break

        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.rstrip("\r\n")
            if line:
                print(f"[{cur_provider}] {line}", flush=True)
            if cur_provider == "cloudflared" and ("status 429" in line.lower() or "429 too many requests" in line.lower()):
                saw_cf_429 = True
            url = extract_tunnel_url(line, cur_provider)
            if url and url != synced_url:
                synced_url = url
                threading.Thread(
                    target=_sync_worker,
                    args=(url, cur_provider, proc, proc_stop),
                    daemon=True,
                    name="line-tunnel-sync",
                ).start()
            if stop_event.is_set():
                break

        proc_stop.set()
        proc.wait()
        current_child[0] = None
        if stop_event.is_set():
            break

        if not provider_state["force_switch"]:
            with _STATE_LOCK:
                _TUNNEL_STATE["ok"] = False
                _TUNNEL_STATE["verified"] = False
                _TUNNEL_STATE["last_error"] = f"{cur_provider} exited with code {proc.returncode}"
                _TUNNEL_STATE["updated_at_epoch"] = time.time()
                exit_snap = dict(_TUNNEL_STATE)
            _persist_state(state_dir, exit_snap)
            print(f"[LINE_TUNNEL] {cur_provider} exited ({proc.returncode}); restarting in {backoff:.0f}s", flush=True)
            if cur_provider == "cloudflared" and pref_provider == "auto" and ssh_bin:
                provider_state["cf_exit_fail_streak"] += 1
                if saw_cf_429 or provider_state["cf_exit_fail_streak"] >= 2:
                    print("[LINE_TUNNEL] cloudflared provisioning blocked/429; switching immediately to Pinggy HTTPS fallback...", flush=True)
                    provider_state["provider"] = "pinggy"
                    provider_state["pinggy_runs_since_cf_retry"] = 0
                    backoff = 2.0
            elif cur_provider == "pinggy" and pref_provider == "auto" and cf_bin:
                provider_state["pinggy_runs_since_cf_retry"] += 1
                if provider_state["pinggy_runs_since_cf_retry"] >= 3:
                    provider_state["provider"] = "cloudflared"
                    provider_state["cf_exit_fail_streak"] = 0
                    provider_state["pinggy_runs_since_cf_retry"] = 0
            stop_event.wait(backoff)
            backoff = min(15.0, backoff * 2.0)
        else:
            backoff = 5.0

    srv.shutdown()
    return 0


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw or raw[0] not in ("biometrics", "rich-menu", "tunnel"):
        parser = argparse.ArgumentParser(description="Antigravity Quant Unified LINE Ops CLI")
        parser.add_argument("command", choices=("biometrics", "rich-menu", "tunnel"))
        parser.parse_args(raw)
        return 1
    sub, rest = raw[0], raw[1:]
    if sub == "biometrics":
        return run_biometrics(rest)
    if sub == "rich-menu":
        return run_rich_menu()
    return run_tunnel()


if __name__ == "__main__":
    raise SystemExit(main())
