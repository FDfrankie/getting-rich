"""
notifications/line_bot_handler.py (P139)
Two-way LINE Messaging API Webhook Handler with Interactive BRAIN Persona Re-Login & Ops Commands.

Required .env keys (local only):
    LINE_CHANNEL_ACCESS_TOKEN=...
    LINE_CHANNEL_SECRET=...
    LINE_USER_ID=U...
    BRAIN_EMAIL=...
    BRAIN_PASSWORD=...
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import math
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping

import requests

from notifications.line_v2 import (
    classify_command as _lv2_classify_command,
    format_quota_summary as _lv2_format_quota_summary,
    format_today_submissions_lines as _lv2_format_today_submissions_lines,
    resolve_regular_count as _lv2_resolve_regular_count,
)
from notifications.line_notifier import (
    DEFAULT_BRAIN_LOGIN_URL,
    TAIPEI_TZ,
    _load_json_safe,
    _write_json_atomic,
    get_line_push_health_banner,
    is_no_token_reply_only,
    pop_pending_line_notices,
    record_pending_line_notice,
    resolve_local_state_dir,
    send_line_push_message,
)

LINE_REPLY_ENDPOINT = "https://api.line.me/v2/bot/message/reply"
BRAIN_BASE_URL = "https://api.worldquantbrain.com"
_logger = logging.getLogger(__name__)
_PERSONA_POLL_LOCK = threading.Lock()
_PERSONA_POLL_ACTIVE = False
_PERSONA_POLL_GEN = 0
_P400_LINE_BOT_HANDLER_GUARD = True


def verify_line_signature(body_bytes: bytes, signature_b64: str, channel_secret: str | None = None) -> bool:
    """Verify X-Line-Signature using HMAC-SHA256."""
    if not isinstance(body_bytes, (bytes, bytearray)) or not isinstance(signature_b64, str):
        return False
    raw_secret = (
        channel_secret
        if channel_secret is not None
        else os.getenv("LINE_CHANNEL_SECRET", "")
    )
    secret = raw_secret.strip() if isinstance(raw_secret, str) else ""
    sig = signature_b64.strip()
    if not secret or not sig:
        return False
    digest = hmac.new(secret.encode("utf-8"), bytes(body_bytes), hashlib.sha256).digest()
    expected = base64.b64encode(digest).decode("ascii")
    return hmac.compare_digest(expected, sig)


def send_line_reply_message(
    reply_token: str,
    messages: list[str],
    *,
    channel_access_token: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Reply to a LINE webhook event using replyToken (free, does not count against monthly push quota)."""
    raw_token = (
        channel_access_token
        if channel_access_token is not None
        else os.getenv("LINE_CHANNEL_ACCESS_TOKEN", "")
    )
    _reply_guard = "P659_LINE_REPLY_HEADER_GUARD"
    _ = _reply_guard
    token = raw_token.strip() if isinstance(raw_token, str) else ""
    clean_reply_token = reply_token.strip() if isinstance(reply_token, str) else ""
    if not token or not clean_reply_token or any(c in token for c in ("\r", "\n")) or any(c in clean_reply_token for c in ("\r", "\n")):
        return {"ok": False, "skipped": True, "reason": "LINE_REPLY_NOT_CONFIGURED"}
    if messages is None:
        msg_seq: list[Any] = []
    elif isinstance(messages, str):
        msg_seq = [messages]
    else:
        try:
            msg_seq = list(messages)
        except TypeError:
            msg_seq = []
    msg_objs = [{"type": "text", "text": str(m).strip()[:4900]} for m in msg_seq[:5] if m is not None and str(m).strip()]
    if not msg_objs:
        return {"ok": False, "skipped": True, "reason": "EMPTY_MESSAGES"}

    body = json.dumps({"replyToken": clean_reply_token, "messages": msg_objs}, ensure_ascii=False, allow_nan=False).encode("utf-8")
    req = urllib.request.Request(
        LINE_REPLY_ENDPOINT,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
        method="POST",
    )
    if isinstance(timeout, bool):
        safe_timeout = 10.0
    else:
        try:
            t_val = float(timeout)
            safe_timeout = min(max(1.0, t_val), 30.0) if math.isfinite(t_val) else 10.0
        except (TypeError, ValueError, OverflowError):
            safe_timeout = 10.0
    try:
        with urllib.request.urlopen(req, timeout=safe_timeout) as resp:
            status = int(getattr(resp, "status", 200))
            return {"ok": 200 <= status < 300, "status_code": status}
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception as _srm_exc:
            _logger.debug("Suppressed %s at line_bot_handler.py:%d: %s", type(_srm_exc).__name__, 129, _srm_exc)
        return {"ok": False, "status_code": int(getattr(exc, "code", 0)), "error": err_body}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def _cookie_file_path(state_dir: Path) -> Path:
    raw = (os.getenv("BRAIN_COOKIE_FILE") or "").strip()
    return Path(raw) if raw else (state_dir / "brain_session_cookies.json")


def _auth_state_path(state_dir: Path) -> Path:
    raw = (os.getenv("QUANT_AUTH_STATE_PATH") or "").strip()
    return Path(raw) if raw else (state_dir / "brain_auth_state.json")


def _is_stale_persona_notice_item(item: Mapping[str, Any]) -> bool:
    cat = str(item.get("category") or "").strip().lower()
    txt = str(item.get("text") or "").lower()
    if cat in ("persona_fail", "persona_timeout", "biometrics_required", "persona_required", "persona_prompt"):
        return True
    return any(
        tok in txt
        for tok in (
            "[brain 生物辨識到期]",
            "[brain 4h 續期提醒]",
            "biometrics_required",
            "proactive_4h_ttl_pre_expiry",
            "請於 3 分鐘內完成 persona 驗證",
            "完成 persona 驗證",
        )
    )


def _clear_stale_persona_notices(state_dir: Path) -> None:
    try:
        np = state_dir / "line_pending_notices.json"
        if not np.exists():
            return
        cur = _load_json_safe(np)
        items = cur.get("notices") if isinstance(cur.get("notices"), list) else []
        kept = [x for x in items if isinstance(x, dict) and not _is_stale_persona_notice_item(x)]
        if len(kept) != len(items):
            _write_json_atomic(
                np,
                {
                    "notices": kept,
                    "updated_at_taipei": datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M:%S+08:00"),
                },
            )
    except Exception as _srm_exc:
        _logger.debug("Suppressed %s at line_bot_handler.py:%d: %s", type(_srm_exc).__name__, 171, _srm_exc)


def _persist_session_and_clear_biometrics(sess: requests.Session, state_dir: Path) -> None:
    cookies = {k: v for k, v in sess.cookies.items() if v}
    if cookies:
        _write_json_atomic(
            _cookie_file_path(state_dir),
            {"cookies": cookies, "saved_at_utc": datetime.now(timezone.utc).isoformat()},
        )
    auth_p = _auth_state_path(state_dir)
    st = _load_json_safe(auth_p)
    st["biometrics_required"] = False
    st["auth_429_blocked_until_utc"] = None
    st["last_signin_utc"] = datetime.now(timezone.utc).isoformat()
    st["updated_at_utc"] = st["last_signin_utc"]
    st["last_signin_epoch"] = 0.0
    st["signin_attempts_today"] = 0
    st["auth_attempts_today"] = 0
    st["last_auth_attempt_utc"] = None
    st["last_error"] = None
    st.pop("persona_url", None)
    st.pop("persona_requested_at_utc", None)
    st.pop("biometrics_set_at_utc", None)
    _write_json_atomic(auth_p, st)
    rem_p = state_dir / "line_biometrics_reminder_state.json"
    if rem_p.is_file():
        rem_st = _load_json_safe(rem_p)
        rem_st["reminded_for_current_expiry"] = False
        rem_st["updated_at_utc"] = st["updated_at_utc"]
        _write_json_atomic(rem_p, rem_st)
    _clear_stale_persona_notices(state_dir)


def request_brain_persona_challenge(
    *,
    email: str | None = None,
    password: str | None = None,
    state_dir: Path | None = None,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Trigger POST /authentication and extract Persona verification URL if 401 Location is returned."""
    em = (email if email is not None else os.getenv("BRAIN_EMAIL", "")).strip()
    pw = (password if password is not None else os.getenv("BRAIN_PASSWORD", "")).strip()
    if not em or not pw:
        return {"status": "ERROR", "error": "BRAIN_EMAIL 或 BRAIN_PASSWORD 未設定於 .env"}

    sdir = state_dir or resolve_local_state_dir()
    sess = session or requests.Session()
    try:
        r = sess.post(f"{BRAIN_BASE_URL}/authentication", auth=(em, pw), timeout=20.0)
    except Exception as exc:
        return {"status": "ERROR", "error": f"連線 BRAIN 失敗: {exc}"}

    if r.status_code in (200, 201):
        _persist_session_and_clear_biometrics(sess, sdir)
        return {"status": "ALREADY_AUTHENTICATED", "session": sess}

    loc = str(r.headers.get("Location") or "").strip()
    if not loc:
        try:
            j = r.json()
            loc = str(j.get("personaUrl") or j.get("location") or "").strip()
        except Exception as _srm_exc:
            _logger.debug("Suppressed %s at line_bot_handler.py:%d: %s", type(_srm_exc).__name__, 222, _srm_exc)
    if loc and loc.startswith("/"):
        loc = f"{BRAIN_BASE_URL}{loc}"

    if r.status_code == 401 and "persona" in loc.lower():
        now_iso = datetime.now(timezone.utc).isoformat()
        auth_p = _auth_state_path(sdir)
        st = _load_json_safe(auth_p)
        st["biometrics_required"] = True
        st["persona_url"] = loc
        st["persona_requested_at_utc"] = now_iso
        st["updated_at_utc"] = now_iso
        _write_json_atomic(auth_p, st)
        _clear_stale_persona_notices(sdir)
        rem_p = sdir / "line_biometrics_reminder_state.json"
        rem_st = _load_json_safe(rem_p)
        rem_st["reminded_for_current_expiry"] = True
        rem_st["last_trigger_reason"] = "USER_REQUESTED_PERSONA"
        rem_st["last_sent_utc"] = now_iso
        _write_json_atomic(rem_p, rem_st)
        return {"status": "PERSONA_REQUIRED", "persona_url": loc, "session": sess}

    return {
        "status": "FAILED",
        "http_status": r.status_code,
        "error": (r.text or "")[:240],
    }


def _is_auth_cooldown_active(state_dir: Path) -> str | None:
    """Return formatted Taipei cooldown end time ONLY for real HTTP 429 rate-limit blocks (not Persona biometrics)."""
    auth = _load_json_safe(_auth_state_path(state_dir))
    if bool(auth.get("biometrics_required", False)):
        err_low = str(auth.get("last_error") or "").lower()
        if "429" not in err_low and "exceeded" not in err_low:
            return None
    raw = str(auth.get("auth_429_blocked_until_utc") or "").strip()
    if not raw:
        return None
    try:
        iso = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        if dt > datetime.now(timezone.utc):
            return dt.astimezone(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M UTC+8")
    except Exception:
        return None
    return None


def _is_process_running(pattern: str) -> bool:
    if os.name != "nt":
        return False
    try:
        out = subprocess.run(
            [
                "powershell", "-NoProfile", "-Command",
                "(Get-CimInstance Win32_Process -Filter \"Name='python.exe' OR Name='pythonw.exe'\" | "
                f"Where-Object {{ $_.CommandLine -match '{pattern}' }} | Measure-Object).Count",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        return int((out.stdout or "0").strip() or "0") > 0
    except Exception:
        return False


def _is_brain_miner_running() -> bool:
    """True if a headless_brain_miner.py process is alive (it hot-reloads fresh cookies by itself)."""
    return _is_process_running("headless_brain_miner")


def restart_brain_miner_runner(*, force_restart: bool = False) -> bool:
    """Ensure Quant_BrainMiner is running cleanly; only stops existing miner when force_restart=True."""
    if os.name == "nt":
        try:
            running = _is_brain_miner_running()
            if running and not force_restart:
                return True
            if running and force_restart:
                subprocess.run(
                    [
                        "powershell", "-NoProfile", "-Command",
                        "Get-CimInstance Win32_Process -Filter \"Name='python.exe' OR Name='pythonw.exe'\" | "
                        "Where-Object { $_.CommandLine -match 'headless_brain_miner' } | "
                        "ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }",
                    ],
                    capture_output=True,
                    timeout=15,
                )
                time.sleep(1.0)
            subprocess.run(
                ["schtasks", "/Run", "/TN", "Quant_BrainMiner"],
                capture_output=True,
                timeout=10,
            )
            return True
        except Exception:
            return False
    return False


def push_restart_complete_notice(
    root: Path,
    *,
    include_crypto: bool = False,
    pusher=send_line_push_message,
    health_url: str | None = None,
    max_checks: int = 3,
    sleep_fn=time.sleep,
) -> dict[str, Any]:
    """Verify local webhook health after smooth restart and push a LINE completion report."""
    try:
        from data_persistence.env_loader import load_quant_dotenv
        load_quant_dotenv(root, override=False)
    except Exception as _srm_exc:
        _logger.debug("Suppressed %s at line_bot_handler.py:%d: %s", type(_srm_exc).__name__, 341, _srm_exc)

    _restart_guard = "P659_LINE_RESTART_NOTICE_GUARD"
    _ = _restart_guard
    raw_port = (os.getenv("LINE_WEBHOOK_PORT") or "8788").strip()
    try:
        port_num = int(raw_port)
        port = str(port_num) if 1 <= port_num <= 65535 else "8788"
    except ValueError:
        port = "8788"
    try:
        checks = max(1, min(int(max_checks), 20))
    except (TypeError, ValueError):
        checks = 3
    url = health_url or f"http://127.0.0.1:{port}/health"
    webhook_ok = False
    for idx in range(checks):
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                if 200 <= int(getattr(resp, "status", 0)) < 300:
                    webhook_ok = True
                    break
        except Exception as _srm_exc:
            _logger.debug("Suppressed %s at line_bot_handler.py:%d: %s", type(_srm_exc).__name__, 354, _srm_exc)
        if idx + 1 < checks:
            sleep_fn(2.0)

    head_patch = ""
    try:
        reg_p = Path(root) / "PATCH_REGISTRY.json"
        if reg_p.is_file():
            reg = json.loads(reg_p.read_text(encoding="utf-8"))
            if isinstance(reg, dict):
                head_patch = str(reg.get("head_applied_patch") or "").strip()
    except Exception as _srm_exc:
        _logger.debug("Suppressed %s at line_bot_handler.py:%d: %s", type(_srm_exc).__name__, 365, _srm_exc)

    target_label = (
        "Quant_BrainMiner + LINE Webhook + CryptoBot"
        if include_crypto
        else "Quant_BrainMiner + LINE Webhook"
    )
    ver_part = f"｜版本 {head_patch}" if head_patch else ""
    if webhook_ok:
        msg = f"✅ 平滑重啟完成（{target_label}{ver_part}｜Webhook 正常），新補包已全部載入。"
    else:
        msg = f"⚠️ 平滑重啟已執行完畢（{target_label}{ver_part}｜Webhook 啟動中），請稍候幾秒。"
    if pusher is not None:
        try:
            res = pusher(msg)
        except Exception as _push_exc:
            res = {"ok": False, "error": str(_push_exc)[:200]}
    else:
        res = {"ok": False, "skipped": True}
    if not isinstance(res, dict) or not res.get("ok"):
        record_pending_line_notice(resolve_local_state_dir(), msg, category="restart")
    return {"ok": True, "webhook_ok": webhook_ok, "head_patch": head_patch, "message": msg, "push": res}


def schedule_detached_full_restart(root: Path, *, include_crypto: bool = False, _os_name: str | None = None) -> bool:
    """Detached Windows smooth restart for Quant_BrainMiner + line_webhook_server (+ optional CryptoBot) with LINE completion report."""
    if (_os_name or os.name) != "nt":
        return False
    try:
        import sys
        root_abs = os.path.abspath(str(root))
        wd_ps1 = os.path.join(root_abs, "scripts", "watchdog_check.ps1").replace("'", "''")
        py_exe = os.path.abspath(sys.executable).replace("'", "''")
        inc_py = "True" if include_crypto else "False"
        pat = (
            r"headless_brain_miner\.py|line_webhook_server\.py|headless_crypto_bot\.py"
            if include_crypto
            else r"headless_brain_miner\.py|line_webhook_server\.py"
        )
        notify_py = (
            "import os, sys; from pathlib import Path; "
            "r = Path(os.getcwd()); sys.path.insert(0, str(r)); "
            "from notifications.line_bot_handler import push_restart_complete_notice; "
            f"push_restart_complete_notice(r, include_crypto={inc_py})"
        )
        self_pid = os.getpid()
        _p364_h = "P364_UNREAD_NOTICE_AND_PID_RESTART"
        _ = _p364_h
        _p419_tag = "P419_CRYPTO_RESTART_FLAG"
        _ = _p419_tag
        if include_crypto:
            from quant_core.io_utils import atomic_replace_with_retry
            _flag_payload = json.dumps({"requested_at_epoch": time.time(), "source": "schedule_detached_full_restart"})
            for _flag_p in (resolve_local_state_dir() / "crypto_restart_request.flag", Path(root_abs) / "data_persistence" / "crypto_restart_request.flag"):
                try:
                    _flag_p.parent.mkdir(parents=True, exist_ok=True)
                    _flag_tmp = _flag_p.with_suffix(f".{os.getpid()}.tmp")
                    _flag_tmp.write_bytes(_flag_payload.encode("utf-8"))
                    atomic_replace_with_retry(_flag_tmp, _flag_p)
                except Exception as _srm_exc:
                    _logger.debug("Suppressed %s at line_bot_handler.py:%d: %s", type(_srm_exc).__name__, 437, _srm_exc)
        ps_cmd = (
            "Start-Sleep -Seconds 2; "
            "Get-CimInstance Win32_Process | "
            f"Where-Object {{ $_.Name -like 'python*' -and $_.CommandLine -match '{pat}' }} | "
            "ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }; "
            f"Stop-Process -Id {self_pid} -Force -ErrorAction SilentlyContinue; "
            "Start-Sleep -Seconds 2; "
            f"powershell -NoProfile -ExecutionPolicy Bypass -File '{wd_ps1}'; "
            "Start-Sleep -Seconds 2; "
            f"& '{py_exe}' -B -c \"{notify_py}\""
        )
        subprocess.Popen(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_cmd],
            cwd=root_abs,
            creationflags=0x00000008 | 0x00000200,
            close_fds=True,
        )
        return True
    except Exception:
        return False


def try_claim_pending_persona_from_state(
    state_dir: Path,
    *,
    session: requests.Session | None = None,
    restarter=restart_brain_miner_runner,
    timeout: float = 6.0,
) -> dict[str, Any] | None:
    """Attempt one immediate POST to stored persona_url if biometrics verification is still pending."""
    global _PERSONA_POLL_ACTIVE, _PERSONA_POLL_GEN
    auth = _load_json_safe(_auth_state_path(state_dir))
    if not bool(auth.get("biometrics_required", False)):
        return None
    purl = str(auth.get("persona_url") or "").strip()
    if not purl.startswith("https://") or "persona" not in purl.lower():
        return None
    sess = session or requests.Session()
    try:
        r = sess.post(purl, timeout=timeout)
    except Exception as exc:
        return {"ok": False, "expired": False, "status_code": 0, "error": str(exc)}
    code = int(getattr(r, "status_code", 0) or 0)
    if code in (200, 201):
        _persist_session_and_clear_biometrics(sess, state_dir)
        with _PERSONA_POLL_LOCK:
            _PERSONA_POLL_GEN += 1
            _PERSONA_POLL_ACTIVE = False
        restarted = bool(restarter())
        tail = "Quant_BrainMiner 已自動繼續執行。" if restarted else "新 Session 已存檔，看門狗將自動拉起 Miner。"
        return {"ok": True, "status_code": code, "restarted": restarted, "message": f"✅ Persona 驗證成功！新 Session 已生效，{tail}"}
    if code in (404, 410):
        return {"ok": False, "expired": True, "status_code": code}
    return {"ok": False, "expired": False, "status_code": code}


def poll_and_complete_persona(
    *,
    persona_url: str,
    session: requests.Session,
    state_dir: Path | None = None,
    max_wait_seconds: int = 300,
    poll_interval_seconds: int = 8,
    initial_delay_seconds: int = 20,
    pusher=send_line_push_message,
    restarter=restart_brain_miner_runner,
    sleep_fn=time.sleep,
    notify_push: bool = True,
    cancel_check=None,
) -> dict[str, Any]:
    """Poll POST <persona_url> until user finishes phone verification, then save cookies & restart runner."""
    sdir = state_dir or resolve_local_state_dir()
    if initial_delay_seconds > 0:
        sleep_fn(initial_delay_seconds)

    elapsed = initial_delay_seconds
    last_http_status = 0
    while elapsed <= max_wait_seconds:
        if callable(cancel_check) and cancel_check():
            return {"ok": False, "reason": "SUPERSEDED"}
        try:
            r = session.post(persona_url, timeout=20.0)
            if callable(cancel_check) and cancel_check():
                return {"ok": False, "reason": "SUPERSEDED"}
            code = int(getattr(r, "status_code", 0) or 0)
            print(f"[PERSONA_POLL] status={code} elapsed={elapsed}s", flush=True)
            if code in (200, 201):
                _persist_session_and_clear_biometrics(session, sdir)
                restarted = bool(restarter())
                tail = "Quant_BrainMiner 已自動繼續執行。" if restarted else "新 Session 已存檔，看門狗將自動拉起 Miner。"
                ok_msg = f"✅ Persona 驗證成功！新 Session 已生效，{tail}"
                res_p = pusher(ok_msg) if (notify_push and pusher is not None) else {"ok": False, "skipped": True}
                if notify_push and (not isinstance(res_p, dict) or not res_p.get("ok")):
                    record_pending_line_notice(sdir, ok_msg, category="persona_ok")
                return {"ok": True, "restarted": restarted}
            if code in (404, 410):
                fail_msg = f"❌ Persona 驗證失敗或連結已失效 (HTTP {code})，請點選「Persona 驗證」重新取得連結。"
                res_p = pusher(fail_msg) if (notify_push and pusher is not None) else {"ok": False, "skipped": True}
                if notify_push and (not isinstance(res_p, dict) or not res_p.get("ok")):
                    record_pending_line_notice(sdir, fail_msg, category="persona_fail")
                return {"ok": False, "reason": f"HTTP_{code}"}
            if code in (400, 403):
                last_http_status = code
        except Exception as _srm_exc:
            _logger.debug("Suppressed %s at line_bot_handler.py:%d: %s", type(_srm_exc).__name__, 521, _srm_exc)
        if elapsed + poll_interval_seconds > max_wait_seconds:
            break
        sleep_fn(poll_interval_seconds)
        elapsed += poll_interval_seconds

    if callable(cancel_check) and cancel_check():
        return {"ok": False, "reason": "SUPERSEDED"}

    if last_http_status in (400, 403):
        fail_msg = f"❌ Persona 驗證失敗或連結已失效 (HTTP {last_http_status})，請點選「Persona 驗證」重新取得連結。"
        res_p = pusher(fail_msg) if (notify_push and pusher is not None) else {"ok": False, "skipped": True}
        if notify_push and (not isinstance(res_p, dict) or not res_p.get("ok")):
            record_pending_line_notice(sdir, fail_msg, category="persona_fail")
        return {"ok": False, "reason": f"HTTP_{last_http_status}"}

    to_msg = "⏱️ Persona 驗證逾時（超過 5 分鐘尚未完成），請點選「Persona 驗證」重新取得連結。"
    res_p = pusher(to_msg) if (notify_push and pusher is not None) else {"ok": False, "skipped": True}
    if notify_push and (not isinstance(res_p, dict) or not res_p.get("ok")):
        record_pending_line_notice(sdir, to_msg, category="persona_timeout")
    return {"ok": False, "reason": "TIMEOUT"}


def _format_last_signin(auth: dict[str, Any]) -> str:
    raw_utc = str(auth.get("last_signin_utc") or "").strip()
    if raw_utc:
        try:
            iso = raw_utc[:-1] + "+00:00" if raw_utc.endswith("Z") else raw_utc
            dt = datetime.fromisoformat(iso)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M UTC+8")
        except Exception:
            return raw_utc[:19]
    try:
        ep = float(auth.get("last_signin_epoch") or 0.0)
        if ep > 0.0:
            return datetime.fromtimestamp(ep, tz=TAIPEI_TZ).strftime("%Y-%m-%d %H:%M UTC+8")
    except (TypeError, ValueError, OSError) as _exc_l574:
        _logger.debug("Suppressed %s at line_bot_handler.py:574: %s", type(_exc_l574).__name__, _exc_l574)
    attempt = str(auth.get("last_auth_attempt_utc") or "").strip()
    return attempt[:19] if attempt else "未知"


BRAIN_PAYMENT_CACHE_TTL_SEC = 900.0
BRAIN_PAYMENT_EMPTY_CACHE_TTL_SEC = 60.0


def _coerce_money_float(val: Any) -> float | None:
    """Safely coerce numeric or formatted currency strings ('$1.26', '1,234.50 USD') to float."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if (f == f and abs(f) < 1e12) else None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        cleaned = re.sub(r"[^0-9.+\-eE]", "", s)
        if not cleaned or cleaned in ("+", "-", ".", "+.", "-."):
            return None
        try:
            f = float(cleaned)
            return f if (f == f and abs(f) < 1e12) else None
        except (TypeError, ValueError):
            return None
    return None


def _parse_brain_activity_payment(payload: Any) -> dict[str, Any]:
    """Parse WorldQuant BRAIN /users/self/activities/{base-payment,other-payment} payload defensively."""
    out: dict[str, Any] = {
        "total": None,
        "currency": "USD",
        "latest_amount": None,
        "latest_date": "",
        "mtd_total": None,
        "record_count": 0,
        "raw_keys": [],
    }
    if payload is None:
        return out

    if isinstance(payload, list):
        payload = {"records": payload}
    if not isinstance(payload, dict):
        return out

    out["raw_keys"] = sorted(str(k) for k in payload.keys())[:12]
    cur = str(payload.get("currency") or "USD").strip().upper() or "USD"
    out["currency"] = cur

    containers: list[dict[str, Any]] = [payload]
    for nk in ("current", "previous", "summary", "data", "payment", "payments", "basePayment", "otherPayment"):
        sub = payload.get(nk)
        if isinstance(sub, dict):
            containers.append(sub)
            if not out["currency"] and sub.get("currency"):
                out["currency"] = str(sub.get("currency")).strip().upper()

    total_keys = (
        "total", "sum", "amount", "value", "totalPayment", "total_payment",
        "basePayment", "base_payment", "otherPayment", "other_payment",
        "totalEarnings", "total_earnings", "totalUsd", "total_usd", "payout", "net", "gross",
    )
    nested_totals: list[float] = []
    for idx_c, cdict in enumerate(containers):
        for tk in total_keys:
            if tk in cdict:
                fv = _coerce_money_float(cdict.get(tk))
                if fv is not None:
                    if idx_c == 0 and out["total"] is None:
                        out["total"] = round(fv, 4)
                    elif idx_c > 0:
                        nested_totals.append(fv)
                    break

    all_records: list[tuple[dict[str, Any], Any]] = []
    for cdict in containers:
        schema = cdict.get("schema") if isinstance(cdict.get("schema"), dict) else payload.get("schema")
        for rk in ("records", "results", "items", "payments", "entries", "rows", "history", "data"):
            recs = cdict.get(rk)
            if isinstance(recs, list) and recs:
                for r in recs:
                    all_records.append((schema if isinstance(schema, dict) else {}, r))
                break

    parsed_rows: list[tuple[str, float]] = []
    seen_rows: set[tuple[str, float]] = set()
    dict_amt_keys = (
        "amount", "payment", "basePayment", "base_payment", "otherPayment", "other_payment",
        "value", "payout", "total", "usd", "fee", "earnings", "reward", "bonus", "net", "gross",
    )
    dict_date_keys = ("date", "end", "start", "period", "created", "updated", "timestamp", "day", "month")

    for schema, rec in all_records:
        date_idx, amt_idx = 0, -1
        if isinstance(schema, dict) and isinstance(schema.get("properties"), list):
            for idx, prop in enumerate(schema["properties"]):
                if not isinstance(prop, dict):
                    continue
                pname = f"{prop.get('name', '')} {prop.get('title', '')}".lower()
                if any(w in pname for w in ("date", "period", "time", "day", "month")):
                    date_idx = idx
                elif any(w in pname for w in ("amount", "payment", "base", "other", "value", "usd", "payout", "earning", "fee", "reward", "bonus", "total")):
                    amt_idx = idx

        if isinstance(rec, (list, tuple)) and len(rec) >= 2:
            d_str = str(rec[date_idx] if 0 <= date_idx < len(rec) else rec[0] or "").strip()[:10]
            fv = None
            if 0 <= amt_idx < len(rec):
                fv = _coerce_money_float(rec[amt_idx])
            if fv is None:
                for j in range(len(rec) - 1, -1, -1):
                    if j == date_idx:
                        continue
                    cand = _coerce_money_float(rec[j])
                    if cand is not None:
                        fv = cand
                        break
            if fv is not None:
                key = (d_str, round(fv, 6))
                if key not in seen_rows:
                    seen_rows.add(key)
                    parsed_rows.append((d_str, fv))
        elif isinstance(rec, dict):
            d_str = ""
            for dk in dict_date_keys:
                if rec.get(dk):
                    d_str = str(rec.get(dk)).strip()[:10]
                    break
            fv = None
            for ak in dict_amt_keys:
                if rec.get(ak) is not None:
                    fv = _coerce_money_float(rec.get(ak))
                    if fv is not None:
                        break
            if fv is None:
                for k_rec, v_rec in rec.items():
                    if str(k_rec).lower() in ("id", "count", "rank", "level", "year", "month", "day"):
                        continue
                    cand = _coerce_money_float(v_rec)
                    if cand is not None:
                        fv = cand
                        break
            if fv is not None:
                key = (d_str, round(fv, 6))
                if key not in seen_rows:
                    seen_rows.add(key)
                    parsed_rows.append((d_str, fv))

    out["record_count"] = len(parsed_rows)
    if parsed_rows:
        parsed_rows.sort(key=lambda x: x[0])
        summed = round(sum(v for _, v in parsed_rows), 2)
        if out["total"] is None or (out["total"] == 0.0 and summed > 0.0):
            out["total"] = summed
        out["latest_date"], out["latest_amount"] = parsed_rows[-1]
        ym_now = datetime.now(TAIPEI_TZ).strftime("%Y-%m")
        mtd_vals = [v for d, v in parsed_rows if d.startswith(ym_now)]
        if mtd_vals:
            out["mtd_total"] = round(sum(mtd_vals), 2)
    elif out["total"] is None and nested_totals:
        out["total"] = round(sum(nested_totals), 2)
    return out


def _load_brain_cookies_into_session(state_dir: Path) -> requests.Session | None:
    """Load persisted WorldQuant BRAIN session cookies without triggering POST /authentication."""
    ck_path = _cookie_file_path(state_dir)
    if not ck_path.exists():
        return None
    raw = _load_json_safe(ck_path)
    if not raw:
        return None
    sess = requests.Session()
    cookies_obj = raw.get("cookies", raw) if isinstance(raw, dict) else raw
    loaded = 0
    _meta_keys = {"saved_at_utc", "updated_at_utc", "expires_at", "email", "username"}
    if isinstance(cookies_obj, dict):
        for k, v in cookies_obj.items():
            if str(k) in _meta_keys:
                continue
            if isinstance(v, str) and v:
                sess.cookies.set(str(k), v, domain=".worldquantbrain.com")
                loaded += 1
    elif isinstance(cookies_obj, list):
        for item in cookies_obj:
            if isinstance(item, dict) and item.get("name") and item.get("value") is not None:
                sess.cookies.set(
                    str(item["name"]),
                    str(item["value"]),
                    domain=str(item.get("domain") or ".worldquantbrain.com"),
                )
                loaded += 1
    return sess if loaded > 0 else None


_TEL_REFRESH_LOCK = threading.Lock()
_TEL_REFRESH_INFLIGHT = False


def _launch_bg_account_telemetry_refresh(root: Path, state_dir: Path, session: Any) -> bool:
    global _TEL_REFRESH_INFLIGHT
    from worldquant_brain.account_telemetry import refresh_brain_account_telemetry

    with _TEL_REFRESH_LOCK:
        if _TEL_REFRESH_INFLIGHT:
            return False
        _TEL_REFRESH_INFLIGHT = True

    def _run() -> None:
        global _TEL_REFRESH_INFLIGHT
        try:
            refresh_brain_account_telemetry(
                root=root,
                state_dir=state_dir,
                session=session,
                allow_network=True,
            )
        except Exception as exc:
            _logger.debug("bg account telemetry refresh failed: %s", exc)
        finally:
            with _TEL_REFRESH_LOCK:
                _TEL_REFRESH_INFLIGHT = False

    threading.Thread(target=_run, daemon=True, name="line-status-tel-refresh").start()
    return True


def fetch_brain_earnings_summary(
    state_dir: Path | None = None,
    *,
    allow_network: bool = True,
    ttl_sec: float = BRAIN_PAYMENT_CACHE_TTL_SEC,
) -> dict[str, Any]:
    """Return cached or live WorldQuant BRAIN Consultant earnings summary (base + other payments)."""
    sdir = state_dir or resolve_local_state_dir()
    cache_path = sdir / "brain_payment_cache.json"
    cached = _load_json_safe(cache_path) if cache_path.exists() else {}
    now_ts = time.time()
    cached_rec_cnt = int(cached.get("base_record_count", 0) or 0) + int(cached.get("other_record_count", 0) or 0)
    eff_ttl = float(ttl_sec) if (cached_rec_cnt > 0 or float(cached.get("total_usd", 0.0) or 0.0) > 0.0) else min(float(ttl_sec), BRAIN_PAYMENT_EMPTY_CACHE_TTL_SEC)
    if cached and cached.get("ok") and (now_ts - float(cached.get("fetched_ts", 0.0) or 0.0)) < eff_ttl:
        out = dict(cached)
        out["from_cache"] = True
        return out
    if not allow_network:
        if cached:
            out = dict(cached)
            out["from_cache"] = True
            out["stale"] = True
            return out
        return {"ok": False, "error": "no_cache"}

    sess = _load_brain_cookies_into_session(sdir)
    if sess is None:
        if cached:
            out = dict(cached)
            out["from_cache"] = True
            out["stale"] = True
            return out
        return {"ok": False, "error": "no_cookies"}

    try:
        r_base = sess.get(f"{BRAIN_BASE_URL}/users/self/activities/base-payment", timeout=3.5)
        r_other = sess.get(f"{BRAIN_BASE_URL}/users/self/activities/other-payment", timeout=3.5)
        base_ok = (r_base.status_code == 200 and bool(r_base.content))
        other_ok = (r_other.status_code == 200 and bool(r_other.content))
        http_diag = f"HTTP {r_base.status_code}/{r_other.status_code}"
        if not base_ok and not other_ok:
            if cached:
                out = dict(cached)
                out["from_cache"] = True
                out["stale"] = True
                return out
            return {"ok": False, "error": http_diag}

        raw_base = r_base.json() if base_ok else {}
        raw_other = r_other.json() if other_ok else {}
        p_base = _parse_brain_activity_payment(raw_base)
        p_other = _parse_brain_activity_payment(raw_other)
        base_tot = float(p_base["total"]) if p_base["total"] is not None else 0.0
        other_tot = float(p_other["total"]) if p_other["total"] is not None else 0.0

        summary_keys: list[str] = []
        if base_tot == 0.0 and other_tot == 0.0:
            try:
                r_sum = sess.get(f"{BRAIN_BASE_URL}/users/self/consultant/summary", timeout=3.5)
                if r_sum.status_code == 200 and r_sum.content:
                    j_sum = r_sum.json()
                    if isinstance(j_sum, dict):
                        summary_keys = sorted(str(k) for k in j_sum.keys())[:12]
                        for bk in ("basePayment", "base_payment", "baseTotal", "base_total"):
                            fv = _coerce_money_float(j_sum.get(bk))
                            if fv is not None and fv > 0.0:
                                base_tot = round(fv, 2)
                                break
                        for ok_k in ("otherPayment", "other_payment", "otherTotal", "other_total", "bonus"):
                            fv = _coerce_money_float(j_sum.get(ok_k))
                            if fv is not None and fv > 0.0:
                                other_tot = round(fv, 2)
                                break
                        if base_tot == 0.0 and other_tot == 0.0:
                            p_sum = _parse_brain_activity_payment(j_sum)
                            if p_sum.get("total") and float(p_sum["total"]) > 0.0:
                                base_tot = round(float(p_sum["total"]), 2)
            except Exception as _srm_exc:
                _logger.debug("Suppressed %s at line_bot_handler.py:%d: %s", type(_srm_exc).__name__, 838, _srm_exc)

        summary = {
            "ok": True,
            "fetched_ts": now_ts,
            "fetched_at_taipei": datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M"),
            "currency": p_base.get("currency") or p_other.get("currency") or "USD",
            "total_usd": round(base_tot + other_tot, 2),
            "base_total": round(base_tot, 2),
            "other_total": round(other_tot, 2),
            "latest_base_amount": p_base.get("latest_amount"),
            "latest_base_date": p_base.get("latest_date") or "",
            "mtd_base": p_base.get("mtd_total"),
            "base_record_count": int(p_base.get("record_count", 0) or 0),
            "other_record_count": int(p_other.get("record_count", 0) or 0),
            "raw_base_keys": p_base.get("raw_keys") or [],
            "raw_other_keys": p_other.get("raw_keys") or [],
            "summary_keys": summary_keys,
            "http_status": http_diag,
            "from_cache": False,
            "stale": False,
        }
        try:
            _write_json_atomic(cache_path, summary)
        except Exception as _srm_exc:
            _logger.debug("Suppressed %s at line_bot_handler.py:%d: %s", type(_srm_exc).__name__, 863, _srm_exc)
        return summary
    except Exception as exc:
        if cached:
            out = dict(cached)
            out["from_cache"] = True
            out["stale"] = True
            return out
        return {"ok": False, "error": str(exc)[:120]}
    finally:
        try:
            sess.close()
        except Exception as _srm_exc:
            _logger.debug("Suppressed %s at line_bot_handler.py:%d: %s", type(_srm_exc).__name__, 876, _srm_exc)


def _format_brain_earnings_lines(earnings: dict[str, Any]) -> list[str]:
    if not earnings or not earnings.get("ok"):
        err = str((earnings or {}).get("error") or "Session待更新")
        return [f"• BRAIN 收益：暫無法讀取（{err}）"]
    cur = str(earnings.get("currency") or "USD")
    tot = float(earnings.get("total_usd") or 0.0)
    base_t = float(earnings.get("base_total") or 0.0)
    other_t = float(earnings.get("other_total") or 0.0)
    rec_cnt = int(earnings.get("base_record_count", 0) or 0) + int(earnings.get("other_record_count", 0) or 0)
    tag = " [快取]" if earnings.get("stale") else ""
    if tot == 0.0 and rec_cnt == 0:
        bkeys = ",".join((earnings.get("raw_base_keys") or [])[:4]) or "empty"
        diag = f" [API無紀錄/{earnings.get('http_status', '?')}/{bkeys}]"
    else:
        diag = ""
    lines = [f"• BRAIN 累計收益：${tot:,.2f} {cur}（Base ${base_t:,.2f} / Other ${other_t:,.2f}）{tag}{diag}"]
    lat_amt = earnings.get("latest_base_amount")
    lat_dt = str(earnings.get("latest_base_date") or "")
    mtd = earnings.get("mtd_base")
    if lat_amt is not None or mtd is not None:
        parts = []
        if lat_amt is not None:
            dt_s = f" ({lat_dt})" if lat_dt else ""
            parts.append(f"最新日結 ${float(lat_amt):,.2f}{dt_s}")
        if mtd is not None:
            parts.append(f"本月累計 ${float(mtd):,.2f}")
        lines.append(f"• BRAIN 明細：{'｜'.join(parts)}")
    return lines


def _resolve_freshest_snapshot_path(
    root: Path,
    state_dir: Path | None,
    filename: str,
    *,
    require_nonempty_json: bool = False,
) -> Path | None:
    candidates: list[Path] = []
    if state_dir is not None:
        candidates.append(state_dir / filename)
    candidates.extend([root / "data_persistence" / filename, root / filename])
    best: tuple[float, int, Path] | None = None
    for idx, cand in enumerate(candidates):
        if not cand.is_file():
            continue
        if require_nonempty_json and not _load_json_safe(cand):
            continue
        try:
            mt = float(cand.stat().st_mtime)
        except OSError:
            mt = 0.0
        cur = (mt, -idx, cand)
        if best is None or (cur[0], cur[1]) > (best[0], best[1]):
            best = cur
    return best[2] if best is not None else None


def _load_status_snapshot(root: Path, state_dir: Path | None, filename: str) -> dict[str, Any]:
    freshest = _resolve_freshest_snapshot_path(
        root,
        state_dir,
        filename,
        require_nonempty_json=True,
    )
    if freshest is None:
        return {}
    return _load_json_safe(freshest)


_POSITION_DUST_NOTIONAL_USDT = 1.0


def _position_notional_usdt(pos: dict[str, Any]) -> tuple[float, float]:
    sz = 0.0
    try:
        sz_raw = float(pos.get("size") or pos.get("contracts") or 0.0)
        if math.isfinite(sz_raw):
            sz = abs(sz_raw)
    except (TypeError, ValueError):
        sz = 0.0
    nv = 0.0
    try:
        nv_raw = float(pos.get("notional") or 0.0)
        if math.isfinite(nv_raw):
            nv = abs(nv_raw)
    except (TypeError, ValueError):
        nv = 0.0
    if nv <= 0.0:
        try:
            px_raw = float(pos.get("mark_price") or pos.get("entry_price") or 0.0)
            if math.isfinite(px_raw):
                nv = abs(sz * px_raw)
        except (TypeError, ValueError):
            nv = 0.0
    return nv, sz


def _summarize_open_positions(open_pos: Any) -> tuple[list[dict[str, Any]], int, int, float]:
    active_positions: list[dict[str, Any]] = []
    dust_cnt = 0
    gross_notional = 0.0
    if not isinstance(open_pos, list):
        return active_positions, 0, 0, 0.0
    for op in open_pos:
        if not isinstance(op, dict):
            continue
        nv, sz = _position_notional_usdt(op)
        gross_notional += nv
        if nv >= _POSITION_DUST_NOTIONAL_USDT:
            active_positions.append(op)
        elif sz > 0.0 or nv > 0.0:
            dust_cnt += 1
    return active_positions, len(active_positions), dust_cnt, gross_notional


def _filter_consultant_elites(brain_pending: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(brain_pending, dict):
        return []
    mstats = brain_pending.get("miner_stats") if isinstance(brain_pending.get("miner_stats"), dict) else {}
    lfs = mstats.get("last_flush_summary") if isinstance(mstats.get("last_flush_summary"), dict) else {}
    lfs_dbg = lfs.get("debug") if isinstance(lfs.get("debug"), dict) else {}
    try:
        attempted_zero = int(float(lfs.get("attempted") or 0)) == 0
    except (TypeError, ValueError):
        attempted_zero = True
    p_list = brain_pending.get("pending_alphas") if isinstance(brain_pending.get("pending_alphas"), list) else []
    from worldquant_brain.telemetry_contract import filter_submit_ready_elites, is_viable_empty_queue
    if is_viable_empty_queue(str(lfs_dbg.get("stage") or ""), p_list) and attempted_zero:
        return []
    return filter_submit_ready_elites(p_list, max_abs_corr=0.68, min_sharpe=1.58, min_fitness=1.0)


def _append_recent_notices_preserving_overflow(msg: str, state_dir: Path, *, limit: int = 3) -> str:
    notices = pop_pending_line_notices(state_dir)
    if not notices:
        return msg
    auth_state = _load_json_safe(_auth_state_path(state_dir))
    has_persona_ok = any(
        isinstance(x, dict) and (str(x.get("category") or "").lower() == "persona_ok" or "persona 驗證成功" in str(x.get("text") or "").lower())
        for x in notices
    )
    if has_persona_ok or not bool(auth_state.get("biometrics_required", False)):
        notices = [x for x in notices if isinstance(x, dict) and not _is_stale_persona_notice_item(x)]
        if not notices:
            return msg
    shown = notices[-limit:]
    overflow = notices[:-limit] if len(notices) > limit else []
    if overflow:
        np = state_dir / "line_pending_notices.json"
        cur = _load_json_safe(np)
        existing = [x for x in (cur.get("notices") or []) if isinstance(x, dict)]
        merged = (overflow + existing)[-50:]
        _write_json_atomic(
            np,
            {
                "notices": merged,
                "updated_at_taipei": datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M:%S+08:00"),
            },
        )
    extra = [f"🔔 [{it.get('at', '')}] {it.get('text', '')}" for it in shown]
    if overflow:
        extra.append(f"📬 另有 {len(overflow)} 則較舊通知已保留，請點「領取通知」查看")
    return msg + "\n\n" + "\n".join(extra)


def _load_labs_bridge_summary(root: Path) -> dict[str, Any]:
    ledger_path = root / "data_persistence" / "labs_ingested_recipes.json"
    data = _load_json_safe(ledger_path)
    recipes_map = data.get("recipes") if isinstance(data.get("recipes"), dict) else {}
    legacy_seen = data.get("seen") if isinstance(data.get("seen"), dict) else {}
    merged: dict[str, dict[str, Any]] = {}
    for rkey, rec in recipes_map.items():
        if isinstance(rec, dict):
            merged[str(rkey)] = {"recipe": str(rec.get("recipe") or rkey), **rec}
    for _h, rec in legacy_seen.items():
        if isinstance(rec, dict):
            rkey = str(rec.get("recipe") or _h)
            if rkey not in merged:
                merged[rkey] = {"recipe": rkey, **rec}
    batches = data.get("batches") if isinstance(data.get("batches"), list) else []
    def _finite_f(val: Any) -> float:
        try:
            f = float(val or 0.0)
            return f if (f == f and abs(f) < 1e12) else 0.0
        except (TypeError, ValueError):
            return 0.0

    items: list[dict[str, Any]] = []
    for rec in merged.values():
        sh = _finite_f(rec.get("sharpe"))
        fit = _finite_f(rec.get("fitness"))
        tvr = _finite_f(rec.get("turnover"))
        items.append({
            "recipe": str(rec.get("recipe") or ""),
            "sharpe": sh,
            "fitness": fit,
            "turnover": tvr,
            "ingested_at": str(rec.get("ingested_at_utc") or rec.get("ingested_at") or ""),
        })
    items.sort(key=lambda x: x["sharpe"], reverse=True)
    latest_batch = batches[-1] if batches and isinstance(batches[-1], dict) else None
    latest_tpe = ""
    if latest_batch and latest_batch.get("created_utc"):
        try:
            dt = datetime.fromisoformat(str(latest_batch["created_utc"]).replace("Z", "+00:00"))
            latest_tpe = dt.astimezone(TAIPEI_TZ).strftime("%m-%d %H:%M")
        except Exception:
            latest_tpe = str(latest_batch["created_utc"])[:16]
    return {
        "total_ingested": len(merged),
        "batches_written": len(batches),
        "best_sharpe": items[0]["sharpe"] if items else None,
        "latest_batch": latest_batch,
        "latest_tpe": latest_tpe,
        "top_items": items[:5],
    }


def _format_labs_bridge_oneliner(root: Path) -> str:
    lb = _load_labs_bridge_summary(root)
    tot = int(lb["total_ingested"])
    if tot <= 0:
        return "• 🧪 Labs 橋接：尚無收件（待 Labs 達標觸發）"
    best = lb["best_sharpe"]
    best_str = f"｜最高 S={best:+.2f}" if isinstance(best, (int, float)) else ""
    t_str = f"｜最新 {lb['latest_tpe']}" if lb["latest_tpe"] else ""
    return f"• 🧪 Labs 橋接：已收件 {tot} 支（{lb['batches_written']} 批{best_str}{t_str}）"


def _build_labs_bridge_report(root: Path) -> str:
    now_tpe = datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M")
    lb = _load_labs_bridge_summary(root)
    tot = int(lb["total_ingested"])
    if tot <= 0:
        return (
            f"🧪 BRAIN Labs 自動橋接 ({now_tpe} UTC+8)\n"
            "• 狀態：目前尚無達標收件\n"
            "• 門檻：Sharpe >= 1.45 且 Turnover <= 0.45\n"
            "• 提示：確認 Labs 光速演化正在跑，且該分頁 F12 Console 已啟動 [LabsBridge]。"
        )
    lines = [
        f"🧪 BRAIN Labs 自動橋接 ({now_tpe} UTC+8)",
        f"• 累計轉譯收件：{tot} 支（共 {lb['batches_written']} 批進 ai_tuned_alphas/）",
    ]
    if lb["latest_tpe"]:
        lb_cnt = (lb["latest_batch"] or {}).get("count", "?")
        lines.append(f"• 最新同步：{lb['latest_tpe']}（本批 {lb_cnt} 支，已交由 Quant_BrainMiner Priority 0.5 排隊模擬）")
    lines.append("• Top 5 初篩配方：")
    for idx, it in enumerate(lb["top_items"], 1):
        lines.append(
            f"  {idx}. S={it['sharpe']:+.2f} F={it['fitness']:+.2f} T={it['turnover']:.3f} | {it['recipe']}"
        )
    return "\n".join(lines)


def _format_staleness_min(path: Path) -> str:
    if not path.is_file():
        return "缺失"
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return "讀取異常"
    raw_ts = ""
    if isinstance(raw, dict):
        raw_ts = str(raw.get("updated_at_utc") or raw.get("timestamp") or "").strip()
    if raw_ts:
        try:
            dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            mins = max(0.0, (datetime.now(timezone.utc) - dt).total_seconds() / 60.0)
            return f"{mins:.1f}m"
        except Exception as _ts_exc:
            _logger.debug("staleness ts parse skipped for %s: %s", path.name, _ts_exc)
    try:
        age_m = max(0.0, (time.time() - path.stat().st_mtime) / 60.0)
        return f"{age_m:.1f}m"
    except OSError:
        return "未知"


def _get_master_pool_pending_total(proj_root: Path, state_dir: Path) -> int:
    pool_dir = proj_root / "ai_tuned_alphas"
    if not pool_dir.is_dir():
        return 0
    total = 0
    master_p = pool_dir / "ai_tuned_batch_master.json"
    if master_p.is_file():
        total += _count_batch_candidates_fast(master_p, use_cache=True)
    for bf in pool_dir.glob("ai_tuned_batch_20*.json"):
        total += _count_batch_candidates_fast(bf, use_cache=True)
    return total


def _build_four_service_lights(proj_root: Path, state_dir: Path) -> dict[str, bool]:
    miner_up = bool(_is_brain_miner_running())
    if not miner_up:
        pend_p = _resolve_freshest_snapshot_path(proj_root, state_dir, "brain_pending_status.json")
        if pend_p is not None:
            try:
                miner_up = (time.time() - pend_p.stat().st_mtime) <= 900.0
            except OSError:
                miner_up = False
    crypto_up = bool(_is_process_running("headless_crypto_bot"))
    webhook_up = bool(_is_process_running("line_webhook_server"))
    webui_up = bool(_is_process_running("web_ui"))
    return {
        "miner": miner_up,
        "crypto": crypto_up,
        "webhook": webhook_up,
        "webui": webui_up,
    }


def _build_zero_quota_inbox_reply(proj_root: Path, state_dir: Path) -> str:
    notices = pop_pending_line_notices(state_dir)
    if not notices:
        lights = _build_four_service_lights(proj_root, state_dir)
        l_str = (
            f"Miner {'🟢' if lights['miner'] else '🔴'}｜"
            f"Crypto {'🟢' if lights['crypto'] else '🔴'}｜"
            f"Webhook {'🟢' if lights['webhook'] else '🔴'}｜"
            f"WebUI {'🟢' if lights['webui'] else '⚪停用'}"
        )
        pool_cnt = _get_master_pool_pending_total(proj_root, state_dir)
        return (
            "📭 目前無未讀告警\n"
            f"• 4 大服務：{l_str}\n"
            f"• AI 彈藥庫待測：{pool_cnt:,} 支"
        )
    ordered = list(reversed(notices))
    grouped: dict[str, dict[str, Any]] = {}
    group_order: list[str] = []
    for n in ordered:
        txt = str(n.get("text") or "").strip()
        if not txt:
            continue
        at_s = str(n.get("at") or "").strip()
        key = txt.splitlines()[0].strip()[:120]
        if key not in grouped:
            grouped[key] = {"at": at_s, "text": txt, "count": 1}
            group_order.append(key)
        else:
            grouped[key]["count"] += 1
    cap = 15
    shown_keys = group_order[:cap]
    overflow = max(0, len(group_order) - cap)
    now_tpe = datetime.now(TAIPEI_TZ).strftime("%H:%M")
    lines = [f"📬 免費收件匣 ({len(notices)} 則，去重後 {len(group_order)} 組｜{now_tpe} UTC+8)"]
    for idx, k in enumerate(shown_keys, 1):
        g = grouped[k]
        cnt_tag = f" (x{g['count']})" if g["count"] > 1 else ""
        head = g["text"].splitlines()[0].strip()[:160]
        lines.append(f"{idx}. [{g['at'] or '--:--'}]{cnt_tag} {head}")
    if overflow > 0:
        lines.append(f"...其餘 {overflow} 組已摘要省略")
    return "\n".join(lines)[:4800]


def _build_service_health_report(proj_root: Path, state_dir: Path) -> str:
    now_tpe = datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M UTC+8")
    lights = _build_four_service_lights(proj_root, state_dir)
    brain_p = _resolve_freshest_snapshot_path(proj_root, state_dir, "brain_pending_status.json")
    crypto_p = _resolve_freshest_snapshot_path(proj_root, state_dir, "crypto_bot_heartbeat.json")
    brain_age = _format_staleness_min(brain_p) if brain_p is not None else "缺失"
    crypto_age = _format_staleness_min(crypto_p) if crypto_p is not None else "缺失"
    cool = _is_auth_cooldown_active(state_dir)
    cool_str = f"冷卻至 {cool}" if cool else "無冷卻"
    pnl = _load_status_snapshot(proj_root, state_dir, "crypto_pnl_status.json")
    hb = _load_status_snapshot(proj_root, state_dir, "crypto_bot_heartbeat.json")
    ex = pnl.get("exchange") if isinstance(pnl.get("exchange"), dict) else {}
    eq = ex.get("total_equity_usdt") or hb.get("total_equity_usdt")
    open_pos = ex.get("open_positions") if isinstance(ex.get("open_positions"), list) else []
    _, pos_cnt, dust_cnt, notional = _summarize_open_positions(open_pos)
    if notional <= 0.0 and isinstance(hb.get("symbols"), list):
        for s in hb["symbols"]:
            if isinstance(s, dict):
                try:
                    notional += abs(float(s.get("notional_usdt") or 0.0))
                except (TypeError, ValueError):
                    continue
    lev_str = "0.00x"
    try:
        eq_f = float(eq) if eq is not None else 0.0
        if eq_f > 0.0:
            lev_str = f"{notional / eq_f:.2f}x"
    except (TypeError, ValueError):
        lev_str = "N/A"
    dust_tag = f"(+{dust_cnt}碎倉)" if dust_cnt > 0 else ""
    pool_cnt = _get_master_pool_pending_total(proj_root, state_dir)
    return "\n".join([
        f"🩺 4 大服務體檢 ({now_tpe})",
        f"• Quant_BrainMiner：{'🟢 運行中' if lights['miner'] else '🔴 未運行'}（pending 延遲 {brain_age}）",
        f"• Quant_CryptoBot：{'🟢 運行中' if lights['crypto'] else '🔴 未運行'}（heartbeat 延遲 {crypto_age}）",
        f"• Quant_LineWebhook：{'🟢 運行中' if lights['webhook'] else '🔴 未運行'}",
        f"• Quant_WebUI：{'🟢 運行中' if lights['webui'] else '⚪ 已停用（依設定關閉）'}",
        f"• BRAIN Auth：{cool_str}",
        f"• Crypto 槓桿/持倉：{lev_str}｜{pos_cnt} 筆{dust_tag}（名義 {notional:,.0f} USDT）",
        f"• AI 彈藥庫待測：{pool_cnt:,} 支",
        "• 指令：「重啟服務 <miner|crypto|webhook|all>」",
    ])


def _trigger_targeted_service_restart(target: str, proj_root: Path, state_dir: Path) -> tuple[bool, str]:
    from quant_core.io_utils import atomic_replace_with_retry
    t = str(target or "").strip().lower()
    if t in ("all", "全部"):
        try:
            state_dir.mkdir(parents=True, exist_ok=True)
            _flag_all = state_dir / "crypto_restart_request.flag"
            _tmp_all = state_dir / f"crypto_restart_request.flag.{os.getpid()}.tmp"
            _tmp_all.write_bytes(b"LINE_RESTART_ALL\n")
            atomic_replace_with_retry(_tmp_all, _flag_all)
        except OSError as _fe:
            _logger.debug("crypto_restart_request.flag write failed: %s", _fe)
        ok = bool(schedule_detached_full_restart(proj_root, include_crypto=False))
        return ok, "🔄 已排程安全重啟全部服務（Crypto 透過 Watchdog 旗標平滑回收，不中斷進行中下單）。" if ok else "⚠️ 排程全部重啟失敗。"
    if t in ("crypto", "cryptobot", "幣", "合約"):
        try:
            state_dir.mkdir(parents=True, exist_ok=True)
            _flag_c = state_dir / "crypto_restart_request.flag"
            _tmp_c = state_dir / f"crypto_restart_request.flag.{os.getpid()}.tmp"
            _tmp_c.write_bytes(b"LINE_RESTART_CRYPTO\n")
            atomic_replace_with_retry(_tmp_c, _flag_c)
            return True, "🔄 已寫入 crypto_restart_request.flag，將由 Watchdog 安全回收重啟 Quant_CryptoBot（不中斷進行中下單）。"
        except OSError as _ce:
            return False, f"⚠️ 寫入 Crypto 重啟旗標失敗：{_ce}"
    task_map = {
        "miner": "Quant_BrainMiner",
        "brain": "Quant_BrainMiner",
        "webhook": "Quant_LineWebhook",
        "line": "Quant_LineWebhook",
        "webui": "Quant_WebUI",
        "web": "Quant_WebUI",
    }
    task_name = task_map.get(t)
    if not task_name:
        return False, "⚠️ 未知服務名稱，可用：miner / crypto / webhook / all。"
    if task_name == "Quant_WebUI":
        return False, "ℹ️ Quant_WebUI 已依設定永久停用，平常用不到不再啟動。"
    if os.name != "nt":
        return True, f"🔄 已接受重啟請求：{task_name}（非 Windows 模擬環境）。"
    try:
        subprocess.Popen(
            [
                "powershell.exe",
                "-NoProfile",
                "-WindowStyle",
                "Hidden",
                "-Command",
                f"Start-Sleep -Seconds 1; Stop-ScheduledTask -TaskName '{task_name}' -ErrorAction SilentlyContinue; Start-Sleep -Seconds 2; Start-ScheduledTask -TaskName '{task_name}'",
            ],
            creationflags=0x08000000,
        )
        return True, f"🔄 已在背景安全重啟 {task_name}。"
    except Exception as _se:
        return False, f"⚠️ 重啟 {task_name} 失敗：{_se}"


def _build_status_report(root: Path, state_dir: Path) -> str:
    now_tpe = datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M")
    auth = _load_json_safe(_auth_state_path(state_dir))
    bio = bool(auth.get("biometrics_required", False))
    last_sign = _format_last_signin(auth)
    brain_pending = _load_status_snapshot(root, state_dir, "brain_pending_status.json")
    crypto_st = _load_status_snapshot(root, state_dir, "crypto_pnl_status.json")
    tunnel_st = _load_json_safe(state_dir / "line_tunnel_state.json")

    pool = brain_pending.get("candidate_pool_counts") or {}
    stats = brain_pending.get("miner_stats") or {}
    exch = crypto_st.get("exchange") or {}
    pending_cnt = brain_pending.get("pending_count", "?")
    sub_cnt = pool.get("SUBMITTED", "?")
    eq = exch.get("total_equity_usdt", crypto_st.get("equity_usdt", "?"))
    cooldown_tpe = _is_auth_cooldown_active(state_dir)
    cooldown_label = cooldown_tpe or ("無（僅需 Persona 驗證）" if bio else "無")
    _miner_alive = _is_brain_miner_running()
    _bp_age_min: float | None = None
    _bp_ts = str(brain_pending.get("updated_at_utc") or "").strip()
    if _bp_ts:
        try:
            _bp_dt = datetime.fromisoformat(_bp_ts.replace("Z", "+00:00"))
            if _bp_dt.tzinfo is None:
                _bp_dt = _bp_dt.replace(tzinfo=timezone.utc)
            _bp_age_min = max(0.0, (datetime.now(timezone.utc) - _bp_dt).total_seconds() / 60.0)
            if not _miner_alive and _bp_age_min <= 3.0:
                _miner_alive = True
        except Exception:
            _bp_age_min = None
    if _miner_alive and _bp_age_min is not None and _bp_age_min > 30.0:
        miner_up = f"🟡 停滯 ({int(round(_bp_age_min))}m)"
    else:
        miner_up = "🟢 運行中" if _miner_alive else "🔴 未運行"
    bot_up = "🟢 運行中" if crypto_st.get("crypto_bot_running") else "🔴 未運行"
    tunnel_ok = "🟢 已同步" if tunnel_st.get("verified") else "🟡 未驗證"
    _st_today = _load_today_brain_submissions(root, state_dir)
    from worldquant_brain.account_telemetry import (
        format_account_progress_line,
        format_elite_list_block,
        refresh_brain_account_telemetry,
    )
    _acct_sess = _load_brain_cookies_into_session(state_dir) if state_dir is not None else None
    _acct_tel = refresh_brain_account_telemetry(
        root=root,
        state_dir=state_dir,
        session=_acct_sess,
        allow_network=False,
    )
    if state_dir is not None and _acct_sess is not None and (not _acct_tel.get("live_fetched") or bool(_acct_tel.get("stale"))):
        _launch_bg_account_telemetry_refresh(root, state_dir, _acct_sess)
    _acct_line = format_account_progress_line(
        _acct_tel,
        submitted_count=sub_cnt,
        today_count=int(_lv2_resolve_regular_count(_st_today)),
        daily_cap=_st_today["daily_cap"],
        quota_summary_label=str(_st_today.get("quota_summary_label") or ""),
    )
    _elite_block = format_elite_list_block(brain_pending, limit=3)
    return (
        f"📊 即時系統狀態 ({now_tpe} UTC+8)\n"
        f"• BRAIN：{ '🔴 需要驗證' if bio else '🟢 正常' }（上次登入 {last_sign}｜冷卻 {cooldown_label}）\n"
        f"• 服務：Miner {miner_up}｜Crypto {bot_up} ({crypto_st.get('trading_mode', '?')})｜Tunnel {tunnel_ok}\n"
        f"• BRAIN Pending：{pending_cnt} 支｜本輪 completed={stats.get('completed', '?')} accepted={stats.get('accepted', '?')}\n"
        f"{_acct_line}\n"
        f"• Crypto 權益：{eq} USDT\n"
        f"\n{_elite_block}"
    )


_P219_STAT_KEYS = ("batches", "mined", "completed", "seeds_promoted", "accepted", "failed", "quota_free_sims")


def _resolve_brain_report_reset_hour() -> int:
    """Resolve Taipei daily rollover hour (default 13:00 UTC+8, matching 00:00 EST)."""
    try:
        raw_h = int(str(os.getenv("BRAIN_REPORT_RESET_HOUR", "13") or "13").strip())
    except (TypeError, ValueError):
        raw_h = 13
    return max(0, min(23, raw_h))


def _update_and_load_cumulative_miner_stats(
    state_dir: Path | None,
    mstats: dict[str, Any] | None,
    updated_at_taipei: str = "",
    *,
    now_taipei_dt: datetime | None = None,
    reset_hour_taipei: int | None = None,
) -> dict[str, Any]:
    """Accumulate within each logical Taipei day, auto-resetting at BRAIN_REPORT_RESET_HOUR (default 13:00 UTC+8)."""
    raw = mstats if isinstance(mstats, dict) else {}
    has_numeric = any(isinstance(raw.get(k), (int, float)) for k in _P219_STAT_KEYS)
    cur_vals = {k: max(0, int(raw.get(k) or 0)) for k in _P219_STAT_KEYS} if has_numeric else None
    now_dt = now_taipei_dt.astimezone(TAIPEI_TZ) if now_taipei_dt is not None else datetime.now(TAIPEI_TZ)
    reset_h = max(0, min(23, int(reset_hour_taipei))) if reset_hour_taipei is not None else _resolve_brain_report_reset_hour()
    reset_hhmm = f"{reset_h:02d}:00"
    now_tpe = now_dt.strftime("%Y-%m-%d %H:%M")
    logical_dt = now_dt - timedelta(hours=reset_h)
    today_tpe = logical_dt.strftime("%Y-%m-%d")

    if state_dir is None:
        return {
            "active_day": today_tpe,
            "reset_hour_taipei": reset_h,
            "started_at_taipei": f"{today_tpe} {reset_hhmm}",
            "totals": cur_vals if cur_vals is not None else {k: raw.get(k, "?") for k in _P219_STAT_KEYS},
            "last_session": cur_vals or {},
        }

    ledger_path = state_dir / "brain_miner_cumulative_stats.json"
    rec = _load_json_safe(ledger_path)
    if not isinstance(rec, dict) or not isinstance(rec.get("totals"), dict):
        started = f"{today_tpe} {reset_hhmm}"
        init_vals = cur_vals or {k: 0 for k in _P219_STAT_KEYS}
        rec = {
            "active_day": today_tpe,
            "reset_hour_taipei": reset_h,
            "started_at_taipei": started,
            "started_at_utc": now_dt.astimezone(timezone.utc).isoformat(),
            "totals": dict(init_vals),
            "last_session": dict(init_vals),
            "daily_history": {},
            "updated_at_taipei": now_tpe,
        }
        try:
            _write_json_atomic(ledger_path, rec)
        except Exception as exc:
            _logger.debug("cumulative miner stats init write failed: %s", exc)
        return rec

    totals = {k: max(0, int(rec.get("totals", {}).get(k) or 0)) for k in _P219_STAT_KEYS}
    last_sess = {k: max(0, int(rec.get("last_session", {}).get(k) or 0)) for k in _P219_STAT_KEYS}
    active_day = str(rec.get("active_day") or str(rec.get("started_at_taipei") or "")[:10] or today_tpe)
    changed = False

    if active_day != today_tpe:
        hist = rec.get("daily_history") if isinstance(rec.get("daily_history"), dict) else {}
        hist[active_day] = dict(totals)
        if len(hist) > 30:
            for old_k in sorted(hist.keys())[:-30]:
                hist.pop(old_k, None)
        rec["daily_history"] = hist
        rec["active_day"] = today_tpe
        rec["reset_hour_taipei"] = reset_h
        rec["started_at_taipei"] = f"{today_tpe} {reset_hhmm}"
        rec["started_at_utc"] = now_dt.astimezone(timezone.utc).isoformat()
        if cur_vals is not None:
            new_totals = {}
            for k in _P219_STAT_KEYS:
                cur_v = cur_vals[k]
                prev_v = last_sess[k]
                new_totals[k] = max(0, (cur_v - prev_v) if cur_v >= prev_v else cur_v)
                last_sess[k] = cur_v
            totals = new_totals
        else:
            totals = {k: 0 for k in _P219_STAT_KEYS}
        changed = True
    elif cur_vals is not None:
        for k in _P219_STAT_KEYS:
            cur_v = cur_vals[k]
            prev_v = last_sess[k]
            if cur_v != prev_v:
                delta = (cur_v - prev_v) if cur_v >= prev_v else cur_v
                totals[k] = max(0, totals[k] + max(0, delta))
                last_sess[k] = cur_v
                changed = True

    _p393_tag = "P393_NO_RESET_HOUR_ZERO_WIPE"
    _ = _p393_tag
    if rec.get("reset_hour_taipei") != reset_h:
        if str(rec.get("started_at_taipei") or "").startswith(f"{today_tpe} "):
            rec["started_at_taipei"] = f"{today_tpe} {reset_hhmm}"
        rec["reset_hour_taipei"] = reset_h
        changed = True

    if (
        cur_vals is not None
        and active_day == today_tpe
        and all(totals[k] == 0 for k in _P219_STAT_KEYS)
        and any(cur_vals[k] > 0 for k in _P219_STAT_KEYS)
    ):
        totals = dict(cur_vals)
        last_sess = dict(cur_vals)
        changed = True

    if changed or rec.get("active_day") != today_tpe:
        rec["active_day"] = today_tpe
        rec["totals"] = totals
        rec["last_session"] = last_sess
        rec["updated_at_taipei"] = now_tpe
        try:
            _write_json_atomic(ledger_path, rec)
        except Exception as exc:
            _logger.debug("cumulative miner stats update write failed: %s", exc)
    return rec


def _today_brain_quota_day_str() -> str:
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
    except Exception:
        return datetime.now(timezone(timedelta(hours=-5))).strftime("%Y-%m-%d")


def _load_today_brain_submissions(root: Path, state_dir: Path | None = None) -> dict[str, Any]:
    """Read today's (US Eastern quota day) BRAIN submissions from alpha_vault.db (read-only)."""
    import sqlite3

    qday = _today_brain_quota_day_str()
    try:
        if not os.getenv("PYTEST_CURRENT_TEST"):
            from data_persistence.env_loader import load_quant_dotenv

            load_quant_dotenv(root, override=True)
    except Exception as exc:
        _logger.debug("today submissions dotenv load failed: %s", exc)
    try:
        from worldquant_brain.pre_submission_gate import (
            resolve_effective_daily_submission_cap,
            resolve_effective_power_pool_daily_quota,
            resolve_effective_superalpha_daily_quota,
        )
        cap = max(1, int(resolve_effective_daily_submission_cap()))
        pp_cap = max(0, int(resolve_effective_power_pool_daily_quota()))
        sa_cap = max(0, int(resolve_effective_superalpha_daily_quota()))
    except Exception:
        try:
            cap = max(1, int(os.getenv("BRAIN_MAX_DAILY_SUBMISSIONS") or os.getenv("BRAIN_ROLLOUT_DAILY_CAP") or "2"))
        except (TypeError, ValueError):
            cap = 2
        pp_cap = 2
        sa_cap = 1
    out: dict[str, Any] = {
        "quota_day": qday,
        "count": 0,
        "daily_cap": cap,
        "regular_count": 0,
        "regular_cap": cap,
        "pp_count": 0,
        "pp_cap": pp_cap,
        "sa_count": 0,
        "sa_cap": sa_cap,
        "quota_summary_label": f"Regular 0/{cap} | PP 0/{pp_cap} | SA 0/{sa_cap}",
        "quota_exhausted": False,
        "items": [],
    }
    candidates: list[Path] = []
    if state_dir is not None:
        candidates.append(state_dir / "alpha_vault.db")
    candidates.append(root / "data_persistence" / "alpha_vault.db")
    db_path = next((p for p in candidates if p.is_file()), None)
    if db_path is None:
        return out

    conn = None
    try:
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=3.0)
        cur = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='brain_daily_submissions'"
        ).fetchone()
        if not cur:
            return out
        cols = {
            str(r[1]).lower()
            for r in conn.execute("PRAGMA table_info(brain_daily_submissions)").fetchall()
        }
        has_pool = bool(
            conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='brain_candidate_pool'"
            ).fetchone()
        )
        has_st = "submission_type" in cols
        st_expr = "COALESCE(UPPER(s.submission_type), 'REGULAR')" if has_st else "'REGULAR'"
        if has_pool:
            rows = conn.execute(
                f"SELECT s.alpha_id, s.created_at, p.sharpe, p.fitness, p.turnover, {st_expr} "
                f"FROM brain_daily_submissions s "
                f"LEFT JOIN brain_candidate_pool p ON s.alpha_id = p.alpha_id "
                f"WHERE s.submitted_date = ? "
                f"ORDER BY s.created_at DESC",
                (qday,),
            ).fetchall()
        else:
            rows = conn.execute(
                f"SELECT s.alpha_id, s.created_at, NULL, NULL, NULL, {st_expr} "
                f"FROM brain_daily_submissions s "
                f"WHERE s.submitted_date = ? "
                f"ORDER BY s.created_at DESC",
                (qday,),
            ).fetchall()

        items: list[dict[str, Any]] = []
        reg_cnt = 0
        pp_cnt = 0
        sa_cnt = 0
        for aid, created_at, sh, ft, to, sub_t in rows:
            st_u = str(sub_t or "REGULAR").strip().upper()
            if st_u in ("SUPERALPHA", "SUPER"):
                sa_cnt += 1
            elif st_u in ("POWER_POOL_PURE", "POWER_POOL"):
                pp_cnt += 1
            else:
                reg_cnt += 1
            tpe_hm = ""
            if created_at:
                try:
                    raw_ts = str(created_at).strip()
                    if raw_ts.endswith("Z"):
                        raw_ts = raw_ts[:-1] + "+00:00"
                    dt = datetime.fromisoformat(raw_ts)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    tpe_hm = dt.astimezone(TAIPEI_TZ).strftime("%H:%M")
                except Exception:
                    tpe_hm = str(created_at)[11:16]
            items.append(
                {
                    "alpha_id": str(aid or "?"),
                    "submission_type": st_u,
                    "time_taipei": tpe_hm,
                    "sharpe": (float(sh) if sh is not None else None),
                    "fitness": (float(ft) if ft is not None else None),
                    "turnover": (float(to) if to is not None else None),
                }
            )
        out["items"] = items
        out["regular_count"] = reg_cnt
        out["pp_count"] = pp_cnt
        out["sa_count"] = sa_cnt
        out["count"] = reg_cnt + pp_cnt
        try:
            from worldquant_brain.telemetry_contract import build_daily_quota_summary as _bdqs
            out["quota_summary_label"] = _bdqs(reg_cnt, cap, pp_cnt, pp_cap, sa_cnt, sa_cap)["label"]
        except Exception:
            out["quota_summary_label"] = _lv2_format_quota_summary(
                out,
                regular_limit=cap,
                pp_limit=pp_cap,
                sa_limit=sa_cap,
            )

        has_qst = bool(
            conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='brain_daily_quota_state'"
            ).fetchone()
        )
        if has_qst:
            qrow = conn.execute(
                "SELECT exhausted_regular FROM brain_daily_quota_state WHERE quota_day = ?",
                (qday,),
            ).fetchone()
            out["quota_exhausted"] = bool(qrow and int(qrow[0] or 0) > 0)
    except Exception as exc:
        _logger.debug("today submissions vault query failed: %s", exc)
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception as exc:
                _logger.debug("today submissions vault close failed: %s", exc)
    return out


def _format_today_submissions_lines(today_sub: dict[str, Any]) -> list[str]:
    items = today_sub.get("items") if isinstance(today_sub.get("items"), list) else []
    cap = int(today_sub.get("daily_cap") or 2)
    cnt = _lv2_resolve_regular_count(today_sub)
    exhausted = bool(today_sub.get("quota_exhausted", False))
    lines: list[str] = []
    if items:
        for it in items[:10]:
            aid = str(it.get("alpha_id") or "?")
            sh = it.get("sharpe")
            ft = it.get("fitness")
            tm = str(it.get("time_taipei") or "")
            metric = f"｜Sh {sh:.2f} / Fit {ft:.2f}" if sh is not None and ft is not None else ""
            t_tag = f"（{tm}）" if tm else ""
            lines.append(f"  - {aid}{metric}{t_tag}")
    else:
        if exhausted:
            lines.append("  - 今日尚未紀錄，但伺服器配額已鎖定")
        else:
            lines.extend(_lv2_format_today_submissions_lines(today_sub))
    return lines


def _build_today_submissions_report(root: Path, state_dir: Path | None = None) -> str:
    now_tpe = datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M")
    ts = _load_today_brain_submissions(root, state_dir)
    qday = ts["quota_day"]
    qlbl = str(ts.get("quota_summary_label") or f"Regular {ts['count']}/{ts['daily_cap']}")
    ex_tag = "｜⚠️ 配額已滿" if ts.get("quota_exhausted") else ""
    lines = _format_today_submissions_lines(ts)
    return (
        f"📤 BRAIN 今日已提交 ({now_tpe} UTC+8)\n"
        f"• 配額日（美東）：{qday}（台北 13:00 日切）\n"
        f"• 今日進度：{qlbl}{ex_tag}\n"
        + "\n".join(lines)
    )


def _build_report_glossary() -> str:
    _rh = _resolve_brain_report_reset_hour()
    return (
        "📖 收益報表詳細說明\n"
        "• BRAIN 累計收益：WorldQuant 顧問分潤總額（Base＝每日基礎分潤；Other＝競賽與額外獎金）。\n"
        f"• BRAIN 今日挖礦：當日（台北 {_rh:02d}:00 自動重計）跨重啟累計的進度——批次（送出批數）、挖（模擬總數）、完（成功回傳數）、晉級（通過初篩進二階）、錄取（達標入庫）、敗（語法或系統失敗）；Pending 待送出池不歸零。\n"
        "• BRAIN Pending：待送審池總數（可送菁英＝Sharpe≥1.58 且 Fitness≥1.00；舊庫存＝未達 Regular 門檻之 Power Pool／低階候選）。\n"
        f"• BRAIN 已提交｜今日送出數量：正式通過並計酬的總 Alpha 數，以及今天（台北 {_rh:02d}:00 美東日切重置）已送出數量與每日上限。\n"
        "• Crypto 權益：加密貨幣帳戶總淨值（Cycle＝巡檢輪數；本輪＝本次啟動後的淨值浮動）。\n"
        "• Crypto 可用餘額：尚未佔用保證金的閒置資金；括號內為持倉筆數、名義倉位與實際槓桿倍數。\n"
        "• Crypto 未實現損益：目前場上所有未平倉部位的即時浮動盈虧。\n"
        "• Crypto 已實現損益：平倉後的累計已實現損益、勝率與手續費。"
    )


def _build_positions_and_elites_report(root: Path, state_dir: Path | None = None) -> str:
    now_tpe = datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M")
    brain_pending = _load_status_snapshot(root, state_dir, "brain_pending_status.json")
    crypto_st = _load_status_snapshot(root, state_dir, "crypto_pnl_status.json")

    exch = crypto_st.get("exchange") or {}
    open_pos = exch.get("open_positions") if isinstance(exch.get("open_positions"), list) else []
    pos_lines: list[str] = []
    _active_open_pos, _active_pos_cnt, _dust_pos_cnt, _ = _summarize_open_positions(open_pos)
    if _active_open_pos:
        for op in _active_open_pos[:10]:
            sym = str(op.get("symbol") or "?").replace(":USDT", "")
            side = "多" if str(op.get("side") or "").upper() == "LONG" else "空"
            try:
                upnl = float(op.get("unrealized_pnl") or 0.0)
            except (TypeError, ValueError):
                upnl = 0.0
            entry_p = op.get("entry_price")
            mark_p = op.get("mark_price")
            px_part = f" ({entry_p}→{mark_p})" if entry_p is not None and mark_p is not None else ""
            pos_lines.append(f"  - {sym} [{side}] {upnl:+.2f} USDT{px_part}")
    else:
        pos_lines.append("  - 目前空手待機（無有效持倉）")

    elites = _filter_consultant_elites(brain_pending)
    elite_lines: list[str] = []
    if elites:
        for it in elites[:5]:
            aid = str(it.get("alpha_id") or "?")
            sh = float(it.get("sharpe") or 0.0)
            ft = float(it.get("fitness") or 0.0)
            to = float(it.get("turnover") or 0.0)
            dt = str(it.get("candidate_date") or "")[:10]
            elite_lines.append(f"  - {aid}｜Sh {sh:.2f} / Fit {ft:.2f} / TO {to:.2f}" + (f" ({dt})" if dt else ""))
    else:
        elite_lines.append("  - 目前無可送菁英候選")

    tot_upnl = exch.get("unrealized_pnl_usdt", "?")
    today_sub = _load_today_brain_submissions(root, state_dir)
    today_lines = _format_today_submissions_lines(today_sub)
    _dust_tag = f"(+{_dust_pos_cnt}碎倉)" if _dust_pos_cnt > 0 else ""
    return (
        f"📌 持倉與菁英明細 ({now_tpe} UTC+8)\n"
        f"🪙 Crypto 持倉（共 {_active_pos_cnt} 筆{_dust_tag}｜浮盈 {tot_upnl} USDT）\n"
        + "\n".join(pos_lines)
        + f"\n\n📤 今日已提交（{today_sub['quota_day']} 美東｜{today_sub.get('quota_summary_label', str(today_sub['count']) + '/' + str(today_sub['daily_cap']))}）\n"
        + "\n".join(today_lines)
        + f"\n\n🏆 BRAIN 可送菁英 Top {min(5, len(elites))}（共 {len(elites)} 支）\n"
        + "\n".join(elite_lines)
    )


def _build_official_links_message() -> str:
    return (
        "🔗 官方網站快速連結\n"
        f"• WorldQuant BRAIN 官網：{DEFAULT_BRAIN_LOGIN_URL}\n"
        "• Binance 幣安官網：https://www.binance.com/\n"
        "• Binance 合約測試網：https://testnet.binancefuture.com/"
    )


_P451_MASTER_POOL_LINE_STATS = True


def should_send_osmosis_sunday_reminder(
    plan: dict[str, Any] | None,
    *,
    now_utc: datetime | None = None,
    state_path: Path | None = None,
) -> tuple[bool, str]:
    if not isinstance(plan, dict) or not plan.get("ok"):
        return False, ""
    from zoneinfo import ZoneInfo
    est = ZoneInfo("America/New_York")
    ref_utc = now_utc or datetime.now(timezone.utc)
    if ref_utc.tzinfo is None:
        ref_utc = ref_utc.replace(tzinfo=timezone.utc)
    now_est = ref_utc.astimezone(est)
    if now_est.weekday() not in (4, 5, 6):
        return False, ""
    lock_raw = str(plan.get("target_lock_est") or "").strip()
    if lock_raw:
        try:
            lock_dt = datetime.fromisoformat(lock_raw.replace("Z", "+00:00"))
            hours_left = (lock_dt - ref_utc).total_seconds() / 3600.0
        except ValueError:
            hours_left = 48.0
    else:
        hours_left = 48.0
    if hours_left <= 0.0 or hours_left > 72.0:
        return False, ""
    elig = int(plan.get("eligible_scope_count") or 0)
    req = int(plan.get("required_scopes") or 3)
    scopes = plan.get("scopes") if isinstance(plan.get("scopes"), dict) else {}
    unallocated = any(
        isinstance(sv, dict) and sv.get("status") == "READY" and int(sv.get("sum_points") or 0) != int(plan.get("scope_budget_points") or 100000)
        for sv in scopes.values()
    )
    if elig >= req and not unallocated:
        return False, ""
    iso_yr, iso_wk, _ = now_est.isocalendar()
    tier = "3H" if hours_left <= 3.0 else ("12H" if hours_left <= 12.0 else "48H")
    dedup_key = f"{iso_yr}-W{iso_wk:02d}:{tier}"
    if state_path is not None and state_path.is_file():
        try:
            st = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(st, dict) and st.get("last_key") == dedup_key:
                return False, ""
        except Exception as _st_exc:
            _logger.debug("osmosis reminder state read skipped: %s", _st_exc)
    if state_path is not None:
        try:
            from quant_core.io_utils import atomic_replace_with_retry
            state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = state_path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_bytes(json.dumps({"last_key": dedup_key, "updated_at_utc": ref_utc.isoformat()}).encode("utf-8"))
            atomic_replace_with_retry(tmp, state_path)
        except Exception as _wr_exc:
            _logger.debug("osmosis reminder state write skipped: %s", _wr_exc)
    msg = (
        f"🎯 Osmosis 週日鎖定倒數 {hours_left:.1f}h（23:59 EST）｜"
        f"目前達標 {elig}/{req} 區｜請補齊 EUR D1 並完成 100,000 pts 配置"
    )
    return True, msg
_MASTER_POOL_COUNT_CACHE: dict[str, tuple[int, int, int]] = {}


def _count_batch_candidates_fast(bf: Path, *, use_cache: bool = False) -> int:
    try:
        st = bf.stat()
        sig = (int(st.st_size), int(st.st_mtime_ns))
    except OSError:
        return 0
    cache_k = str(bf.resolve())
    if use_cache:
        hit = _MASTER_POOL_COUNT_CACHE.get(cache_k)
        if hit is not None and hit[0] == sig[0] and hit[1] == sig[1]:
            return hit[2]
    try:
        raw = json.loads(bf.read_text(encoding="utf-8-sig"))
    except Exception:
        return 0
    from worldquant_brain.telemetry_contract import extract_ai_pool_batch_items
    _items, cnt = extract_ai_pool_batch_items(raw)
    if cnt == 0 and isinstance(raw, dict):
        cnt = int(raw.get("total_candidates") or raw.get("pending_count") or raw.get("count") or 0)
    if use_cache:
        _MASTER_POOL_COUNT_CACHE[cache_k] = (sig[0], sig[1], cnt)
    return cnt


def _load_cloud_ai_pool_summary(
    root: Path,
    state_dir: Path | None = None,
    *,
    now_taipei_dt: datetime | None = None,
) -> dict[str, int]:
    """Summarize cloud AI-tuned alpha batches generated and dispatched in the current logical Taipei day."""
    import sqlite3

    now_tpe = now_taipei_dt or datetime.now(TAIPEI_TZ)
    reset_h = _resolve_brain_report_reset_hour()
    win_start_tpe = now_tpe.replace(hour=reset_h, minute=0, second=0, microsecond=0)
    if now_tpe < win_start_tpe:
        win_start_tpe -= timedelta(days=1)
    win_start_stamp = win_start_tpe.strftime("%Y%m%d_%H%M")
    win_start_ts = win_start_tpe.timestamp()
    win_start_utc_iso = win_start_tpe.astimezone(timezone.utc).isoformat()

    out = {
        "window_batches": 0,
        "window_generated": 0,
        "window_dispatched": 0,
        "window_pending": 0,
        "total_dispatched": 0,
        "master_total": 0,
        "master_pending": 0,
    }

    pool_dir = root / "ai_tuned_alphas"
    master_mtime_utc_iso: str | None = None
    active_non_master_total = 0
    if pool_dir.is_dir():
        master_path = pool_dir / "ai_tuned_batch_master.json"
        if master_path.is_file():
            out["master_total"] = _count_batch_candidates_fast(master_path, use_cache=True)
            try:
                master_mtime_utc_iso = datetime.fromtimestamp(
                    master_path.stat().st_mtime,
                    tz=timezone.utc,
                ).isoformat()
            except OSError:
                master_mtime_utc_iso = None

        ymds = {win_start_tpe.strftime("%Y%m%d"), now_tpe.strftime("%Y%m%d")}
        seen_files: set[Path] = set()
        for ymd in sorted(ymds):
            for bf in sorted(pool_dir.glob(f"ai_tuned_batch_{ymd}*.json")):
                if bf in seen_files:
                    continue
                seen_files.add(bf)
                m = re.search(r"ai_tuned_batch_(\d{8})_(\d{4})", bf.name)
                if m:
                    if f"{m.group(1)}_{m.group(2)}" < win_start_stamp:
                        continue
                else:
                    try:
                        if bf.stat().st_mtime < win_start_ts:
                            continue
                    except OSError:
                        continue
                cnt = _count_batch_candidates_fast(bf, use_cache=False)
                out["window_batches"] += 1
                out["window_generated"] += cnt

        if out["master_total"] > 0:
            for bf in sorted(pool_dir.glob("ai_tuned_batch_*.json")):
                if bf.name == "ai_tuned_batch_master.json":
                    continue
                active_non_master_total += _count_batch_candidates_fast(bf, use_cache=False)

    dispatched_since_master = 0
    db_path: Path | None = None
    try:
        from data_persistence.state_paths import resolve_sqlite_path
        cand_db = resolve_sqlite_path(
            "ALPHA_VAULT_DB_PATH",
            "alpha_vault.db",
            root / "data_persistence" / "alpha_vault.db",
            local_state_dir=state_dir,
        )
        if cand_db and Path(cand_db).is_file():
            db_path = Path(cand_db)
    except Exception:
        db_path = None
    if db_path is None:
        db_candidates: list[Path] = []
        if state_dir is not None:
            db_candidates.append(state_dir / "alpha_vault.db")
        db_candidates.append(root / "data_persistence" / "alpha_vault.db")
        db_path = next((p for p in db_candidates if p.is_file()), None)
    if db_path is not None:
        conn = None
        try:
            conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=3.0)
            has_tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ai_tuned_ingest_history'"
            ).fetchone()
            if has_tbl:
                row_tot = conn.execute("SELECT COUNT(*) FROM ai_tuned_ingest_history").fetchone()
                out["total_dispatched"] = int(row_tot[0] or 0) if row_tot else 0
                win_start_dt = datetime.fromisoformat(win_start_utc_iso.replace("Z", "+00:00")).astimezone(timezone.utc)
                master_dt = datetime.fromisoformat(master_mtime_utc_iso.replace("Z", "+00:00")).astimezone(timezone.utc) if master_mtime_utc_iso else None
                for (raw_ts,) in conn.execute("SELECT ingested_at FROM ai_tuned_ingest_history WHERE ingested_at IS NOT NULL").fetchall():
                    try:
                        s_ts = str(raw_ts).strip()
                        if s_ts.endswith("Z"):
                            s_ts = s_ts[:-1] + "+00:00"
                        dt_row = datetime.fromisoformat(s_ts)
                        if dt_row.tzinfo is None:
                            dt_row = dt_row.replace(tzinfo=timezone.utc)
                        else:
                            dt_row = dt_row.astimezone(timezone.utc)
                        if dt_row >= win_start_dt:
                            out["window_dispatched"] += 1
                        if master_dt is not None and dt_row >= master_dt:
                            dispatched_since_master += 1
                    except Exception:
                        continue
        except Exception as _srm_exc:
            out["db_error"] = f"{type(_srm_exc).__name__}: {str(_srm_exc)[:120]}"
            _logger.warning("_load_cloud_ai_pool_summary DB read error on %s: %s", db_path, _srm_exc)
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception as _srm_exc:
                    _logger.debug("Suppressed %s at line_bot_handler.py close: %s", type(_srm_exc).__name__, _srm_exc)

    if out["master_total"] > 0:
        out["master_pending"] = max(0, out["master_total"] + active_non_master_total - dispatched_since_master)
        out["window_pending"] = out["master_pending"]
    else:
        out["window_pending"] = max(0, out["window_generated"] - out["window_dispatched"])
    return out


def _format_cloud_ai_pool_line(summary: dict[str, int]) -> str:
    master_total = int(summary.get("master_total", 0))
    if master_total > 0:
        return (
            f"• ☁️ 雲端 AI 彈藥庫：本輪產出 {int(summary.get('window_batches', 0))} 批"
            f" ({int(summary.get('window_generated', 0))} 支)｜"
            f"已送測 {int(summary.get('window_dispatched', 0))} 支 / "
            f"總待測 {int(summary.get('window_pending', 0))} 支"
            f"（主庫 {master_total}｜累計送測 {int(summary.get('total_dispatched', 0))} 支）"
        )
    return (
        f"• ☁️ 雲端 AI 彈藥庫：本輪產出 {int(summary.get('window_batches', 0))} 批"
        f" ({int(summary.get('window_generated', 0))} 支)｜"
        f"已送測 {int(summary.get('window_dispatched', 0))} 支 / "
        f"待測 {int(summary.get('window_pending', 0))} 支"
        f"（累計送測 {int(summary.get('total_dispatched', 0))} 支）"
    )


def _num_or(_val: Any, _default: float = 0.0) -> float:
    try:
        if _val is None or isinstance(_val, bool):
            return _default
        _fv = float(_val)
        return _fv if math.isfinite(_fv) else _default
    except (TypeError, ValueError):
        return _default


def _build_profit_report(root: Path, state_dir: Path | None = None) -> str:
    now_tpe = datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M")
    brain_pending = _load_status_snapshot(root, state_dir, "brain_pending_status.json")
    crypto_st = _load_status_snapshot(root, state_dir, "crypto_pnl_status.json")
    crypto_hb = _load_status_snapshot(root, state_dir, "crypto_bot_heartbeat.json")

    pool = brain_pending.get("candidate_pool_counts") or {}
    mstats = brain_pending.get("miner_stats") or {}
    pyr = brain_pending.get("pyramid_coverage") or {}
    exch = crypto_st.get("exchange") or {}
    sq = crypto_st.get("sqlite") or {}

    p_list = brain_pending.get("pending_alphas")
    p_total = brain_pending.get("pending_count", len(p_list) if isinstance(p_list, list) else "?")
    p_consult = len(_filter_consultant_elites(brain_pending))
    pending_str = f"{p_total}（可送菁英 {p_consult} / 舊庫存 {max(0, int(p_total) - p_consult)}）" if isinstance(p_total, int) and isinstance(p_list, list) else str(p_total)

    _upd_full = str(brain_pending.get("updated_at_taipei") or "")
    _cum_rec = _update_and_load_cumulative_miner_stats(state_dir, mstats, updated_at_taipei=_upd_full)
    _cum_tot = _cum_rec.get("totals") if isinstance(_cum_rec.get("totals"), dict) else {}
    _cum_start = str(_cum_rec.get("started_at_taipei") or "")
    m_batches = _cum_tot.get("batches", mstats.get("batches", "?"))
    m_mined = _cum_tot.get("mined", mstats.get("mined", "?"))
    m_comp = _cum_tot.get("completed", mstats.get("completed", "?"))
    m_seeds = _cum_tot.get("seeds_promoted", mstats.get("seeds_promoted", "?"))
    m_acc = _cum_tot.get("accepted", mstats.get("accepted", "?"))
    m_fail = _cum_tot.get("failed", mstats.get("failed", "?"))
    m_qf = _cum_tot.get("quota_free_sims", mstats.get("quota_free_sims", 0))
    m_upd = _upd_full[11:16]
    m_err = str(mstats.get("last_batch_error") or "").strip()
    _start_tag = f"（自 {_cum_start} 起）" if _cum_start else ""
    _qf_tag = f"（含免費 {m_qf} 支）" if isinstance(m_qf, int) and m_qf > 0 else ""
    miner_line = f"• BRAIN 今日挖礦{_start_tag}：批次 {m_batches}｜挖 {m_mined} / 完 {m_comp} / 晉級 {m_seeds} / 錄取 {m_acc} / 敗 {m_fail}{_qf_tag}"
    if m_upd:
        miner_line += f"（更新 {m_upd}）"
    if m_err:
        miner_line += f"｜⚠️ {m_err[:220]}"

    pyr_filled = pyr.get("filled_pyramids", "?")
    pyr_total = pyr.get("total_blueprint_pyramids", "?")
    _pf_today = _load_today_brain_submissions(root, state_dir)

    open_pos = exch.get("open_positions")
    _, pos_cnt, dust_cnt, gross_notional = _summarize_open_positions(open_pos)
    try:
        _eq_val = float(exch.get("total_equity_usdt") or 0.0)
    except Exception:
        _eq_val = 0.0
    exp_ratio = (gross_notional / _eq_val) if _eq_val > 0.0 else 0.0
    _dust_tag = f"(+{dust_cnt}碎倉)" if dust_cnt > 0 else ""
    pos_detail = (
        f"持倉 {pos_cnt} 筆{_dust_tag}｜名義 {gross_notional:.0f} USDT ({exp_ratio:.2f}x)"
        if pos_cnt > 0 and gross_notional > 0.0
        else f"持倉 {pos_cnt} 筆{_dust_tag}"
    )
    free_bal = exch.get("free_balance_usdt") if exch.get("free_balance_usdt") is not None else "?"
    hb_cyc = crypto_hb.get("cycle", "?")
    _init_eq = crypto_hb.get("initial_equity_usdt")
    _ex_eq = exch.get("total_equity_usdt")
    if isinstance(_ex_eq, (int, float)) and isinstance(_init_eq, (int, float)) and float(_init_eq) > 0:
        hb_pnl = float(_ex_eq) - float(_init_eq)
    else:
        hb_pnl = crypto_hb.get("pnl_usdt")
    hb_str = f"Cycle {hb_cyc}" + (f"｜本輪 {float(hb_pnl):+.2f} USDT" if isinstance(hb_pnl, (int, float)) else "")

    _ex_inc = exch.get("exchange_income") if isinstance(exch.get("exchange_income"), dict) else {}
    if int(_num_or(_ex_inc.get("records_count"), 0.0)) > 0 and _ex_inc.get("net_income_usdt") is not None:
        _net_inc = _num_or(_ex_inc.get("net_income_usdt"), 0.0)
        _comm = abs(_num_or(_ex_inc.get("commission_usdt"), 0.0))
        _fund = _num_or(_ex_inc.get("funding_fee_usdt"), 0.0)
        _sq_pnl = _num_or(sq.get("realized_pnl_usdt"), 0.0)
        _sq_adj = _num_or(sq.get("reconciliation_adjustment_usdt"), 0.0)
        if abs(_sq_adj) >= 0.01:
            _sq_line = (
                f"• Crypto 本地記帳淨損益：{_sq_pnl + _sq_adj:+.2f} USDT"
                f"（原始 {_sq_pnl:+.2f} / 對帳調整 {_sq_adj:+.2f}｜{sq.get('total_closes', 0)} 筆/勝率 {sq.get('win_rate_pct', 0.0)}%｜手續費 {_num_or(sq.get('total_fees_usdt'), 0.0):.2f}）"
            )
        else:
            _sq_line = (
                f"• Crypto 本地記帳淨損益：{_sq_pnl:+.2f} USDT"
                f"（{sq.get('total_closes', 0)} 筆/勝率 {sq.get('win_rate_pct', 0.0)}%｜手續費 {_num_or(sq.get('total_fees_usdt'), 0.0):.2f}）"
            )
        crypto_pnl_block = (
            f"• Crypto 已實現淨損益：{_net_inc:+.2f} USDT"
            f"（交易所近 {int(_num_or(_ex_inc.get('records_count'), 0.0))} 筆｜手續費 {_comm:.2f}｜資費 {_fund:+.2f}）\n"
            + _sq_line
        )
    else:
        _sq_pnl_e = _num_or(sq.get("realized_pnl_usdt"), 0.0)
        _sq_adj_e = _num_or(sq.get("reconciliation_adjustment_usdt"), 0.0)
        if abs(_sq_adj_e) >= 0.01:
            crypto_pnl_block = (
                f"• Crypto 已實現損益：{_sq_pnl_e + _sq_adj_e:+.2f} USDT"
                f"（原始 {_sq_pnl_e:+.2f} / 對帳調整 {_sq_adj_e:+.2f}｜勝率 {sq.get('win_rate_pct', 0.0)}% / {sq.get('total_closes', 0)} 筆｜手續費 {_num_or(sq.get('total_fees_usdt'), 0.0):.2f}）"
            )
        else:
            crypto_pnl_block = (
                f"• Crypto 已實現損益：{_sq_pnl_e:+.2f} USDT"
                f"（勝率 {sq.get('win_rate_pct', 0.0)}% / {sq.get('total_closes', 0)} 筆｜手續費 {_num_or(sq.get('total_fees_usdt'), 0.0):.2f}）"
            )
    _pa = crypto_st.get("pnl_attribution") if isinstance(crypto_st, dict) else {}
    if isinstance(_pa, dict) and _pa.get("ok") and isinstance(_pa.get("cumulative"), dict):
        _cf = _pa["cumulative"].get("factors") or {}
        crypto_pnl_block += (
            f"\n• Crypto 歸因：Beta {_num_or(_cf.get('directional_beta_pnl_usdt'), 0.0):+.2f}"
            f" / Alpha {_num_or(_cf.get('cross_sectional_alpha_pnl_usdt'), 0.0):+.2f}"
            f" / 資費 {_num_or(_cf.get('funding_carry_pnl_usdt'), 0.0):+.2f}"
            f" / 手續費 {_num_or(_cf.get('fee_drag_pnl_usdt'), 0.0):+.2f}"
            f" / 滑點 {_num_or(_cf.get('implementation_shortfall_pnl_usdt'), 0.0):+.2f} USDT"
        )
    _tca = crypto_st.get("tca") if isinstance(crypto_st, dict) else {}
    if isinstance(_tca, dict) and _tca.get("ok"):
        _hb_is_bps = None
        _hb_fills_n = 0
        _dt_qm_usdt = None
        _cum_is_bps = None
        _eq_hb: dict[str, Any] = {}
        try:
            _hb_snap = _load_status_snapshot(root, state_dir, "crypto_bot_heartbeat.json")
            _eq_hb_raw = _hb_snap.get("execution_quality") if isinstance(_hb_snap, dict) else {}
            _eq_hb = _eq_hb_raw if isinstance(_eq_hb_raw, dict) else {}
            if isinstance(_eq_hb, dict):
                _hb_fills_n = int(_eq_hb.get("maker_fills") or 0) + int(_eq_hb.get("taker_fills") or 0) + int(_eq_hb.get("ioc_fills") or 0)
                if _eq_hb.get("mean_is_bps") is not None:
                    _hb_is_bps = _num_or(_eq_hb.get("mean_is_bps"), 0.0)
        except Exception:
            _hb_is_bps = None
        if _hb_fills_n == 0:
            try:
                _ed_snap = _load_status_snapshot(root, state_dir, "execution_drift_report.json")
                if isinstance(_ed_snap, dict):
                    _ed_is_top = _ed_snap.get("implementation_shortfall") if isinstance(_ed_snap.get("implementation_shortfall"), dict) else {}
                    _ed_is_sub = _ed_is_top.get("implementation_shortfall") if isinstance(_ed_is_top.get("implementation_shortfall"), dict) else {}
                    _ed_val = (
                        _ed_snap.get("mean_is_bps")
                        if _ed_snap.get("mean_is_bps") is not None
                        else (
                            (_ed_snap.get("summary") or {}).get("mean_is_bps")
                            if isinstance(_ed_snap.get("summary"), dict) and (_ed_snap.get("summary") or {}).get("mean_is_bps") is not None
                            else _ed_is_sub.get("mean_bps")
                        )
                    )
                    if _ed_val is not None:
                        _cum_is_bps = _num_or(_ed_val, 0.0)
            except Exception as _ed_exc:
                _logger.debug("execution_drift_report IS fallback skipped: %s", _ed_exc)
        try:
            _dt_snap = _load_status_snapshot(root, state_dir, "crypto_digital_twin_report.json")
            _dt_fdc = _dt_snap.get("five_drift_components") if isinstance(_dt_snap, dict) else {}
            _dt_qm = _dt_fdc.get("maker_queue_miss_opportunity_cost") if isinstance(_dt_fdc, dict) else {}
            if isinstance(_dt_qm, dict) and _dt_qm.get("usdt") is not None:
                _dt_qm_usdt = _num_or(_dt_qm.get("usdt"), 0.0)
        except Exception:
            _dt_qm_usdt = None
        if _hb_fills_n > 0 and _hb_is_bps is not None:
            _is_bit = f"｜IS {_hb_is_bps:.2f}bps"
        elif _cum_is_bps is not None:
            _is_bit = f"｜IS(累計) {_cum_is_bps:.2f}bps"
        else:
            _is_bit = "｜IS(本輪0筆)"
        try:
            _mv_ioc = _eq_hb.get("maker_vs_ioc_is_bps") if isinstance(_eq_hb, dict) else None
            if _hb_fills_n > 0 and isinstance(_mv_ioc, dict) and (float(_mv_ioc.get("maker_mean_is_bps") or 0.0) != 0.0 or float(_mv_ioc.get("ioc_mean_is_bps") or 0.0) != 0.0):
                _is_bit += f"(M:{_num_or(_mv_ioc.get('maker_mean_is_bps'), 0.0):.1f}/I:{_num_or(_mv_ioc.get('ioc_mean_is_bps'), 0.0):.1f})"
        except Exception as _mv_exc:
            _logger.debug("maker_vs_ioc_is_bps format skipped: %s", _mv_exc)
        _qm_bit = f"｜漏單 {_dt_qm_usdt:+.2f}" if _dt_qm_usdt is not None else ""
        _rc_n = int(_tca.get("rapid_churn_count") or 0)
        _rc_pnl = _num_or(_tca.get("rapid_churn_realized_pnl_usdt"), 0.0)
        _rc_bit = f"｜急沖洗 {_rc_n}筆({_rc_pnl:+.2f})" if _rc_n > 0 else "｜急沖洗 0筆"
        crypto_pnl_block += (
            f"\n• Crypto TCA：Maker {_num_or(_tca.get('maker_ratio_pct'), 0.0):.1f}%"
            f"｜P557+ {_tca.get('post_p557_maker', 0)}/{_tca.get('post_p557_taker', 0)}"
            f" @{_num_or(_tca.get('post_p557_avg_fee_bps'), 0.0):.2f}bps"
            f"{_is_bit}{_qm_bit}{_rc_bit}"
        )
    _p596c = crypto_st.get("post_p596_cohort") if isinstance(crypto_st, dict) else None
    if isinstance(_p596c, dict) and _p596c.get("since_utc"):
        crypto_pnl_block += (
            f"\n• Crypto 新區間(P596+)：已平 {int(_p596c.get('closes_count') or 0)} 筆"
            f"（勝率 {_num_or(_p596c.get('win_rate_pct'), 0.0):.1f}%）"
            f"｜已實現 {_num_or(_p596c.get('realized_pnl_usdt'), 0.0):+.2f}"
            f"｜Alpha {_num_or(_p596c.get('alpha_pnl_usdt'), 0.0):+.2f}"
            f"｜M/T {int(_p596c.get('maker_fills') or 0)}/{int(_p596c.get('taker_fills') or 0)}"
        )

    brain_earn = fetch_brain_earnings_summary(state_dir=state_dir, allow_network=(state_dir is not None))
    earn_block = "\n".join(_format_brain_earnings_lines(brain_earn))
    from worldquant_brain.account_telemetry import (
        format_account_progress_line,
        format_elite_list_block,
        refresh_brain_account_telemetry,
    )
    _acct_sess = _load_brain_cookies_into_session(state_dir) if state_dir is not None else None
    _acct_tel = refresh_brain_account_telemetry(
        root=root,
        state_dir=state_dir,
        session=_acct_sess,
        allow_network=False,
    )
    if state_dir is not None and _acct_sess is not None and (not _acct_tel.get("live_fetched") or bool(_acct_tel.get("stale"))):
        _launch_bg_account_telemetry_refresh(root, state_dir, _acct_sess)
    _acct_line = format_account_progress_line(
        _acct_tel,
        submitted_count=pool.get("SUBMITTED", "?"),
        today_count=int(_lv2_resolve_regular_count(_pf_today)),
        daily_cap=_pf_today["daily_cap"],
        quota_summary_label=str(_pf_today.get("quota_summary_label") or ""),
    )
    _osm_line = ""
    try:
        _osm_snap = _load_status_snapshot(root, state_dir, "osmosis_allocation_plan.json")
        if isinstance(_osm_snap, dict) and _osm_snap.get("ok"):
            _o_elig = int(_osm_snap.get("eligible_scope_count") or 0)
            _o_req = int(_osm_snap.get("required_scopes") or 3)
            _o_lock = str(_osm_snap.get("target_lock_est") or "2027-01-03T23:59:00-05:00")[:10]
            _o_act = str(_osm_snap.get("action_needed") or "").strip()
            _o_tail = f"｜{_o_act}" if _o_act else ""
            _osm_line = f"\n• 🎯 Osmosis：{_o_elig}/{_o_req} 區達標（鎖定 {_o_lock} EST{_o_tail}）"
    except Exception as _osm_exc:
        _logger.debug("osmosis plan line skipped: %s", _osm_exc)
    _acct_line = _acct_line + _osm_line
    _sa_line = ""
    try:
        _sa_snap = _load_status_snapshot(root, state_dir, "superalpha_ready_baskets.json")
        if isinstance(_sa_snap, dict) and _sa_snap.get("ok"):
            _sa_cnt = int(_sa_snap.get("live_submitted_baskets_count") or 0)
            _sa_best = _sa_snap.get("best_live_submitted_basket") if isinstance(_sa_snap.get("best_live_submitted_basket"), dict) else None
            if _sa_cnt > 0 and _sa_best is not None:
                _sa_st = (brain_pending.get("miner_stats") or {}).get("superalpha_status") if isinstance(brain_pending, dict) else None
                _sa_rsn = str((_sa_st or {}).get("reason") or "") if isinstance(_sa_st, dict) else ""
                _sa_gate = "｜需Expert解鎖" if "EXPERT" in _sa_rsn.upper() else (f"｜{_sa_rsn[:18]}" if _sa_rsn and _sa_rsn != "ALREADY_SUBMITTED_TODAY" else "")
                _sa_line = (
                    f"\n• 🧩 SuperAlpha 就緒：{_sa_cnt} 組"
                    f"（最佳 {_sa_best.get('actual_basket_size', 0)} 支"
                    f"｜預估 {_num_or(_sa_best.get('consultant_payout_multiplier_lift'), 1.0):.2f}x"
                    f"｜S={_num_or(_sa_best.get('simulated_portfolio_sharpe'), 0.0):.2f}{_sa_gate}）"
                )
    except Exception:
        _sa_line = ""
    if _sa_line:
        _acct_line = f"{_acct_line}{_sa_line}"
    _elite_block = format_elite_list_block(brain_pending, limit=5)

    _cloud_pool_line = _format_cloud_ai_pool_line(_load_cloud_ai_pool_summary(root, state_dir))

    return (
        f"💰 收益與研究報表 ({now_tpe} UTC+8)\n"
        f"{earn_block}\n"
        f"{miner_line}\n"
        f"{_cloud_pool_line}\n"
        f"• BRAIN Pending：{pending_str}\n"
        f"{_acct_line}\n\n"
        f"• Crypto 權益：{exch.get('total_equity_usdt', '?')} USDT（{hb_str}）\n"
        f"• Crypto 可用餘額：{free_bal} USDT（{pos_detail}）\n"
        f"• Crypto 未實現損益：{exch.get('unrealized_pnl_usdt', '?')} USDT\n"
        f"{crypto_pnl_block}\n\n"
        f"{_elite_block}"
    )


def _build_deep_diagnostic_report(root: Path, state_dir: Path) -> str:
    bp = _load_status_snapshot(root, state_dir, "brain_pending_status.json")
    ms = bp.get("miner_stats") or {}
    pyr = bp.get("pyramid_coverage") or {}
    mined = int(ms.get("mined") or 0)
    comp = int(ms.get("completed") or 0)
    nm = int(ms.get("near_miss") or 0)
    s2 = int(ms.get("seeds_promoted") or 0)
    acc = int(ms.get("accepted") or 0)
    sub = int(ms.get("submitted") or 0)
    pyr_f = int(pyr.get("filled_pyramids") or 0)
    pyr_t = int(pyr.get("total_blueprint_pyramids") or 31)
    nm_rate = round(100.0 * nm / max(1, comp), 1)
    acc_rate = round(100.0 * acc / max(1, comp), 2)

    cp = _load_status_snapshot(root, state_dir, "crypto_pnl_status.json")
    ex = cp.get("exchange") or {}
    rec = cp.get("reconciliation") or {}
    mon_syms = ex.get("monitored_symbols") or []
    mm_cnt = int(rec.get("partial_fill_qty_mismatches") or 0)
    wl_count = 0
    wl_syms: list[str] = []
    try:
        wl_p = root / "data_persistence" / "approved_crypto_profiles.json"
        if wl_p.is_file():
            wl = json.loads(wl_p.read_text(encoding="utf-8", errors="ignore"))
            profs = wl.get("profiles") or []
            wl_count = len(profs)
            wl_syms = sorted({str(p.get("symbol") or "") for p in profs if isinstance(p, dict) and p.get("symbol")})
    except Exception as _wl_exc:
        _logger.debug("_build_deep_diagnostic_report whitelist read skipped: %s", _wl_exc)
        wl_count = 0

    try:
        import sqlite3 as _sq3
        db_p = state_dir / "system_state.db"
        if db_p.is_file():
            _conn = _sq3.connect(f"file:{db_p.as_posix()}?mode=ro", uri=True, timeout=2.0)
            try:
                _reconciled_oids: set[str] = set()
                _has_log = _conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ledger_reconciliation_log'"
                ).fetchone()
                if _has_log:
                    _rec_rows = _conn.execute(
                        "SELECT exchange_order_id FROM ledger_reconciliation_log WHERE action='MARK_PARTIALLY_FILLED' AND exchange_order_id IS NOT NULL"
                    ).fetchall()
                    _reconciled_oids = {str(r[0] or "").strip() for r in _rec_rows if str(r[0] or "").strip()}
                _mm_rows = _conn.execute(
                    """
                    SELECT o.exchange_order_id, UPPER(COALESCE(o.status, '')), UPPER(COALESCE(i.state, ''))
                    FROM orders o
                    INNER JOIN idempotent_orders i ON o.exchange_order_id = i.exchange_order_id
                    WHERE o.exchange_order_id IS NOT NULL AND o.exchange_order_id != ''
                      AND i.amount IS NOT NULL AND o.amount IS NOT NULL
                      AND ABS(o.amount - i.amount) > 1e-6
                    """
                ).fetchall()
                mm_cnt = sum(
                    1
                    for _oid, _ost, _ist in _mm_rows
                    if not ((_ost == "PARTIALLY_FILLED" and _ist == "PARTIALLY_FILLED") or (str(_oid or "").strip() in _reconciled_oids))
                )
            finally:
                _conn.close()
    except Exception as _diag_exc:
        _logger.debug("_build_deep_diagnostic_report sqlite check skipped: %s", _diag_exc)

    fb_line = ""
    try:
        fb_raw = _load_status_snapshot(root, state_dir, "continuous_feedback_state.json")
        if isinstance(fb_raw, dict) and fb_raw:
            fb_b = fb_raw.get("brain") if isinstance(fb_raw.get("brain"), dict) else {}
            fb_c = fb_raw.get("crypto") if isinstance(fb_raw.get("crypto"), dict) else {}
            fb_parts: list[str] = []
            r_thr = fb_b.get("recommended_corr_threshold")
            c_auc = fb_b.get("corr_auc")
            p_auc = fb_b.get("pass_auc")
            c_rec = fb_b.get("val_corr_recall")
            c_ece = fb_b.get("corr_ece")
            auc_bits: list[str] = []
            if p_auc is not None:
                auc_bits.append(f"pAUC {_num_or(p_auc, 0.0):.3f}")
            if c_auc is not None:
                auc_bits.append(f"corrAUC {_num_or(c_auc, 0.0):.3f}")
            if c_rec is not None:
                auc_bits.append(f"rec {_num_or(c_rec, 0.0):.2f}")
            if c_ece is not None:
                auc_bits.append(f"ECE {_num_or(c_ece, 0.0):.3f}")
            if r_thr is not None or auc_bits:
                auc_txt = f" ({' / '.join(auc_bits)})" if auc_bits else ""
                thr_txt = f"thr={_num_or(r_thr, 0.0):.2f}" if r_thr is not None else "thr=N/A"
                fb_parts.append(f"Surrogate {thr_txt}{auc_txt}")
            hrp_w = fb_c.get("hrp_weights") if isinstance(fb_c.get("hrp_weights"), dict) else {}
            if hrp_w:
                hrp_txt = "/".join(f"{k.split('/')[0]} {_num_or(v, 0.0)*100:.0f}%" for k, v in sorted(hrp_w.items()))
                vr_val = fb_c.get("vol_regime_scale")
                vr_txt = f" VR={_num_or(vr_val, 1.0):.2f}x" if vr_val is not None else ""
                fb_parts.append(f"HRP {hrp_txt}{vr_txt}")
            l3_sh = fb_c.get("leg3_shadow") if isinstance(fb_c.get("leg3_shadow"), dict) else {}
            if l3_sh:
                _l3_strats = l3_sh.get("strategies") if isinstance(l3_sh.get("strategies"), dict) else l3_sh
                _b_sh = _l3_strats.get("B_cs_momentum_reversal_1d_c0") if isinstance(_l3_strats.get("B_cs_momentum_reversal_1d_c0"), dict) else {}
                _c_sh = _l3_strats.get("C_btc_resid_momentum_1d_c1") if isinstance(_l3_strats.get("C_btc_resid_momentum_1d_c1"), dict) else {}
                if _b_sh or _c_sh:
                    fb_parts.append(
                        f"[SHADOW] Leg3 B Sh={_num_or(_b_sh.get('m4_sharpe'), 0.0):.2f} / C Sh={_num_or(_c_sh.get('m4_sharpe'), 0.0):.2f}"
                    )
            cooled_rd = [str(r) for r in (fb_b.get("cooled_down_region_delays") or []) if str(r).strip()]
            cooled = cooled_rd or [str(r) for r in (fb_b.get("cooled_down_regions") or []) if str(r).strip()]
            if cooled:
                _d0_ex = " (D0豁免)" if bool(fb_b.get("usa_d0_exempt_from_cooldown", False)) else ""
                fb_parts.append(f"冷卻 {','.join(cooled[:4])}{_d0_ex}")
            ws_fb = fb_b.get("whitespace_discovery") if isinstance(fb_b.get("whitespace_discovery"), dict) else {}
            if ws_fb:
                if bool(ws_fb.get("skipped")) and str(ws_fb.get("reason") or "") == "EVQ_SUFFICIENT":
                    ws_pend = int(_num_or(ws_fb.get("evq_pending_before"), 0))
                    fb_parts.append(f"空白EVQ充足({ws_pend}筆)")
                elif ws_fb.get("enqueued") is not None:
                    ws_enq = int(_num_or(ws_fb.get("enqueued"), 0))
                    fb_parts.append(f"空白補血 {ws_enq}筆")
            raw_mults = fb_c.get("symbol_risk_multipliers") if isinstance(fb_c.get("symbol_risk_multipliers"), dict) else {}
            act_mults = [
                f"{k}={float(v):.2f}x"
                for k, v in sorted(raw_mults.items())
                if isinstance(v, (int, float)) and abs(float(v) - 1.0) > 1e-4
            ]
            if act_mults:
                fb_parts.append(f"風控乘數 {' / '.join(act_mults[:4])}")
            if fb_parts:
                fb_line = f"\n• 持續回饋：{'｜'.join(fb_parts)}"
    except Exception as _fb_exc:
        _logger.debug("_build_deep_diagnostic_report continuous_feedback read skipped: %s", _fb_exc)

    srm_line = ""
    try:
        cb_open = 0
        cb_p = state_dir / "miner_circuit_breaker.json"
        if cb_p.is_file():
            cb_raw = json.loads(cb_p.read_text(encoding="utf-8", errors="ignore"))
            subs = cb_raw.get("submodules") if isinstance(cb_raw, dict) else {}
            if isinstance(subs, dict):
                cb_open = sum(1 for v in subs.values() if isinstance(v, dict) and str(v.get("status") or "").upper() == "OPEN")
        ev_pend, ev_neg, ev_p1 = 0, 0, 0
        evq_p = state_dir / "ev_priority_queue.db"
        if evq_p.is_file():
            import sqlite3 as _srm_sq3
            ev_conn = _srm_sq3.connect(f"file:{evq_p.as_posix()}?mode=ro", uri=True, timeout=2.0)
            try:
                rp = ev_conn.execute("SELECT COUNT(*) FROM ev_priority_queue WHERE status = 'PENDING'").fetchone()
                rn = ev_conn.execute("SELECT COUNT(*) FROM negative_hypotheses").fetchone()
                ev_pend = int(rp[0] or 0) if rp else 0
                ev_neg = int(rn[0] or 0) if rn else 0
                ev_cols = {str(r[1]) for r in ev_conn.execute("PRAGMA table_info(ev_priority_queue)").fetchall()}
                if "popped_at_utc" in ev_cols:
                    r_p1 = ev_conn.execute("SELECT COUNT(*) FROM ev_priority_queue WHERE status = 'POPPED' AND popped_at_utc >= ?", ((datetime.now(timezone.utc) - timedelta(hours=1)).isoformat(),)).fetchone()
                    ev_p1 = int(r_p1[0] or 0) if r_p1 else 0
            finally:
                ev_conn.close()
        fee_bps, is_bps, drag_bps, dr_alerts = 0.0, 0.0, 0.0, 0
        dr_p = root / "data_persistence" / "execution_drift_report.json"
        if dr_p.is_file():
            dr_raw = json.loads(dr_p.read_text(encoding="utf-8", errors="ignore"))
            is_top = dr_raw.get("implementation_shortfall") if isinstance(dr_raw, dict) and isinstance(dr_raw.get("implementation_shortfall"), dict) else {}
            is_sub = is_top.get("implementation_shortfall") if isinstance(is_top.get("implementation_shortfall"), dict) else {}
            fee_bps = float(is_top.get("avg_fee_bps") or 0.0)
            is_bps = float(is_sub.get("mean_bps") or 0.0)
            drag_bps = float(is_top.get("total_exec_drag_bps") or 0.0)
            dr_alerts = len(is_top.get("alerts") or [])
        srm_line = f"\n• SRM 健康度：熔斷 OPEN={cb_open}｜EVQ {ev_pend}/{ev_neg} (1h:{ev_p1})｜漂移費 {fee_bps:.2f}bps / IS {is_bps:.2f}bps / 拖累 {drag_bps:.1f}bps (告警 {dr_alerts})"
        if comp >= 50 and acc == 0:
            srm_line += "\n• ⚠️ 告警：BRAIN 今日 completed≥50 但 accepted=0"
        rc_p = state_dir / "rclone_sync_status.json"
        if rc_p.is_file():
            rc_raw = json.loads(rc_p.read_text(encoding="utf-8", errors="ignore"))
            if isinstance(rc_raw, dict):
                srm_line += f"\n• 鏡像同步：{rc_raw.get('mode', '?')} exit={rc_raw.get('exit_code', '?')} conflicts={rc_raw.get('conflict_count', 0)}"
    except Exception as _srm_exc:
        _logger.debug("_build_deep_diagnostic_report srm check skipped: %s", _srm_exc)

    mon_str = ", ".join(str(x) for x in (mon_syms or wl_syms)[:6]) or "無"
    recon_icon = "🟢 0 異常" if mm_cnt == 0 else f"🟡 {mm_cnt} 筆差異"
    _diag_sq_raw = rec.get("sqlite_clean_realized_pnl_usdt", "N/A")
    _diag_adj = _num_or(rec.get("reconciliation_adjustment_usdt"), 0.0) if "reconciliation_adjustment_usdt" in rec else 0.0
    _diag_adj_total = rec.get("sqlite_adjusted_realized_pnl_usdt", rec.get("adjusted_realized_pnl_usdt"))
    _diag_sq_disp = f"{_diag_adj_total} (調整 {_diag_adj:+.2f})" if (_diag_adj_total is not None and abs(_diag_adj) >= 0.01) else str(_diag_sq_raw)
    return (
        f"🔬 系統深度診斷 (免額度 Reply)\n"
        f"• BRAIN 24h 漏斗：挖 {mined} → 完 {comp} → NM {nm} ({nm_rate}%) → S2 {s2} → 錄取 {acc} ({acc_rate}%) → 已交 {sub}\n"
        f"• Master Pyramid：{pyr_f}/{pyr_t} ({round(100.0 * pyr_f / max(1, pyr_t), 1)}%)\n"
        f"• Crypto 白名單：{wl_count} 組 ({mon_str})\n"
        f"• 帳本對帳：{recon_icon}｜SQLite {_diag_sq_disp} vs EX {rec.get('exchange_recent_net_usdt', 'N/A')} USDT"
        f"{fb_line}"
        f"{srm_line}"
    )


def handle_line_text_command(
    text: str,
    *,
    reply_token: str = "",
    user_id: str = "",
    root: Path | None = None,
    state_dir: Path | None = None,
    replier=send_line_reply_message,
    pusher=send_line_push_message,
    async_persona: bool = True,
) -> dict[str, Any]:
    """Process a verified LINE user text command."""
    allowed_uid = os.getenv("LINE_USER_ID", "").strip()
    if allowed_uid and user_id != allowed_uid:
        return {"ok": False, "ignored": True, "reason": "UNAUTHORIZED_LINE_USER"}

    cmd = " ".join(str(text or "").strip().split())
    low = cmd.lower()
    proj_root = root or Path(__file__).resolve().parent.parent
    sdir = state_dir or resolve_local_state_dir()

    def _replier_with_notices(rt: str, msgs: list[str], *, include_pending: bool = True) -> Any:
        out_msgs = [str(m) for m in (msgs or []) if str(m).strip()]
        if include_pending and out_msgs and len(out_msgs) < 5:
            try:
                pending = pop_pending_line_notices(sdir)
                if pending:
                    auth_state = _load_json_safe(_auth_state_path(sdir))
                    has_persona_ok = any(
                        isinstance(x, dict) and (str(x.get("category") or "").lower() == "persona_ok" or "persona 驗證成功" in str(x.get("text") or "").lower())
                        for x in pending
                    )
                    if has_persona_ok or not bool(auth_state.get("biometrics_required", False)):
                        pending = [x for x in pending if isinstance(x, dict) and not _is_stale_persona_notice_item(x)]
                if pending:
                    summary_lines = ["🔔 背景任務執行結果（免額度回覆）："]
                    for it in pending:
                        summary_lines.append(f"[{it.get('at', '')}] {it.get('text', '')}")
                    out_msgs.append("\n".join(summary_lines))
            except Exception as _pend_exc:
                _logger.debug("_replier_with_notices pending notice pop skipped: %s", _pend_exc)
        return replier(rt, out_msgs[:5])

    _route_key = _lv2_classify_command(cmd)
    if _route_key == "quota_status" and low in ("配額", "quota"):
        rep = _build_today_submissions_report(proj_root, sdir)
        if reply_token:
            _replier_with_notices(reply_token, [rep])
        return {"ok": True, "action": "QUOTA_STATUS", "route": _route_key, "text": rep, "message": rep}

    if cmd in ("Persona 驗證", "驗證", "重登") or low in ("persona", "reauth", "login"):
        cooldown_until = _is_auth_cooldown_active(sdir)
        if cooldown_until:
            msg = f"⏳ BRAIN 登入目前在 429 冷卻中（至 {cooldown_until}），請待冷卻結束後再試，以免延長限流。"
            if reply_token:
                _replier_with_notices(reply_token, [msg])
            return {"ok": False, "action": "PERSONA_COOLDOWN", "cooldown_until": cooldown_until}
        chal = request_brain_persona_challenge(state_dir=sdir)
        if chal.get("status") == "ALREADY_AUTHENTICATED":
            msg = "✅ 目前 BRAIN Session 仍有效（已續期），無需重新刷臉驗證。"
            if reply_token:
                _replier_with_notices(reply_token, [msg])
            return {"ok": True, "action": "ALREADY_AUTHENTICATED", "message": msg}
        if chal.get("status") == "PERSONA_REQUIRED":
            purl = str(chal["persona_url"])
            no_push_hint = ""
            if is_no_token_reply_only() or get_line_push_health_banner(sdir):
                no_push_hint = "\n\n💡 目前使用免推播額度回覆（no-token reply），完成驗證後請點「查結果」或傳「ok」，系統會立刻回覆成功／失敗！"
            msg = (
                f"🔐 請於 3 分鐘內完成 Persona 驗證：\n{purl}\n\n"
                f"系統將於背景自動輪詢換取新 Session，完成後會回報結果並重啟 Quant_BrainMiner。{no_push_hint}"
            )
            if reply_token:
                _replier_with_notices(reply_token, [msg], include_pending=False)
            if async_persona:
                global _PERSONA_POLL_ACTIVE, _PERSONA_POLL_GEN
                with _PERSONA_POLL_LOCK:
                    _PERSONA_POLL_GEN += 1
                    my_gen = _PERSONA_POLL_GEN
                    _PERSONA_POLL_ACTIVE = True

                def _run_persona_poller() -> None:
                    global _PERSONA_POLL_ACTIVE
                    try:
                        poll_and_complete_persona(
                            persona_url=purl,
                            session=chal["session"],
                            state_dir=sdir,
                            pusher=pusher,
                            notify_push=True,
                            cancel_check=lambda: _PERSONA_POLL_GEN != my_gen,
                        )
                    finally:
                        with _PERSONA_POLL_LOCK:
                            if _PERSONA_POLL_GEN == my_gen:
                                _PERSONA_POLL_ACTIVE = False

                t = threading.Thread(target=_run_persona_poller, daemon=True)
                t.start()
            return {"ok": True, "action": "PERSONA_DISPATCHED", "persona_url": purl, "message": msg}
        msg = f"⚠️ 無法取得 Persona 連結：{chal.get('error', '未知錯誤')} (HTTP {chal.get('http_status', '?')})"
        if reply_token:
            _replier_with_notices(reply_token, [msg])
        return {"ok": False, "action": "PERSONA_FAILED", "detail": chal, "message": msg}

    if cmd in ("查結果", "驗證結果", "待讀通知", "剛才結果", "完成", "完成了", "結果", "檢查", "成功了嗎", "失敗了嗎") or low in ("result", "results", "notices", "ok", "check"):
        notices = pop_pending_line_notices(sdir)
        has_ok_notice = any(isinstance(it, dict) and str(it.get("category") or "") == "persona_ok" for it in notices)
        claim = None if has_ok_notice else try_claim_pending_persona_from_state(sdir)
        banner = get_line_push_health_banner(sdir)
        parts: list[str] = []
        if claim and claim.get("ok"):
            parts.append(str(claim["message"]))
            notices = [
                it
                for it in notices
                if not (isinstance(it, dict) and str(it.get("category") or "") in ("persona_fail", "persona_timeout"))
            ]
        elif claim and claim.get("expired"):
            parts.append(f"❌ 目前暫存的 Persona 驗證連結已過期失效 (HTTP {claim.get('status_code')})，請點選「Persona 驗證」取得新連結。")
        if notices:
            parts.append("🔔 近期背景執行結果：")
            for it in notices:
                parts.append(f"[{it.get('at', '')}] {it.get('text', '')}")
        elif not parts:
            if _PERSONA_POLL_ACTIVE:
                parts.append("⏳ Persona 驗證仍在背景輪詢中（尚未偵測到手機完成驗證），請確認網頁顯示通過後幾秒再傳「ok」或點「查結果」。")
            else:
                parts.append("📭 目前沒有待領取的背景完成通知。")
        if banner:
            parts.append(banner)
        msg = "\n".join(parts)
        if reply_token:
            replier(reply_token, [msg])
        return {"ok": True, "action": "CHECK_RESULTS", "notice_count": len(notices), "message": msg}

    if cmd in ("即時狀態", "狀態") or low == "status":
        msg = _build_status_report(proj_root, sdir)
        try:
            msg = _append_recent_notices_preserving_overflow(msg, sdir, limit=3)
        except Exception as _srm_exc:
            _logger.debug("Suppressed %s at line_bot_handler.py:%d: %s", type(_srm_exc).__name__, 2292, _srm_exc)
        if reply_token:
            replier(reply_token, [msg])
        return {"ok": True, "action": "STATUS", "message": msg}

    if cmd in ("收益報表", "報表") or low in ("pnl", "report"):
        msg = _build_profit_report(proj_root, sdir)
        try:
            msg = _append_recent_notices_preserving_overflow(msg, sdir, limit=3)
        except Exception as _srm_exc:
            _logger.debug("Suppressed %s at line_bot_handler.py:%d: %s", type(_srm_exc).__name__, 2305, _srm_exc)
        if reply_token:
            replier(reply_token, [msg])
        return {"ok": True, "action": "REPORT", "message": msg}

    if cmd in ("告警已讀", "已讀") or low == "ack":
        for wd_name in ("watchdog_restart_state.json", "brain_watchdog_state.json"):
            wd_p = sdir / wd_name
            if wd_p.exists():
                wd = _load_json_safe(wd_p)
                wd["crash_loop_count"] = 0
                wd["backoff_until_utc"] = None
                wd["restart_timestamps_utc"] = []
                _write_json_atomic(wd_p, wd)
        msg = "✅ 已清除看門狗告警與退避狀態。"
        if reply_token:
            _replier_with_notices(reply_token, [msg])
        return {"ok": True, "action": "ACK"}

    if cmd in ("平滑重啟", "重啟", "全套重啟") or low in ("restart", "restart_all"):
        include_crypto = cmd == "全套重啟" or low == "restart_all"
        ok = schedule_detached_full_restart(proj_root, include_crypto=include_crypto)
        target_label = "Quant_BrainMiner + LINE Webhook + CryptoBot" if include_crypto else "Quant_BrainMiner + LINE Webhook"
        msg = (
            f"🔄 已排程背景平滑重啟（{target_label}），約 5 秒內自動重啟並載入最新補包；完成後可點「查結果」或傳「ok」免額度確認。"
            if ok
            else "⚠️ 重啟指令僅支援 Windows 排程主機。"
        )
        if reply_token:
            _replier_with_notices(reply_token, [msg])
        return {"ok": ok, "action": "RESTART"}

    if cmd in ("詳細說明", "報表說明", "指標說明") or low in ("glossary", "explain"):
        msg = _build_report_glossary()
        if reply_token:
            _replier_with_notices(reply_token, [msg])
        return {"ok": True, "action": "GLOSSARY", "message": msg}

    if cmd in ("今日已提交", "今日提交", "今天已提交", "已提交") or low in ("today", "submitted"):
        msg = _build_today_submissions_report(proj_root, sdir)
        if reply_token:
            _replier_with_notices(reply_token, [msg])
        return {"ok": True, "action": "TODAY_SUBMISSIONS", "message": msg}

    if cmd in ("Labs 橋接", "Labs橋接", "Labs狀態", "Labs") or low in ("labs", "labs_bridge"):
        msg = _build_labs_bridge_report(proj_root)
        if reply_token:
            _replier_with_notices(reply_token, [msg])
        return {"ok": True, "action": "LABS_BRIDGE", "message": msg}

    if cmd in ("更新選單", "刷新選單", "更新面板") or low in ("refresh_menu", "rich_menu"):
        try:
            from scripts.line_ops_cli import run_rich_menu
            rc = int(run_rich_menu())
            ok_menu = (rc == 0)
        except Exception:
            ok_menu = False
        msg = "✅ 已更新 LINE 3x3 圖文選單（服務體檢／領取通知／測試與推送），請重開聊天室確認。" if ok_menu else "⚠️ 更新 LINE 圖文選單失敗，請檢查 LINE_CHANNEL_ACCESS_TOKEN。"
        if reply_token:
            _replier_with_notices(reply_token, [msg])
        return {"ok": ok_menu, "action": "REFRESH_MENU", "message": msg}

    if cmd in ("領取通知", "收件匣", "未讀", "未讀通知") or low in ("inbox", "free", "unread"):
        msg = _build_zero_quota_inbox_reply(proj_root, sdir)
        if reply_token:
            replier(reply_token, [msg])
        return {"ok": True, "action": "FREE_REPLY_INBOX", "message": msg}

    if cmd in ("服務體檢", "體檢", "系統體檢") or low in ("health", "service_health"):
        msg = _build_service_health_report(proj_root, sdir)
        if reply_token:
            _replier_with_notices(reply_token, [msg])
        return {"ok": True, "action": "SERVICE_HEALTH", "message": msg}

    if cmd == "重啟服務" or cmd.startswith("重啟服務 ") or low == "restart service" or low.startswith("restart service "):
        parts = cmd.split(maxsplit=1) if cmd.startswith("重啟服務") else cmd.split(maxsplit=2)[-1:]
        tgt = parts[1].strip() if (cmd.startswith("重啟服務") and len(parts) > 1) else (parts[0].strip() if (not cmd.startswith("重啟服務") and parts and low != "restart service") else "")
        if not tgt:
            msg = "請指定要重啟的服務：重啟服務 <miner|crypto|webhook|webui|all>"
            if reply_token:
                _replier_with_notices(reply_token, [msg])
            return {"ok": False, "action": "RESTART_SERVICE", "message": msg}
        ok_rs, msg = _trigger_targeted_service_restart(tgt, proj_root, sdir)
        if reply_token:
            _replier_with_notices(reply_token, [msg])
        return {"ok": ok_rs, "action": "RESTART_SERVICE", "target": tgt.lower(), "message": msg}

    if cmd in ("診斷", "深度診斷", "日報") or low in ("diag", "funnel", "diagnostic"):
        msg = _build_deep_diagnostic_report(proj_root, sdir)
        if reply_token:
            _replier_with_notices(reply_token, [msg])
        return {"ok": True, "action": "DEEP_DIAGNOSTIC", "message": msg}

    if cmd in ("帳號進度", "顧問進度", "帳號狀態") or low in ("account", "progress"):
        from worldquant_brain.account_telemetry import (
            format_account_progress_line,
            refresh_brain_account_telemetry,
        )
        _acct_sess = _load_brain_cookies_into_session(sdir)
        _acct_tel = refresh_brain_account_telemetry(
            root=proj_root,
            state_dir=sdir,
            session=_acct_sess,
            allow_network=False,
        )
        if _acct_sess is not None and (not _acct_tel.get("live_fetched") or bool(_acct_tel.get("stale"))):
            _launch_bg_account_telemetry_refresh(proj_root, sdir, _acct_sess)
        _bp = _load_status_snapshot(proj_root, sdir, "brain_pending_status.json")
        _pool = _bp.get("candidate_pool_counts") or {}
        _td = _load_today_brain_submissions(proj_root, sdir)
        _line = format_account_progress_line(
            _acct_tel,
            submitted_count=_pool.get("SUBMITTED", "?"),
            today_count=int(_lv2_resolve_regular_count(_td)),
            daily_cap=_td["daily_cap"],
            quota_summary_label=str(_td.get("quota_summary_label") or ""),
        )
        _miss = _acct_tel.get("pyramid_missing_themes") or []
        _miss_str = "、".join(str(x) for x in _miss[:5]) if _miss else "無"
        msg = f"{_line}\n• Pyramid 缺口主題：{_miss_str}"
        if reply_token:
            _replier_with_notices(reply_token, [msg])
        return {"ok": True, "action": "ACCOUNT_PROGRESS", "message": msg}

    if cmd in ("持倉與菁英", "持倉明細", "持倉", "菁英", "菁英列表") or low in ("positions", "elites", "top"):
        msg = _build_positions_and_elites_report(proj_root, sdir)
        if reply_token:
            _replier_with_notices(reply_token, [msg])
        return {"ok": True, "action": "POSITIONS_ELITES", "message": msg}

    if cmd in ("官網連結", "官網", "連結", "說明", "選單") or low in ("wq_brain", "links", "help", "menu"):
        msg = _build_official_links_message()
        if reply_token:
            _replier_with_notices(reply_token, [msg])
        return {"ok": True, "action": "OFFICIAL_LINKS", "message": msg}

    try:
        from notifications.line_remote_ops import handle_remote_ops_command as _p247_remote_ops
        _ro_out = _p247_remote_ops(
            cmd,
            proj_root=proj_root,
            reply_token=reply_token,
            user_id=user_id,
            replier=_replier_with_notices,
            pusher=pusher,
            async_exec=async_persona,
        )
        if _ro_out is not None:
            return _ro_out
    except Exception as _ro_exc:
        if reply_token:
            _replier_with_notices(reply_token, [f"⚠️ 遠端運維模組錯誤：{_ro_exc}"])
        return {"ok": False, "action": "REMOTE_OPS_ERROR", "error": str(_ro_exc)}

    if cmd in ("嗨", "你好", "哈囉", "早", "早安", "午安", "晚安", "謝謝", "感謝", "收到") or low in ("hi", "hey", "thanks", "thx"):
        greet_msg = "收到 👍 目前系統正常運行中。要看數據可直接點選單，或輸入「報表」、「狀態」、「菁英」、「已提交」。"
        if reply_token:
            _replier_with_notices(reply_token, [greet_msg])
        return {"ok": True, "action": "NOOP", "message": greet_msg}

    _has_task_verb = any(
        tok in low
        for tok in ("幫我", "修復", "修改", "新增", "建立", "實作", "升級", "調整", "處理", "寫一個", "補包", "調查", "研究", "交辦", "任務", "todo")
    )
    _is_report_q = any(
        tok in low
        for tok in ("收益", "賺", "賠", "虧", "損益", "權益", "餘額", "pnl", "挖礦", "進度", "alpha", "送出", "提交", "菁英", "持倉", "狀態", "怎樣", "如何", "多少", "幾支", "為什麼", "怎麼")
    )
    if _is_report_q and not _has_task_verb:
        if any(tok in low for tok in ("送出", "提交", "幾支")) and "幣" not in low and "虧" not in low and "賺" not in low:
            msg = _build_today_submissions_report(proj_root, sdir)
            if reply_token:
                _replier_with_notices(reply_token, [msg])
            return {"ok": True, "action": "TODAY_SUBMISSIONS_NLP", "message": msg}
        if any(tok in low for tok in ("菁英", "持倉", "倉位")) and "收益" not in low:
            msg = _build_positions_and_elites_report(proj_root, sdir)
            if reply_token:
                _replier_with_notices(reply_token, [msg])
            return {"ok": True, "action": "POSITIONS_ELITES_NLP", "message": msg}
        if any(tok in low for tok in ("收益", "賺", "賠", "虧", "損益", "權益", "餘額", "幣", "挖礦", "alpha", "pnl")):
            msg = _build_profit_report(proj_root, sdir)
            if reply_token:
                _replier_with_notices(reply_token, [msg])
            return {"ok": True, "action": "REPORT_NLP", "message": msg}
        msg = _build_status_report(proj_root, sdir)
        if reply_token:
            _replier_with_notices(reply_token, [msg])
        return {"ok": True, "action": "STATUS_NLP", "message": msg}

    if _has_task_verb or len(cmd) >= 24:
        try:
            from notifications.line_remote_ops import capture_natural_language_inbox as _p248_inbox
            _inb_out = _p248_inbox(
                cmd,
                proj_root=proj_root,
                reply_token=reply_token,
                user_id=user_id,
                replier=_replier_with_notices,
            )
            if _inb_out is not None:
                return _inb_out
        except Exception as _srm_exc:
            _logger.debug("Suppressed %s at line_bot_handler.py:%d: %s", type(_srm_exc).__name__, 2511, _srm_exc)

    if cmd and reply_token:
        _replier_with_notices(
            reply_token,
            ["無法識別的指令，想查詢可直接問「現在狀況」或點選「收益報表」「即時狀態」「帳號進度」「測試與推送」；若要指派工程工作請用「交辦 <內容>」。"],
        )
    return {"ok": True, "action": "NOOP", "text": cmd}


def process_line_webhook_payload(
    raw_body: bytes,
    signature_b64: str,
    *,
    root: Path | None = None,
    state_dir: Path | None = None,
    channel_secret: str | None = None,
    replier=send_line_reply_message,
    pusher=send_line_push_message,
    async_persona: bool = True,
) -> tuple[int, dict[str, Any]]:
    """Validate signature and dispatch all text message events from LINE Webhook POST."""
    if not verify_line_signature(raw_body, signature_b64, channel_secret=channel_secret):
        return 401, {"ok": False, "error": "INVALID_LINE_SIGNATURE"}
    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except Exception:
        return 400, {"ok": False, "error": "INVALID_JSON"}
    if not isinstance(payload, dict):
        return 400, {"ok": False, "error": "INVALID_JSON"}

    raw_events = payload.get("events")
    events = raw_events if isinstance(raw_events, list) else []
    outcomes: list[dict[str, Any]] = []
    for ev in events:
        if not isinstance(ev, dict):
            continue
        if ev.get("type") == "message" and isinstance(ev.get("message"), dict):
            if ev["message"].get("type") == "text":
                uid = str((ev.get("source") or {}).get("userId") or "")
                rt = str(ev.get("replyToken") or "")
                txt = str(ev["message"].get("text") or "")
                outcomes.append(
                    handle_line_text_command(
                        txt,
                        reply_token=rt,
                        user_id=uid,
                        root=root,
                        state_dir=state_dir,
                        replier=replier,
                        pusher=pusher,
                        async_persona=async_persona,
                    )
                )
    return 200, {"ok": True, "processed": len(outcomes), "outcomes": outcomes}

_P335_CRYPTO_REPORT_ACCURACY = True

_P341_LINE_FULL_SMOOTH_RESTART = True
