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
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests

from notifications.line_notifier import (
    DEFAULT_BRAIN_LOGIN_URL,
    TAIPEI_TZ,
    _load_json_safe,
    _write_json_atomic,
    resolve_local_state_dir,
    send_line_push_message,
)

LINE_REPLY_ENDPOINT = "https://api.line.me/v2/bot/message/reply"
BRAIN_BASE_URL = "https://api.worldquantbrain.com"


def verify_line_signature(body_bytes: bytes, signature_b64: str, channel_secret: str | None = None) -> bool:
    """Verify X-Line-Signature using HMAC-SHA256."""
    secret = (
        channel_secret
        if channel_secret is not None
        else os.getenv("LINE_CHANNEL_SECRET", "")
    ).strip()
    if not secret or not signature_b64:
        return False
    digest = hmac.new(secret.encode("utf-8"), body_bytes, hashlib.sha256).digest()
    expected = base64.b64encode(digest).decode("ascii")
    return hmac.compare_digest(expected, signature_b64.strip())


def send_line_reply_message(
    reply_token: str,
    messages: list[str],
    *,
    channel_access_token: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Reply to a LINE webhook event using replyToken (free, does not count against monthly push quota)."""
    token = (
        channel_access_token
        if channel_access_token is not None
        else os.getenv("LINE_CHANNEL_ACCESS_TOKEN", "")
    ).strip()
    if not token or not reply_token:
        return {"ok": False, "skipped": True, "reason": "LINE_REPLY_NOT_CONFIGURED"}
    msg_objs = [{"type": "text", "text": str(m)[:4900]} for m in messages[:5] if str(m).strip()]
    if not msg_objs:
        return {"ok": False, "skipped": True, "reason": "EMPTY_MESSAGES"}

    body = json.dumps({"replyToken": reply_token, "messages": msg_objs}, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        LINE_REPLY_ENDPOINT,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200))
            return {"ok": 200 <= status < 300, "status_code": status}
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            pass
        return {"ok": False, "status_code": int(getattr(exc, "code", 0)), "error": err_body}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def _cookie_file_path(state_dir: Path) -> Path:
    raw = (os.getenv("BRAIN_COOKIE_FILE") or "").strip()
    return Path(raw) if raw else (state_dir / "brain_session_cookies.json")


def _auth_state_path(state_dir: Path) -> Path:
    raw = (os.getenv("QUANT_AUTH_STATE_PATH") or "").strip()
    return Path(raw) if raw else (state_dir / "brain_auth_state.json")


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
    st.pop("persona_url", None)
    _write_json_atomic(auth_p, st)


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
        except Exception:
            pass
    if loc and loc.startswith("/"):
        loc = f"{BRAIN_BASE_URL}{loc}"

    if r.status_code == 401 and "persona" in loc.lower():
        auth_p = _auth_state_path(sdir)
        st = _load_json_safe(auth_p)
        st["biometrics_required"] = True
        st["persona_url"] = loc
        st["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        _write_json_atomic(auth_p, st)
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
                "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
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
                        "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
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


def poll_and_complete_persona(
    *,
    persona_url: str,
    session: requests.Session,
    state_dir: Path | None = None,
    max_wait_seconds: int = 210,
    poll_interval_seconds: int = 15,
    initial_delay_seconds: int = 30,
    pusher=send_line_push_message,
    restarter=restart_brain_miner_runner,
    sleep_fn=time.sleep,
) -> dict[str, Any]:
    """Poll POST <persona_url> until user finishes phone verification, then save cookies & restart runner."""
    sdir = state_dir or resolve_local_state_dir()
    if initial_delay_seconds > 0:
        sleep_fn(initial_delay_seconds)

    elapsed = initial_delay_seconds
    while elapsed <= max_wait_seconds:
        try:
            r = session.post(persona_url, timeout=20.0)
            if r.status_code in (200, 201):
                _persist_session_and_clear_biometrics(session, sdir)
                restarted = bool(restarter())
                tail = "Quant_BrainMiner 已自動繼續執行。" if restarted else "新 Session 已存檔，看門狗將自動拉起 Miner。"
                pusher(f"✅ Persona 驗證成功！新 Session 已生效，{tail}")
                return {"ok": True, "restarted": restarted}
        except Exception:
            pass
        if elapsed + poll_interval_seconds > max_wait_seconds:
            break
        sleep_fn(poll_interval_seconds)
        elapsed += poll_interval_seconds

    pusher("⏱️ Persona 驗證逾時（超過 3.5 分鐘尚未完成），請點選「Persona 驗證」重新取得連結。")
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
    except (TypeError, ValueError, OSError):
        pass
    attempt = str(auth.get("last_auth_attempt_utc") or "").strip()
    return attempt[:19] if attempt else "未知"


def _build_status_report(root: Path, state_dir: Path) -> str:
    now_tpe = datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M")
    auth = _load_json_safe(_auth_state_path(state_dir))
    bio = bool(auth.get("biometrics_required", False))
    last_sign = _format_last_signin(auth)
    brain_pending = _load_json_safe(root / "data_persistence" / "brain_pending_status.json")
    if not brain_pending:
        brain_pending = _load_json_safe(root / "brain_pending_status.json")
    crypto_st = _load_json_safe(root / "data_persistence" / "crypto_pnl_status.json")
    if not crypto_st:
        crypto_st = _load_json_safe(root / "crypto_pnl_status.json")
    tunnel_st = _load_json_safe(state_dir / "line_tunnel_state.json")

    pool = brain_pending.get("candidate_pool_counts") or {}
    stats = brain_pending.get("miner_stats") or {}
    exch = crypto_st.get("exchange") or {}
    pending_cnt = brain_pending.get("pending_count", "?")
    sub_cnt = pool.get("SUBMITTED", "?")
    eq = exch.get("total_equity_usdt", crypto_st.get("equity_usdt", "?"))
    cooldown_tpe = _is_auth_cooldown_active(state_dir)
    cooldown_label = cooldown_tpe or ("無（僅需 Persona 驗證）" if bio else "無")
    miner_up = "🟢 運行中" if _is_brain_miner_running() else "🔴 未運行"
    bot_up = "🟢 運行中" if crypto_st.get("crypto_bot_running") else "🔴 未運行"
    tunnel_ok = "🟢 已同步" if tunnel_st.get("verified") else "🟡 未驗證"
    return (
        f"📊 即時系統狀態 ({now_tpe} UTC+8)\n"
        f"• BRAIN 生物辨識：{'🔴 需要驗證' if bio else '🟢 正常'}\n"
        f"• 上次登入：{last_sign}\n"
        f"• 登入冷卻：{cooldown_label}\n"
        f"• Quant_BrainMiner：{miner_up}\n"
        f"• CryptoBot ({crypto_st.get('trading_mode', '?')})：{bot_up}\n"
        f"• LINE Tunnel：{tunnel_ok}\n"
        f"• BRAIN Pending / 已提交：{pending_cnt} / {sub_cnt}\n"
        f"• 本輪 Sim：completed={stats.get('completed', '?')} accepted={stats.get('accepted', '?')}\n"
        f"• Crypto 權益：{eq} USDT"
    )


def _build_profit_report(root: Path) -> str:
    now_tpe = datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M")
    brain_pending = _load_json_safe(root / "data_persistence" / "brain_pending_status.json")
    if not brain_pending:
        brain_pending = _load_json_safe(root / "brain_pending_status.json")
    crypto_st = _load_json_safe(root / "data_persistence" / "crypto_pnl_status.json")
    if not crypto_st:
        crypto_st = _load_json_safe(root / "crypto_pnl_status.json")
    pool = brain_pending.get("candidate_pool_counts") or {}
    exch = crypto_st.get("exchange") or {}
    sq = crypto_st.get("sqlite") or {}
    open_pos = exch.get("open_positions")
    pos_cnt = len(open_pos) if isinstance(open_pos, list) else 0
    free_bal = exch.get("free_balance_usdt", exch.get("session_pnl_usdt", "?"))
    return (
        f"💰 收益與研究報表 ({now_tpe} UTC+8)\n"
        f"• BRAIN Pending：{brain_pending.get('pending_count', '?')}\n"
        f"• BRAIN Reserve：{brain_pending.get('consultant_reserve_count', '?')}\n"
        f"• BRAIN 已提交：{pool.get('SUBMITTED', '?')}\n"
        f"• Crypto 權益：{exch.get('total_equity_usdt', '?')} USDT\n"
        f"• Crypto 可用餘額：{free_bal} USDT（持倉 {pos_cnt} 筆）\n"
        f"• Crypto 未實現損益：{exch.get('unrealized_pnl_usdt', '?')} USDT\n"
        f"• Crypto 累計已實現(模擬)：{sq.get('realized_pnl_usdt', '?')} USDT\n"
        f"• Crypto 勝率 / 平倉：{sq.get('win_rate_pct', '?')}% ({sq.get('total_closes', '?')} 筆)"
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
    if allowed_uid and user_id and user_id != allowed_uid:
        return {"ok": False, "ignored": True, "reason": "UNAUTHORIZED_LINE_USER"}

    cmd = " ".join(str(text or "").strip().split())
    low = cmd.lower()
    proj_root = root or Path(__file__).resolve().parent.parent
    sdir = state_dir or resolve_local_state_dir()

    if cmd in ("Persona 驗證", "驗證", "重登") or low in ("persona", "reauth", "login"):
        cooldown_until = _is_auth_cooldown_active(sdir)
        if cooldown_until:
            msg = f"⏳ BRAIN 登入目前在 429 冷卻中（至 {cooldown_until}），請待冷卻結束後再試，以免延長限流。"
            if reply_token:
                replier(reply_token, [msg])
            return {"ok": False, "action": "PERSONA_COOLDOWN", "cooldown_until": cooldown_until}
        if reply_token:
            replier(reply_token, ["請稍等，正在向 WorldQuant BRAIN 申請 Persona 驗證連結..."])
        chal = request_brain_persona_challenge(state_dir=sdir)
        if chal.get("status") == "ALREADY_AUTHENTICATED":
            pusher("✅ 目前 BRAIN Session 仍有效（已續期），無需重新刷臉驗證。")
            return {"ok": True, "action": "ALREADY_AUTHENTICATED"}
        if chal.get("status") == "PERSONA_REQUIRED":
            purl = str(chal["persona_url"])
            pusher(
                f"🔐 請於 3 分鐘內完成 Persona 驗證：\n{purl}\n\n"
                "系統將於背景自動輪詢換取新 Session 並重啟 Quant_BrainMiner。"
            )
            if async_persona:
                t = threading.Thread(
                    target=poll_and_complete_persona,
                    kwargs={"persona_url": purl, "session": chal["session"], "state_dir": sdir, "pusher": pusher},
                    daemon=True,
                )
                t.start()
            return {"ok": True, "action": "PERSONA_DISPATCHED", "persona_url": purl}
        pusher(f"⚠️ 無法取得 Persona 連結：{chal.get('error', '未知錯誤')} (HTTP {chal.get('http_status', '?')})")
        return {"ok": False, "action": "PERSONA_FAILED", "detail": chal}

    if cmd in ("即時狀態", "狀態") or low == "status":
        msg = _build_status_report(proj_root, sdir)
        if reply_token:
            replier(reply_token, [msg])
        return {"ok": True, "action": "STATUS", "message": msg}

    if cmd in ("收益報表", "報表") or low in ("pnl", "report"):
        msg = _build_profit_report(proj_root)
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
            replier(reply_token, [msg])
        return {"ok": True, "action": "ACK"}

    if cmd in ("平滑重啟", "重啟") or low == "restart":
        ok = restart_brain_miner_runner(force_restart=True)
        msg = "🔄 已停止舊進程並觸發 Quant_BrainMiner 單實例平滑重啟。" if ok else "⚠️ 重啟指令僅支援 Windows 排程主機。"
        if reply_token:
            replier(reply_token, [msg])
        return {"ok": ok, "action": "RESTART"}

    if low == "wq_brain" or cmd in ("說明", "選單"):
        msg = (
            "🤖 Antigravity Quant (P139)\n"
            "可用指令：Persona 驗證｜即時狀態｜收益報表｜告警已讀｜平滑重啟\n"
            f"快速登入：{DEFAULT_BRAIN_LOGIN_URL}"
        )
        if reply_token:
            replier(reply_token, [msg])
        return {"ok": True, "action": "HELP"}

    if cmd and reply_token:
        replier(
            reply_token,
            ["❓ 無法識別的指令。可用：Persona 驗證｜即時狀態｜收益報表｜告警已讀｜平滑重啟｜wq_brain"],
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

    events = payload.get("events") or []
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
