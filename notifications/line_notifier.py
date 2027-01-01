"""
notifications/line_notifier.py (P138)
LINE Messaging API v2 Push Notifier + 4-Hour WorldQuant BRAIN Biometrics Mobile Login Reminder.

Required .env keys (user-configured locally; never committed):
    LINE_CHANNEL_ACCESS_TOKEN=<Long-lived Channel Access Token>
    LINE_USER_ID=<Your LINE User ID starting with U...>

Optional .env tuning:
    LINE_QUIET_HOURS=01:00-08:00            # Taipei time (UTC+8); set OFF to disable
    LINE_PROACTIVE_4H_REMINDER=true         # Also remind once at 4h (240m) TTL
    LINE_REMINDER_INTERVAL_MINUTES=240      # 4h (240m) default
    LINE_BIOMETRICS_COOLDOWN_MINUTES=240    # Cooldown if LINE_REMIND_ONCE_PER_EXPIRY=false
    LINE_REMIND_ONCE_PER_EXPIRY=true        # Remind ONCE per expiry; stop repeating until re-login (P277)
    LINE_MONTHLY_QUOTA_CAP=190              # Hard cap below 200/month free Messaging API tier
"""
from __future__ import annotations
import logging
_logger = logging.getLogger(__name__)

import json
import math
import os
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

LINE_PUSH_ENDPOINT = "https://api.line.me/v2/bot/message/push"
TAIPEI_TZ = timezone(timedelta(hours=8))
DEFAULT_BRAIN_LOGIN_URL = "https://platform.worldquantbrain.com/"
_P399_LINE_NOTIFIER_GUARD = True
_P425_LINE_NOTICE_DEDUP_AND_BOOL_GUARD = True
_P664_LINE_NOTIFIER_HARDENING = True


def _has_control_chars(val: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in val)


def _safe_nonneg_int(raw: Any, default: int = 0) -> int:
    if isinstance(raw, bool) or raw is None:
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(val):
        return default
    return max(0, int(val))


def _parse_bool_flag(raw: Any, default: bool = False) -> bool:
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return default
    if isinstance(raw, (int, float)):
        if isinstance(raw, float) and not math.isfinite(raw):
            return default
        return raw != 0
    txt = str(raw).strip().lower()
    if txt in ("1", "true", "yes", "on"):
        return True
    if txt in ("0", "false", "no", "off", ""):
        return False
    return default


def _sanitize_json_value(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_value(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_json_value(v) for v in obj]
    return obj


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw or not str(raw).strip():
        return None
    txt = str(raw).strip()
    if txt.endswith("Z"):
        txt = txt[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(txt)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def _parse_hhmm(raw: str) -> tuple[int, int] | None:
    if not isinstance(raw, str):
        return None
    parts = raw.strip().split(":")
    if len(parts) != 2:
        return None
    try:
        h, m = int(parts[0]), int(parts[1])
        if 0 <= h <= 23 and 0 <= m <= 59:
            return h, m
    except ValueError:
        return None
    return None


def _safe_int_env(name: str, default: int, *, minimum: int | None = None) -> int:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        val = int(default)
    else:
        try:
            val = int(raw)
        except ValueError:
            val = int(default)
    return max(minimum, val) if minimum is not None else val


def is_quiet_hours(
    now_local: datetime | None = None,
    quiet_hours_spec: str | None = None,
) -> bool:
    """Return True if now_local (default Taipei UTC+8) falls inside quiet hours (e.g. '01:00-08:00')."""
    raw_spec = (
        quiet_hours_spec
        if quiet_hours_spec is not None
        else os.getenv("LINE_QUIET_HOURS", "01:00-08:00")
    )
    spec = str(raw_spec).strip()
    if not spec or spec.upper() in ("OFF", "NONE", "FALSE", "0"):
        return False
    if "-" not in spec:
        return False
    start_s, end_s = spec.split("-", 1)
    st = _parse_hhmm(start_s)
    en = _parse_hhmm(end_s)
    if st is None or en is None:
        return False
    if now_local is None:
        dt = datetime.now(TAIPEI_TZ)
    elif now_local.tzinfo is None:
        dt = now_local.replace(tzinfo=TAIPEI_TZ)
    else:
        dt = now_local.astimezone(TAIPEI_TZ)
    cur_min = dt.hour * 60 + dt.minute
    st_min = st[0] * 60 + st[1]
    en_min = en[0] * 60 + en[1]
    if st_min <= en_min:
        return st_min <= cur_min < en_min
    return cur_min >= st_min or cur_min < en_min


def is_no_token_reply_only() -> bool:
    return (os.getenv("LINE_NO_TOKEN_REPLY_ONLY") or "").strip().lower() in ("1", "true", "yes", "on")


def send_line_push_message(
    text: str,
    *,
    channel_access_token: str | None = None,
    user_id: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Send a text push message via LINE Messaging API v2. Safe no-op if credentials are unset."""
    raw_token = (
        channel_access_token
        if channel_access_token is not None
        else os.getenv("LINE_CHANNEL_ACCESS_TOKEN", "")
    )
    token = raw_token.strip() if isinstance(raw_token, str) else ""
    raw_uid = user_id if user_id is not None else os.getenv("LINE_USER_ID", "")
    uid = raw_uid.strip() if isinstance(raw_uid, str) else ""
    if not token or not uid:
        return {"ok": False, "skipped": True, "reason": "LINE_NOT_CONFIGURED"}
    if _has_control_chars(token) or _has_control_chars(uid):
        return {"ok": False, "skipped": True, "reason": "INVALID_LINE_CREDENTIALS"}

    clean_text = str(text or "").strip()
    if not clean_text:
        return {"ok": False, "skipped": True, "reason": "EMPTY_MESSAGE"}
    if len(clean_text) > 4900:
        clean_text = clean_text[:4897] + "..."
    if is_no_token_reply_only():
        record_pending_line_notice(None, clean_text, category="no_token_reply")
        return {"ok": False, "skipped": True, "reason": "NO_TOKEN_REPLY_ONLY"}

    _sdir = resolve_local_state_dir()
    _health = _load_json_safe(_sdir / "line_push_health.json")
    _now_tpe_dt = datetime.now(TAIPEI_TZ)
    _cur_month = _now_tpe_dt.strftime("%Y-%m")
    _h_updated = str(_health.get("updated_at_taipei") or "")
    if _parse_bool_flag(_health.get("quota_exhausted"), False) and _h_updated.startswith(_cur_month):
        record_pending_line_notice(_sdir, clean_text, category="push_http_429_cached")
        return {
            "ok": False,
            "skipped": True,
            "status_code": 429,
            "reason": "LINE_MONTHLY_QUOTA_EXHAUSTED_CACHED",
        }
    _rem_p = _sdir / "line_biometrics_reminder_state.json"
    _rem_st = _load_json_safe(_rem_p)
    _mc = _rem_st.get("monthly_push_counts") if isinstance(_rem_st.get("monthly_push_counts"), dict) else {}
    _used_m = _safe_nonneg_int(_mc.get(_cur_month, 0), 0)
    try:
        _cap_m = int(os.getenv("LINE_MONTHLY_QUOTA_CAP", "190") or "190")
    except (TypeError, ValueError):
        _cap_m = 190
    if _cap_m > 0 and _used_m >= _cap_m:
        record_pending_line_notice(_sdir, clean_text, category="push_quota_cap")
        return {
            "ok": False,
            "skipped": True,
            "status_code": 429,
            "reason": "LINE_MONTHLY_QUOTA_CAP_REACHED",
        }

    payload = {
        "to": uid,
        "messages": [{"type": "text", "text": clean_text}],
    }
    body = json.dumps(_sanitize_json_value(payload), ensure_ascii=False, allow_nan=False).encode("utf-8")
    req = urllib.request.Request(
        LINE_PUSH_ENDPOINT,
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
            ok_flag = 200 <= status < 300
            _record_line_push_health(ok=ok_flag, status_code=status, error="")
            if ok_flag:
                try:
                    _mc[_cur_month] = _used_m + 1
                    _rem_st["monthly_push_counts"] = _mc
                    _write_json_atomic(_rem_p, _rem_st)
                except Exception as _mc_exc:
                    _logger.debug("monthly_push_counts update skipped: %s", _mc_exc)
            return {"ok": ok_flag, "status_code": status, "skipped": False}
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception as _srm_exc:
            _logger.debug("Suppressed %s at line_notifier.py:%d: %s", type(_srm_exc).__name__, 179, _srm_exc)
        code = int(getattr(exc, "code", 0))
        err_str = f"HTTP {code}: {err_body}"
        _record_line_push_health(ok=False, status_code=code, error=err_str)
        record_pending_line_notice(None, clean_text, category=f"push_http_{code}")
        return {
            "ok": False,
            "skipped": False,
            "status_code": code,
            "error": err_str,
        }
    except Exception as exc:
        err_str = str(exc)
        _record_line_push_health(ok=False, status_code=0, error=err_str)
        record_pending_line_notice(None, clean_text, category="push_error")
        return {"ok": False, "skipped": False, "error": err_str}


def _record_line_push_health(
    *,
    ok: bool,
    status_code: int,
    error: str,
    state_dir: Path | None = None,
) -> None:
    """P364_LINE_PUSH_HEALTH_AND_INBOX: Persist LINE push API health including HTTP 429 monthly quota exhaustion."""
    try:
        sdir = state_dir or resolve_local_state_dir()
        hp = sdir / "line_push_health.json"
        now_tpe = datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M:%S+08:00")
        rec = {
            "ok": bool(ok),
            "status_code": int(status_code),
            "quota_exhausted": (int(status_code) == 429),
            "error": str(error or "")[:240],
            "updated_at_taipei": now_tpe,
        }
        _write_json_atomic(hp, rec)
    except Exception as _srm_exc:
        _logger.debug("Suppressed %s at line_notifier.py:%d: %s", type(_srm_exc).__name__, 218, _srm_exc)


def record_pending_line_notice(
    state_dir: Path | None,
    text: str,
    *,
    category: str = "async",
) -> None:
    """Store undelivered async LINE completion notice so the next free replyToken command delivers it."""
    clean = str(text or "").strip()
    if not clean:
        return
    try:
        sdir = state_dir or resolve_local_state_dir()
        np = sdir / "line_pending_notices.json"
        cur = _load_json_safe(np)
        items = cur.get("notices") if isinstance(cur.get("notices"), list) else []
        now_tpe = datetime.now(TAIPEI_TZ).strftime("%H:%M")
        low_clean = clean.lower()
        is_bio_notice = (
            "[brain 生物辨識到期]" in low_clean
            or "[brain 4h 續期提醒]" in low_clean
            or "biometrics_required" in low_clean
            or "proactive_4h_ttl_pre_expiry" in low_clean
        )
        if is_bio_notice:
            items = [
                x
                for x in items
                if isinstance(x, dict)
                and "[brain 生物辨識到期]" not in str(x.get("text") or "").lower()
                and "[brain 4h 續期提醒]" not in str(x.get("text") or "").lower()
                and "biometrics_required" not in str(x.get("text") or "").lower()
                and "proactive_4h_ttl_pre_expiry" not in str(x.get("text") or "").lower()
            ]
        elif str(category or "") == "persona_ok" or "persona 驗證成功" in low_clean:
            items = [
                x
                for x in items
                if isinstance(x, dict)
                and str(x.get("category") or "") not in ("persona_fail", "persona_timeout")
                and "[brain 生物辨識到期]" not in str(x.get("text") or "").lower()
                and "[brain 4h 續期提醒]" not in str(x.get("text") or "").lower()
                and "biometrics_required" not in str(x.get("text") or "").lower()
                and "proactive_4h_ttl_pre_expiry" not in str(x.get("text") or "").lower()
            ]
        trimmed = clean[:1200]
        import re as _re_dedup
        _norm_new = _re_dedup.sub(r"^\s*\[?\d{2,4}[-/:\s\d+T]+\]?\s*", "", trimmed).strip()
        for _prev in items[-10:]:
            if not isinstance(_prev, dict):
                continue
            _prev_txt = str(_prev.get("text") or "")
            if _prev_txt == trimmed:
                return
            _norm_prev = _re_dedup.sub(r"^\s*\[?\d{2,4}[-/:\s\d+T]+\]?\s*", "", _prev_txt).strip()
            if _norm_new and _norm_prev == _norm_new:
                return
        eff_cat = "biometrics_required" if is_bio_notice else str(category or "async")
        items.append({"at": now_tpe, "category": eff_cat, "text": trimmed})
        _write_json_atomic(np, {"notices": items[-50:], "updated_at_taipei": datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M:%S+08:00")})
    except Exception as _rec_exc:
        _logger.debug("record_pending_line_notice skipped: %s", _rec_exc)


def pop_pending_line_notices(state_dir: Path | None) -> list[dict[str, Any]]:
    """Read and clear undelivered async LINE notices for delivery via free replyToken."""
    try:
        sdir = state_dir or resolve_local_state_dir()
        np = sdir / "line_pending_notices.json"
        cur = _load_json_safe(np)
        items = cur.get("notices") if isinstance(cur.get("notices"), list) else []
        valid = [x for x in items if isinstance(x, dict) and str(x.get("text") or "").strip()]
        if valid:
            _write_json_atomic(np, {"notices": [], "cleared_at_taipei": datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M:%S+08:00")})
        return valid
    except Exception as _pop_exc:
        _logger.debug("pop_pending_line_notices skipped: %s", _pop_exc)
        return []


def get_line_push_health_banner(state_dir: Path | None) -> str:
    """Return a concise 1-line warning if LINE Push API recently failed (e.g. HTTP 429 monthly limit)."""
    try:
        sdir = state_dir or resolve_local_state_dir()
        rec = _load_json_safe(sdir / "line_push_health.json")
        if not isinstance(rec, dict) or _parse_bool_flag(rec.get("ok"), True):
            return ""
        code = _safe_nonneg_int(rec.get("status_code"), 0)
        if _parse_bool_flag(rec.get("quota_exhausted"), False) or code == 429:
            return "⚠️ LINE 主動推播額度已達本月上限 (HTTP 429)，背景結果將改由免費回覆自動帶出（可傳「查結果」即時領取）。"
        if code:
            return f"⚠️ LINE 主動推播近期失敗 (HTTP {code})，背景結果已暫存，將由免費回覆自動帶出。"
    except Exception as _srm_exc:
        _logger.debug("Suppressed %s at line_notifier.py:%d: %s", type(_srm_exc).__name__, 304, _srm_exc)
    return ""


def _load_json_safe(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        raw = path.read_bytes()
        if raw.startswith(b"\xef\xbb\xbf"):
            raw = raw[3:]
        data = json.loads(raw.decode("utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp, "wb") as fh:
            fh.write((json.dumps(_sanitize_json_value(data), indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt >= 4:
                    raise
                time.sleep(0.05 * (2 ** attempt))
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError as _exc_l388:
                _logger.debug("Suppressed %s at line_notifier.py:388: %s", type(_exc_l388).__name__, _exc_l388)


def resolve_local_state_dir() -> Path:
    raw = (os.getenv("QUANT_LOCAL_STATE_DIR") or "").strip()
    if raw:
        return Path(raw)
    if os.name == "nt":
        return Path(r"C:\quant_envs\state")
    return Path.home() / ".quant_envs" / "state"


def check_and_remind_brain_biometrics(
    *,
    auth_state_path: Path | None = None,
    reminder_state_path: Path | None = None,
    now_utc: datetime | None = None,
    force: bool = False,
    dry_run: bool = False,
    sender=send_line_push_message,
) -> dict[str, Any]:
    """Evaluate BRAIN 4h Biometrics TTL and send a LINE push reminder when needed."""
    state_dir = resolve_local_state_dir()
    auth_path = auth_state_path or Path(
        os.getenv("QUANT_AUTH_STATE_PATH") or (state_dir / "brain_auth_state.json")
    )
    rem_path = reminder_state_path or (state_dir / "line_biometrics_reminder_state.json")

    if now_utc is None:
        now = datetime.now(timezone.utc)
    elif now_utc.tzinfo is None:
        now = now_utc.replace(tzinfo=timezone.utc)
    else:
        now = now_utc.astimezone(timezone.utc)
    now_tpe = now.astimezone(TAIPEI_TZ)
    month_key = now_tpe.strftime("%Y-%m")

    rem_state = _load_json_safe(rem_path)
    monthly_counts = rem_state.get("monthly_push_counts")
    if not isinstance(monthly_counts, dict):
        monthly_counts = {}
    _P322_NOTIFICATIONS_RESILIENCE_HARDENING = True
    _raw_used = monthly_counts.get(month_key, 0)
    used_this_month = 0
    if not isinstance(_raw_used, bool):
        try:
            _uf = float(_raw_used or 0)
            if math.isfinite(_uf):
                used_this_month = max(0, int(_uf))
        except (TypeError, ValueError, OverflowError):
            used_this_month = 0
    quota_cap = _safe_int_env("LINE_MONTHLY_QUOTA_CAP", 190, minimum=1)

    if (not force) and used_this_month >= quota_cap:
        return {
            "sent": False,
            "reason": "MONTHLY_QUOTA_CAP_REACHED",
            "used_this_month": used_this_month,
            "quota_cap": quota_cap,
        }

    if (not force) and is_quiet_hours(now_tpe):
        return {
            "sent": False,
            "reason": "QUIET_HOURS_ACTIVE",
            "taipei_time": now_tpe.strftime("%H:%M"),
        }

    auth = _load_json_safe(auth_path)
    _raw_bio = auth.get("biometrics_required", False)
    bio_req = _raw_bio if isinstance(_raw_bio, bool) else str(_raw_bio or "").strip().lower() in ("1", "true", "yes")
    _raw_url = str(
        auth.get("persona_url")
        or auth.get("biometrics_url")
        or auth.get("inquiry_url")
        or ""
    ).strip()
    login_url = _raw_url if _raw_url.startswith("https://") else DEFAULT_BRAIN_LOGIN_URL

    last_sent = _parse_iso_utc(rem_state.get("last_sent_utc"))
    bio_cooldown_min = _safe_int_env("LINE_BIOMETRICS_COOLDOWN_MINUTES", 240, minimum=15)
    proactive_enabled = os.getenv("LINE_PROACTIVE_4H_REMINDER", "true").strip().lower() in ("1", "true", "yes")
    interval_min = _safe_int_env("LINE_REMINDER_INTERVAL_MINUTES", 240, minimum=60)
    remind_once = os.getenv("LINE_REMIND_ONCE_PER_EXPIRY", "true").strip().lower() in ("1", "true", "yes")

    _epoch_anchor = None
    _raw_ep = auth.get("last_signin_epoch")
    if not isinstance(_raw_ep, bool):
        try:
            _ep = float(_raw_ep or 0.0)
            if math.isfinite(_ep) and _ep > 0.0:
                _epoch_anchor = datetime.fromtimestamp(_ep, tz=timezone.utc)
        except (TypeError, ValueError, OSError, OverflowError):
            _epoch_anchor = None
    signin_anchor = (
        _parse_iso_utc(auth.get("last_signin_utc"))
        or _epoch_anchor
        or _parse_iso_utc(auth.get("last_auth_utc"))
    )

    _raw_reminded = rem_state.get("reminded_for_current_expiry", False)
    already_reminded = (
        _raw_reminded
        if isinstance(_raw_reminded, bool)
        else str(_raw_reminded or "").strip().lower() in ("1", "true", "yes")
    )
    if (
        not already_reminded
        and "reminded_for_current_expiry" not in rem_state
        and last_sent is not None
        and rem_state.get("last_trigger_reason") in ("BIOMETRICS_REQUIRED", "PROACTIVE_4H_TTL_PRE_EXPIRY")
    ):
        already_reminded = True

    if already_reminded:
        relogged_in = bool(signin_anchor is not None and last_sent is not None and signin_anchor > last_sent)
        cleared_to_healthy = (
            (not bio_req)
            and rem_state.get("last_trigger_reason") in ("BIOMETRICS_REQUIRED", "USER_REQUESTED_PERSONA")
            and (signin_anchor is None or (now - signin_anchor) < timedelta(minutes=interval_min))
        )
        if relogged_in or cleared_to_healthy:
            already_reminded = False
            rem_state["reminded_for_current_expiry"] = False
            if not dry_run:
                rem_state["monthly_push_counts"] = monthly_counts
                _write_json_atomic(rem_path, rem_state)

    if (not force) and remind_once and already_reminded:
        return {
            "sent": False,
            "reason": "ALREADY_REMINDED_ONCE",
            "biometrics_required": bio_req,
            "used_this_month": used_this_month,
        }

    persona_req_at = _parse_iso_utc(auth.get("persona_requested_at_utc"))
    if (
        (not force)
        and bio_req
        and persona_req_at is not None
        and (signin_anchor is None or persona_req_at > signin_anchor)
        and (now - persona_req_at) < timedelta(minutes=bio_cooldown_min)
    ):
        return {
            "sent": False,
            "reason": "PERSONA_ALREADY_REQUESTED_BY_USER",
            "biometrics_required": bio_req,
            "used_this_month": used_this_month,
        }

    trigger_reason = ""
    if force:
        trigger_reason = "FORCED_REMINDER"
    elif bio_req:
        if remind_once:
            trigger_reason = "BIOMETRICS_REQUIRED"
        elif last_sent is None or (now - last_sent) >= timedelta(minutes=bio_cooldown_min):
            trigger_reason = "BIOMETRICS_REQUIRED"
    elif proactive_enabled:
        anchor_dt = signin_anchor or _parse_iso_utc(auth.get("updated_at_utc")) or last_sent
        if anchor_dt is None:
            if not dry_run:
                rem_state["last_sent_utc"] = now.isoformat()
                rem_state["reminded_for_current_expiry"] = False
                rem_state["monthly_push_counts"] = monthly_counts
                _write_json_atomic(rem_path, rem_state)
            return {"sent": False, "reason": "INITIALIZED_TIMER_ANCHOR"}
        elapsed = now - anchor_dt
        if elapsed >= timedelta(minutes=interval_min):
            if remind_once or last_sent is None or (now - last_sent) >= timedelta(minutes=interval_min):
                trigger_reason = "PROACTIVE_4H_TTL_PRE_EXPIRY"

    if not trigger_reason:
        return {
            "sent": False,
            "reason": "NOT_DUE_YET",
            "biometrics_required": bio_req,
            "used_this_month": used_this_month,
        }

    header = (
        "[BRAIN 生物辨識到期] 請立刻在手機刷臉登入"
        if bio_req
        else "[BRAIN 4h 續期提醒] 驗證即將到期，請在手機快速登入"
    )
    msg = (
        f"{header}\n"
        f"時間：{now_tpe.strftime('%Y-%m-%d %H:%M')} (UTC+8)\n"
        f"觸發：{trigger_reason}\n"
        f"手機登入連結：{login_url}\n"
        f"本月額度：{used_this_month + 1}/{quota_cap}"
    )

    if dry_run:
        return {
            "sent": False,
            "dry_run": True,
            "would_send": True,
            "trigger_reason": trigger_reason,
            "message": msg,
        }

    try:
        res = sender(msg)
    except Exception as _send_exc:
        res = {"ok": False, "error": f"{type(_send_exc).__name__}: {_send_exc}"}
    if not isinstance(res, dict):
        res = {"ok": bool(res)}
    if res.get("ok"):
        monthly_counts[month_key] = max(_safe_nonneg_int(monthly_counts.get(month_key, 0), 0), used_this_month + 1)
        rem_state["last_sent_utc"] = now.isoformat()
        rem_state["last_trigger_reason"] = trigger_reason
        rem_state["monthly_push_counts"] = monthly_counts
        if trigger_reason in ("BIOMETRICS_REQUIRED", "PROACTIVE_4H_TTL_PRE_EXPIRY"):
            rem_state["reminded_for_current_expiry"] = True
            rem_state["reminded_anchor_utc"] = signin_anchor.isoformat() if signin_anchor else None
        _write_json_atomic(rem_path, rem_state)
        return {
            "sent": True,
            "trigger_reason": trigger_reason,
            "used_this_month": used_this_month + 1,
            "quota_cap": quota_cap,
        }
    if _safe_nonneg_int(res.get("status_code"), 0) == 429 or "QUOTA" in str(res.get("reason") or "").upper():
        rem_state["last_sent_utc"] = now.isoformat()
        rem_state["last_trigger_reason"] = f"{trigger_reason}_429_FALLBACK"
        if trigger_reason in ("BIOMETRICS_REQUIRED", "PROACTIVE_4H_TTL_PRE_EXPIRY"):
            rem_state["reminded_for_current_expiry"] = True
            rem_state["reminded_anchor_utc"] = signin_anchor.isoformat() if signin_anchor else None
        _write_json_atomic(rem_path, rem_state)
    return {
        "sent": False,
        "trigger_reason": trigger_reason,
        "sender_result": res,
    }
