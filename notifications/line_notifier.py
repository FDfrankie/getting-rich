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
    spec = (
        quiet_hours_spec
        if quiet_hours_spec is not None
        else os.getenv("LINE_QUIET_HOURS", "01:00-08:00")
    ).strip()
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


def send_line_push_message(
    text: str,
    *,
    channel_access_token: str | None = None,
    user_id: str | None = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Send a text push message via LINE Messaging API v2. Safe no-op if credentials are unset."""
    token = (
        channel_access_token
        if channel_access_token is not None
        else os.getenv("LINE_CHANNEL_ACCESS_TOKEN", "")
    ).strip()
    uid = (user_id if user_id is not None else os.getenv("LINE_USER_ID", "")).strip()
    if not token or not uid:
        return {"ok": False, "skipped": True, "reason": "LINE_NOT_CONFIGURED"}

    clean_text = str(text or "").strip()
    if not clean_text:
        return {"ok": False, "skipped": True, "reason": "EMPTY_MESSAGE"}
    if len(clean_text) > 4900:
        clean_text = clean_text[:4897] + "..."

    payload = {
        "to": uid,
        "messages": [{"type": "text", "text": clean_text}],
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        LINE_PUSH_ENDPOINT,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
        method="POST",
    )
    try:
        t_val = float(timeout)
        safe_timeout = min(max(1.0, t_val), 30.0) if math.isfinite(t_val) else 10.0
    except (TypeError, ValueError):
        safe_timeout = 10.0
    try:
        with urllib.request.urlopen(req, timeout=safe_timeout) as resp:
            status = int(getattr(resp, "status", 200))
            return {"ok": 200 <= status < 300, "status_code": status, "skipped": False}
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            pass
        return {
            "ok": False,
            "skipped": False,
            "status_code": int(getattr(exc, "code", 0)),
            "error": f"HTTP {exc.code}: {err_body}",
        }
    except Exception as exc:
        return {"ok": False, "skipped": False, "error": str(exc)}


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
            fh.write((json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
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
            except OSError:
                pass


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
    try:
        used_this_month = max(0, int(monthly_counts.get(month_key, 0) or 0))
    except (TypeError, ValueError):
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
    try:
        _ep = float(auth.get("last_signin_epoch") or 0.0)
        if math.isfinite(_ep) and _ep > 0.0:
            _epoch_anchor = datetime.fromtimestamp(_ep, tz=timezone.utc)
    except (TypeError, ValueError, OSError, OverflowError):
        _epoch_anchor = None
    signin_anchor = (
        _parse_iso_utc(auth.get("last_signin_utc"))
        or _epoch_anchor
        or _parse_iso_utc(auth.get("last_auth_utc"))
    )

    already_reminded = bool(rem_state.get("reminded_for_current_expiry", False))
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
            and rem_state.get("last_trigger_reason") == "BIOMETRICS_REQUIRED"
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

    res = sender(msg)
    if res.get("ok"):
        monthly_counts[month_key] = used_this_month + 1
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
    return {
        "sent": False,
        "trigger_reason": trigger_reason,
        "sender_result": res,
    }
