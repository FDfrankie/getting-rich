from __future__ import annotations

import logging
import math
import os
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from notifications.line_v2.state_store import (
    TAIPEI_TZ,
    file_lock,
    load_json_safe,
    resolve_local_state_dir,
    rollover_monthly_counts,
    write_json_atomic,
)

_logger = logging.getLogger(__name__)

DEFAULT_BRAIN_LOGIN_URL = "https://platform.worldquantbrain.com/sign-in"
_PERSONA_POLL_LOCK = threading.Lock()
_PERSONA_POLL_ACTIVE = False
_PERSONA_POLL_GEN = 0

_P618_LINE_V2_BIOMETRICS_FSM = True


class BiometricsState(str, Enum):
    HEALTHY = "HEALTHY"
    EXPIRED_UNNOTIFIED = "EXPIRED_UNNOTIFIED"
    EXPIRED_NOTIFIED = "EXPIRED_NOTIFIED"
    RECOVERED = "RECOVERED"


@dataclass(frozen=True)
class BiometricsTransition:
    prev_state: BiometricsState
    next_state: BiometricsState
    should_notify: bool
    trigger_reason: str
    reason_code: str


def _parse_iso_utc(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    s = raw.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_bool(raw: Any, default: bool = False) -> bool:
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


def _extract_signin_anchor(auth: dict[str, Any]) -> datetime | None:
    raw_ep = auth.get("last_signin_epoch")
    ep_dt = None
    if not isinstance(raw_ep, bool) and raw_ep is not None:
        try:
            ep = float(raw_ep)
            if math.isfinite(ep) and ep > 0.0:
                ep_dt = datetime.fromtimestamp(ep, tz=timezone.utc)
        except (TypeError, ValueError, OSError, OverflowError):
            ep_dt = None
    return _parse_iso_utc(auth.get("last_signin_utc")) or ep_dt or _parse_iso_utc(auth.get("last_auth_utc"))


def resolve_fsm_state(auth: dict[str, Any], rem_state: dict[str, Any]) -> BiometricsState:
    bio_req = _parse_bool(auth.get("biometrics_required", False), False)
    already_reminded = _parse_bool(rem_state.get("reminded_for_current_expiry", False), False)
    last_reason = str(rem_state.get("last_trigger_reason") or "")
    if (
        not already_reminded
        and "reminded_for_current_expiry" not in rem_state
        and _parse_iso_utc(rem_state.get("last_sent_utc")) is not None
        and last_reason in ("BIOMETRICS_REQUIRED", "PROACTIVE_4H_TTL_PRE_EXPIRY")
    ):
        already_reminded = True
    if bio_req:
        return BiometricsState.EXPIRED_NOTIFIED if already_reminded else BiometricsState.EXPIRED_UNNOTIFIED
    if already_reminded:
        return BiometricsState.RECOVERED
    return BiometricsState.HEALTHY


def evaluate_biometrics_transition(
    *,
    auth: dict[str, Any],
    rem_state: dict[str, Any],
    now_utc: datetime,
    interval_min: int = 240,
    bio_cooldown_min: int = 240,
    proactive_enabled: bool = True,
    remind_once: bool = True,
    force: bool = False,
) -> BiometricsTransition:
    bio_req = _parse_bool(auth.get("biometrics_required", False), False)
    prev_state = resolve_fsm_state(auth, rem_state)
    last_sent = _parse_iso_utc(rem_state.get("last_sent_utc"))
    signin_anchor = _extract_signin_anchor(auth)
    last_reason = str(rem_state.get("last_trigger_reason") or "")

    if force:
        return BiometricsTransition(prev_state, BiometricsState.EXPIRED_NOTIFIED, True, "FORCED_REMINDER", "FORCED")

    if prev_state == BiometricsState.EXPIRED_NOTIFIED and remind_once:
        return BiometricsTransition(prev_state, prev_state, False, "", "ALREADY_REMINDED_ONCE")

    if prev_state == BiometricsState.RECOVERED:
        relogged_in = bool((not bio_req) and signin_anchor is not None and last_sent is not None and signin_anchor > last_sent)
        cleared_to_healthy = (
            (not bio_req)
            and last_reason in ("BIOMETRICS_REQUIRED", "BIOMETRICS_REQUIRED_429_FALLBACK", "USER_REQUESTED_PERSONA")
            and (signin_anchor is None or (now_utc - signin_anchor) < timedelta(minutes=interval_min))
        )
        if not (relogged_in or cleared_to_healthy):
            if remind_once:
                return BiometricsTransition(prev_state, prev_state, False, "", "ALREADY_REMINDED_ONCE")
        else:
            prev_state = BiometricsState.HEALTHY

    persona_req_at = _parse_iso_utc(auth.get("persona_requested_at_utc"))
    if (
        bio_req
        and persona_req_at is not None
        and (signin_anchor is None or persona_req_at > signin_anchor)
        and (now_utc - persona_req_at) < timedelta(minutes=bio_cooldown_min)
    ):
        return BiometricsTransition(prev_state, prev_state, False, "", "PERSONA_ALREADY_REQUESTED_BY_USER")

    if bio_req:
        if remind_once or last_sent is None or (now_utc - last_sent) >= timedelta(minutes=bio_cooldown_min):
            return BiometricsTransition(prev_state, BiometricsState.EXPIRED_NOTIFIED, True, "BIOMETRICS_REQUIRED", "DUE")
        return BiometricsTransition(prev_state, prev_state, False, "", "NOT_DUE_YET")

    if proactive_enabled:
        anchor_dt = signin_anchor or _parse_iso_utc(auth.get("updated_at_utc")) or last_sent
        if anchor_dt is None:
            return BiometricsTransition(prev_state, BiometricsState.HEALTHY, False, "", "INITIALIZED_TIMER_ANCHOR")
        if (now_utc - anchor_dt) >= timedelta(minutes=interval_min):
            if remind_once or last_sent is None or (now_utc - last_sent) >= timedelta(minutes=interval_min):
                return BiometricsTransition(
                    prev_state,
                    BiometricsState.EXPIRED_NOTIFIED,
                    True,
                    "PROACTIVE_4H_TTL_PRE_EXPIRY",
                    "DUE",
                )
    return BiometricsTransition(prev_state, BiometricsState.HEALTHY, False, "", "NOT_DUE_YET")


def claim_persona_poll_generation() -> tuple[bool, int]:
    global _PERSONA_POLL_ACTIVE, _PERSONA_POLL_GEN
    with _PERSONA_POLL_LOCK:
        _PERSONA_POLL_GEN += 1
        gen = _PERSONA_POLL_GEN
        already = _PERSONA_POLL_ACTIVE
        _PERSONA_POLL_ACTIVE = True
        return (not already), gen


def is_current_persona_poll_generation(gen: int) -> bool:
    with _PERSONA_POLL_LOCK:
        return gen == _PERSONA_POLL_GEN


def release_persona_poll_generation(gen: int) -> None:
    global _PERSONA_POLL_ACTIVE
    with _PERSONA_POLL_LOCK:
        if gen == _PERSONA_POLL_GEN:
            _PERSONA_POLL_ACTIVE = False


def clear_auth_biometrics_and_cooldown(auth_state_path: Path, *, now_utc: datetime | None = None) -> dict[str, Any]:
    now = now_utc or datetime.now(timezone.utc)
    now_iso = now.isoformat()
    with file_lock(auth_state_path):
        st = load_json_safe(auth_state_path, {})
        if not isinstance(st, dict):
            st = {}
        st["biometrics_required"] = False
        st["auth_429_blocked_until_utc"] = None
        st["last_error"] = None
        st["last_signin_utc"] = now_iso
        st["last_signin_epoch"] = now.timestamp()
        st["updated_at_utc"] = now_iso
        st["persona_requested_at_utc"] = None
        write_json_atomic(auth_state_path, st)
    return st


def run_biometrics_fsm_check(
    *,
    auth_state_path: Path | None = None,
    reminder_state_path: Path | None = None,
    now_utc: datetime | None = None,
    force: bool = False,
    dry_run: bool = False,
    sender: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    sdir = resolve_local_state_dir()
    a_path = auth_state_path or Path(os.getenv("QUANT_AUTH_STATE_PATH") or (sdir / "brain_auth_state.json"))
    r_path = reminder_state_path or (sdir / "line_biometrics_reminder_state.json")
    now = datetime.now(timezone.utc) if now_utc is None else (now_utc.replace(tzinfo=timezone.utc) if now_utc.tzinfo is None else now_utc.astimezone(timezone.utc))
    now_tpe = now.astimezone(TAIPEI_TZ)
    month_key = now_tpe.strftime("%Y-%m")
    auth = load_json_safe(a_path, {})
    rem_state = load_json_safe(r_path, {})
    if not isinstance(auth, dict):
        auth = {}
    if not isinstance(rem_state, dict):
        rem_state = {}
    monthly_counts = rollover_monthly_counts(rem_state, month_key)
    used_this_month = int(monthly_counts.get(month_key, 0))
    try:
        quota_cap = max(1, int(os.getenv("LINE_MONTHLY_QUOTA_CAP", "190") or "190"))
    except (TypeError, ValueError):
        quota_cap = 190
    if (not force) and used_this_month >= quota_cap:
        return {"sent": False, "reason": "MONTHLY_QUOTA_CAP_REACHED", "used_this_month": used_this_month, "quota_cap": quota_cap}

    bio_req = _parse_bool(auth.get("biometrics_required", False), False)
    try:
        bio_cd = max(15, int(os.getenv("LINE_BIOMETRICS_COOLDOWN_MINUTES", "240") or "240"))
    except (TypeError, ValueError):
        bio_cd = 240
    try:
        int_min = max(60, int(os.getenv("LINE_REMINDER_INTERVAL_MINUTES", "240") or "240"))
    except (TypeError, ValueError):
        int_min = 240
    proactive = os.getenv("LINE_PROACTIVE_4H_REMINDER", "true").strip().lower() in ("1", "true", "yes")
    remind_once = os.getenv("LINE_REMIND_ONCE_PER_EXPIRY", "true").strip().lower() in ("1", "true", "yes")

    trans = evaluate_biometrics_transition(
        auth=auth,
        rem_state=rem_state,
        now_utc=now,
        interval_min=int_min,
        bio_cooldown_min=bio_cd,
        proactive_enabled=proactive,
        remind_once=remind_once,
        force=force,
    )
    if trans.prev_state == BiometricsState.RECOVERED and trans.next_state == BiometricsState.HEALTHY and not dry_run:
        with file_lock(r_path):
            cur = load_json_safe(r_path, {})
            if not isinstance(cur, dict):
                cur = {}
            cur["reminded_for_current_expiry"] = False
            cur["fsm_state"] = BiometricsState.HEALTHY.value
            cur["monthly_push_counts"] = monthly_counts
            write_json_atomic(r_path, cur)
    if trans.reason_code == "INITIALIZED_TIMER_ANCHOR" and not dry_run:
        with file_lock(r_path):
            rem_state["last_sent_utc"] = now.isoformat()
            rem_state["reminded_for_current_expiry"] = False
            rem_state["fsm_state"] = BiometricsState.HEALTHY.value
            rem_state["monthly_push_counts"] = monthly_counts
            write_json_atomic(r_path, rem_state)
        return {"sent": False, "reason": "INITIALIZED_TIMER_ANCHOR", "fsm_state": BiometricsState.HEALTHY.value}
    if not trans.should_notify:
        return {
            "sent": False,
            "reason": trans.reason_code,
            "fsm_state": trans.next_state.value,
            "biometrics_required": bio_req,
            "used_this_month": used_this_month,
        }
    raw_url = str(auth.get("persona_url") or auth.get("biometrics_url") or auth.get("inquiry_url") or "").strip()
    login_url = raw_url if raw_url.startswith("https://") else DEFAULT_BRAIN_LOGIN_URL
    header = "[BRAIN 生物辨識到期] 請立刻在手機刷臉登入" if bio_req else "[BRAIN 4h 續期提醒] 驗證即將到期，請在手機快速登入"
    msg = (
        f"{header}\n"
        f"時間：{now_tpe.strftime('%Y-%m-%d %H:%M')} (UTC+8)\n"
        f"觸發：{trans.trigger_reason}\n"
        f"手機登入連結：{login_url}\n"
        f"本月額度：{used_this_month + 1}/{quota_cap}"
    )
    if dry_run or sender is None:
        return {"sent": False, "dry_run": True, "would_send": True, "trigger_reason": trans.trigger_reason, "fsm_state": trans.next_state.value, "message": msg}
    try:
        if getattr(sender, "__name__", "") in ("send_line_push_message", "send_push"):
            res = sender(msg, purpose="biometrics_4h_reminder")
        else:
            res = sender(msg)
    except Exception as exc:
        res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    if not isinstance(res, dict):
        res = {"ok": bool(res)}
    signin_anchor = _extract_signin_anchor(auth)
    if res.get("ok"):
        with file_lock(r_path):
            cur = load_json_safe(r_path, {})
            if not isinstance(cur, dict):
                cur = {}
            mc = rollover_monthly_counts(cur, month_key)
            mc[month_key] = max(mc.get(month_key, 0), used_this_month + 1)
            cur["last_sent_utc"] = now.isoformat()
            cur["last_trigger_reason"] = trans.trigger_reason
            cur["fsm_state"] = trans.next_state.value
            if trans.trigger_reason in ("BIOMETRICS_REQUIRED", "PROACTIVE_4H_TTL_PRE_EXPIRY"):
                cur["reminded_for_current_expiry"] = True
                cur["reminded_anchor_utc"] = signin_anchor.isoformat() if signin_anchor else None
            write_json_atomic(r_path, cur)
        return {"sent": True, "trigger_reason": trans.trigger_reason, "fsm_state": trans.next_state.value, "used_this_month": used_this_month + 1, "quota_cap": quota_cap}
    if str(res.get("status_code") or "") == "429" or "QUOTA" in str(res.get("reason") or "").upper():
        with file_lock(r_path):
            cur = load_json_safe(r_path, {})
            if not isinstance(cur, dict):
                cur = {}
            cur["last_sent_utc"] = now.isoformat()
            cur["last_trigger_reason"] = f"{trans.trigger_reason}_429_FALLBACK"
            cur["fsm_state"] = trans.next_state.value
            if trans.trigger_reason in ("BIOMETRICS_REQUIRED", "PROACTIVE_4H_TTL_PRE_EXPIRY"):
                cur["reminded_for_current_expiry"] = True
                cur["reminded_anchor_utc"] = signin_anchor.isoformat() if signin_anchor else None
            write_json_atomic(r_path, cur)
    return {"sent": False, "reason": res.get("reason") or res.get("error") or "SEND_FAILED", "fsm_state": trans.prev_state.value}
