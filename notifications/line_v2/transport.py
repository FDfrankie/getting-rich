from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import math
import os
import re
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from notifications.line_v2.state_store import (
    TAIPEI_TZ,
    LineStateStore,
    file_lock,
    load_json_safe,
    resolve_local_state_dir,
    sanitize_json_value,
    write_json_atomic,
)

_logger = logging.getLogger(__name__)

LINE_PUSH_ENDPOINT = "https://api.line.me/v2/bot/message/push"
LINE_REPLY_ENDPOINT = "https://api.line.me/v2/bot/message/reply"
LINE_RICH_MENU_ENDPOINT = "https://api.line.me/v2/bot/richmenu"
ALLOWED_MONTHLY_QUOTA_PUSH_PURPOSES = frozenset({"biometrics_4h_reminder"})
_LEADING_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2})?\s*")

_P618_LINE_V2_TRANSPORT = True
_P619_LINE_PUSH_ONLY_BIOMETRICS_GUARD = True


def is_push_only_biometrics_reminder() -> bool:
    raw = os.getenv("LINE_PUSH_ONLY_BIOMETRICS_REMINDER")
    if raw is None or not str(raw).strip():
        return True
    return str(raw).strip().lower() not in ("0", "false", "no", "off")


def has_control_chars(value: Any) -> bool:
    return not isinstance(value, str) or any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def verify_line_signature(body: bytes, signature: str, channel_secret: str) -> bool:
    if not isinstance(body, (bytes, bytearray)):
        return False
    if not isinstance(signature, str) or not isinstance(channel_secret, str):
        return False
    if has_control_chars(signature) or has_control_chars(channel_secret):
        return False
    sig = signature.strip()
    sec = channel_secret.strip()
    if not sig or not sec:
        return False
    if not sig.isascii():
        return False
    digest = hmac.new(sec.encode("utf-8"), bytes(body), hashlib.sha256).digest()
    expected = base64.b64encode(digest).decode("ascii")
    return hmac.compare_digest(expected, sig)


def _normalize_timeout(timeout: Any, default: float = 10.0) -> float:
    if isinstance(timeout, bool):
        return default
    try:
        fv = float(timeout)
        if math.isfinite(fv):
            return min(max(1.0, fv), 30.0)
    except (TypeError, ValueError, OverflowError):
        return default
    return default


def is_persona_notice_stale(item: dict[str, Any], *, biometrics_required: bool) -> bool:
    if biometrics_required:
        return False
    cat = str(item.get("category") or "").lower()
    txt = str(item.get("text") or "").lower()
    if cat in ("persona_ok", "persona_fail", "persona_timeout") or "persona 驗證成功" in txt or "persona 驗證失敗" in txt or "persona 驗證逾時" in txt:
        return False
    return _is_bio_notice_text(txt) or cat in ("biometrics_required", "proactive_4h_ttl_pre_expiry")


def _is_bio_notice_text(text: str) -> bool:
    low = str(text or "").lower()
    return (
        "[brain 生物辨識到期]" in low
        or "[brain 4h 續期提醒]" in low
        or "biometrics_required" in low
        or "proactive_4h_ttl_pre_expiry" in low
    )


def _notice_dedup_key(text: str, category: str) -> str:
    clean = _LEADING_TS_RE.sub("", str(text or "").strip())
    norm = re.sub(r"\s+", " ", clean).strip().lower()
    return hashlib.sha1(f"{category.lower()}|{norm[:240]}".encode("utf-8")).hexdigest()[:16]


def record_pending_notice(
    state_dir: Path | None,
    text: str,
    *,
    category: str = "general",
    max_items: int = 50,
) -> dict[str, Any]:
    sdir = Path(state_dir) if state_dir is not None else resolve_local_state_dir()
    clean_text = str(text or "").strip()
    if not clean_text:
        return {"ok": False, "skipped": True, "reason": "EMPTY_NOTICE"}
    auth = load_json_safe(sdir / "brain_auth_state.json", {})
    bio_req = bool(auth.get("biometrics_required", False)) if isinstance(auth, dict) else False
    is_bio = _is_bio_notice_text(clean_text)
    cat_s = str(category or "general")
    candidate = {"category": cat_s, "text": clean_text}
    if is_persona_notice_stale(candidate, biometrics_required=bio_req) and cat_s != "persona_ok" and "persona 驗證成功" not in clean_text.lower():
        return {"ok": True, "skipped": True, "reason": "STALE_PERSONA_SUPPRESSED"}
    npath = sdir / "line_pending_notices.json"
    trimmed = clean_text[:1200]
    eff_cat = "biometrics_required" if is_bio else cat_s
    dkey = _notice_dedup_key(trimmed, eff_cat)
    now_tpe_full = datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M:%S+08:00")
    now_tpe_hm = datetime.now(TAIPEI_TZ).strftime("%H:%M")
    safe_max = max(1, min(100, int(max_items)))
    with file_lock(npath):
        data = load_json_safe(npath, {"notices": []})
        raw_items = data.get("notices") if isinstance(data, dict) and isinstance(data.get("notices"), list) else (data.get("items") if isinstance(data, dict) else [])
        items = [x for x in raw_items if isinstance(x, dict)] if isinstance(raw_items, list) else []
        if is_bio:
            items = [x for x in items if not _is_bio_notice_text(str(x.get("text") or ""))]
        elif cat_s == "persona_ok" or "persona 驗證成功" in clean_text.lower():
            items = [
                x
                for x in items
                if str(x.get("category") or "") not in ("persona_fail", "persona_timeout")
                and not _is_bio_notice_text(str(x.get("text") or ""))
            ]
        elif not bio_req:
            items = [x for x in items if not is_persona_notice_stale(x, biometrics_required=False)]
        norm_new = _LEADING_TS_RE.sub("", trimmed).strip()
        for prev in items[-10:]:
            prev_txt = str(prev.get("text") or "")
            if prev_txt == trimmed or prev.get("dedup_key") == dkey:
                return {"ok": True, "deduped": True, "count": len(items)}
            if norm_new and _LEADING_TS_RE.sub("", prev_txt).strip() == norm_new:
                return {"ok": True, "deduped": True, "count": len(items)}
        items.append({"at": now_tpe_hm, "category": eff_cat, "text": trimmed, "dedup_key": dkey})
        if len(items) > safe_max:
            items = items[-safe_max:]
        write_json_atomic(npath, {"notices": items, "updated_at_taipei": now_tpe_full})
    return {"ok": True, "deduped": False, "count": len(items)}


def pop_pending_notices(state_dir: Path | None = None, *, limit: int = 50) -> list[dict[str, Any]]:
    sdir = Path(state_dir) if state_dir is not None else resolve_local_state_dir()
    npath = sdir / "line_pending_notices.json"
    auth = load_json_safe(sdir / "brain_auth_state.json", {})
    bio_req = bool(auth.get("biometrics_required", False)) if isinstance(auth, dict) else False
    safe_lim = max(1, min(100, int(limit)))
    with file_lock(npath):
        data = load_json_safe(npath, {"notices": []})
        raw_items = data.get("notices") if isinstance(data, dict) and isinstance(data.get("notices"), list) else (data.get("items") if isinstance(data, dict) else [])
        items = [x for x in raw_items if isinstance(x, dict) and str(x.get("text") or "").strip()] if isinstance(raw_items, list) else []
        items = [x for x in items if not is_persona_notice_stale(x, biometrics_required=bio_req)]
        taken = items[:safe_lim]
        rem = items[safe_lim:]
        if taken or rem:
            write_json_atomic(
                npath,
                {
                    "notices": rem,
                    "cleared_at_taipei": datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M:%S+08:00"),
                },
            )
    return taken


def classify_http_error(status_code: int) -> str:
    if status_code == 429:
        return "QUOTA_EXHAUSTED"
    if status_code in (401, 403):
        return "AUTH_FAILED"
    if status_code >= 500:
        return "LINE_SERVER_ERROR"
    if 400 <= status_code < 500:
        return "CLIENT_ERROR"
    return "NETWORK_ERROR"


class LineTransportClient:
    def __init__(
        self,
        *,
        state_store: LineStateStore | None = None,
        urlopen_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.store = state_store or LineStateStore()
        self._urlopen = urlopen_fn or urllib.request.urlopen

    def send_push(
        self,
        text: str,
        *,
        channel_access_token: str | None = None,
        user_id: str | None = None,
        timeout: float = 10.0,
        no_token_reply_only: bool | None = None,
        quota_cap: int | None = None,
        purpose: str = "general",
    ) -> dict[str, Any]:
        raw_token = channel_access_token if channel_access_token is not None else os.getenv("LINE_CHANNEL_ACCESS_TOKEN", "")
        token = raw_token.strip() if isinstance(raw_token, str) else ""
        raw_uid = user_id if user_id is not None else os.getenv("LINE_USER_ID", "")
        uid = raw_uid.strip() if isinstance(raw_uid, str) else ""
        if not token or not uid:
            return {"ok": False, "skipped": True, "reason": "LINE_NOT_CONFIGURED"}
        if has_control_chars(token) or has_control_chars(uid):
            return {"ok": False, "skipped": True, "reason": "INVALID_LINE_CREDENTIALS"}
        clean_text = str(text or "").strip()
        if not clean_text:
            return {"ok": False, "skipped": True, "reason": "EMPTY_MESSAGE"}
        if len(clean_text) > 4900:
            clean_text = clean_text[:4897] + "..."
        reply_only = (
            bool(no_token_reply_only)
            if no_token_reply_only is not None
            else (os.getenv("LINE_NO_TOKEN_REPLY_ONLY") or "").strip().lower() in ("1", "true", "yes", "on")
        )
        if reply_only:
            record_pending_notice(self.store.state_dir, clean_text, category="no_token_reply")
            return {"ok": False, "skipped": True, "reason": "NO_TOKEN_REPLY_ONLY"}
        norm_purpose = str(purpose or "general").strip().lower() or "general"
        if is_push_only_biometrics_reminder() and norm_purpose not in ALLOWED_MONTHLY_QUOTA_PUSH_PURPOSES:
            record_pending_notice(self.store.state_dir, clean_text, category=norm_purpose)
            return {
                "ok": False,
                "skipped": True,
                "reason": "PUSH_BLOCKED_NON_BIOMETRICS_QUOTA_GUARD",
                "purpose": norm_purpose,
            }
        if self.store.is_push_quota_exhausted_cached():
            record_pending_notice(self.store.state_dir, clean_text, category="push_http_429_cached")
            return {
                "ok": False,
                "skipped": True,
                "status_code": 429,
                "reason": "LINE_MONTHLY_QUOTA_EXHAUSTED_CACHED",
            }
        used_m = self.store.get_monthly_push_used()
        if quota_cap is None:
            try:
                eff_cap = int(os.getenv("LINE_MONTHLY_QUOTA_CAP", "190") or "190")
            except (TypeError, ValueError):
                eff_cap = 190
        else:
            eff_cap = int(quota_cap)
        if eff_cap > 0 and used_m >= eff_cap:
            record_pending_notice(self.store.state_dir, clean_text, category="push_quota_cap")
            return {
                "ok": False,
                "skipped": True,
                "status_code": 429,
                "reason": "LINE_MONTHLY_QUOTA_CAP_REACHED",
            }
        payload = {"to": uid, "messages": [{"type": "text", "text": clean_text}]}
        body = json.dumps(sanitize_json_value(payload), ensure_ascii=False, allow_nan=False).encode("utf-8")
        req = urllib.request.Request(
            LINE_PUSH_ENDPOINT,
            data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
            method="POST",
        )
        safe_timeout = _normalize_timeout(timeout)
        try:
            with self._urlopen(req, timeout=safe_timeout) as resp:
                status = int(getattr(resp, "status", 200))
                ok_flag = 200 <= status < 300
                self.store.record_push_health(ok=ok_flag, status_code=status, error="")
                if ok_flag:
                    self.store.increment_monthly_push()
                return {"ok": ok_flag, "status_code": status, "skipped": False}
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception as read_exc:
                _logger.debug("LINE push HTTPError body read warning: %s", read_exc)
            code = int(getattr(exc, "code", 0))
            err_str = f"HTTP {code}: {err_body}"
            self.store.record_push_health(ok=False, status_code=code, error=err_str)
            record_pending_notice(self.store.state_dir, clean_text, category=f"push_http_{code}")
            return {
                "ok": False,
                "skipped": False,
                "status_code": code,
                "error_class": classify_http_error(code),
                "error": err_str,
            }
        except Exception as exc:
            err_str = str(exc)
            self.store.record_push_health(ok=False, status_code=0, error=err_str)
            record_pending_notice(self.store.state_dir, clean_text, category="push_error")
            return {
                "ok": False,
                "skipped": False,
                "error_class": "NETWORK_ERROR",
                "error": err_str,
            }

    def send_reply(
        self,
        reply_token: str,
        messages: list[str] | list[dict[str, Any]],
        *,
        channel_access_token: str | None = None,
        timeout: float = 10.0,
    ) -> dict[str, Any]:
        raw_token = channel_access_token if channel_access_token is not None else os.getenv("LINE_CHANNEL_ACCESS_TOKEN", "")
        token = raw_token.strip() if isinstance(raw_token, str) else ""
        rtok = str(reply_token or "").strip()
        if not token or not rtok:
            return {"ok": False, "skipped": True, "reason": "LINE_REPLY_NOT_CONFIGURED"}
        if has_control_chars(token) or has_control_chars(rtok):
            return {"ok": False, "skipped": True, "reason": "INVALID_LINE_CREDENTIALS"}
        formatted: list[dict[str, Any]] = []
        for item in (messages or [])[:5]:
            if isinstance(item, dict):
                formatted.append(item)
            else:
                txt = str(item or "").strip()
                if txt:
                    formatted.append({"type": "text", "text": txt[:4900]})
        if not formatted:
            return {"ok": False, "skipped": True, "reason": "EMPTY_REPLY_MESSAGES"}
        payload = {"replyToken": rtok, "messages": formatted}
        body = json.dumps(sanitize_json_value(payload), ensure_ascii=False, allow_nan=False).encode("utf-8")
        req = urllib.request.Request(
            LINE_REPLY_ENDPOINT,
            data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
            method="POST",
        )
        safe_timeout = _normalize_timeout(timeout)
        try:
            with self._urlopen(req, timeout=safe_timeout) as resp:
                status = int(getattr(resp, "status", 200))
                return {"ok": 200 <= status < 300, "status_code": status, "skipped": False}
        except urllib.error.HTTPError as exc:
            code = int(getattr(exc, "code", 0))
            return {"ok": False, "status_code": code, "error_class": classify_http_error(code), "error": str(exc)}
        except Exception as exc:
            return {"ok": False, "error_class": "NETWORK_ERROR", "error": str(exc)}

    def rich_menu_request(
        self,
        method: str,
        path: str,
        *,
        channel_access_token: str | None = None,
        payload: dict[str, Any] | None = None,
        timeout: float = 15.0,
    ) -> dict[str, Any]:
        raw_token = channel_access_token if channel_access_token is not None else os.getenv("LINE_CHANNEL_ACCESS_TOKEN", "")
        token = raw_token.strip() if isinstance(raw_token, str) else ""
        if not token or has_control_chars(token):
            return {"ok": False, "skipped": True, "reason": "LINE_NOT_CONFIGURED"}
        url = f"{LINE_RICH_MENU_ENDPOINT}{path}"
        headers = {"Authorization": f"Bearer {token}"}
        data = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(sanitize_json_value(payload), ensure_ascii=False, allow_nan=False).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
        try:
            with self._urlopen(req, timeout=_normalize_timeout(timeout, default=15.0)) as resp:
                status = int(getattr(resp, "status", 200))
                raw = resp.read().decode("utf-8", errors="replace")
                parsed = json.loads(raw) if raw.strip() else {}
                return {"ok": 200 <= status < 300, "status_code": status, "data": parsed}
        except urllib.error.HTTPError as exc:
            return {"ok": False, "status_code": int(getattr(exc, "code", 0)), "error": str(exc)}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
