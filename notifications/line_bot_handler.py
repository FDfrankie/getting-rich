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
import re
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
_PERSONA_POLL_LOCK = threading.Lock()
_PERSONA_POLL_ACTIVE = False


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



# P170_LINE_BRAIN_EARNINGS | P171_BRAIN_EARNINGS_DIAGNOSTIC: Fetch WorldQuant BRAIN Base + Other Payment totals using persisted cookies (15m TTL cache)
# P206_LINE_REPORT_AND_EARNINGS_V2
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

    # Support top-level list of records directly
    if isinstance(payload, list):
        payload = {"records": payload}
    if not isinstance(payload, dict):
        return out

    out["raw_keys"] = sorted(str(k) for k in payload.keys())[:12]
    cur = str(payload.get("currency") or "USD").strip().upper() or "USD"
    out["currency"] = cur

    # Collect candidate container dicts (top-level + nested current/previous/summary/data)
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

    # Extract records from top-level or nested containers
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
                # Fallback: scan right-to-left for first valid numeric column (excluding date_idx)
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
                # Deep scan any numeric leaf value in dict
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
        r_base = sess.get(f"{BRAIN_BASE_URL}/users/self/activities/base-payment", timeout=10.0)
        r_other = sess.get(f"{BRAIN_BASE_URL}/users/self/activities/other-payment", timeout=10.0)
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

        # Fallback: query /users/self/consultant/summary if activity totals are both 0
        summary_keys: list[str] = []
        if base_tot == 0.0 and other_tot == 0.0:
            try:
                r_sum = sess.get(f"{BRAIN_BASE_URL}/users/self/consultant/summary", timeout=10.0)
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
            except Exception:
                pass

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
        except Exception:
            pass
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
        except Exception:
            pass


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


def _load_status_snapshot(root: Path, state_dir: Path | None, filename: str) -> dict[str, Any]:
    candidates = []
    if state_dir is not None:
        candidates.append(state_dir / filename)
    candidates.extend([root / "data_persistence" / filename, root / filename])
    for cand in candidates:
        data = _load_json_safe(cand)
        if data:
            return data
    return {}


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


def _build_profit_report(root: Path, state_dir: Path | None = None) -> str:
    # P206_COMPLETE_LINE_PROFIT_REPORT
    now_tpe = datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M")
    brain_pending = _load_status_snapshot(root, state_dir, "brain_pending_status.json")
    crypto_st = _load_status_snapshot(root, state_dir, "crypto_pnl_status.json")
    crypto_hb = _load_status_snapshot(root, state_dir, "crypto_bot_heartbeat.json")

    pool = brain_pending.get("candidate_pool_counts") or {}
    mstats = brain_pending.get("miner_stats") or {}
    pyr = brain_pending.get("pyramid_coverage") or {}
    exch = crypto_st.get("exchange") or {}
    sq = crypto_st.get("sqlite") or {}

    # Split Pending into Consultant-ready (Sh>=1.58 & Fit>=1.00) vs Legacy Bronze
    p_list = brain_pending.get("pending_alphas")
    p_total = brain_pending.get("pending_count", len(p_list) if isinstance(p_list, list) else "?")
    p_consult = 0
    if isinstance(p_list, list):
        for _it in p_list:
            if not isinstance(_it, dict):
                continue
            try:
                if float(_it.get("sharpe") or 0.0) >= 1.58 and float(_it.get("fitness") or 0.0) >= 1.0:
                    p_consult += 1
            except (TypeError, ValueError):
                continue
    pending_str = f"{p_total}（可送菁英 {p_consult} / 舊庫存 {max(0, int(p_total) - p_consult)}）" if isinstance(p_total, int) and isinstance(p_list, list) else str(p_total)

    # Miner live telemetry
    m_batches = mstats.get("batches", "?")
    m_mined = mstats.get("mined", "?")
    m_comp = mstats.get("completed", "?")
    m_seeds = mstats.get("seeds_promoted", "?")
    m_acc = mstats.get("accepted", "?")
    m_fail = mstats.get("failed", "?")
    m_upd = str(brain_pending.get("updated_at_taipei") or "")[11:16]
    m_err = str(mstats.get("last_batch_error") or "").strip()
    miner_line = f"• BRAIN 挖礦進度：批次 {m_batches}｜挖 {m_mined} / 完 {m_comp} / 晉級 {m_seeds} / 錄取 {m_acc} / 敗 {m_fail}"
    if m_upd:
        miner_line += f"（{m_upd}）"
    if m_err:
        miner_line += f"｜⚠️ {m_err[:40]}"

    # Pyramid coverage
    pyr_filled = pyr.get("filled_pyramids", "?")
    pyr_total = pyr.get("total_blueprint_pyramids", "?")

    # Crypto telemetry (P213_LINE_COHORT_AND_NOTIONAL)
    open_pos = exch.get("open_positions")
    pos_cnt = len(open_pos) if isinstance(open_pos, list) else 0
    gross_notional = 0.0
    if isinstance(open_pos, list):
        for _op in open_pos:
            if isinstance(_op, dict):
                try:
                    _sz = abs(float(_op.get("size") or _op.get("contracts") or 0.0))
                    _px = float(_op.get("mark_price") or _op.get("entry_price") or 0.0)
                    gross_notional += _sz * _px
                except Exception:
                    pass
    try:
        _eq_val = float(exch.get("total_equity_usdt") or 0.0)
    except Exception:
        _eq_val = 0.0
    exp_ratio = (gross_notional / _eq_val) if _eq_val > 0.0 else 0.0
    pos_detail = (
        f"持倉 {pos_cnt} 筆｜名義 {gross_notional:.0f} USDT ({exp_ratio:.2f}x)"
        if pos_cnt > 0 and gross_notional > 0.0
        else f"持倉 {pos_cnt} 筆"
    )
    free_bal = exch.get("free_balance_usdt", exch.get("session_pnl_usdt", "?"))
    hb_cyc = crypto_hb.get("cycle", "?")
    hb_pnl = crypto_hb.get("pnl_usdt")
    hb_str = f"Cycle {hb_cyc}" + (f"｜本輪 {float(hb_pnl):+.2f} USDT" if isinstance(hb_pnl, (int, float)) else "")

    cohorts = sq.get("cohorts") if isinstance(sq.get("cohorts"), dict) else None
    if cohorts and isinstance(cohorts.get("clean_post_p170"), dict) and isinstance(cohorts.get("legacy_pre_p170"), dict):
        cln = cohorts["clean_post_p170"]
        leg = cohorts["legacy_pre_p170"]
        crypto_pnl_block = (
            f"• Crypto 新版已實現(P170後)：{float(cln.get('realized_pnl_usdt') or 0.0):+.2f} USDT"
            f"（勝率 {cln.get('win_rate_pct', 0.0)}% / {cln.get('total_closes', 0)} 筆｜手續費 {float(cln.get('total_fees_usdt') or 0.0):.2f}）\n"
            f"• Crypto 歷史舊帳(P170前)：{float(leg.get('realized_pnl_usdt') or 0.0):+.2f} USDT"
            f"（勝率 {leg.get('win_rate_pct', 0.0)}% / {leg.get('total_closes', 0)} 筆｜手續費 {float(leg.get('total_fees_usdt') or 0.0):.2f}）"
        )
    else:
        crypto_pnl_block = (
            f"• Crypto 累計已實現(模擬)：{sq.get('realized_pnl_usdt', '?')} USDT\n"
            f"• Crypto 勝率 / 平倉：{sq.get('win_rate_pct', '?')}% ({sq.get('total_closes', '?')} 筆)"
        )

    brain_earn = fetch_brain_earnings_summary(state_dir=state_dir, allow_network=(state_dir is not None))
    earn_block = "\n".join(_format_brain_earnings_lines(brain_earn))

    return (
        f"💰 收益與研究報表 ({now_tpe} UTC+8)\n"
        f"{earn_block}\n"
        f"{miner_line}\n"
        f"• BRAIN Pending：{pending_str}\n"
        f"• BRAIN Reserve：{brain_pending.get('consultant_reserve_count', '?')}（待降換手/提Fit修復）\n"
        f"• BRAIN 已提交：{pool.get('SUBMITTED', '?')}｜Pyramid：{pyr_filled}/{pyr_total}\n"
        f"• Crypto 權益：{exch.get('total_equity_usdt', '?')} USDT（{hb_str}）\n"
        f"• Crypto 可用餘額：{free_bal} USDT（{pos_detail}）\n"
        f"• Crypto 未實現損益：{exch.get('unrealized_pnl_usdt', '?')} USDT\n"
        f"{crypto_pnl_block}"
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
                global _PERSONA_POLL_ACTIVE
                with _PERSONA_POLL_LOCK:
                    should_spawn = not _PERSONA_POLL_ACTIVE
                    if should_spawn:
                        _PERSONA_POLL_ACTIVE = True
                if should_spawn:
                    def _run_persona_poller() -> None:
                        global _PERSONA_POLL_ACTIVE
                        try:
                            poll_and_complete_persona(
                                persona_url=purl,
                                session=chal["session"],
                                state_dir=sdir,
                                pusher=pusher,
                            )
                        finally:
                            with _PERSONA_POLL_LOCK:
                                _PERSONA_POLL_ACTIVE = False

                    t = threading.Thread(target=_run_persona_poller, daemon=True)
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
        msg = _build_profit_report(proj_root, sdir)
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
