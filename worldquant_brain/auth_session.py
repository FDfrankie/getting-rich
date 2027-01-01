"""WorldQuant BRAIN authentication, cookie persistence, and 429/persona circuit breaker."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import re
import threading
import time
import traceback
from collections.abc import Iterator, Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from quant_core.settings import get_env, get_float_env, get_int_env

logger = logging.getLogger("BrainClient")

def mask_sensitive_data(text: Any) -> str:
    """Mask tokens, passwords, cookies, and authorization data from string."""
    if text is None:
        return ""
    text_str = str(text)
    text_str = re.sub(r"://([^:]+):([^@]+)@", r"://\1:***@", text_str)
    patterns = [
        (r'(?i)(password|passwd|pwd)[\'"]?\s*[:=]\s*[\'"][^\'"]+[\'"]', r'\1: "***"'),
        (r'(?i)(authorization|bearer|token|secret)[\'"]?\s*[:=]\s*[\'"][^\'"]+[\'"]', r'\1: "***"'),
        (r'(?i)(cookie[\'"]?\s*[:=]\s*[\'"]?)[^\'";\r\n]+', r"\1***"),
        (r'(?i)(session_id[\'"]?\s*[:=]\s*)[^\'";\s]+', r"\1***"),
        (r"(?i)(bearer\s+)[a-zA-Z0-9_\-\.]+", r"\1***"),
    ]
    for p, r in patterns:
        text_str = re.sub(p, r, text_str)
    return text_str


class BrainBiometricRequired(RuntimeError):
    error_code = "BRAIN_BIOMETRIC_REQUIRED"


class BrainWAFBlocked(RuntimeError):
    error_code = "BRAIN_WAF_BLOCKED"


class AuthDailyLimitError(RuntimeError):
    error_code = "BRAIN_AUTH_DAILY_LIMIT"

    def __init__(
        self,
        message: str,
        *,
        blocked_until_utc: str | None = None,
        reason: str = "AUTH_429",
        biometrics_required: bool = False,
    ) -> None:
        super().__init__(message)
        self.blocked_until_utc = blocked_until_utc
        self.reason = reason
        self.biometrics_required = bool(biometrics_required)


def _est_tz() -> Any:
    try:
        from zoneinfo import ZoneInfo

        return ZoneInfo("America/New_York")
    except Exception:
        return timezone(timedelta(hours=-5))


def _latest_est_reset_utc(now_utc: datetime | None = None) -> datetime:
    cur = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    ny_tz = _est_tz()
    cur_ny = cur.astimezone(ny_tz)
    reset_ny = cur_ny.replace(hour=0, minute=5, second=0, microsecond=0)
    if cur_ny < reset_ny:
        reset_ny = (cur_ny - timedelta(days=1)).replace(hour=0, minute=5, second=0, microsecond=0)
    return reset_ny.astimezone(timezone.utc)


def _est_reset_day_key(now_utc: datetime | None = None) -> str:
    return _latest_est_reset_utc(now_utc).astimezone(_est_tz()).strftime("%Y-%m-%d")


def next_est_midnight_plus_5m(now_utc: datetime | None = None) -> str:
    """Return ISO-8601 UTC timestamp for next America/New_York midnight + 5 minutes."""
    cur = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    ny_tz = _est_tz()
    cur_ny = cur.astimezone(ny_tz)
    cand_ny = cur_ny.replace(hour=0, minute=5, second=0, microsecond=0)
    if cur_ny >= cand_ny:
        cand_ny = (cur_ny + timedelta(days=1)).replace(hour=0, minute=5, second=0, microsecond=0)
    return cand_ny.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def next_utc_midnight_plus_5m(now_utc: datetime | None = None) -> str:
    """Return ISO-8601 UTC timestamp for next UTC midnight + 5 minutes (YYYY-MM-DDT00:05:00Z)."""
    cur = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    nxt = (cur + timedelta(days=1)).replace(hour=0, minute=5, second=0, microsecond=0)
    return nxt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc_iso(ts_str: str | None) -> datetime | None:
    if not ts_str or not str(ts_str).strip():
        return None
    raw = str(ts_str).strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _atomic_write_json_file(path: Path, payload: Mapping[str, Any]) -> None:
    from quant_core.io_utils import atomic_write_json

    atomic_write_json(path, dict(payload), indent=2, ensure_ascii=False, fsync=True, max_retries=8)


@contextlib.contextmanager
def _cross_process_file_lock(lock_path: Path, timeout_sec: float = 5.0) -> Iterator[None]:
    """Portable advisory lock across Windows (msvcrt) and POSIX (fcntl) with safe fallback."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lock_path, "a+b")
    locked = False
    _t_sec = float(timeout_sec) if isinstance(timeout_sec, (int, float)) and not isinstance(timeout_sec, bool) else 5.0
    _t_sec = min(30.0, max(0.2, _t_sec)) if math.isfinite(_t_sec) else 5.0
    deadline = time.monotonic() + _t_sec
    try:
        if fh.tell() == 0:
            try:
                fh.write(b"\0")
                fh.flush()
            except OSError as _init_exc:
                logger.debug("Lockfile initial byte write skipped: %s", _init_exc)
        if os.name == "nt":
            import msvcrt

            while True:
                try:
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    locked = True
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Lock timeout on {lock_path}")
                    time.sleep(0.05)
        else:
            import fcntl

            while True:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked = True
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Lock timeout on {lock_path}")
                    time.sleep(0.05)
        yield
    finally:
        if locked:
            try:
                if os.name == "nt":
                    import msvcrt

                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError as _unlock_exc:
                logger.debug("Advisory lock release skipped: %s", _unlock_exc)
        try:
            fh.close()
        except OSError as _close_exc:
            logger.debug("Advisory lock file close skipped: %s", _close_exc)


def _auth_safe_int(val: Any, default: int, *, min_val: int | None = None) -> int:
    if val is None or isinstance(val, bool):
        out = int(default)
    else:
        try:
            f_val = float(val)
            out = int(f_val) if math.isfinite(f_val) else int(default)
        except (TypeError, ValueError):
            out = int(default)
    if min_val is not None and out < min_val:
        out = int(min_val)
    return out


def _auth_safe_float(
    val: Any,
    default: float,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    if val is None or isinstance(val, bool):
        out = float(default)
    else:
        try:
            out = float(val)
        except (TypeError, ValueError):
            out = float(default)
    if not math.isfinite(out):
        out = float(default)
    if min_val is not None and out < min_val:
        out = float(min_val)
    if max_val is not None and out > max_val:
        out = float(max_val)
    return out


def _classify_auth_challenge(response) -> str | None:
    hdrs = getattr(response, "headers", None) or {}
    authenticate = str(hdrs.get("WWW-Authenticate") or "").lower()
    body = str(getattr(response, "text", "") or "").lower()
    if getattr(response, "status_code", None) in {401, 403}:
        if "persona" in authenticate or "biometric" in body:
            return "BRAIN_BIOMETRIC_REQUIRED"
        if "cloudflare" in body or "waf" in body or "captcha" in body:
            return "BRAIN_WAF_BLOCKED"
    return None


def _parse_retry_after(header_val: str | None, default: float = 2.0, cap: float = 15.0) -> float:
    default = _auth_safe_float(default, 2.0, min_val=0.1)
    cap = _auth_safe_float(cap, 15.0, min_val=0.1)
    if not header_val or isinstance(header_val, bool):
        return default
    raw = str(header_val).strip()
    try:
        val = float(raw)
        if not math.isfinite(val):
            return default
        return min(max(val, 0.1), cap)
    except ValueError:
        try:
            from datetime import datetime, timezone
            from email.utils import parsedate_to_datetime
            dt = parsedate_to_datetime(raw)
            delta = (dt - datetime.now(dt.tzinfo or timezone.utc)).total_seconds()
            if not math.isfinite(delta):
                return default
            return min(max(delta, 0.5), cap)
        except Exception:
            return default


class BrainAuthSessionMixin:
    """Thread-local HTTP session pool, cookie store, and 429 cooldown circuit breaker."""

    BASE_URL = "https://api.worldquantbrain.com"

    @staticmethod
    def _default_state_dir() -> Path:
        env_dir = get_env("QUANT_LOCAL_STATE_DIR", "")
        if env_dir:
            return Path(env_dir)
        if os.name == "nt":
            return Path(r"C:\quant_envs\state")
        return Path.home() / ".quant_envs" / "state"

    def _effective_cookie_file(self) -> Path | None:
        if self._cookie_file_arg is not None:
            raw = str(self._cookie_file_arg).strip()
            return Path(raw) if raw else None
        env_p = get_env("BRAIN_SESSION_COOKIES_PATH", "")
        if env_p:
            return Path(env_p)
        if self._fixed_session is not None:
            return None
        return self._default_state_dir() / "brain_session_cookies.json"

    def _effective_auth_state_file(self) -> Path | None:
        if self._auth_state_file_arg is not None:
            raw = str(self._auth_state_file_arg).strip()
            return Path(raw) if raw else None
        env_p = get_env("BRAIN_AUTH_STATE_PATH", "")
        if env_p:
            return Path(env_p)
        if self._fixed_session is not None:
            return None
        return self._default_state_dir() / "brain_auth_state.json"

    @staticmethod
    def _extract_session_cookies(sess: Any) -> dict[str, str]:
        jar = getattr(sess, "cookies", None)
        if jar is None:
            return {}
        if hasattr(jar, "get_dict"):
            try:
                return {str(k): str(v) for k, v in jar.get_dict().items() if v is not None}
            except Exception as _ck_exc:
                logger.debug("Session cookie get_dict skipped: %s", _ck_exc)
                return {}
        if isinstance(jar, Mapping):
            return {str(k): str(v) for k, v in jar.items() if v is not None}
        try:
            return {str(k): str(v) for k, v in dict(jar).items() if v is not None}
        except Exception as _ck_exc2:
            logger.debug("Session cookie dict coercion skipped: %s", _ck_exc2)
            return {}

    def _clear_session_cookies(self) -> None:
        with self._auth_lock:
            self._shared_cookies.clear()
            if self._fixed_session is None:
                self._auth_generation += 1
                self._thread_local.auth_generation = self._auth_generation
        jar = getattr(self.session, "cookies", None)
        if jar is not None and hasattr(jar, "clear"):
            try:
                jar.clear()
            except Exception as exc:
                logger.debug("Session cookie jar clear skipped: %s", exc)

    def reauthenticate_if_stale(self, failed_generation: int) -> bool:
        with self._auth_lock:
            cur_gen = int(getattr(self, "_auth_generation", 0) or 0)
            if self._fixed_session is None and self.authenticated and cur_gen != int(failed_generation):
                return True
            self._clear_session_cookies()
            self.authenticated = False
            return bool(self.authenticate())

    def _load_persisted_cookies(self) -> bool:
        clean_cookies: dict[str, str] = {}
        cpath = self._effective_cookie_file()
        if cpath is not None and cpath.exists():
            try:
                data = json.loads(cpath.read_text(encoding="utf-8-sig"))
                if isinstance(data, dict):
                    raw_ck = data.get("cookies") if isinstance(data.get("cookies"), dict) else (data if "t" in data else None)
                    if isinstance(raw_ck, dict):
                        clean_cookies = {str(k): str(v) for k, v in raw_ck.items() if v is not None and str(v) != ""}
            except Exception:
                clean_cookies = {}
        if not clean_cookies:
            env_t = str(os.getenv("BRAIN_T_COOKIE", "") or os.getenv("BRAIN_COOKIE", "")).strip()
            if env_t:
                if "=" not in env_t:
                    clean_cookies = {"t": env_t}
                else:
                    clean_cookies = {
                        k.strip(): v.strip()
                        for pt in env_t.split(";")
                        if "=" in pt
                        for k, v in (pt.split("=", 1),)
                        if k.strip() and v.strip()
                    }
        if not clean_cookies:
            return False
        with self._auth_lock:
            self._shared_cookies.update(clean_cookies)
            jar = getattr(self.session, "cookies", None)
            if jar is not None and hasattr(jar, "update"):
                jar.update(clean_cookies)
            if self._fixed_session is None:
                self._auth_generation += 1
                self._thread_local.auth_generation = self._auth_generation
        return True

    def _save_persisted_cookies(self) -> None:
        cpath = self._effective_cookie_file()
        if cpath is None:
            return
        cookies = self._extract_session_cookies(self.session)
        if not cookies:
            cookies = dict(self._shared_cookies)
        if not cookies:
            return
        payload = {
            "saved_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "cookies": cookies,
        }
        try:
            _atomic_write_json_file(cpath, payload)
        except Exception as exc:
            logger.debug("Could not persist BRAIN session cookies: %s", exc)

    def _read_auth_state(self, state_path: Path) -> dict[str, Any]:
        if not state_path.exists():
            return {}
        try:
            obj = json.loads(state_path.read_text(encoding="utf-8-sig"))
            return obj if isinstance(obj, dict) else {}
        except Exception as _st_exc:
            logger.debug("Could not read auth state %s: %s", state_path, _st_exc)
            return {}

    def _load_auth_state(self) -> dict[str, Any]:
        spath = self._effective_auth_state_file()
        if spath is None:
            return {}
        return self._read_auth_state(spath)

    def get_auth_blocked_until_utc(self, *, now_utc: datetime | None = None) -> str | None:
        spath = self._effective_auth_state_file()
        if spath is None:
            return None
        cur = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        lock_p = spath.with_suffix(spath.suffix + ".lock")
        with _cross_process_file_lock(lock_p):
            st = self._read_auth_state(spath)
        latest_est_reset = _latest_est_reset_utc(cur)
        cur_est_day = _est_reset_day_key(cur)
        bio_ts = _parse_utc_iso(st.get("biometrics_set_at_utc"))
        blocked_str = st.get("auth_429_blocked_until_utc")
        blocked_dt = _parse_utc_iso(blocked_str)
        if blocked_dt is not None and blocked_dt > cur:
            if bio_ts is None or bio_ts >= latest_est_reset:
                return blocked_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        if bool(st.get("biometrics_required")):
            if bio_ts is not None:
                if bio_ts >= latest_est_reset:
                    return next_est_midnight_plus_5m(cur)
                return None
            if st.get("est_reset_date"):
                if str(st.get("est_reset_date") or "") == cur_est_day:
                    return next_est_midnight_plus_5m(cur)
                return None
            st_date = str(st.get("utc_date") or "")
            today_str = cur.strftime("%Y-%m-%d")
            if st_date == today_str and (blocked_dt is None or blocked_dt > latest_est_reset):
                return next_est_midnight_plus_5m(cur)
        return None

    def _check_and_record_auth_attempt(self, *, now_utc: datetime | None = None) -> None:
        spath = self._effective_auth_state_file()
        if spath is None:
            return
        cur = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        today_str = cur.strftime("%Y-%m-%d")
        latest_est_reset = _latest_est_reset_utc(cur)
        cur_est_day = _est_reset_day_key(cur)
        max_daily = _auth_safe_int(get_int_env("BRAIN_MAX_DAILY_AUTH_ATTEMPTS", 8), 8, min_val=1)
        cooldown_sec = _auth_safe_float(get_float_env("BRAIN_MIN_AUTH_COOLDOWN_SEC", 120.0), 120.0, min_val=0.0, max_val=86400.0)
        lock_p = spath.with_suffix(spath.suffix + ".lock")
        with _cross_process_file_lock(lock_p):
            st = self._read_auth_state(spath)
            blocked_dt = _parse_utc_iso(st.get("auth_429_blocked_until_utc"))
            bio_ts = _parse_utc_iso(st.get("biometrics_set_at_utc"))
            st_date_chk = str(st.get("utc_date") or "")
            if bool(st.get("biometrics_required")):
                if bio_ts is not None:
                    bio_req = bio_ts >= latest_est_reset
                elif st.get("est_reset_date"):
                    bio_req = str(st.get("est_reset_date") or "") == cur_est_day
                else:
                    bio_req = (st_date_chk == today_str) and (blocked_dt is None or blocked_dt > latest_est_reset)
            else:
                bio_req = False
            blk_active = bool(blocked_dt is not None and blocked_dt > cur and (bio_ts is None or bio_ts >= latest_est_reset))
            if not bio_req and bool(st.get("biometrics_required")):
                st["biometrics_required"] = False
                if not blk_active:
                    st["auth_429_blocked_until_utc"] = None
                _atomic_write_json_file(spath, st)
            if blk_active or bio_req:
                b_str = blocked_dt.strftime("%Y-%m-%dT%H:%M:%SZ") if blk_active else next_est_midnight_plus_5m(cur)
                raise AuthDailyLimitError(
                    f"WorldQuant BRAIN auth circuit breaker active until {b_str} (skipping POST /authentication).",
                    blocked_until_utc=b_str,
                    reason="BIOMETRICS_PERSONA_REQUIRED" if bio_req else "CIRCUIT_BREAKER_ACTIVE",
                    biometrics_required=bio_req,
                )
            if st.get("est_reset_date"):
                same_day = str(st.get("est_reset_date") or "") == cur_est_day
            elif st.get("est_date"):
                same_day = str(st.get("est_date") or "") == cur_est_day
            else:
                same_day = str(st.get("utc_date") or "") == today_str
                if same_day and bio_ts is not None and bio_ts < latest_est_reset:
                    same_day = False
            attempts = _auth_safe_int(st.get("auth_attempts_today"), 0, min_val=0) if same_day else 0
            if attempts >= max_daily:
                b_str = next_est_midnight_plus_5m(cur)
                st["utc_date"] = today_str
                st["est_reset_date"] = cur_est_day
                st["auth_attempts_today"] = attempts
                st["auth_429_blocked_until_utc"] = b_str
                st["biometrics_required"] = bio_req
                st["last_error"] = f"LOCAL_DAILY_AUTH_CAP_REACHED ({attempts}/{max_daily})"
                _atomic_write_json_file(spath, st)
                raise AuthDailyLimitError(
                    f"Local BRAIN daily auth cap reached ({attempts}/{max_daily}); blocked until {b_str}.",
                    blocked_until_utc=b_str,
                    reason="LOCAL_DAILY_CAP",
                )
            last_dt = _parse_utc_iso(st.get("last_auth_attempt_utc"))
            if last_dt is not None and cooldown_sec > 0:
                elapsed = (cur - last_dt).total_seconds()
                if 0 <= elapsed < cooldown_sec:
                    wait_until = (last_dt + timedelta(seconds=cooldown_sec)).strftime("%Y-%m-%dT%H:%M:%SZ")
                    raise AuthDailyLimitError(
                        f"BRAIN auth cooldown active ({int(cooldown_sec - elapsed)}s remaining until {wait_until}).",
                        blocked_until_utc=wait_until,
                        reason="AUTH_COOLDOWN",
                    )
            st["utc_date"] = today_str
            st["est_reset_date"] = cur_est_day
            st["auth_attempts_today"] = attempts + 1
            st["last_auth_attempt_utc"] = cur.strftime("%Y-%m-%dT%H:%M:%SZ")
            st["auth_429_blocked_until_utc"] = None
            st["biometrics_required"] = False
            st["last_error"] = st.get("last_error")
            _atomic_write_json_file(spath, st)

    def _record_auth_429_block(
        self,
        reason: str,
        *,
        biometrics_required: bool = False,
        now_utc: datetime | None = None,
    ) -> str:
        cur = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        blocked_until = next_est_midnight_plus_5m(cur)
        spath = self._effective_auth_state_file()
        if spath is None:
            return blocked_until
        lock_p = spath.with_suffix(spath.suffix + ".lock")
        cur_est_day = _est_reset_day_key(cur)
        with _cross_process_file_lock(lock_p):
            st = self._read_auth_state(spath)
            prev_date = st.get("utc_date")
            today_str = cur.strftime("%Y-%m-%d")
            same_day = (str(st.get("est_reset_date") or "") == cur_est_day) if st.get("est_reset_date") else (prev_date == today_str)
            st["utc_date"] = today_str
            st["est_reset_date"] = cur_est_day
            st["auth_attempts_today"] = _auth_safe_int(st.get("auth_attempts_today"), 0, min_val=0) if same_day else 1
            st["last_auth_attempt_utc"] = cur.strftime("%Y-%m-%dT%H:%M:%SZ")
            st["updated_at_utc"] = cur.isoformat()
            st["auth_429_blocked_until_utc"] = blocked_until
            st["biometrics_required"] = bool(biometrics_required)
            if biometrics_required:
                st["biometrics_set_at_utc"] = cur.isoformat()
            st["last_error"] = reason[:500]
            _atomic_write_json_file(spath, st)
        try:
            from notifications.alert_manager import AlertSeverity, notify_alert
            notify_alert(
                "BRAIN_AUTH_429",
                f"WorldQuant BRAIN auth circuit breaker tripped until {blocked_until} (biometrics={bool(biometrics_required)}): {reason[:400]}",
                severity=AlertSeverity.CRITICAL,
            )
        except Exception as exc:
            logger.debug("BRAIN_AUTH_429 alert dispatch skipped: %s", exc)
        return blocked_until

    def _clear_auth_429_block(self, *, reset_cooldown: bool = True) -> None:
        spath = self._effective_auth_state_file()
        if spath is None:
            return
        lock_p = spath.with_suffix(spath.suffix + ".lock")
        with _cross_process_file_lock(lock_p):
            st = self._read_auth_state(spath)
            if not st:
                return
            st["auth_429_blocked_until_utc"] = None
            st["biometrics_required"] = False
            st["last_error"] = None
            if reset_cooldown:
                st["last_signin_epoch"] = 0.0
                st["last_auth_attempt_utc"] = None
            _atomic_write_json_file(spath, st)

    @property
    def session(self) -> requests.Session:
        """Return a thread-local requests.Session (or injected fixed session) with synced auth cookies."""
        if self._fixed_session is not None:
            return self._fixed_session
        sess = getattr(self._thread_local, "session", None)
        gen = getattr(self._thread_local, "auth_generation", -1)
        if sess is None:
            sess = requests.Session()
            try:
                adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4)
                sess.mount("https://", adapter)
                sess.mount("http://", adapter)
            except Exception as _mount_exc:
                logger.debug("HTTPAdapter mount skipped: %s", _mount_exc)
            self._thread_local.session = sess
            gen = -1
        if gen != self._auth_generation:
            with self._auth_lock:
                gen = getattr(self._thread_local, "auth_generation", -1)
                if gen != self._auth_generation:
                    if hasattr(sess.cookies, "clear"):
                        try:
                            sess.cookies.clear()
                        except Exception as exc:
                            logger.debug("Thread-local session cookie clear skipped: %s", exc)
                    if self._shared_cookies:
                        sess.cookies.update(self._shared_cookies)
                    if self._shared_headers:
                        sess.headers.update(self._shared_headers)
                    self._thread_local.auth_generation = self._auth_generation
        return sess

    @session.setter
    def session(self, value: requests.Session | None) -> None:
        self._fixed_session = value

    def _reset_thread_session(self) -> None:
        """P60: Close and recreate thread-local requests.Session after SSL/EOF socket errors."""
        if self._fixed_session is not None:
            return
        old_sess = getattr(self._thread_local, "session", None)
        if old_sess is not None:
            try:
                old_sess.close()
            except Exception as _close_exc:
                logger.debug("Session close skipped: %s", _close_exc)
        self._thread_local.session = None
        self._thread_local.auth_generation = -1

    @property
    def offline_mode(self) -> bool:
        return not bool(self.email and self.password)

    @property
    def is_authenticated(self) -> bool:
        return bool(self.authenticated and not self.offline_mode)


    def _consume_local_signin_budget(self, *, dry_run: bool = False) -> None:
        """Hard local guard: max 4 POST /authentication calls per EST reset day and >=900s min gap."""
        max_daily = _auth_safe_int(get_int_env("BRAIN_MAX_DAILY_SIGNINS", 4), 4, min_val=1)
        min_gap = _auth_safe_float(get_float_env("BRAIN_MIN_SIGNIN_GAP_SEC", 900.0), 900.0, min_val=0.0, max_val=86400.0)
        spath = self._effective_auth_state_file() if hasattr(self, "_effective_auth_state_file") else None
        if spath is None:
            return
        sp = Path(spath)
        lock_p = sp.with_suffix(sp.suffix + ".lock")
        now_utc = datetime.now(timezone.utc)
        if now_utc.tzinfo is None:
            now_utc = now_utc.replace(tzinfo=timezone.utc)
        else:
            now_utc = now_utc.astimezone(timezone.utc)
        today_str = now_utc.strftime("%Y-%m-%d")
        cur_est_day = _est_reset_day_key(now_utc)
        latest_est_reset = _latest_est_reset_utc(now_utc)
        now_ep = time.time()
        with _cross_process_file_lock(lock_p):
            state = self._read_auth_state(sp)
            if state.get("signin_est_reset_date"):
                same_day = str(state.get("signin_est_reset_date") or "") == cur_est_day
            elif state.get("signin_est_date"):
                same_day = str(state.get("signin_est_date") or "") == cur_est_day
            else:
                same_day = state.get("signin_utc_date") == today_str
            if same_day and not state.get("signin_est_reset_date"):
                last_ep_chk = _auth_safe_float(state.get("last_signin_epoch"), 0.0, min_val=0.0)
                upd_dt = _parse_utc_iso(state.get("updated_at_utc")) or _parse_utc_iso(state.get("last_signin_utc"))
                if last_ep_chk > 0.0:
                    if last_ep_chk < latest_est_reset.timestamp():
                        same_day = False
                elif upd_dt is not None and upd_dt < latest_est_reset:
                    same_day = False
            cnt = _auth_safe_int(state.get("signin_attempts_today"), 0, min_val=0) if same_day else 0
            last_ep = _auth_safe_float(state.get("last_signin_epoch"), 0.0, min_val=0.0)
            if cnt >= max_daily:
                b_str = next_est_midnight_plus_5m(now_utc)
                raise AuthDailyLimitError(
                    f"Local daily sign-in guard reached ({cnt}/{max_daily} EST); blocking POST /authentication until {b_str}.",
                    blocked_until_utc=b_str,
                    reason="LOCAL_DAILY_SIGNIN_CAP",
                )
            if last_ep > 0.0 and (now_ep - last_ep) < min_gap:
                wait_left = int(min_gap - (now_ep - last_ep))
                wait_until = datetime.fromtimestamp(last_ep + min_gap, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                self.last_auth_error = f"LOCAL_SIGNIN_COOLDOWN_{wait_left}s"
                raise AuthDailyLimitError(
                    f"Local sign-in cooldown active ({wait_left}s remaining); skipping POST /authentication.",
                    blocked_until_utc=wait_until,
                    reason="LOCAL_SIGNIN_COOLDOWN",
                )
            if dry_run:
                return
            state["signin_utc_date"] = today_str
            state["signin_est_reset_date"] = cur_est_day
            state["signin_attempts_today"] = cnt + 1
            state["last_signin_epoch"] = now_ep
            state["updated_at_utc"] = now_utc.isoformat()
            state["last_signin_utc"] = now_utc.isoformat()
            try:
                _atomic_write_json_file(sp, state)
            except Exception:
                logger.debug("Failed to persist sign-in counter state", exc_info=True)

    def authenticate(self) -> bool:
        if self.offline_mode:
            return False

        with self._auth_lock:
            _ttl_raw = get_float_env("BRAIN_SESSION_TTL_SEC", 13800.0)
            _ttl_sec = _ttl_raw if (math.isfinite(_ttl_raw) and _ttl_raw > 0.0) else 13800.0
            _auth_ts = float(getattr(self, "_auth_obtained_at_monotonic", 0.0) or 0.0)
            _jwt_exp = float(getattr(self, "_jwt_exp_epoch", 0.0) or 0.0)
            _jwt_fresh = (_jwt_exp <= 0.0) or (time.time() < (_jwt_exp - 600.0))
            _last_probe = float(getattr(self, "_last_jwt_probe_monotonic", 0.0) or 0.0)
            _probe_throttled = (not _jwt_fresh) and (_last_probe > 0.0) and ((time.monotonic() - _last_probe) < 120.0)
            if self.authenticated and (_jwt_fresh or _probe_throttled) and (_auth_ts <= 0.0 or (time.monotonic() - _auth_ts) < _ttl_sec):
                return True
            self._last_jwt_probe_monotonic = time.monotonic()
            if self.authenticated and _auth_ts > 0.0 and (time.monotonic() - _auth_ts) >= _ttl_sec:
                logger.info("BRAIN session TTL (%.0fs) reached; re-validating via GET /users/self.", _ttl_sec)
                self.authenticated = False

            self._load_persisted_cookies()
            existing_cookies = self._extract_session_cookies(self.session)
            if existing_cookies:
                try:
                    probe = self.session.get(
                        f"{self.BASE_URL}/users/self",
                        timeout=min(_auth_safe_float(getattr(self, "timeout", 15.0), 15.0, min_val=0.5), 15.0),
                    )
                    if getattr(probe, "status_code", None) == 200:
                        self._shared_cookies.update(self._extract_session_cookies(self.session))
                        if self._fixed_session is None:
                            self._auth_generation += 1
                            self._thread_local.auth_generation = self._auth_generation
                        self.authenticated = True
                        self._auth_obtained_at_monotonic = time.monotonic()
                        _t_ck = self._extract_session_cookies(self.session).get("t", "")
                        _exp_v = extract_jwt_exp(_t_ck)
                        self._jwt_exp_epoch = float(_exp_v) if _exp_v else 0.0
                        self._save_persisted_cookies()
                        self._clear_auth_429_block()
                        logger.info("Reused persisted WorldQuant BRAIN session cookies (0 POST /authentication calls)")
                        return True
                    _pcode = int(getattr(probe, "status_code", 0) or 0)
                    if _pcode == 401:
                        time.sleep(1.5)
                        try:
                            _probe2 = self.session.get(f"{self.BASE_URL}/users/self", timeout=min(self.timeout, 15.0))
                            if int(getattr(_probe2, "status_code", 0) or 0) == 200:
                                if self._fixed_session is None:
                                    self._auth_generation += 1
                                    self._thread_local.auth_generation = self._auth_generation
                                self.authenticated = True
                                self._auth_obtained_at_monotonic = time.monotonic()
                                _t_ck2 = self._extract_session_cookies(self.session).get("t", "")
                                _exp_v2 = extract_jwt_exp(_t_ck2)
                                self._jwt_exp_epoch = float(_exp_v2) if _exp_v2 else 0.0
                                self._save_persisted_cookies()
                                self._clear_auth_429_block()
                                logger.info("Reused persisted WorldQuant BRAIN session cookies on 401 retry (0 POST /authentication calls)")
                                return True
                        except Exception as _r401_exc:
                            logger.debug("401 preflight retry skipped: %s", _r401_exc)
                        logger.info("Persisted WorldQuant BRAIN cookies expired (HTTP 401); checking fresh disk cookie before login.")
                        self.authenticated = False
                        _prev_t = str(existing_cookies.get("t") or "")
                        self._clear_session_cookies()
                        if self._load_persisted_cookies():
                            _new_cookies = self._extract_session_cookies(self.session)
                            _new_t = str(_new_cookies.get("t") or "")
                            if _new_t and _new_t != _prev_t:
                                try:
                                    _probe_hot = self.session.get(f"{self.BASE_URL}/users/self", timeout=min(self.timeout, 15.0))
                                    if int(getattr(_probe_hot, "status_code", 0) or 0) == 200:
                                        self._shared_cookies.update(self._extract_session_cookies(self.session))
                                        if self._fixed_session is None:
                                            self._auth_generation += 1
                                            self._thread_local.auth_generation = self._auth_generation
                                        self.authenticated = True
                                        self._auth_obtained_at_monotonic = time.monotonic()
                                        _exp_vh = extract_jwt_exp(_new_t)
                                        self._jwt_exp_epoch = float(_exp_vh) if _exp_vh else 0.0
                                        self._save_persisted_cookies()
                                        self._clear_auth_429_block(reset_cooldown=True)
                                        logger.info("Reloaded fresh disk WorldQuant BRAIN cookies after 401 (0 POST /authentication calls)")
                                        return True
                                except Exception as _hot_exc:
                                    logger.debug("Fresh disk cookie probe skipped: %s", _hot_exc)
                                self._clear_session_cookies()
                            else:
                                self._clear_session_cookies()
                    elif _pcode == 403:
                        self.authenticated = False
                        self._clear_session_cookies()
                        logger.warning("GET /users/self HTTP 403; cleared stale cookies & skipping POST /authentication to protect daily quota.")
                        return False
                    elif _pcode >= 500:
                        self.authenticated = False
                        logger.warning("GET /users/self transient HTTP %s; keeping cookies & skipping POST /authentication to protect daily quota.", _pcode)
                        return False
                    elif _pcode != 200:
                        self.authenticated = False
                        logger.warning("GET /users/self non-401 HTTP %s; skipping POST /authentication to protect daily quota.", _pcode)
                        return False
                except Exception as probe_exc:
                    self.last_auth_error = f"PREFLIGHT_TRANSIENT_{type(probe_exc).__name__}"
                    logger.warning("GET /users/self transient network error (%s); skipping POST /authentication to protect daily sign-in quota.", probe_exc)
                    return False

            try:
                self._consume_local_signin_budget(dry_run=True)
                self._check_and_record_auth_attempt()
                t0 = time.monotonic()
                self._consume_local_signin_budget()
            except AuthDailyLimitError as _cd_exc:
                _ck_disk = self._effective_cookie_file()
                if _ck_disk is not None and _ck_disk.exists() and self._load_persisted_cookies():
                    try:
                        _probe_disk = self.session.get(
                            f"{self.BASE_URL}/users/self",
                            timeout=min(self.timeout, 15.0),
                        )
                        if int(getattr(_probe_disk, "status_code", 0) or 0) == 200:
                            self._shared_cookies.update(self._extract_session_cookies(self.session))
                            if self._fixed_session is None:
                                self._auth_generation += 1
                                self._thread_local.auth_generation = self._auth_generation
                            self.authenticated = True
                            self._auth_obtained_at_monotonic = time.monotonic()
                            _t_ck_d = self._extract_session_cookies(self.session).get("t", "")
                            _exp_vd = extract_jwt_exp(_t_ck_d)
                            self._jwt_exp_epoch = float(_exp_vd) if _exp_vd else 0.0
                            self._save_persisted_cookies()
                            self._clear_auth_429_block()
                            logger.info("Reused valid brain_session_cookies.json before AuthDailyLimitError (0 POST /authentication calls)")
                            return True
                    except Exception as _disk_exc:
                        logger.debug("Cookie probe before AuthDailyLimitError skipped: %s", _disk_exc)
                if getattr(_cd_exc, "reason", "") == "LOCAL_SIGNIN_COOLDOWN" and existing_cookies and not self._extract_session_cookies(self.session):
                    with self._auth_lock:
                        self._shared_cookies.update(existing_cookies)
                        jar = getattr(self.session, "cookies", None)
                        if jar is not None and hasattr(jar, "update"):
                            jar.update(existing_cookies)
                raise
            try:
                r = self.session.post(
                    f"{self.BASE_URL}/authentication",
                    auth=(self.email, self.password),
                    timeout=self.timeout,
                )
                elapsed = time.monotonic() - t0
                if r.status_code != 200 and r.status_code != 201:
                    self.authenticated = False
                    self._clear_session_cookies()
                    www_auth = str(r.headers.get("WWW-Authenticate") or "").lower()
                    body_lower = (r.text or "").lower()
                    logger.error(
                        "WorldQuant authentication failed: status=%s, content_type=%s, elapsed=%.2fs, body_prefix=%s",
                        r.status_code,
                        r.headers.get("Content-Type"),
                        elapsed,
                        mask_sensitive_data(r.text[:500]),
                    )
                    is_biometrics = (
                        "persona" in www_auth
                        or "persona" in body_lower
                        or "biometric" in body_lower
                        or "biometrics_throttled" in body_lower
                    )
                    is_rate_limit = (r.status_code == 429) or ("exceeded the number of sign-ins" in body_lower)
                    if is_rate_limit or is_biometrics:
                        blocked_until = self._record_auth_429_block(
                            mask_sensitive_data(r.text[:500] or www_auth[:500]),
                            biometrics_required=is_biometrics,
                        )
                        _err_prefix = "PERSONA_BIOMETRICS_REQUIRED" if (is_biometrics and r.status_code in {401, 403}) else "AUTH_429"
                        raise AuthDailyLimitError(
                            f"WorldQuant BRAIN {_err_prefix} circuit breaker active until {blocked_until}.",
                            blocked_until_utc=blocked_until,
                            reason="BIOMETRICS_PERSONA_REQUIRED" if (is_biometrics and r.status_code in {401, 403}) else "AUTH_429",
                            biometrics_required=is_biometrics,
                        )
                    challenge = _classify_auth_challenge(r)
                    if challenge == "BRAIN_BIOMETRIC_REQUIRED":
                        raise BrainBiometricRequired(
                            "WorldQuant BRAIN requires interactive verification. Complete verification in the official browser session and retry."
                        )
                    if challenge == "BRAIN_WAF_BLOCKED":
                        raise BrainWAFBlocked("WorldQuant BRAIN request blocked by WAF/anti-bot challenge.")
                    r.raise_for_status()
                    raise RuntimeError(f"WorldQuant authentication failed with HTTP {r.status_code}")
                if self._fixed_session is None:
                    try:
                        self._shared_cookies.update(self._extract_session_cookies(self.session))
                        auth_hdr = self.session.headers.get("Authorization")
                        if auth_hdr:
                            self._shared_headers["Authorization"] = str(auth_hdr)
                        self._auth_generation += 1
                        self._thread_local.auth_generation = self._auth_generation
                    except Exception as _sync_exc:
                        logger.debug("Could not sync auth cookies across threads: %s", _sync_exc)
                self.authenticated = True
                self._auth_obtained_at_monotonic = time.monotonic()
                _t_v = self._extract_session_cookies(self.session).get('t', '')
                _e_v = extract_jwt_exp(_t_v)
                self._jwt_exp_epoch = float(_e_v) if _e_v else 0.0
                self._save_persisted_cookies()
                self._clear_auth_429_block()
                logger.info("WorldQuant authentication successful in %.2fs", elapsed)
                return True
            except Exception as e:
                if isinstance(e, AuthDailyLimitError) and getattr(e, "reason", "") == "LOCAL_SIGNIN_COOLDOWN":
                    if existing_cookies and not self._extract_session_cookies(self.session):
                        with self._auth_lock:
                            self._shared_cookies.update(existing_cookies)
                            jar = getattr(self.session, "cookies", None)
                            if jar is not None and hasattr(jar, "update"):
                                jar.update(existing_cookies)
                    logger.warning("Local sign-in cooldown active; preserving existing session cookies: %s", mask_sensitive_data(str(e)))
                    raise
                self.authenticated = False
                self._clear_session_cookies()
                elapsed = time.monotonic() - t0
                logger.error(
                    "WorldQuant authentication exception: type=%s, message=%s, elapsed=%.2fs\n%s",
                    type(e).__name__,
                    mask_sensitive_data(str(e)),
                    elapsed,
                    mask_sensitive_data(traceback.format_exc()),
                )
                raise


def extract_jwt_exp(cookie_val: str) -> float | None:
    """Decode JWT `exp` epoch from BRAIN `t` session cookie (pure base64url, no signature verify)."""
    import base64
    import json as _json
    try:
        parts = str(cookie_val or "").split(".")
        if len(parts) < 2:
            return None
        pad = "=" * (-len(parts[1]) % 4)
        payload = _json.loads(base64.urlsafe_b64decode(parts[1] + pad).decode("utf-8"))
        if not isinstance(payload, dict) or "exp" not in payload or isinstance(payload["exp"], bool):
            return None
        exp_val = float(payload["exp"])
        return exp_val if math.isfinite(exp_val) else None
    except Exception:
        return None
