from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import tempfile
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

_logger = logging.getLogger(__name__)

TAIPEI_TZ = timezone(timedelta(hours=8))
_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[str, threading.RLock] = {}

_P618_LINE_V2_STATE_STORE = True


def _get_thread_lock(lock_path: Path) -> threading.RLock:
    key = str(lock_path.resolve())
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _THREAD_LOCKS[key] = lock
        return lock


def resolve_local_state_dir(env_override: str | None = None) -> Path:
    raw = env_override if env_override is not None else os.getenv("QUANT_LOCAL_STATE_DIR")
    env_dir = str(raw or "").strip()
    if env_dir:
        return Path(env_dir)
    if os.name == "nt":
        return Path(r"C:\quant_envs\state")
    return Path.home() / ".quant_envs" / "state"


def sanitize_json_value(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json_value(v) for v in obj]
    if isinstance(obj, tuple):
        return [sanitize_json_value(v) for v in obj]
    return obj


@contextlib.contextmanager
def file_lock(target_path: Path, *, timeout_sec: float = 5.0, poll_sec: float = 0.02) -> Iterator[None]:
    lock_path = target_path.with_suffix(target_path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    t_lock = _get_thread_lock(lock_path)
    with t_lock:
        deadline = time.monotonic() + max(0.1, float(timeout_sec))
        fh = None
        locked = False
        try:
            fh = open(lock_path, "a+b")
            fh.seek(0)
            if lock_path.stat().st_size == 0:
                fh.write(b"0")
                fh.flush()
            while True:
                try:
                    if os.name == "nt":
                        import msvcrt

                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked = True
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Lock timeout on {lock_path}")
                    time.sleep(max(0.005, float(poll_sec)))
            yield
        finally:
            if fh is not None:
                if locked:
                    try:
                        if os.name == "nt":
                            import msvcrt

                            fh.seek(0)
                            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                        else:
                            import fcntl

                            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                    except OSError as exc:
                        _logger.debug("file_lock unlock warning for %s: %s", lock_path, exc)
                try:
                    fh.close()
                except OSError as exc:
                    _logger.debug("file_lock close warning for %s: %s", lock_path, exc)


def load_json_safe(path: Path, default: Any = None) -> Any:
    fallback = {} if default is None else default
    if not path.exists() or not path.is_file():
        return fallback
    try:
        raw = path.read_text(encoding="utf-8-sig", errors="replace")
        if not raw.strip():
            return fallback
        data = json.loads(raw)
        return data if data is not None else fallback
    except Exception as exc:
        _logger.debug("load_json_safe failed for %s: %s", path, exc)
        return fallback


def write_json_atomic(path: Path, payload: Any, *, indent: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_json_value(payload)
    content = json.dumps(clean, indent=indent, ensure_ascii=False, allow_nan=False) + "\n"
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp.write_text(content, encoding="utf-8", newline="\n")
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt >= 4:
                    raise
                time.sleep(0.03 * (attempt + 1))
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError as exc:
                _logger.debug("write_json_atomic cleanup warning for %s: %s", tmp, exc)


def rollover_monthly_counts(state: dict[str, Any], month_key: str) -> dict[str, int]:
    raw_mc = state.get("monthly_push_counts")
    out: dict[str, int] = {}
    if isinstance(raw_mc, dict) and month_key in raw_mc:
        raw_v = raw_mc.get(month_key)
        if not isinstance(raw_v, bool):
            try:
                fv = float(raw_v)
                out[month_key] = max(0, int(fv)) if math.isfinite(fv) else 0
            except (TypeError, ValueError, OverflowError):
                out[month_key] = 0
    else:
        out[month_key] = 0
    state["monthly_push_counts"] = out
    state["active_quota_month"] = month_key
    return out


class LineStateStore:
    def __init__(self, state_dir: Path | None = None, repo_root: Path | None = None) -> None:
        self.state_dir = Path(state_dir) if state_dir is not None else resolve_local_state_dir()
        self.repo_root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]

    @property
    def biometrics_reminder_path(self) -> Path:
        return self.state_dir / "line_biometrics_reminder_state.json"

    @property
    def push_health_path(self) -> Path:
        return self.state_dir / "line_push_health.json"

    @property
    def pending_notices_path(self) -> Path:
        return self.state_dir / "line_pending_notices.json"

    @property
    def applied_patches_path(self) -> Path:
        return self.repo_root / "data_persistence" / "line_applied_patches.json"

    def update_json(self, path: Path, updater, default: Any = None) -> Any:
        with file_lock(path):
            cur = load_json_safe(path, {} if default is None else default)
            nxt = updater(cur)
            write_json_atomic(path, nxt)
            return nxt

    def get_monthly_push_used(self, now_dt: datetime | None = None) -> int:
        dt = (now_dt or datetime.now(TAIPEI_TZ)).astimezone(TAIPEI_TZ)
        month_key = dt.strftime("%Y-%m")
        st = load_json_safe(self.biometrics_reminder_path, {})
        if not isinstance(st, dict):
            return 0
        mc = st.get("monthly_push_counts")
        if not isinstance(mc, dict):
            return 0
        raw_v = mc.get(month_key, 0)
        if isinstance(raw_v, bool):
            return 0
        try:
            fv = float(raw_v)
            return max(0, int(fv)) if math.isfinite(fv) else 0
        except (TypeError, ValueError, OverflowError):
            return 0

    def increment_monthly_push(self, now_dt: datetime | None = None) -> int:
        dt = (now_dt or datetime.now(TAIPEI_TZ)).astimezone(TAIPEI_TZ)
        month_key = dt.strftime("%Y-%m")

        def _upd(cur: Any) -> dict[str, Any]:
            st = dict(cur) if isinstance(cur, dict) else {}
            mc = rollover_monthly_counts(st, month_key)
            mc[month_key] = mc.get(month_key, 0) + 1
            st["monthly_push_counts"] = mc
            return st

        res = self.update_json(self.biometrics_reminder_path, _upd, {})
        return int((res.get("monthly_push_counts") or {}).get(month_key, 0))

    def is_push_quota_exhausted_cached(self, now_dt: datetime | None = None) -> bool:
        dt = (now_dt or datetime.now(TAIPEI_TZ)).astimezone(TAIPEI_TZ)
        month_key = dt.strftime("%Y-%m")
        health = load_json_safe(self.push_health_path, {})
        if not isinstance(health, dict):
            return False
        updated = str(health.get("updated_at_taipei") or "")
        if not updated.startswith(month_key):
            return False
        raw_q = health.get("quota_exhausted")
        if isinstance(raw_q, bool):
            return raw_q
        return str(raw_q or "").strip().lower() in ("1", "true", "yes", "on")

    def record_push_health(self, *, ok: bool, status_code: int, error: str) -> dict[str, Any]:
        rec = {
            "ok": bool(ok),
            "status_code": int(status_code),
            "quota_exhausted": (int(status_code) == 429),
            "error": str(error or "")[:240],
            "updated_at_taipei": datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M:%S+08:00"),
        }
        with file_lock(self.push_health_path):
            write_json_atomic(self.push_health_path, rec)
        return rec

    def record_applied_patch(self, patch_name: str, *, ok: bool, test_summary: str, registry_head: str | None = None) -> dict[str, Any]:
        applied_at = datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M:%S+08:00")

        def _upd(cur: Any) -> dict[str, Any]:
            data = dict(cur) if isinstance(cur, dict) else {"applied": {}}
            applied = data.get("applied")
            if not isinstance(applied, dict):
                applied = {}
                data["applied"] = applied
            applied[patch_name] = {
                "applied_at": applied_at,
                "ok": bool(ok),
                "test_summary": str(test_summary or ""),
            }
            if registry_head:
                data["registry_head"] = str(registry_head)
            return data

        return self.update_json(self.applied_patches_path, _upd, {"applied": {}})

    def list_applied_patches(self) -> dict[str, Any]:
        data = load_json_safe(self.applied_patches_path, {"applied": {}})
        applied = data.get("applied") if isinstance(data, dict) else None
        return dict(applied) if isinstance(applied, dict) else {}


def ensure_temp_dir_fallback() -> Path:
    return Path(tempfile.gettempdir()) / "quant_line_v2"
