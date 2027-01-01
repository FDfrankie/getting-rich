from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

_GUARD_LOCK = threading.Lock()


def _default_state_dir() -> Path:
    env_dir = (os.getenv("QUANT_LOCAL_STATE_DIR") or "").strip()
    if env_dir:
        return Path(env_dir)
    if os.getenv("PYTEST_CURRENT_TEST"):
        return Path(tempfile.gettempdir()) / "quant_pytest_state"
    if os.name == "nt":
        return Path(r"C:\quant_envs\state")
    return Path.home() / ".antigravity_quant_state"


def _epoch_to_utc_iso(ts: float) -> str:
    safe_ts = ts if (math.isfinite(ts) and 0.0 <= ts <= 4102444800.0) else time.time()
    try:
        return datetime.fromtimestamp(safe_ts, tz=timezone.utc).isoformat().replace("+00:00", "Z")
    except (OSError, OverflowError, ValueError):
        return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sanitize_crash_json(obj: Any) -> Any:
    _cg_guard = "P663_CRASH_GUARD_FINITE_AND_ATOMIC"
    _ = _cg_guard
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_crash_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_sanitize_crash_json(v) for v in obj]
    return obj


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp")
    raw = json.dumps(_sanitize_crash_json(payload), ensure_ascii=False, indent=2, allow_nan=False, default=str) + "\n"
    try:
        tmp_path.write_text(raw, encoding="utf-8", newline="\n")
        for attempt in range(5):
            try:
                os.replace(tmp_path, path)
                break
            except PermissionError:
                if attempt >= 4:
                    raise
                time.sleep(0.05 * (2 ** attempt))
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def extract_traceback_tail(exc: Optional[BaseException] = None, max_lines: int = 50) -> List[str]:
    if exc is not None:
        formatted = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    else:
        formatted = traceback.format_exc()
    lines = [line.rstrip("\r\n") for line in formatted.splitlines()]
    return lines[-max_lines:] if max_lines > 0 else lines


def record_structured_crash(
    exc: BaseException,
    state_dir: Optional[Path | str] = None,
    component: str = "headless_brain_miner",
    extra: Optional[Dict[str, Any]] = None,
    max_tb_lines: int = 50,
    trip_threshold: int = 3,
    cooldown_sec: float = 1800.0,
) -> Dict[str, Any]:
    target_dir = Path(state_dir) if state_dir is not None else _default_state_dir()
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        target_dir = Path(tempfile.gettempdir()) / "antigravity_quant_state"
        target_dir.mkdir(parents=True, exist_ok=True)
    now_ts = time.time()
    now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    tb_tail = extract_traceback_tail(exc, max_lines=max_tb_lines)
    event: Dict[str, Any] = {
        "timestamp_utc": now_iso,
        "epoch_sec": round(now_ts, 3),
        "component": str(component),
        "pid": os.getpid(),
        "exc_type": type(exc).__name__,
        "exc_message": str(exc)[:1000],
        "traceback_tail": tb_tail,
        "traceback_line_count": len(tb_tail),
    }
    if isinstance(extra, dict) and extra:
        event["extra"] = _sanitize_crash_json(dict(extra))
    events_path = target_dir / "miner_crash_events.jsonl"
    with _GUARD_LOCK:
        with events_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(_sanitize_crash_json(event), ensure_ascii=False, allow_nan=False, default=str) + "\n")
    breaker = SubmoduleCircuitBreaker(
        state_dir=target_dir,
        trip_threshold=trip_threshold,
        cooldown_sec=cooldown_sec,
    )
    event["breaker_state"] = breaker.record_failure(
        submodule=str(component),
        exc=exc,
        reason=f"{type(exc).__name__}: {str(exc)[:240]}",
        now_ts=now_ts,
    )
    return event


class SubmoduleCircuitBreaker:
    def __init__(
        self,
        state_dir: Optional[Path | str] = None,
        trip_threshold: int = 3,
        cooldown_sec: float = 1800.0,
        filename: str = "miner_circuit_breaker.json",
    ) -> None:
        self.state_dir = Path(state_dir) if state_dir is not None else _default_state_dir()
        thr = self._safe_int(trip_threshold, 3)
        self.trip_threshold = max(1, thr)
        cd = self._safe_float(cooldown_sec, 1800.0)
        self.cooldown_sec = max(1.0, cd) if math.isfinite(cd) else 1800.0
        self.path = self.state_dir / filename

    @staticmethod
    def _safe_float(val: Any, default: float = 0.0) -> float:
        if val is None or isinstance(val, bool):
            return default
        try:
            f = float(val)
            return f if math.isfinite(f) else default
        except (TypeError, ValueError, OverflowError):
            return default

    @staticmethod
    def _safe_int(val: Any, default: int = 0) -> int:
        if val is None or isinstance(val, bool):
            return default
        try:
            if isinstance(val, float) and not math.isfinite(val):
                return default
            return int(val)
        except (TypeError, ValueError, OverflowError):
            return default

    def _load(self) -> Dict[str, Any]:
        data = _read_json(self.path)
        submodules = data.get("submodules")
        if not isinstance(submodules, dict):
            data = {"schema_version": 1, "submodules": {}}
        return data

    def _save(self, data: Dict[str, Any]) -> None:
        data["updated_at_utc"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        _atomic_write_json(self.path, data)

    def record_failure(
        self,
        submodule: str,
        exc: Optional[BaseException] = None,
        reason: str = "",
        now_ts: Optional[float] = None,
    ) -> Dict[str, Any]:
        ts = self._safe_float(now_ts, time.time()) if now_ts is not None else time.time()
        with _GUARD_LOCK:
            data = self._load()
            raw_entry = data["submodules"].get(submodule)
            entry = dict(raw_entry) if isinstance(raw_entry, dict) else {}
            count = max(0, self._safe_int(entry.get("consecutive_failures"), 0)) + 1
            total = max(0, self._safe_int(entry.get("total_failures"), 0)) + 1
            entry["consecutive_failures"] = count
            entry["total_failures"] = total
            entry["last_failure_epoch"] = round(ts, 3)
            entry["last_failure_utc"] = _epoch_to_utc_iso(ts)
            entry["last_error_type"] = type(exc).__name__ if exc is not None else entry.get("last_error_type", "")
            entry["last_reason"] = (reason or (str(exc) if exc is not None else ""))[:400]
            if count >= self.trip_threshold:
                prev_open_until = self._safe_float(entry.get("open_until_epoch"), 0.0)
                was_currently_open = entry.get("status") == "OPEN" and ts < prev_open_until
                open_until = max(prev_open_until, ts + self.cooldown_sec)
                entry["status"] = "OPEN"
                entry["open_until_epoch"] = round(open_until, 3)
                entry["open_until_utc"] = _epoch_to_utc_iso(open_until)
                if not was_currently_open:
                    entry["trip_count"] = max(0, self._safe_int(entry.get("trip_count"), 0)) + 1
            else:
                entry["status"] = "CLOSED"
            data["submodules"][submodule] = entry
            self._save(data)
            return entry

    def record_success(self, submodule: str, now_ts: Optional[float] = None) -> Dict[str, Any]:
        ts = self._safe_float(now_ts, time.time()) if now_ts is not None else time.time()
        with _GUARD_LOCK:
            data = self._load()
            raw_entry = data["submodules"].get(submodule)
            entry = dict(raw_entry) if isinstance(raw_entry, dict) else {}
            entry["consecutive_failures"] = 0
            entry["status"] = "CLOSED"
            entry["open_until_epoch"] = 0.0
            entry["open_until_utc"] = ""
            entry["last_success_epoch"] = round(ts, 3)
            entry["last_success_utc"] = _epoch_to_utc_iso(ts)
            data["submodules"][submodule] = entry
            self._save(data)
            return entry

    def is_open(self, submodule: str, now_ts: Optional[float] = None) -> bool:
        ts = self._safe_float(now_ts, time.time()) if now_ts is not None else time.time()
        with _GUARD_LOCK:
            data = self._load()
        entry = data["submodules"].get(submodule)
        if not isinstance(entry, dict):
            return False
        if entry.get("status") != "OPEN":
            return False
        open_until = self._safe_float(entry.get("open_until_epoch"), 0.0)
        return ts < open_until

    def status(self, now_ts: Optional[float] = None) -> Dict[str, Any]:
        ts = self._safe_float(now_ts, time.time()) if now_ts is not None else time.time()
        with _GUARD_LOCK:
            data = self._load()
        result: Dict[str, Any] = {}
        for name, entry in data["submodules"].items():
            if not isinstance(entry, dict):
                continue
            item = dict(entry)
            open_until = self._safe_float(item.get("open_until_epoch"), 0.0)
            item["currently_open"] = item.get("status") == "OPEN" and ts < open_until
            item["remaining_cooldown_sec"] = max(0.0, round(open_until - ts, 1)) if item["currently_open"] else 0.0
            result[name] = item
        return result
