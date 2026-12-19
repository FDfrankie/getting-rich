from __future__ import annotations

import json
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


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp")
    raw = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    tmp_path.write_text(raw, encoding="utf-8", newline="\n")
    os.replace(tmp_path, path)


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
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
    if extra:
        event["extra"] = dict(extra)
    events_path = target_dir / "miner_crash_events.jsonl"
    with _GUARD_LOCK:
        with events_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")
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
        self.trip_threshold = max(1, int(trip_threshold))
        self.cooldown_sec = max(1.0, float(cooldown_sec))
        self.path = self.state_dir / filename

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
        ts = float(now_ts if now_ts is not None else time.time())
        with _GUARD_LOCK:
            data = self._load()
            entry = dict(data["submodules"].get(submodule) or {})
            count = int(entry.get("consecutive_failures") or 0) + 1
            total = int(entry.get("total_failures") or 0) + 1
            entry["consecutive_failures"] = count
            entry["total_failures"] = total
            entry["last_failure_epoch"] = round(ts, 3)
            entry["last_failure_utc"] = datetime.fromtimestamp(ts, tz=timezone.utc).isoformat().replace("+00:00", "Z")
            entry["last_error_type"] = type(exc).__name__ if exc is not None else entry.get("last_error_type", "")
            entry["last_reason"] = (reason or (str(exc) if exc is not None else ""))[:400]
            if count >= self.trip_threshold:
                open_until = ts + self.cooldown_sec
                entry["status"] = "OPEN"
                entry["open_until_epoch"] = round(open_until, 3)
                entry["open_until_utc"] = datetime.fromtimestamp(open_until, tz=timezone.utc).isoformat().replace("+00:00", "Z")
                entry["trip_count"] = int(entry.get("trip_count") or 0) + 1
            else:
                entry["status"] = "CLOSED"
            data["submodules"][submodule] = entry
            self._save(data)
            return entry

    def record_success(self, submodule: str, now_ts: Optional[float] = None) -> Dict[str, Any]:
        ts = float(now_ts if now_ts is not None else time.time())
        with _GUARD_LOCK:
            data = self._load()
            entry = dict(data["submodules"].get(submodule) or {})
            entry["consecutive_failures"] = 0
            entry["status"] = "CLOSED"
            entry["open_until_epoch"] = 0.0
            entry["open_until_utc"] = ""
            entry["last_success_epoch"] = round(ts, 3)
            entry["last_success_utc"] = datetime.fromtimestamp(ts, tz=timezone.utc).isoformat().replace("+00:00", "Z")
            data["submodules"][submodule] = entry
            self._save(data)
            return entry

    def is_open(self, submodule: str, now_ts: Optional[float] = None) -> bool:
        ts = float(now_ts if now_ts is not None else time.time())
        data = self._load()
        entry = data["submodules"].get(submodule)
        if not isinstance(entry, dict):
            return False
        if entry.get("status") != "OPEN":
            return False
        open_until = float(entry.get("open_until_epoch") or 0.0)
        return ts < open_until

    def status(self, now_ts: Optional[float] = None) -> Dict[str, Any]:
        ts = float(now_ts if now_ts is not None else time.time())
        data = self._load()
        result: Dict[str, Any] = {}
        for name, entry in data["submodules"].items():
            if not isinstance(entry, dict):
                continue
            item = dict(entry)
            open_until = float(item.get("open_until_epoch") or 0.0)
            item["currently_open"] = item.get("status") == "OPEN" and ts < open_until
            item["remaining_cooldown_sec"] = max(0.0, round(open_until - ts, 1)) if item["currently_open"] else 0.0
            result[name] = item
        return result
