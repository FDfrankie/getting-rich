"""Resolve non-synced local SQLite state paths (avoiding Google Drive disk I/O locks) with safe backup."""
from __future__ import annotations
import logging
_logger = logging.getLogger(__name__)

import math
import os
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path


def _replace_with_retry(src_path: Path, dst_path: Path, *, attempts: int = 5, base_delay: float = 0.05) -> None:
    """Atomically replace dst_path with retry on transient Windows PermissionError."""
    safe_attempts = 5
    if not isinstance(attempts, bool):
        try:
            af = float(attempts)
            if math.isfinite(af):
                safe_attempts = max(1, min(20, int(af)))
        except (TypeError, ValueError, OverflowError):
            safe_attempts = 5
    safe_delay = 0.05
    if not isinstance(base_delay, bool):
        try:
            df = float(base_delay)
            if math.isfinite(df) and df >= 0.0:
                safe_delay = min(df, 5.0)
        except (TypeError, ValueError, OverflowError):
            safe_delay = 0.05
    for attempt in range(safe_attempts):
        try:
            os.replace(src_path, dst_path)
            return
        except PermissionError:
            if attempt >= safe_attempts - 1:
                raise
            time.sleep(min(5.0, safe_delay * (2 ** min(attempt, 10))))


def _atomic_sqlite_backup(src_db: Path, dst_db: Path, *, timeout: float = 10.0) -> None:
    """Snapshot a SQLite database safely via sqlite3.backup() and atomic replace."""
    if isinstance(timeout, bool):
        safe_timeout = 10.0
    else:
        try:
            t_val = float(timeout)
            safe_timeout = min(max(1.0, t_val), 300.0) if math.isfinite(t_val) else 10.0
        except (TypeError, ValueError, OverflowError):
            safe_timeout = 10.0
    if not src_db.exists():
        raise FileNotFoundError(f"Source SQLite DB not found: {src_db}")
    if src_db.resolve() == dst_db.resolve():
        return
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_db.parent / f".{dst_db.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with closing(sqlite3.connect(str(src_db), timeout=safe_timeout)) as src_conn:
            try:
                src_conn.execute(f"PRAGMA busy_timeout = {int(safe_timeout * 1000)}")
            except sqlite3.OperationalError as _bt_exc:
                _logger.debug("backup busy_timeout pragma skipped: %s", _bt_exc)
            with closing(sqlite3.connect(str(tmp_path), timeout=safe_timeout)) as dst_conn:
                try:
                    dst_conn.execute("PRAGMA journal_mode = DELETE")
                except sqlite3.OperationalError as _jm_exc:
                    _logger.debug("backup journal_mode pragma skipped: %s", _jm_exc)
                src_conn.backup(dst_conn, pages=256, sleep=0.05)
        _replace_with_retry(tmp_path, dst_db)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError as _exc_l76:
                _logger.debug("Suppressed %s at state_paths.py:76: %s", type(_exc_l76).__name__, _exc_l76)


_P394_STATE_PATHS_GUARD = True
_P408_STATE_PATHS_ENV_KEY_GUARD = True
_P415_STATE_PATHS_OVERFLOW_GUARD = True
_P669_STATE_PATHS_HARDENING = True


def _clean_env_path(raw_value: str) -> str:
    s = raw_value.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        s = s[1:-1].strip()
    if not s or "\x00" in s:
        return ""
    return s


def _default_local_state_dir() -> Path:
    if os.name == "nt":
        return Path(r"C:\quant_envs\state")
    return Path.home() / ".quant_envs" / "state"


def resolve_local_state_dir() -> Path:
    raw = _clean_env_path(os.getenv("QUANT_LOCAL_STATE_DIR", ""))
    target = Path(raw) if raw else _default_local_state_dir()
    target.mkdir(parents=True, exist_ok=True)
    return target


def is_cloud_synced_path(path: str | Path | None) -> bool:
    if path is None:
        return False
    raw = str(path).strip()
    if not raw or "\x00" in raw:
        return False
    try:
        s = os.path.abspath(raw).lower()
    except (OSError, ValueError):
        return False
    return any(tok in s for tok in ("google drive", "my drive", "我的雲端硬碟", "googledrive", "gdrive", "onedrive", "dropbox"))


def resolve_sqlite_path(
    env_var: str,
    default_filename: str,
    legacy_path: str | Path,
    *,
    local_state_dir: str | Path | None = None,
) -> str:
    """Return env override if set; otherwise use non-synced local dir on Windows cloud-synced repos."""
    env_key = str(env_var).strip() if isinstance(env_var, str) else ""
    if "\x00" in env_key:
        env_key = ""
    override = _clean_env_path(os.getenv(env_key, "")) if env_key else ""
    if not override and env_key == "BRAIN_DB_PATH":
        override = _clean_env_path(os.getenv("ALPHA_VAULT_DB_PATH", ""))
    elif not override and env_key == "ALPHA_VAULT_DB_PATH":
        override = _clean_env_path(os.getenv("BRAIN_DB_PATH", ""))
    if override:
        return override

    legacy = Path(str(legacy_path).strip()) if isinstance(legacy_path, str) else Path(legacy_path)
    _P323_AUTH_STATE_HARDENED = True
    raw_default = Path(str(default_filename or "").strip()).name if str(default_filename or "").strip() else ""
    safe_default_name = raw_default if raw_default not in ("", ".", "..") else legacy.name
    state_dir_env = _clean_env_path(os.getenv("QUANT_LOCAL_STATE_DIR", ""))
    local_dir_str = str(local_state_dir).strip() if local_state_dir is not None else ""
    if local_dir_str:
        target_dir = Path(local_dir_str)
    elif state_dir_env:
        target_dir = Path(state_dir_env)
    elif os.name == "nt" and (
        is_cloud_synced_path(legacy)
        or (not os.getenv("PYTEST_CURRENT_TEST") and (Path(r"C:\quant_envs\state") / safe_default_name).is_file())
    ):
        target_dir = Path(r"C:\quant_envs\state")
    else:
        return str(legacy)

    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / safe_default_name
    if not target.exists() and legacy.exists():
        try:
            _atomic_sqlite_backup(legacy, target, timeout=15.0)
        except Exception as exc:
            if is_cloud_synced_path(legacy):
                raise RuntimeError(f"Fail-Closed: refused SQLite fallback onto cloud-synced path {legacy}: {exc}") from exc
            return str(legacy)
    return str(target)


def resolve_canonical_system_state_db(
    legacy_path: str | Path | None = None,
    *,
    local_state_dir: str | Path | None = None,
) -> Path:
    fallback = Path(legacy_path) if legacy_path is not None else (Path(__file__).resolve().parent / "system_state.db")
    resolved = Path(
        resolve_sqlite_path(
            "STATE_DB_PATH",
            "system_state.db",
            fallback,
            local_state_dir=local_state_dir,
        )
    )
    if os.name == "nt" and not os.getenv("PYTEST_CURRENT_TEST"):
        local_dir = Path(str(local_state_dir).strip()) if local_state_dir is not None and str(local_state_dir).strip() else resolve_local_state_dir()
        canonical_local = local_dir / "system_state.db"
        try:
            if canonical_local.is_file() and resolved.resolve() == fallback.resolve() and canonical_local.resolve() != resolved.resolve():
                return canonical_local
        except OSError:
            pass
    return resolved


def backup_sqlite_to_drive(local_db_path: str | Path, backup_dir: str | Path, filename: str | None = None) -> str | None:
    """Safely snapshot a local SQLite DB back to Google Drive using sqlite3.backup()."""
    if local_db_path is None:
        return None
    raw_src = str(local_db_path).strip()
    if not raw_src or raw_src == ":memory:":
        return None
    src_path = Path(raw_src)
    if not src_path.exists() or not src_path.is_file():
        return None
    if backup_dir is None or not str(backup_dir).strip():
        return None
    dest_dir = Path(str(backup_dir).strip())
    raw_name = Path(str(filename).strip()).name if (filename and str(filename).strip()) else ""
    safe_name = raw_name if raw_name not in ("", ".", "..") else src_path.name
    dest_path = dest_dir / safe_name
    _atomic_sqlite_backup(src_path, dest_path, timeout=10.0)
    return str(dest_path)
