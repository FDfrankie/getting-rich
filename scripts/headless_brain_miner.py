#!/usr/bin/env python3
"""CLI entrypoint for headless WorldQuant BRAIN miner (P109: unbuffered + local runtime log)."""
from __future__ import annotations

import logging
import logging.handlers
import os
import sys
from pathlib import Path

_logger = logging.getLogger(__name__)

os.environ.setdefault("PYTHONUNBUFFERED", "1")
try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True, encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True, encoding="utf-8", errors="replace")
except Exception as _reconf_exc:
    logging.getLogger(__name__).debug("Stream reconfigure skipped: %s", _reconf_exc)


class _FlushingRotatingFileHandler(logging.handlers.RotatingFileHandler):
    def doRollover(self) -> None:
        _miner_guard = "P661_MINER_ROLLOVER_AND_LOCK_FALLBACK"
        _ = _miner_guard
        try:
            super().doRollover()
        except (PermissionError, OSError) as _roll_exc:
            _logger.debug("Skipped log rollover due to file lock: %s", _roll_exc)

    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        if getattr(self, "stream", None) is not None and not getattr(self.stream, "closed", False):
            try:
                self.flush()
            except OSError as _exc_l27:
                _logger.debug("Suppressed %s at headless_brain_miner.py:27: %s", type(_exc_l27).__name__, _exc_l27)


def configure_brain_miner_runtime_log() -> Path:
    """Route miner log outside Google Drive sync folder to prevent 0-byte buffering & lock contention."""
    import tempfile

    default_runtime = r"C:\quant_envs\runtime" if os.name == "nt" else str(Path.home() / ".antigravity_quant_runtime")
    runtime_dir = Path((os.getenv("QUANT_LOCAL_RUNTIME_DIR") or "").strip() or default_runtime)
    if os.getenv("PYTEST_CURRENT_TEST"):
        runtime_dir = Path(tempfile.gettempdir()) / "quant_pytest_runtime"
    try:
        runtime_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        runtime_dir = Path(tempfile.gettempdir()) / "antigravity_quant_runtime"
        runtime_dir.mkdir(parents=True, exist_ok=True)
    log_path = runtime_dir / "headless_miner.log"
    root_log = logging.getLogger()
    norm_target = os.path.normcase(os.path.abspath(str(log_path)))
    if not any(
        isinstance(h, _FlushingRotatingFileHandler)
        and os.path.normcase(os.path.abspath(getattr(h, "baseFilename", ""))) == norm_target
        for h in root_log.handlers
    ):
        try:
            fh = _FlushingRotatingFileHandler(str(log_path), maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8")
        except OSError:
            fallback_dir = Path(tempfile.gettempdir()) / "antigravity_quant_runtime"
            fallback_dir.mkdir(parents=True, exist_ok=True)
            log_path = fallback_dir / "headless_miner.log"
            fh = _FlushingRotatingFileHandler(str(log_path), maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        root_log.addHandler(fh)
        if root_log.level == logging.NOTSET:
            root_log.setLevel(logging.INFO)
    return log_path


BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from worldquant_brain.miner_service import (
    DEFAULT_DATASETS,
    AlphaVault,
    AuthDailyLimitError,
    BrainClient,
    LocalCrossSectionalScreener,
    TwoStageAlphaFunnel,
    _is_rate_or_auth_cooldown,
    _maybe_sync_consultant_capabilities,
    _parse_utc_iso,
    apply_consultant_quick_mode,
    authenticate_with_backoff,
    classify_verdict,
    compute_rate_limit_backoff_sec,
    fetch_available_datasets,
    fetch_dataset_fields,
    is_consultant_mode,
    is_price_volume_only,
    main,
    next_utc_midnight_plus_5m,
    run_headless_miner,
    simulate_multi_alpha,
    sync_vault_snapshot_to_drive,
    wait_in_auth_standby,
)

def _acquire_miner_single_instance_lock() -> object | None:
    if os.getenv("PYTEST_CURRENT_TEST"):
        return None
    import tempfile
    state_dir = Path((os.getenv("QUANT_LOCAL_STATE_DIR") or "").strip() or (r"C:\quant_envs\state" if os.name == "nt" else str(Path.home() / ".antigravity_quant_state")))
    try:
        state_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        state_dir = Path(tempfile.gettempdir()) / "antigravity_quant_state"
        state_dir.mkdir(parents=True, exist_ok=True)
    lp = state_dir / "brain_miner.lock"
    fh = open(lp, "a+b")
    try:
        fh.seek(0)
        if fh.read(1) == b"":
            fh.write(b"0")
            fh.flush()
        fh.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        try:
            fh.close()
        except OSError as _exc_l112:
            _logger.debug("Suppressed %s at headless_brain_miner.py:112: %s", type(_exc_l112).__name__, _exc_l112)
        raise RuntimeError(f"Another HeadlessBrainMiner instance holds lock {lp}: {exc}") from exc
    return fh


def _release_miner_single_instance_lock(lock_fh: object | None) -> None:
    if lock_fh is None:
        return
    try:
        lock_fh.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock_fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
    except Exception as exc:
        logging.getLogger(__name__).debug("Miner lock release warning: %s", exc)
    finally:
        try:
            lock_fh.close()
        except Exception as exc:
            logging.getLogger(__name__).debug("Miner lock close warning: %s", exc)


if __name__ == "__main__":
    configure_brain_miner_runtime_log()
    _miner_lock_fh = _acquire_miner_single_instance_lock()
    try:
        main()
    except Exception as _miner_exc:
        try:
            from worldquant_brain.crash_guard import record_structured_crash

            record_structured_crash(_miner_exc, component="headless_brain_miner")
        except Exception as _cg_exc:
            logging.getLogger(__name__).error("Crash guard record failed: %s", _cg_exc)
        raise
    finally:
        _release_miner_single_instance_lock(_miner_lock_fh)
