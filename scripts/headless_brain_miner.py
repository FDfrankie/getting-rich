#!/usr/bin/env python3
"""CLI entrypoint for headless WorldQuant BRAIN miner (P109: unbuffered + local runtime log)."""
from __future__ import annotations

import logging
import logging.handlers
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTHONUNBUFFERED", "1")
try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True, encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True, encoding="utf-8", errors="replace")
except Exception as _reconf_exc:
    logging.getLogger(__name__).debug("Stream reconfigure skipped: %s", _reconf_exc)


class _FlushingRotatingFileHandler(logging.handlers.RotatingFileHandler):
    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        if getattr(self, "stream", None) is not None and not getattr(self.stream, "closed", False):
            try:
                self.flush()
            except OSError:
                pass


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

if __name__ == "__main__":
    configure_brain_miner_runtime_log()
    try:
        main()
    except Exception as _miner_exc:
        try:
            from worldquant_brain.crash_guard import record_structured_crash

            record_structured_crash(_miner_exc, component="headless_brain_miner")
        except Exception as _cg_exc:
            logging.getLogger(__name__).error("Crash guard record failed: %s", _cg_exc)
        raise
