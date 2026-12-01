"""Shared pytest configuration ensuring repository root is on sys.path and isolating live DB/API state."""
from __future__ import annotations

import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_PYTEST_STATE_DIR = Path(tempfile.mkdtemp(prefix="antigravity_pytest_"))
os.environ["STATE_DB_PATH"] = str(_PYTEST_STATE_DIR / "system_state.db")
os.environ["ALPHA_VAULT_DB_PATH"] = str(_PYTEST_STATE_DIR / "alpha_vault.db")
os.environ["BINANCE_TESTNET_API_KEY"] = ""
os.environ["BINANCE_TESTNET_API_SECRET"] = ""


@atexit.register
def _cleanup_pytest_state_dir() -> None:
    shutil.rmtree(_PYTEST_STATE_DIR, ignore_errors=True)
