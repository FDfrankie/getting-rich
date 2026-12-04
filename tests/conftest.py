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
os.environ["QUANT_LOCAL_STATE_DIR"] = str(_PYTEST_STATE_DIR)
os.environ["STATE_DB_PATH"] = str(_PYTEST_STATE_DIR / "system_state.db")
os.environ["BRAIN_DB_PATH"] = str(_PYTEST_STATE_DIR / "alpha_vault.db")
os.environ["ALPHA_VAULT_DB_PATH"] = str(_PYTEST_STATE_DIR / "alpha_vault.db")
os.environ["BRAIN_SESSION_COOKIES_PATH"] = str(_PYTEST_STATE_DIR / "brain_session_cookies.json")
os.environ["BRAIN_AUTH_STATE_PATH"] = str(_PYTEST_STATE_DIR / "brain_auth_state.json")
os.environ["BRAIN_CONSULTANT_MODE"] = "false"
os.environ["BRAIN_ENABLE_MULTI_REGION"] = "false"
os.environ["HOST"] = "127.0.0.1"
for _secret_env_var in (
    "BINANCE_API_KEY",
    "BINANCE_API_SECRET",
    "BINANCE_TESTNET_API_KEY",
    "BINANCE_TESTNET_API_SECRET",
    "BITUNIX_API_KEY",
    "BITUNIX_API_SECRET",
    "BRAIN_EMAIL",
    "BRAIN_PASSWORD",
    "ALERT_WEBHOOK_URL",
):
    os.environ[_secret_env_var] = ""

import pytest


@pytest.fixture(autouse=True)
def _isolate_per_test_auth_and_env(monkeypatch: pytest.MonkeyPatch):
    """Prevent shared pytest auth-cooldown/cookie state and .env leaks across tests."""
    for fname in ("brain_auth_state.json", "brain_auth_state.json.lock", "brain_session_cookies.json"):
        fp = _PYTEST_STATE_DIR / fname
        if fp.exists():
            try:
                fp.unlink()
            except OSError:
                pass
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "false")
    monkeypatch.setenv("BRAIN_ENABLE_MULTI_REGION", "false")
    monkeypatch.setenv("HOST", "127.0.0.1")
    yield


@atexit.register
def _cleanup_pytest_state_dir() -> None:
    shutil.rmtree(_PYTEST_STATE_DIR, ignore_errors=True)
