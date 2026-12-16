"""Shared pytest configuration ensuring repository root is on sys.path and isolating live DB/API/cloud state."""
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
_PYTEST_DATA_DIR = _PYTEST_STATE_DIR / "data_persistence"
_PYTEST_REPORTS_DIR = _PYTEST_STATE_DIR / "reports"
_PYTEST_DATA_DIR.mkdir(parents=True, exist_ok=True)
_PYTEST_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

os.environ["QUANT_LOCAL_STATE_DIR"] = str(_PYTEST_STATE_DIR)
os.environ["DATA_DIR"] = str(_PYTEST_DATA_DIR)
os.environ["REPORTS_DIR"] = str(_PYTEST_REPORTS_DIR)
os.environ["STATE_DB_PATH"] = str(_PYTEST_STATE_DIR / "system_state.db")
os.environ["BRAIN_DB_PATH"] = str(_PYTEST_STATE_DIR / "alpha_vault.db")
os.environ["ALPHA_VAULT_DB_PATH"] = str(_PYTEST_STATE_DIR / "alpha_vault.db")
os.environ["TAIWAN_UNIVERSE_DB_PATH"] = str(_PYTEST_STATE_DIR / "taiwan_universe.db")
os.environ["BRAIN_SESSION_COOKIES_PATH"] = str(_PYTEST_STATE_DIR / "brain_session_cookies.json")
os.environ["BRAIN_AUTH_STATE_PATH"] = str(_PYTEST_STATE_DIR / "brain_auth_state.json")
os.environ["BRAIN_CONSULTANT_MODE"] = "false"
os.environ["BRAIN_ENABLE_MULTI_REGION"] = "false"
os.environ["BRAIN_AUTO_SUBMIT_ENABLED"] = "false"
os.environ["BRAIN_FAILED_CHECKS_FEEDBACK_PATH"] = str(_PYTEST_DATA_DIR / "failed_checks_feedback.json")
os.environ["TRADING_MODE"] = "LOCAL_PAPER"
os.environ["CRYPTO_SYMBOL_PROFILES"] = ""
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
def _isolate_per_test_auth_and_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Redirect DATA_DIR, QUANT_LOCAL_STATE_DIR, REPORTS_DIR and vault exports strictly to tmp_path."""
    for fname in ("brain_auth_state.json", "brain_auth_state.json.lock", "brain_session_cookies.json"):
        fp = _PYTEST_STATE_DIR / fname
        if fp.exists():
            try:
                fp.unlink()
            except OSError:
                pass

    t_state = tmp_path / "antigravity_pytest_state"
    t_data = tmp_path / "data_persistence"
    t_reports = tmp_path / "reports"
    t_state.mkdir(parents=True, exist_ok=True)
    t_data.mkdir(parents=True, exist_ok=True)
    t_reports.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("QUANT_LOCAL_STATE_DIR", str(t_state))
    monkeypatch.setenv("DATA_DIR", str(t_data))
    monkeypatch.setenv("REPORTS_DIR", str(t_reports))
    monkeypatch.setenv("STATE_DB_PATH", str(t_state / "system_state.db"))
    monkeypatch.setenv("BRAIN_DB_PATH", str(t_state / "alpha_vault.db"))
    monkeypatch.setenv("ALPHA_VAULT_DB_PATH", str(t_state / "alpha_vault.db"))
    monkeypatch.setenv("TAIWAN_UNIVERSE_DB_PATH", str(t_state / "taiwan_universe.db"))
    monkeypatch.setenv("BRAIN_SESSION_COOKIES_PATH", str(t_state / "brain_session_cookies.json"))
    monkeypatch.setenv("BRAIN_AUTH_STATE_PATH", str(t_state / "brain_auth_state.json"))
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "false")
    monkeypatch.setenv("BRAIN_ENABLE_MULTI_REGION", "false")
    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "false")
    monkeypatch.setenv("BRAIN_FAILED_CHECKS_FEEDBACK_PATH", str(t_data / "failed_checks_feedback.json"))
    if "worldquant_brain.throughput_and_prescreen" in sys.modules:
        sys.modules["worldquant_brain.throughput_and_prescreen"]._GLOBAL_CIRCUIT_BREAKER = None
    monkeypatch.setenv("TRADING_MODE", "LOCAL_PAPER")
    monkeypatch.setenv("CRYPTO_SYMBOL_PROFILES", "")
    monkeypatch.setenv("HOST", "127.0.0.1")
    if "crypto_trading.settings" in sys.modules:
        sys.modules["crypto_trading.settings"]._DEFAULT_SETTINGS = None

    t_state_db = str(t_state / "system_state.db")
    t_backup_dir = str(t_data / "backups")
    t_snapshot_json = str(t_data / "cloud_state_snapshot.json")
    t_alpha_db = str(t_state / "alpha_vault.db")

    import data_persistence.gdrive_sync as _gdrive_sync

    monkeypatch.setattr(_gdrive_sync, "DATA_DIR", str(t_data), raising=False)
    monkeypatch.setattr(_gdrive_sync, "BACKUP_DIR", t_backup_dir, raising=False)
    monkeypatch.setattr(_gdrive_sync, "STATE_DB_PATH", t_state_db, raising=False)
    monkeypatch.setattr(_gdrive_sync, "SNAPSHOT_JSON_PATH", t_snapshot_json, raising=False)

    if "data_persistence.database_migration" in sys.modules:
        _dm = sys.modules["data_persistence.database_migration"]
        monkeypatch.setattr(_dm, "STATE_DB_PATH", t_state_db, raising=False)
        monkeypatch.setattr(_dm, "BACKUP_DIR", t_backup_dir, raising=False)
    if "crypto_trading.order_manager" in sys.modules:
        _om = sys.modules["crypto_trading.order_manager"]
        monkeypatch.setattr(_om, "STATE_DB_PATH", t_state_db, raising=False)
        om_cls = getattr(_om, "OrderManager", None)
        if om_cls is not None and hasattr(om_cls.__init__, "__defaults__"):
            monkeypatch.setattr(om_cls.__init__, "__defaults__", (t_state_db,), raising=False)
    if "crypto_trading.manual_controller" in sys.modules:
        _mc = sys.modules["crypto_trading.manual_controller"]
        monkeypatch.setattr(_mc, "STATE_DB_PATH", t_state_db, raising=False)
        mc_cls = getattr(_mc, "ManualController", None)
        if mc_cls is not None and hasattr(mc_cls.__init__, "__defaults__"):
            monkeypatch.setattr(mc_cls.__init__, "__defaults__", (t_state_db, None), raising=False)
    if "web_ui.server" in sys.modules:
        _srv = sys.modules["web_ui.server"]
        monkeypatch.setattr(_srv, "DATA_DIR", str(t_data), raising=False)
        monkeypatch.setattr(_srv, "STATE_DB_PATH", t_state_db, raising=False)
    if "taiwan_stock.config" in sys.modules:
        monkeypatch.setattr(sys.modules["taiwan_stock.config"], "REPORTS_DIR", str(t_reports), raising=False)
    if "taiwan_stock.report_generator" in sys.modules:
        monkeypatch.setattr(sys.modules["taiwan_stock.report_generator"], "REPORTS_DIR", str(t_reports), raising=False)
    if "taiwan_stock.universe_registry" in sys.modules:
        _ur = sys.modules["taiwan_stock.universe_registry"]
        monkeypatch.setattr(_ur, "DEFAULT_DB_PATH", str(t_state / "taiwan_universe.db"), raising=False)
    if "worldquant_brain.alpha_vault" in sys.modules:
        _av = sys.modules["worldquant_brain.alpha_vault"]
        monkeypatch.setattr(_av, "DEFAULT_DB_PATH", t_alpha_db, raising=False)
        vault_cls = getattr(_av, "AlphaVault", None)
        if vault_cls is not None:
            monkeypatch.setattr(
                vault_cls,
                "DEFAULT_EXPORT_JSON",
                str(t_data / "qualified_alpha_formulas_vault.json"),
                raising=False,
            )
            monkeypatch.setattr(
                vault_cls,
                "DEFAULT_DB_PATH",
                t_alpha_db,
                raising=False,
            )
    if "scripts.build_consultant_action_plans" in sys.modules:
        _bcap = sys.modules["scripts.build_consultant_action_plans"]
        monkeypatch.setattr(_bcap, "DEFAULT_DB_PATH", Path(t_alpha_db), raising=False)
        monkeypatch.setattr(_bcap, "DEFAULT_RESERVE_PLAN_OUT", t_data / "consultant_reserve_port_plan.json", raising=False)
        monkeypatch.setattr(_bcap, "DEFAULT_PYRAMID_PLAN_OUT", t_data / "consultant_pyramid_and_superalpha_plan.json", raising=False)

    yield


@atexit.register
def _cleanup_pytest_state_dir() -> None:
    shutil.rmtree(_PYTEST_STATE_DIR, ignore_errors=True)
