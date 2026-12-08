"""P92 Master regression tests covering Wave A containment & Wave B core/architecture upgrades."""
from __future__ import annotations

import inspect
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_p92_pytest_cloud_isolation(tmp_path: Path) -> None:
    import data_persistence.gdrive_sync as gdrive_sync
    import taiwan_stock.config as tw_cfg
    from worldquant_brain.alpha_vault import AlphaVault

    assert str(tmp_path) in str(os.getenv("DATA_DIR", ""))
    assert str(tmp_path) in str(os.getenv("REPORTS_DIR", ""))
    assert str(tmp_path) in str(os.getenv("QUANT_LOCAL_STATE_DIR", ""))
    assert str(tmp_path) in str(gdrive_sync.DATA_DIR)
    assert str(tmp_path) in str(tw_cfg.REPORTS_DIR)
    assert str(tmp_path) in str(AlphaVault.DEFAULT_EXPORT_JSON)

    v = AlphaVault(db_path=str(tmp_path / "vault.db"))
    exported = Path(v.export_to_json())
    assert exported.exists()
    assert str(tmp_path) in str(exported.resolve())


def test_p92_brain_reserve_lock_and_submission_frozen(tmp_path: Path, monkeypatch) -> None:
    from worldquant_brain.brain_client import BrainClient
    from worldquant_brain.pre_submission_gate import guarded_submit

    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "false")
    monkeypatch.setenv("BRAIN_RESERVE_PROTECT_ENABLED", "false")
    monkeypatch.setenv("BRAIN_DB_PATH", str(tmp_path / "vault.db"))

    enabled, min_sh, min_fit = BrainClient._consultant_reserve_thresholds()
    assert enabled is True
    assert min_sh == 1.50
    assert min_fit == 1.20

    # Explicit BRAIN_RESERVE_PROTECT_ENABLED=true still protects even if auto_submit=true
    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "true")
    monkeypatch.setenv("BRAIN_RESERVE_PROTECT_ENABLED", "true")
    enabled2, _, _ = BrainClient._consultant_reserve_thresholds()
    assert enabled2 is True

    # Fail-Closed SUBMISSION_FROZEN lock when BRAIN_AUTO_SUBMIT_ENABLED != true
    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "false")
    bc = BrainClient(email="", password="")
    sub_res = bc.submit_alpha("ALPHA_TEST_1")
    assert sub_res["success"] is False
    assert sub_res["status"] == "SUBMISSION_FROZEN"

    gate_res = guarded_submit({"alpha_id": "ALPHA_TEST_1"}, lambda aid: {"success": True}, automatic=True)
    assert gate_res["success"] is False
    assert gate_res["status"] == "SUBMISSION_FROZEN"


def test_p92_cross_region_pv1_guard_and_non_pv_markers() -> None:
    from worldquant_brain.local_cs_screener import NON_PV_MARKERS, is_price_volume_only

    for tok in ("mdl", "oth", "insd", "rsk", "mac", "sharesout"):
        assert tok in NON_PV_MARKERS
    assert is_price_volume_only("rank(close / adv20)") is True

    assert is_price_volume_only("rank(opt6_put_iv - opt6_call_iv)") is False
    assert is_price_volume_only("rank(scl12_short_interest / sharesout)") is False
    assert is_price_volume_only("rank(fnd28_ebitda / cap)") is False
    assert is_price_volume_only("rank(mdl175_score)") is False
    assert is_price_volume_only("rank(close / ts_delay(close, 5))") is True


def test_p92_data_loader_cache_retains_taker_buy_base_vol_and_open_time(tmp_path: Path, monkeypatch) -> None:
    import requests
    from crypto_trading.data_loader import CryptoDataLoader, DataSource

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    n = 30
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rows = []
    for i in range(n):
        ts = t0 + timedelta(hours=4 * i)
        rows.append(
            {
                "timestamp": ts.isoformat(),
                "OpenTime": int(ts.timestamp() * 1000),
                "open": 2000.0 + i,
                "high": 2010.0 + i,
                "low": 1995.0 + i,
                "close": 2005.0 + i,
                "volume": 1000.0 + 10 * i,
                "TakerBuyBaseVol": 550.0 + i,
                "taker_buy_base_volume": 550.0 + i,
            }
        )
    csv_path = cache_dir / "ETH_USDT_4h_180d.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    monkeypatch.setattr("crypto_trading.data_loader.ccxt", None)
    loader = CryptoDataLoader(symbol="ETH/USDT")
    loader.cache_dir = str(cache_dir)
    res = loader.fetch_ohlcv_result(limit=n, timeframe="4h", allow_synthetic=False, allow_cache=True)
    assert res.source == DataSource.CACHE
    assert "TakerBuyBaseVol" in res.df.columns
    assert "taker_buy_base_volume" in res.df.columns
    assert "OpenTime" in res.df.columns


def test_p92_donchian_fast_crash_not_exclusive_and_bar_drop_atr_ioc() -> None:
    from crypto_trading.strategies.donchian_trend_4h_strategy import DonchianTrend4hStrategy

    n = 120
    idx = pd.date_range("2026-01-01", periods=n, freq="4h", tz="UTC")
    # Slow steady drift down so ema_fast < ema_slow, followed by a sharp waterfall drop (bar_drop_atr >= 1.2)
    closes = np.linspace(3000.0, 2900.0, n - 5).tolist() + [2880.0, 2850.0, 2810.0, 2750.0, 2600.0]
    closes_arr = np.asarray(closes, dtype=np.float64)
    df = pd.DataFrame(
        {
            "Open": closes_arr + 5.0,
            "High": closes_arr + 8.0,
            "Low": closes_arr - 5.0,
            "Close": closes_arr,
            "Volume": np.full(n, 5000.0),
            "TakerBuyBaseVol": np.array([2500.0] * (n - 5) + [1200.0] * 5),
        },
        index=idx,
    )
    strat = DonchianTrend4hStrategy(timeframe="4h")
    sig = strat.generate_signals(df)
    last = sig.iloc[-1]
    assert int(last["signal"] < 0) == 1
    assert int(last["fast_crash_triggered"]) == 1
    assert str(last["entry_style"]) == "taker_ioc_crash"


def test_p92_quant_core_settings_fail_closed(monkeypatch) -> None:
    from quant_core.settings import (
        get_bool_env,
        is_auto_submit_enabled,
        is_consultant_mode_enabled,
        is_reserve_protect_enabled,
    )

    for key in (
        "BRAIN_AUTO_SUBMIT_ENABLED",
        "BRAIN_CONSULTANT_MODE",
        "BRAIN_RESERVE_PROTECT_ENABLED",
        "P92_UNKNOWN_FLAG",
    ):
        monkeypatch.delenv(key, raising=False)

    assert is_auto_submit_enabled() is False
    assert is_consultant_mode_enabled() is False
    assert is_reserve_protect_enabled() is False
    assert get_bool_env("P92_UNKNOWN_FLAG") is False


def test_p92_strategy_protocol_db_guard_and_no_bare_sqlite_connect() -> None:
    from crypto_trading.strategies.base import StrategyProtocol
    from crypto_trading.strategies.conditional_prob_rl_strategy import ConditionalProbRLStrategy
    from crypto_trading.strategies.donchian_trend_4h_strategy import DonchianTrend4hStrategy
    from crypto_trading.strategies.fib_condprob_kline_strategy import FibCondProbKLineStrategy
    from crypto_trading.strategies.momentum_breakout import BaseStrategy, MomentumBreakoutStrategy
    from quant_core.db import is_cloud_sync_path

    for cls in (
        DonchianTrend4hStrategy,
        FibCondProbKLineStrategy,
        ConditionalProbRLStrategy,
        BaseStrategy,
        MomentumBreakoutStrategy,
    ):
        sig = inspect.signature(cls.generate_signals)
        assert "df" in sig.parameters
        assert "btc_df" in sig.parameters
        assert hasattr(cls, "generate_signals")
        assert isinstance(cls(), StrategyProtocol)

    assert is_cloud_sync_path(r"G:\My Drive\quant\state.db") is True
    wd_ps1 = (ROOT / "scripts" / "watchdog_check.ps1").read_text(encoding="utf-8", errors="replace")
    assert r"Global\AntigravityQuantWatchdog" in wd_ps1

    refactored_modules = [
        "crypto_trading/meta_labeling.py",
        "crypto_trading/order_manager.py",
        "crypto_trading/risk_manager.py",
        "scripts/headless_brain_miner.py",
        "worldquant_brain/miner_service.py",
        "web_ui/server.py",
        "web_ui/telemetry_reader.py",
        "web_ui/control_routes.py",
        "worldquant_brain/active_pnl_cache.py",
        "worldquant_brain/brain_client.py",
        "worldquant_brain/auth_session.py",
        "worldquant_brain/sim_api.py",
        "worldquant_brain/submit_api.py",
        "worldquant_brain/local_alpha_prescreener.py",
    ]
    for rel in refactored_modules:
        src = (ROOT / rel).read_text(encoding="utf-8", errors="replace")
        assert "sqlite3.connect(" not in src, f"Bare sqlite3.connect() found in {rel}"
