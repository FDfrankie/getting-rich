from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from crypto_trading.bot_runner import _build_strategy_for_profile_name
from crypto_trading.continuous_rebalance_engine import (
    ContinuousRebalanceConfig,
    backtest_continuous_target_weight,
    compute_rebalance_order,
)
from crypto_trading.strategies.vol_squeeze_funding_strategy import VolSqueezeFundingStrategy
from crypto_trading.strategies.vol_target_tsmom_strategy import VolTargetTSMOMStrategy


def _make_trend_ohlcv(n: int = 360) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rets = 0.0015 + rng.normal(0.0, 0.015, size=n)
    close = 100.0 * np.cumprod(1.0 + rets)
    idx = pd.date_range("2025-01-01", periods=n, freq="4h", tz="UTC")
    return pd.DataFrame(
        {
            "Open": close * 0.999,
            "High": close * 1.008,
            "Low": close * 0.992,
            "Close": close,
            "Volume": np.full(n, 5000.0),
        },
        index=idx,
    )


def test_approved_profiles_map_fail_closed_to_exact_classes() -> None:
    ap_path = Path(__file__).resolve().parents[1] / "data_persistence" / "approved_crypto_profiles.json"
    ap = json.loads(ap_path.read_text(encoding="utf-8-sig"))
    expected = {
        "vol_squeeze_funding_4h": VolSqueezeFundingStrategy,
        "vol_target_tsmom_4h": VolTargetTSMOMStrategy,
    }
    for prof in ap.get("profiles") or []:
        sname = str(prof.get("strategy_name") or "").strip().lower()
        tf = str(prof.get("timeframe") or "4h").strip().lower()
        inst = _build_strategy_for_profile_name(sname, exec_timeframe=tf, strict=True)
        if sname in expected:
            assert isinstance(inst, expected[sname]), f"{sname} resolved to {type(inst).__name__}"
        assert type(inst).__name__ != "NativeCryptoEnsembleStrategy"

    with pytest.raises(ValueError, match="UNMAPPED_STRATEGY_PROFILE"):
        _build_strategy_for_profile_name("nonexistent_alpha_999", exec_timeframe="4h", strict=True)


def test_compute_rebalance_order_modes() -> None:
    cfg = ContinuousRebalanceConfig(deadband=0.05, emergency_atr_mult=4.5, max_portfolio_daily_dd=0.03, min_rebalance_notional_usdt=25.0)

    hold = compute_rebalance_order(0.40, 0.43, 5000.0, 2000.0, config=cfg)
    assert hold["action"] == "HOLD" and hold["order_type"] == "NONE"

    reb = compute_rebalance_order(0.10, 0.40, 5000.0, 2000.0, config=cfg)
    assert reb["action"] == "REBALANCE" and reb["order_type"] == "LIMIT_MAKER"
    assert abs(reb["delta_weight"] - 0.30) < 1e-6

    emg = compute_rebalance_order(0.50, 0.50, 5000.0, 2000.0, atr_pct=0.02, unrealized_loss_pct=0.10, config=cfg)
    assert emg["action"] == "EMERGENCY_EXIT" and emg["order_type"] == "MARKET_EMERGENCY"
    assert emg["target_weight"] == 0.0

    halt = compute_rebalance_order(0.10, 0.50, 5000.0, 2000.0, daily_dd_pct=0.035, config=cfg)
    assert halt["action"] == "DD_HALT" and halt["order_type"] == "NONE"


def test_backtest_continuous_causality_and_fee_monotonicity() -> None:
    df = _make_trend_ohlcv(360)
    cfg = ContinuousRebalanceConfig(deadband=0.05, emergency_atr_mult=4.5)
    r1 = backtest_continuous_target_weight(df, VolTargetTSMOMStrategy(timeframe="4h", lookback_bars=60, vol_window_bars=30), config=cfg, fee_multiplier=1.0)
    r2 = backtest_continuous_target_weight(df, VolTargetTSMOMStrategy(timeframe="4h", lookback_bars=60, vol_window_bars=30), config=cfg, fee_multiplier=2.0)
    assert r1["ok"] is True and r2["ok"] is True
    assert r2["net_return_pct"] <= r1["net_return_pct"]

    df_shock = df.copy()
    df_shock.iloc[-1, df_shock.columns.get_loc("Close")] *= 2.0
    rs = backtest_continuous_target_weight(df_shock, VolTargetTSMOMStrategy(timeframe="4h", lookback_bars=60, vol_window_bars=30), config=cfg, fee_multiplier=1.0)
    assert np.allclose(r1["daily_returns"].iloc[:-1].to_numpy(), rs["daily_returns"].iloc[:-1].to_numpy())
