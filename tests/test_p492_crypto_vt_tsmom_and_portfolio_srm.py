from __future__ import annotations

import numpy as np
import pandas as pd

from crypto_trading.multi_symbol_runner import MultiSymbolBotManager
from crypto_trading.prejudge_gate import build_strategy_for_profile
from crypto_trading.strategies.vol_target_tsmom_strategy import VolTargetTSMOMStrategy


class _DummyRisk:
    initial_capital = 5000.0


class _DummyBot:
    def __init__(self, symbol: str, equity: float = 5000.0) -> None:
        self.symbol = symbol
        self.balance_usdt = equity
        self.position_side = "FLAT"
        self.position_qty = 0.0
        self.position_size = 0.0
        self.entry_price = 0.0
        self.risk_manager = _DummyRisk()
        self.strategy = VolTargetTSMOMStrategy(timeframe="4h")


def _make_ohlcv(n: int = 420, drift: float = 0.001) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rets = drift + rng.normal(0.0, 0.015, size=n)
    close = 100.0 * np.cumprod(1.0 + rets)
    idx = pd.date_range("2025-01-01", periods=n, freq="4h", tz="UTC")
    return pd.DataFrame(
        {
            "Open": close * 0.999,
            "High": close * 1.005,
            "Low": close * 0.995,
            "Close": close,
            "Volume": np.full(n, 1000.0),
        },
        index=idx,
    )


def test_vol_target_tsmom_strategy_causality_bounds_and_deadband() -> None:
    df1 = _make_ohlcv(420, drift=0.0012)
    df2 = df1.copy()
    df2.iloc[-1, df2.columns.get_loc("Close")] *= 1.50
    strat = VolTargetTSMOMStrategy(timeframe="4h", lookback_bars=60, vol_window_bars=30, rebalance_deadband=0.05)
    s1 = strat.generate_signals(df1)
    s2 = strat.generate_signals(df2)
    assert (s1["signal"].abs() <= 1.0 + 1e-9).all()
    assert np.allclose(s1["signal"].iloc[:-1].to_numpy(), s2["signal"].iloc[:-1].to_numpy())
    assert set(s1["signal_dir"].unique()).issubset({-1, 0, 1})
    assert float(s1["signal"].iloc[:60].abs().sum()) == 0.0


def test_build_strategy_for_profile_vol_target_tsmom() -> None:
    strat, fee, slip, mode = build_strategy_for_profile("vol_target_tsmom_4h", timeframe="4h", maker_mode=True, symbol="ETHUSDT")
    assert isinstance(strat, VolTargetTSMOMStrategy)
    assert strat.timeframe == "4h"
    assert fee == 0.00035
    assert slip == 0.00010
    assert mode == "MAKER_ENTRY_TAKER_SL"


def test_portfolio_srm_daily_dd_corr_spike_and_exec_drift() -> None:
    b_xrp = _DummyBot("XRPUSDT", 5000.0)
    b_eth = _DummyBot("ETHUSDT", 5000.0)
    mgr = MultiSymbolBotManager(symbols=[])
    mgr.bots = {"XRPUSDT": b_xrp, "ETHUSDT": b_eth}

    blocked = mgr.evaluate_portfolio_gate(
        "ETHUSDT",
        1000.0,
        daily_drawdown_pct=0.035,
        max_daily_dd_pct=0.03,
    )
    assert blocked.allowed is False
    assert "DAILY_DD_BREAKER" in blocked.reason

    reduce_ok = mgr.evaluate_portfolio_gate(
        "ETHUSDT",
        1000.0,
        is_reduce_only=True,
        daily_drawdown_pct=0.05,
        max_daily_dd_pct=0.03,
    )
    assert "DAILY_DD_BREAKER" not in reduce_ok.reason

    base = mgr.evaluate_portfolio_gate("ETHUSDT", 1000.0)
    corr_single = mgr.evaluate_portfolio_gate("ETHUSDT", 1000.0, avg_pairwise_corr=0.82)
    mgr.external_positions_notional = {"SOL/USDT": 800.0}
    corr_scaled = mgr.evaluate_portfolio_gate("ETHUSDT", 1000.0, avg_pairwise_corr=0.82)
    mgr.external_positions_notional = {}
    drift_scaled = mgr.evaluate_portfolio_gate(
        "ETHUSDT",
        1000.0,
        execution_drift_summary={"mean_bps": 12.5, "p95_bps": 15.0},
    )
    assert base.allowed is True
    assert corr_single.allowed is True
    assert abs(corr_single.approved_notional_usdt - base.approved_notional_usdt) < 1e-6
    assert corr_scaled.allowed is True
    assert drift_scaled.allowed is True
    assert corr_scaled.approved_notional_usdt <= base.approved_notional_usdt * 0.61
    assert drift_scaled.approved_notional_usdt <= base.approved_notional_usdt * 0.76
