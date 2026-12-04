"""Comprehensive offline verification tests for P88 + P89 + P90 Master Upgrade."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from crypto_trading.strategies.donchian_trend_4h_strategy import DonchianTrend4hStrategy
from portfolio.multi_engine_allocator import (
    evaluate_idle_margin_funding_carry,
    optimize_multi_engine_portfolio,
)
from worldquant_brain.local_alpha_prescreener import (
    backtest_local_alpha,
    enqueue_prescreened_candidates,
    evaluate_fastexpr,
    prescreen_candidates,
    validate_fastexpr_ast,
)


def _make_ohlcv(n: int = 200, crash_at: int | None = None) -> pd.DataFrame:
    idx = pd.date_range("2025-01-01", periods=n, freq="4h", tz="UTC")
    prices = np.linspace(100.0, 120.0, n)
    if crash_at is not None:
        for i in range(crash_at, n):
            prices[i] = prices[crash_at - 1] * (0.97 ** (i - crash_at + 1))
    df = pd.DataFrame({
        "OpenTime": (idx.astype("int64") // 10**6).to_numpy(),
        "Open": prices * 1.002,
        "High": prices * 1.008,
        "Low": prices * 0.992,
        "Close": prices,
        "Volume": np.full(n, 1000.0),
        "TakerBuyBaseVol": np.full(n, 300.0),  # strong selling pressure
        "OI_QUADRANT": "LIQ_FLUSH",
        "FUNDING_RATE_8H": -0.0005,
        "DVOL_ZSCORE": 2.8,
    }, index=idx)
    return df


def test_p88_bounded_penalty_never_kills_valid_breakout():
    df = _make_ohlcv(160, crash_at=100)
    strat = DonchianTrend4hStrategy(timeframe="4h", enable_mtf_structure=True, fast_crash_entry=True)
    out = strat.generate_signals(df)
    shorts = out["signal"][out["signal"] < 0]
    assert len(shorts) > 0, "Fast-crash breakdown must fire even under LIQ_FLUSH + DVOL>2 + negative funding"
    assert float(shorts.abs().min()) >= strat.min_signal_threshold, "Bounded penalty floor must stay above min_signal_threshold"
    assert (out["entry_style"] == "taker_ioc_crash").any(), "Fast-crash bars must emit taker_ioc_crash entry style"


def test_p89_local_fastexpr_strict_delay1_causality_and_self_corr(tmp_path):
    rng = np.random.default_rng(7)
    dates = pd.date_range("2024-01-01", periods=180, freq="B")
    syms = [f"S{i}" for i in range(12)]
    rets = pd.DataFrame(rng.normal(0.0005, 0.015, size=(180, 12)), index=dates, columns=syms)
    close = 100.0 * (1.0 + rets).cumprod()
    vol = pd.DataFrame(rng.uniform(1e5, 5e5, size=(180, 12)), index=dates, columns=syms)
    panel = {"close": close, "volume": vol}

    expr = "-rank(ts_delta(close, 5))"
    a1 = evaluate_fastexpr(expr, panel)
    # Perturb future bar t+1..end and verify bar 0..100 is bit-for-bit identical
    close_pert = close.copy()
    close_pert.iloc[101:] *= 1.5
    a2 = evaluate_fastexpr(expr, {"close": close_pert, "volume": vol})
    pd.testing.assert_frame_equal(a1.iloc[:101], a2.iloc[:101])

    # Unsafe AST rejection
    with pytest.raises(ValueError):
        validate_fastexpr_ast("__import__('os').system('echo hi')")

    # Self-correlation filter rejects identical clone
    net_ret, _ = backtest_local_alpha(a1, close)
    res = prescreen_candidates([expr], panel, vault_returns={"v1": net_ret}, min_sharpe=-10.0, min_fitness=-10.0, min_turnover=0.0, max_turnover=2.0, max_self_corr=0.50)
    assert len(res) == 1 and (not res[0].passed) and "self_corr" in res[0].reason

    # SQLite queue isolated to tmp_path
    db = tmp_path / "queue.db"
    passed_res = prescreen_candidates([expr], panel, min_sharpe=-10.0, min_fitness=-10.0, min_turnover=0.0, max_turnover=2.0)
    assert enqueue_prescreened_candidates(db, passed_res) == 1


def test_p90_multi_engine_portfolio_dd_cap_and_funding_carry():
    rng = np.random.default_rng(42)
    idx = pd.date_range("2025-01-01", periods=500, freq="4h")
    e1 = pd.Series(rng.normal(0.0006, 0.008, 500), index=idx)
    e2 = pd.Series(rng.normal(0.0005, 0.005, 500), index=idx)
    e3 = pd.Series(rng.normal(0.0004, 0.006, 500), index=idx)
    stats = optimize_multi_engine_portfolio({"trend_4h": e1, "maker_3m": e2, "cs_8coin": e3}, max_portfolio_dd_pct=12.0, max_gross_leverage=2.0)
    assert abs(sum(stats.weights.values()) - 1.0) < 0.01
    assert stats.max_drawdown_pct <= 12.0
    assert stats.net_return_pct > 0.0

    c_hi = evaluate_idle_margin_funding_carry(0.0004)
    c_lo = evaluate_idle_margin_funding_carry(0.00005)
    assert c_hi["carry_attractive"] is True
    assert c_lo["carry_attractive"] is False
