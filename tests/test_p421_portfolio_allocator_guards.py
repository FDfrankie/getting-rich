from __future__ import annotations

import math
import pandas as pd

from portfolio.multi_engine_allocator import optimize_multi_engine_portfolio
from portfolio.risk_allocator import (
    PortfolioRiskAllocator,
    apply_correlation_discount,
    compute_hrp_herc_weights,
)


def test_multi_engine_allocator_nan_and_extreme_cancellation_guard() -> None:
    s1 = pd.Series([1e308] + [0.002] * 24)
    s2 = pd.Series([-1e308] + [0.001] * 24)
    stats = optimize_multi_engine_portfolio({"e1": s1, "e2": s2}, max_gross_leverage=1.5)
    assert math.isfinite(stats.avg_pairwise_corr)
    assert math.isfinite(stats.net_return_pct)
    assert math.isfinite(stats.max_drawdown_pct)
    assert stats.max_drawdown_pct < 50.0


def test_risk_allocator_hrp_rejects_bytearray_payload() -> None:
    weights = compute_hrp_herc_weights(
        {
            "BTC": [0.01, -0.01, 0.02, -0.005, 0.015, 0.004],
            "BAD": bytearray(b"abcdef"),
        }
    )
    assert weights == {"BTC": 1.0}


def test_risk_allocator_position_sum_overflow_guard() -> None:
    disc = apply_correlation_discount(
        "ETH/USDT",
        100.0,
        {"BTC/USDT": 1e308, "BTC/USDT:USDT": 1e308},
        {"ETH/USDT": {"BTC/USDT": 0.9}},
    )
    assert disc["error"] == "NON_FINITE_INPUT"
    assert disc["adjusted_notional"] == 0.0

    alloc = PortfolioRiskAllocator(total_equity_usdt=10000.0)
    dec = alloc.evaluate_allocation(
        "ETH/USDT",
        100.0,
        {"BTC/USDT": 1e308, "BTC/USDT:USDT": 1e308},
    )
    assert dec.allowed is False
    assert dec.reason == "NON_FINITE_INPUT"
