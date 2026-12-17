from __future__ import annotations

import math

import numpy as np
import pandas as pd

from portfolio.multi_engine_allocator import compute_inverse_vol_hrp_weights, optimize_multi_engine_portfolio
from portfolio.risk_allocator import (
    PortfolioRiskAllocator,
    compute_conformal_var_leverage_cap,
    compute_hrp_herc_weights,
    compute_wasserstein_cvar_cap,
)


def test_multi_engine_allocator_inf_vol_and_extreme_return_guard() -> None:
    df = pd.DataFrame({
        "a": [0.01, -0.01, 0.02, -0.01, 0.015, -0.005] * 4,
        "b": [1e308, -1e308, 1e308, -1e308, 1e308, -1e308] * 4,
    })
    w = compute_inverse_vol_hrp_weights(df)
    assert set(w.keys()) == {"a", "b"}
    assert all(math.isfinite(v) and v >= 0.0 for v in w.values())
    assert abs(sum(w.values()) - 1.0) <= 1e-3

    stats = optimize_multi_engine_portfolio(
        {"a": pd.Series([0.01, -0.005, 0.02, -0.005] * 6), "b": pd.Series([1e300, 0.0, 1e300, 0.0] * 6)},
        max_gross_leverage=1.5,
    )
    assert math.isfinite(stats.net_return_pct)
    assert math.isfinite(stats.cagr_pct)
    assert math.isfinite(stats.sharpe)
    assert math.isfinite(stats.calmar)
    assert math.isfinite(stats.max_drawdown_pct)


def test_risk_allocator_string_scalar_and_alpha_guards() -> None:
    cvar_str = compute_conformal_var_leverage_cap("1234567890")
    assert cvar_str["sample_size"] == 0
    assert cvar_str["leverage_cap"] == 1.0

    w_non_map = compute_hrp_herc_weights(["not", "a", "dict"])
    assert w_non_map == {}

    w_bad_vals = compute_hrp_herc_weights({
        "BTC": [0.01, -0.02, 0.015, -0.01, 0.02, -0.005],
        "ETH": "1234567890",
        "SOL": 42,
    })
    assert w_bad_vals == {"BTC": 1.0}

    cap_str = compute_wasserstein_cvar_cap("123456789012345")
    assert cap_str == 1.0
    cap_scalar = compute_wasserstein_cvar_cap(12345)
    assert cap_scalar == 1.0

    rets = [-0.08] * 12
    cap_over_alpha = compute_wasserstein_cvar_cap(rets, alpha=2.5, max_cvar=0.04, epsilon=0.0)
    assert cap_over_alpha <= 0.55

    alloc = PortfolioRiskAllocator(total_equity_usdt=10000.0, max_open_positions=2)
    dec = alloc.evaluate_allocation(
        "BTC/USDT",
        1000.0,
        {"ETH/USDT": 500.0},
        slot_exempt_symbols=12345,
    )
    assert dec.allowed is True
    assert dec.approved_notional_usdt == 1000.0
