from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio.multi_engine_allocator import (
    evaluate_idle_margin_funding_carry,
    optimize_multi_engine_portfolio,
)
from portfolio.risk_allocator import (
    compute_conformal_var_leverage_cap,
    compute_hrp_herc_weights,
    compute_wasserstein_cvar_cap,
)


def test_risk_allocator_overflow_and_alpha_clamp_guards() -> None:
    res_cvar = compute_conformal_var_leverage_cap([1e200, -1e200, 1e200, -1e200, 1e200, -1e200])
    assert math.isfinite(res_cvar["conformal_var_pct"])
    assert math.isfinite(res_cvar["leverage_cap"])
    assert math.isfinite(res_cvar["regime_vol_ratio"])

    res_ba = compute_conformal_var_leverage_cap(bytearray(b"0.01"))
    assert res_ba["sample_size"] == 0
    assert res_ba["leverage_cap"] == 1.0

    hrp_extreme = compute_hrp_herc_weights(
        {
            "BTC/USDT": [1e200, -1e200, 1e200, -1e200, 1e200, -1e200],
            "ETH/USDT": [0.01, -0.01, 0.02, -0.01, 0.01, 0.0],
        }
    )
    assert set(hrp_extreme.keys()) == {"BTC/USDT", "ETH/USDT"}
    assert abs(sum(hrp_extreme.values()) - 1.0) <= 1e-4
    assert all(math.isfinite(v) for v in hrp_extreme.values())

    rets = [-0.01, -0.02, -0.03, 0.01, 0.02, 0.01, -0.005, 0.015, 0.005, -0.01]
    cap_alpha_1 = compute_wasserstein_cvar_cap(rets, epsilon=0.05, alpha=1.0, max_cvar=0.04)
    cap_alpha_5 = compute_wasserstein_cvar_cap(rets, epsilon=0.05, alpha=5.0, max_cvar=0.04)
    assert cap_alpha_5 == cap_alpha_1

    cap_extreme = compute_wasserstein_cvar_cap([-1e308] * 12, epsilon=0.0015, alpha=0.05, max_cvar=0.04)
    assert math.isfinite(cap_extreme)
    assert cap_extreme == 0.20


def test_multi_engine_allocator_apr_and_leverage_overflow_guards() -> None:
    carry_overflow = evaluate_idle_margin_funding_carry(1e307, min_apr_pct=25.0)
    assert carry_overflow["carry_attractive"] is False
    assert math.isfinite(carry_overflow["annualized_apr_pct"])
    assert carry_overflow["annualized_apr_pct"] == 0.0

    carry_ok = evaluate_idle_margin_funding_carry(0.0005, min_apr_pct=25.0)
    assert carry_ok["carry_attractive"] is True
    assert carry_ok["annualized_apr_pct"] > 50.0

    idx = pd.date_range("2026-01-01", periods=30, freq="4h")
    s1 = pd.Series(np.full(30, 0.002), index=idx)
    s2 = pd.Series(np.where(np.arange(30) % 2 == 0, 0.003, -0.001), index=idx)
    stats = optimize_multi_engine_portfolio(
        {"trend": s1, "arb": s2},
        max_gross_leverage=1e308,
        max_portfolio_dd_pct=12.0,
    )
    assert math.isfinite(stats.gross_leverage)
    assert math.isfinite(stats.net_return_pct)
    assert math.isfinite(stats.sharpe)
    assert math.isfinite(stats.max_drawdown_pct)
    assert Path("portfolio/risk_allocator.py").name == "risk_allocator.py"
