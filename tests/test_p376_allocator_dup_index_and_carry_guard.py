from __future__ import annotations

import pandas as pd

from portfolio.multi_engine_allocator import (
    evaluate_idle_margin_funding_carry,
    optimize_multi_engine_portfolio,
)


def test_optimize_handles_duplicate_series_indices() -> None:
    idx = pd.date_range("2026-01-01", periods=30, freq="4h")
    dup_idx = idx.append(pd.DatetimeIndex([idx[-1]]))
    s1 = pd.Series([0.004] * 31, index=dup_idx)
    s2 = pd.Series([0.002] * 30, index=idx)
    stats = optimize_multi_engine_portfolio({"trend": s1, "stat_arb": s2})
    assert stats.gross_leverage > 0.0
    assert abs(sum(stats.weights.values()) - 1.0) <= 1e-3


def test_optimize_empty_returns_zero_leverage() -> None:
    stats = optimize_multi_engine_portfolio({})
    assert stats.weights == {}
    assert stats.gross_leverage == 0.0


def test_carry_guard_rejects_zero_or_negative_funding_with_negative_min_apr() -> None:
    res_zero = evaluate_idle_margin_funding_carry(0.0, min_apr_pct=-10.0)
    assert res_zero["carry_attractive"] is False
    res_neg = evaluate_idle_margin_funding_carry(-0.0001, min_apr_pct=-20.0)
    assert res_neg["carry_attractive"] is False
    res_pos = evaluate_idle_margin_funding_carry(0.0003, min_apr_pct=25.0)
    assert res_pos["carry_attractive"] is True
