"""Unit tests for upgraded local FastExpr AST prescreener, 13-region panels, and multi-volume KB compiler."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from worldquant_brain.local_alpha_prescreener import (
    evaluate_fastexpr,
    is_pure_pv_fastexpr,
    prescreen_candidates,
)
from worldquant_brain.local_cs_screener import (
    REGION_TICKER_POOLS,
    attach_panel_groups,
)
from worldquant_brain.miner_service import prescreen_pure_pv_batch_if_ready


def _make_panel(n_days: int = 160, n_stocks: int = 24, seed: int = 7) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=n_days, freq="B")
    cols = [f"STK{i:02d}" for i in range(n_stocks)]
    rets = rng.normal(0.0004, 0.02, size=(n_days, n_stocks))
    # Inject modest short-term reversal so mean-reversion signals score positive locally
    for t in range(1, n_days):
        rets[t] = rets[t] - 0.12 * rets[t - 1]
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=cols)
    open_ = close.shift(1).bfill() * (1.0 + rng.normal(0.0, 0.003, size=(n_days, n_stocks)))
    high = np.maximum(close, open_) * 1.01
    low = np.minimum(close, open_) * 0.99
    volume = pd.DataFrame(rng.uniform(1e5, 2e6, size=(n_days, n_stocks)), index=dates, columns=cols)
    return attach_panel_groups({"open": open_, "high": high, "low": low, "close": close, "volume": volume})


def test_expanded_pv_whitelist_and_ast_evaluation() -> None:
    panel = _make_panel()
    exprs = [
        "group_rank(ts_zscore(close / vwap, 20), subindustry)",
        "hump(group_neutralize(-ts_backfill(returns, 2), industry), hump=0.01)",
        "ts_target_tvr_decay(group_rank(-ts_delta(close, 5), sector), lambda_min=0, lambda_max=1, target_tvr=0.15)",
        "vector_neut(rank(-returns), rank(ts_std_dev(returns, 20)))",
        "regression_proj(rank(close - open), rank(volume))",
        "ts_regression(winsorize(returns, std=4.0), ts_delay(returns, 1), 20, lag=0, rettype=0)",
        "trade_when(volume > adv20, -ts_rank(close, 10), returns < -0.1)",
    ]
    for e in exprs:
        assert is_pure_pv_fastexpr(e) is True, f"Expected pure PV: {e}"
        df = evaluate_fastexpr(e, panel)
        assert df.shape == panel["close"].shape
        assert np.isfinite(df.to_numpy()).sum() > 0

    assert is_pure_pv_fastexpr("rank(est_eps / close)") is False
    assert is_pure_pv_fastexpr("rank(fn_tax_payable_a / cap)") is False


def test_prescreen_pure_pv_filters_bad_and_bypasses_non_pv() -> None:
    rng = np.random.default_rng(11)
    dates = pd.date_range("2025-01-01", periods=160, freq="B")
    cols = [f"STK{i:02d}" for i in range(24)]
    rets = rng.normal(0.0, 0.005, size=(160, 24))
    # Strong positive 1-day momentum so rank(returns) is profitable and rank(-returns) loses
    for t in range(1, 160):
        rets[t] = 0.35 * rets[t - 1] + rng.normal(0.0, 0.004, size=24)
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=cols)
    open_ = close.shift(1).bfill()
    high = np.maximum(close, open_) * 1.005
    low = np.minimum(close, open_) * 0.995
    volume = pd.DataFrame(1e6, index=dates, columns=cols)
    panel = attach_panel_groups({"open": open_, "high": high, "low": low, "close": close, "volume": volume})
    batch = [
        {"expression": "group_rank(returns, subindustry)", "settings": {"region": "USA"}},
        {"expression": "group_rank(-returns, subindustry)", "settings": {"region": "USA"}},
        {"expression": "rank(est_eps / close)", "settings": {"region": "USA"}},
    ]
    kept = prescreen_pure_pv_batch_if_ready(batch, panel)
    kept_exprs = {b["expression"] for b in kept}
    assert "rank(est_eps / close)" in kept_exprs
    assert "group_rank(returns, subindustry)" in kept_exprs
    assert "group_rank(-returns, subindustry)" not in kept_exprs


def test_region_ticker_pools_include_all_13_regions() -> None:
    for r in ("USA", "JPN", "GBR", "DEU", "EUR", "AMR", "ASI", "IND", "GLB", "CHN", "KOR", "HKG", "TWN"):
        assert r in REGION_TICKER_POOLS
        assert len(REGION_TICKER_POOLS[r]) >= 30


def test_compiler_handles_base_volume_merge_marker() -> None:
    src = Path("scripts/compile_kb_for_ai_and_runtime.py").read_text(encoding="utf-8")
    assert "base_volume_1_file" in src
