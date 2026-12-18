"""Real-object unit tests for P433 Donchian fast-crash squeeze guard and Multi-Engine Allocator net carry."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from crypto_trading.strategies.donchian_trend_4h_strategy import DonchianTrend4hStrategy
from portfolio.multi_engine_allocator import (
    compute_inverse_vol_hrp_weights,
    evaluate_idle_margin_funding_carry,
)


def _build_crash_df(funding_last: float, taker_buy_ratio_last: float) -> pd.DataFrame:
    n = 80
    idx = pd.date_range("2026-10-01", periods=n, freq="4h", tz="UTC")
    close = np.linspace(100.0, 110.0, n - 12).tolist()
    close += np.linspace(109.0, 92.0, 12).tolist()
    close_arr = np.array(close, dtype=float)
    open_arr = np.concatenate([[close_arr[0]], close_arr[:-1]])
    high_arr = np.maximum(open_arr, close_arr) + 0.5
    low_arr = np.minimum(open_arr, close_arr) - 0.5
    vol_arr = np.full(n, 1000.0, dtype=float)
    tbv_arr = np.full(n, 400.0, dtype=float)
    tbv_arr[-1] = 1000.0 * taker_buy_ratio_last
    fr_arr = np.zeros(n, dtype=float)
    fr_arr[-1] = funding_last
    return pd.DataFrame(
        {
            "Open": open_arr,
            "High": high_arr,
            "Low": low_arr,
            "Close": close_arr,
            "Volume": vol_arr,
            "taker_buy_base_volume": tbv_arr,
            "FUNDING_RATE_8H": fr_arr,
        },
        index=idx,
    )


def test_donchian_blocks_fast_crash_on_crowded_short_squeeze() -> None:
    strat = DonchianTrend4hStrategy()
    df_squeeze = _build_crash_df(funding_last=-0.0008, taker_buy_ratio_last=0.65)
    out_sq = strat.generate_signals(df_squeeze)
    assert int(out_sq["fast_crash_triggered"].iloc[-1]) == 0

    df_clean = _build_crash_df(funding_last=0.0001, taker_buy_ratio_last=0.35)
    out_cl = strat.generate_signals(df_clean)
    assert int(out_cl["fast_crash_triggered"].iloc[-1]) == 1
    assert out_cl["entry_style"].iloc[-1] == "taker_ioc_crash"


def test_allocator_net_carry_deducts_amortized_fee_drag() -> None:
    borderline = evaluate_idle_margin_funding_carry(
        0.00025,
        min_apr_pct=25.0,
        roundtrip_fee_bps=10.0,
        expected_hold_days=7.0,
    )
    assert borderline["annualized_apr_pct"] > 25.0
    assert borderline["fee_drag_apr_pct"] > 5.0
    assert borderline["net_annualized_apr_pct"] < 25.0
    assert borderline["carry_attractive"] is False

    strong = evaluate_idle_margin_funding_carry(
        0.00035,
        min_apr_pct=25.0,
        roundtrip_fee_bps=10.0,
        expected_hold_days=7.0,
    )
    assert strong["net_annualized_apr_pct"] >= 25.0
    assert strong["carry_attractive"] is True


def test_allocator_hrp_weights_respect_optional_max_single_weight() -> None:
    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {
            "low_vol": rng.normal(0.001, 0.002, 100),
            "mid_vol": rng.normal(0.001, 0.020, 100),
            "high_vol": rng.normal(0.001, 0.040, 100),
        }
    )
    uncapped = compute_inverse_vol_hrp_weights(df)
    assert uncapped["low_vol"] > 0.70
    capped = compute_inverse_vol_hrp_weights(df, max_single_weight=0.55)
    assert capped["low_vol"] <= 0.5501
    assert abs(sum(capped.values()) - 1.0) <= 1e-3


def test_allocator_net_carry_handles_invalid_fee_inputs_safely() -> None:
    res = evaluate_idle_margin_funding_carry(0.0004, roundtrip_fee_bps=float("nan"), expected_hold_days=0.0)
    assert res["carry_attractive"] is False
    assert res["net_annualized_apr_pct"] == 0.0


def run_all() -> None:
    test_donchian_blocks_fast_crash_on_crowded_short_squeeze()
    test_allocator_net_carry_deducts_amortized_fee_drag()
    test_allocator_hrp_weights_respect_optional_max_single_weight()
    test_allocator_net_carry_handles_invalid_fee_inputs_safely()
