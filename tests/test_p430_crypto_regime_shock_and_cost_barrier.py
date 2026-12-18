"""Real-object unit tests for P430 crypto flash-shock regime guard and USDT cost barrier."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from crypto_trading.execution_cost_filter import evaluate_usdt_cost_barrier
from crypto_trading.regime_filter import HierarchicalRegimeFilter


def _make_ohlc(rows: list[tuple[float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["high", "low", "close"])


def test_flash_drop_triggers_crash_cascade_even_when_atr14_low() -> None:
    rows = [(100.3, 99.7, 100.0) for _ in range(35)]
    rows.append((100.0, 95.5, 95.8))
    rf = HierarchicalRegimeFilter()
    info = rf.detect_regime(_make_ohlc(rows))
    assert info["regime"] == "CRASH_CASCADE"
    assert info["allow_long"] is False
    assert info["allow_short"] is True
    assert info["sizing_multiplier"] == 0.65
    assert info["edge_hurdle_multiplier"] == 1.5
    assert info["bar_ret_pct"] <= -3.5
    assert rf.filter_micro_signal(1, info) == 0
    assert rf.filter_micro_signal(-1, info) == -1


def test_flash_range_spike_triggers_high_vol_shock() -> None:
    rows = [(100.2, 99.8, 100.0) for _ in range(35)]
    rows.append((103.5, 97.5, 100.0))
    rf = HierarchicalRegimeFilter()
    info = rf.detect_regime(_make_ohlc(rows))
    assert info["regime"] == "HIGH_VOL_SHOCK"
    assert info["allow_long"] is False
    assert info["allow_short"] is False
    assert info["sizing_multiplier"] == 0.0
    assert info["edge_hurdle_multiplier"] == 2.0
    assert info["bar_range_pct"] >= 5.0
    assert rf.filter_micro_signal(1, info) == 0
    assert rf.filter_micro_signal(-1, info) == 0


def test_chop_range_neutral_score_tighter_sizing_and_hurdle() -> None:
    rows = []
    for i in range(40):
        c = 100.0 + (0.15 if i % 2 == 0 else -0.15)
        rows.append((c + 0.2, c - 0.2, c))
    rf = HierarchicalRegimeFilter()
    info = rf.detect_regime(_make_ohlc(rows))
    assert info["regime"] == "CHOP_RANGE"
    assert info["score"] == 0
    assert info["sizing_multiplier"] == 0.35
    assert info["edge_hurdle_multiplier"] == 1.4


def test_usdt_cost_barrier_default_fee_cap_and_regime_scale() -> None:
    thin_dec = evaluate_usdt_cost_barrier(
        expected_return=0.0025,
        entry_mode="taker",
        exit_mode="taker",
        use_bnb_discount=False,
        spread_cost=0.0,
        slippage=0.0,
        funding=0.0,
        uncertainty_buffer=0.0,
    )
    assert thin_dec.trade_allowed is False
    assert "NO_TRADE_FEE_TO_GROSS_RATIO" in thin_dec.reason

    trend_dec = evaluate_usdt_cost_barrier(
        expected_return=0.0018,
        entry_mode="maker",
        exit_mode="maker",
        use_bnb_discount=False,
        regime_edge_multiplier=1.0,
    )
    assert trend_dec.trade_allowed is True
    assert trend_dec.minimum_edge_multiple == 1.25

    chop_dec = evaluate_usdt_cost_barrier(
        expected_return=0.0018,
        entry_mode="maker",
        exit_mode="maker",
        use_bnb_discount=False,
        regime_edge_multiplier=1.4,
    )
    assert chop_dec.trade_allowed is False
    assert round(chop_dec.minimum_edge_multiple, 4) == 1.75


def run_all() -> None:
    test_flash_drop_triggers_crash_cascade_even_when_atr14_low()
    test_flash_range_spike_triggers_high_vol_shock()
    test_chop_range_neutral_score_tighter_sizing_and_hurdle()
    test_usdt_cost_barrier_default_fee_cap_and_regime_scale()
