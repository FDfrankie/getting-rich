from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crypto_trading.regime_filter import HierarchicalRegimeFilter
from crypto_trading.risk_manager import (
    DecisionAction,
    RiskManager,
    compute_hmm_posterior_throttle,
)


def test_p333_risk_manager_equity_sizer_and_hmm_fail_closed() -> None:
    rm = RiskManager(initial_capital=1000.0)
    for bad_sig in (float("nan"), float("inf"), True, "bad", None):
        res = rm.calculate_equity_aware_position_size(100.0, 2.0, signal_strength=bad_sig)
        assert res["size"] == 0.0
        assert res["notional"] == 0.0

    for bad_px in (float("nan"), float("inf"), -10.0, 0.0, True, "bad", None):
        res = rm.calculate_equity_aware_position_size(bad_px, 2.0, signal_strength=1.0)
        assert res["size"] == 0.0
        assert res["skip_reason"] == "HALTED_OR_INVALID_EQUITY"

    res_inf_lev = rm.calculate_equity_aware_position_size(
        100.0,
        2.0,
        signal_strength=1.0,
        target_leverage=float("inf"),
        step_size=0.001,
    )
    assert res_inf_lev["size"] == 0.0
    assert res_inf_lev["skip_reason"] == "INVALID_SIZER_PARAMS"

    assert compute_hmm_posterior_throttle(float("nan"), min_scale=0.25) == 0.25
    assert compute_hmm_posterior_throttle(True, min_scale=0.25) == 0.25
    assert compute_hmm_posterior_throttle(0.5, min_scale=float("nan")) == 0.625


def test_p333_risk_manager_evaluate_order_bool_and_context_guards() -> None:
    rm = RiskManager(initial_capital=10000.0)
    base_ctx = {
        "data_source": "TEST",
        "data_timestamp": "2026-12-15T14:00:00Z",
        "max_stale_seconds": "invalid",
        "data_quality_passed": True,
        "reconciliation_fresh": True,
        "has_unknown_orders": False,
        "exchange_connected": True,
    }
    dec_bool_amt = rm.evaluate_order("BTC/USDT", "BUY", "LIMIT", True, 50000.0, context=base_ctx)
    assert not dec_bool_amt.allowed
    assert dec_bool_amt.action == DecisionAction.REJECT
    assert any("INVALID_QUANTITY" in r for r in dec_bool_amt.reasons)

    dec_bool_px = rm.evaluate_order("BTC/USDT", "BUY", "LIMIT", 0.1, True, context=base_ctx)
    assert not dec_bool_px.allowed
    assert any("INVALID_PRICE" in r for r in dec_bool_px.reasons)

    bad_exp_ctx = dict(base_ctx, total_exposure_notional="not_a_number", min_notional=True)
    dec_bad_ctx = rm.evaluate_order("BTC/USDT", "BUY", "LIMIT", 0.1, 50000.0, context=bad_exp_ctx)
    assert not dec_bad_ctx.allowed
    assert any("INVALID_EXPOSURE" in r for r in dec_bad_ctx.reasons)


def test_p333_regime_filter_non_df_and_nan_multiplier_fail_closed() -> None:
    rf = HierarchicalRegimeFilter()
    res_bad = rf.detect_regime([{"close": 100.0}])
    assert res_bad["regime"] == "HIGH_VOL_SHOCK"
    assert res_bad["sizing_multiplier"] == 0.0
    assert res_bad["atr_pct"] == 0.0

    short_df = pd.DataFrame({"close": [100.0] * 10, "high": [101.0] * 10, "low": [99.0] * 10})
    res_short = rf.detect_regime(short_df)
    assert res_short["regime"] == "CHOP_RANGE"
    assert "atr_pct" in res_short

    assert rf.filter_micro_signal(1, None) == 0
    assert rf.filter_micro_signal(1, {"allow_long": True, "sizing_multiplier": float("nan")}) == 0
    assert rf.filter_micro_signal(1, {"allow_long": True, "sizing_multiplier": True}) == 0
    assert rf.filter_micro_signal(1, {"allow_long": True, "sizing_multiplier": "bad"}) == 0
    assert rf.filter_micro_signal(1, {"allow_long": True, "sizing_multiplier": 0.5}) == 1
