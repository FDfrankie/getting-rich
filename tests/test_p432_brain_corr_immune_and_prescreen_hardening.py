"""Real-object unit tests for P432 BRAIN CorrImmune and PreScreen hardening."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from worldquant_brain.corr_immune import (
    CorrImmuneTracker,
    core_signal_signature,
    strip_cosmetic_wrappers,
)
from worldquant_brain.throughput_and_prescreen import (
    FATAL_CHECK_CODES,
    FeedbackCircuitBreaker,
    PreFlightAlphaScreener,
)


def test_cosmetic_wrappers_normalize_backfill_and_sigmoid() -> None:
    e1 = "rank(ts_backfill(fnd90_roe, 60))"
    e2 = "sigmoid(pasteurize(ts_scale(fnd90_roe, 20)))"
    assert strip_cosmetic_wrappers(e1) == "fnd90_roe"
    assert strip_cosmetic_wrappers(e2) == "fnd90_roe"
    assert core_signal_signature(e1) == core_signal_signature(e2)


def test_corr_immune_blocks_repeat_failed_neut_and_exhausted_field() -> None:
    tracker = CorrImmuneTracker()
    expr = "vector_neut(rank(fnd90_roe), rank(returns))"
    csig = core_signal_signature(expr)
    tracker.corr_fail_counts[("IND", csig)] = 2
    tracker.tried_corr_neuts[("IND", csig)] = {"REVERSION_AND_MOMENTUM"}
    blocked, reason = tracker.should_block_candidate(
        "IND",
        expr,
        is_rescue=True,
        neutralization="REVERSION_AND_MOMENTUM",
    )
    assert blocked is True
    assert "REPEAT_FAILED_CORR_NEUT" in reason

    tracker2 = CorrImmuneTracker()
    tracker2.field_corr_fails[("IND", "fnd90_roe")] = 6
    b2, r2 = tracker2.should_block_candidate(
        "IND",
        "rank(fnd90_roe)",
        is_rescue=True,
        neutralization="MARKET",
    )
    assert b2 is True
    assert "FIELD_CORR_EXHAUSTED" in r2 or "OVER_CORRELATED_FIELD" in r2


def test_feedback_circuit_breaker_includes_ladder_sharpe_and_tighter_corr_cap() -> None:
    assert "IS_LADDER_SHARPE" in FATAL_CHECK_CODES
    with tempfile.TemporaryDirectory() as td:
        fb_path = Path(td) / "failed_checks_feedback.json"
        failures = [
            {"region": "IND", "dataset_id": "fundamental90", "failed_codes": ["PROD_CORRELATION"]}
            for _ in range(5)
        ] + [
            {"region": "USA", "dataset_id": "pv1", "failed_codes": ["IS_LADDER_SHARPE"]}
            for _ in range(3)
        ]
        fb_path.write_text(json.dumps({"recent_failures": failures}), encoding="utf-8")
        cb = FeedbackCircuitBreaker(fb_path)
        assert cb.corr_block_threshold == 5
        ind_blocked, ind_reason = cb.is_blocked("IND", "fundamental90")
        assert ind_blocked is True
        assert "corr_congestion=5" in ind_reason
        usa_blocked, usa_reason = cb.is_blocked("USA", "pv1")
        assert usa_blocked is True
        assert "IS_LADDER_SHARPE" in usa_reason


def test_preflight_screener_rejects_zero_window_and_no_fields() -> None:
    ok_zero, reason_zero, _ = PreFlightAlphaScreener.check_expression("ts_mean(close, 0)")
    assert ok_zero is False
    assert reason_zero == "ZERO_LOOKBACK_WINDOW"

    ok_nf, reason_nf, _ = PreFlightAlphaScreener.check_expression("rank(1.0 + 2.0)")
    assert ok_nf is False
    assert reason_nf == "NO_DATA_FIELDS"

    ok_good, reason_good, meta = PreFlightAlphaScreener.check_expression("rank(ts_mean(close, 20))")
    assert ok_good is True
    assert reason_good == "OK"
    assert meta["fields"] == 1


def run_all() -> None:
    test_cosmetic_wrappers_normalize_backfill_and_sigmoid()
    test_corr_immune_blocks_repeat_failed_neut_and_exhausted_field()
    test_feedback_circuit_breaker_includes_ladder_sharpe_and_tighter_corr_cap()
    test_preflight_screener_rejects_zero_window_and_no_fields()
