from __future__ import annotations

import json
from pathlib import Path

from worldquant_brain.throughput_and_prescreen import (
    CORR_CONGESTION_CODES,
    DailySimBudgetPacer,
    FeedbackCircuitBreaker,
    PreFlightAlphaScreener,
)


def test_corr_congestion_soft_penalty_and_block(tmp_path: Path) -> None:
    fb = tmp_path / "failed_checks_feedback.json"
    recs = [
        {"region": "USA", "dataset_id": "pv1", "failed_codes": ["PROD_CORRELATION"]}
        for _ in range(3)
    ]
    fb.write_text(json.dumps({"recent_failures": recs}), encoding="utf-8")

    cb = FeedbackCircuitBreaker(fb, ttl_seconds=10.0, corr_block_threshold=5)
    blocked, reason = cb.is_blocked("USA", "pv1")
    assert not blocked
    assert reason == ""
    mult = cb.penalty_multiplier("USA", "pv1")
    assert 0.25 <= mult < 1.0

    recs.extend(
        {"region": "USA", "dataset_id": "pv1", "failed_codes": ["SELF_CORRELATION"]}
        for _ in range(2)
    )
    fb.write_text(json.dumps({"recent_failures": recs}), encoding="utf-8")
    cb.refresh(force=True)
    blocked2, reason2 = cb.is_blocked("USA", "pv1")
    assert blocked2
    assert "corr_congestion=5" in reason2
    assert cb.penalty_multiplier("USA", "pv1") == 0.05
    assert "PROD_CORRELATION" in CORR_CONGESTION_CODES


def test_preflight_rejects_literal_inf() -> None:
    ok, code, _ = PreFlightAlphaScreener.check_expression("rank(close / inf)")
    assert not ok
    assert code == "LITERAL_INF_FORBIDDEN"


def test_pacer_safe_int_arg_guards_bad_inputs() -> None:
    pacer = DailySimBudgetPacer(
        target_rate_24h=float("nan"),
        active_daily_cap=True,
        burst_allowance="bad",
    )
    assert pacer.target_rate_24h == 28800
    assert pacer.active_daily_cap == 18000
    assert pacer.burst_allowance == 500
