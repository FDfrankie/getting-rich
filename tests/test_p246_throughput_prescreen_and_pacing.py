"""Unit tests for P246 Throughput, Pre-Screen & Daily Sim Budget Pacing."""
from __future__ import annotations

import json
from pathlib import Path

from worldquant_brain.throughput_and_prescreen import (
    DailySimBudgetPacer,
    FeedbackCircuitBreaker,
    PreFlightAlphaScreener,
)


def test_feedback_circuit_breaker_blocks_toxic_families(tmp_path: Path) -> None:
    fb_path = tmp_path / "failed_checks_feedback.json"
    fb_path.write_text(
        json.dumps(
            {
                "schema_version": "1.1",
                "recent_failures": [
                    {"region": "ASI", "dataset_id": "mdl68_ram", "failure_codes": ["LOW_ASI_JPN_SHARPE"]},
                    {"region": "ASI", "dataset_id": "mdl68_ram", "failure_codes": ["LOW_ASI_JPN_SHARPE"]},
                    {"region": "EUR", "dataset_id": "fnd17", "failure_codes": ["LOW_SUB_UNIVERSE_SHARPE"]},
                    {"region": "EUR", "dataset_id": "fnd17", "failure_codes": ["LOW_SUB_UNIVERSE_SHARPE"]},
                    {"region": "EUR", "dataset_id": "fnd17", "failure_codes": ["LOW_2Y_SHARPE"]},
                    {"region": "JPN", "dataset_id": "fundamental109", "failure_codes": ["LOW_DURATION", "LOW_2Y_SHARPE"]},
                    {"region": "JPN", "dataset_id": "fundamental109", "failure_codes": ["LOW_DURATION"]},
                    {"region": "GLB", "dataset_id": "fundamental6", "failure_codes": ["CONCENTRATED_WEIGHT"]},
                ],
            }
        ),
        encoding="utf-8",
    )
    cb = FeedbackCircuitBreaker(fb_path, ttl_seconds=10.0)
    assert cb.is_blocked("ASI", "mdl68_ram")[0] is True
    assert cb.is_blocked("EUR", "fnd17")[0] is True
    assert cb.is_blocked("JPN", "fundamental109")[0] is True
    assert cb.is_blocked("ASI", "mdl68_ram_x_analyst4")[0] is True
    assert cb.is_blocked("GLB", "fundamental6")[0] is False
    assert cb.penalty_multiplier("GLB", "fundamental6") < 1.0


def test_preflight_alpha_screener_catches_nesting_and_power_pool() -> None:
    ok_pp, _, meta_pp = PreFlightAlphaScreener.check_expression(
        "group_rank(ts_zscore(fnd6_ebitda / cap, 60), industry)",
        require_power_pool=True,
    )
    assert ok_pp is True
    assert meta_pp["power_pool_ready"] is True

    bad_nest, reason_nest, _ = PreFlightAlphaScreener.check_expression(
        "ts_target_tvr_decay(ts_target_tvr_decay(rank(close), lambda_min=0, lambda_max=1, target_tvr=0.15), lambda_min=0, lambda_max=1, target_tvr=0.15)"
    )
    assert bad_nest is False
    assert reason_nest == "NESTED_TS_TARGET_TVR_DECAY"

    assert PreFlightAlphaScreener.has_fatal_quick_check(["LOW_SUB_UNIVERSE_SHARPE"]) is True
    assert PreFlightAlphaScreener.has_fatal_quick_check(["HIGH_TURNOVER"]) is False


def test_daily_sim_budget_pacer_8000_rate_and_5000_active_cap() -> None:
    pacer = DailySimBudgetPacer(target_rate_24h=8000, active_daily_cap=5000, burst_allowance=100)
    d0 = pacer.evaluate(est_date="2026-12-12", daily_sims_done=0, now_mono=1000.0)
    assert d0["allow_stage1"] is True
    assert d0["sleep_sec"] == 0.0

    # Ahead of 333/hr pace after 1 hour (600 sims > 333 + 100)
    d_fast = pacer.evaluate(est_date="2026-12-12", daily_sims_done=600, now_mono=4600.0)
    assert d_fast["allow_stage1"] is True
    assert d_fast["sleep_sec"] > 0.0

    # At 5,000 active cap: blind Stage-1 pauses, but high-priority rescues still bypass
    d_cap = pacer.evaluate(est_date="2026-12-12", daily_sims_done=5000, is_high_priority=False, now_mono=50000.0)
    assert d_cap["allow_stage1"] is False
    d_rescue = pacer.evaluate(est_date="2026-12-12", daily_sims_done=5000, is_high_priority=True, now_mono=50000.0)
    assert d_rescue["allow_stage1"] is True
