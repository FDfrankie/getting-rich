from __future__ import annotations

import json
from pathlib import Path

from worldquant_brain.throughput_and_prescreen import (
    FeedbackCircuitBreaker,
    _infer_datasets_from_expression,
    _is_synthetic_dataset_label,
)


def test_infer_datasets_from_expression_maps_short_prefixes() -> None:
    expr = "vector_neut(ts_zscore(ts_backfill(fnd109_quantitative_target_score, 60), 20), rank(anl14_eps_mean))"
    assert _infer_datasets_from_expression(expr) == ["fundamental109", "analyst14"]
    assert _is_synthetic_dataset_label("near_miss_rescue_corr_breaker_vneut") is True
    assert _is_synthetic_dataset_label("ai_tuned_pool") is True
    assert _is_synthetic_dataset_label("fundamental109") is False


def test_circuit_breaker_quarantines_inferred_dataset_behind_synthetic_rescue_label(tmp_path: Path) -> None:
    fb_path = tmp_path / "failed_checks_feedback.json"
    fb_path.write_text(
        json.dumps(
            {
                "recent_failures": [
                    {
                        "region": "JPN",
                        "dataset_id": "near_miss_rescue_corr_breaker_vneut",
                        "expression": "vector_neut(ts_backfill(fnd109_quantitative_target_score, 60), rank(returns))",
                        "failed_codes": ["LOW_DURATION", "CONCENTRATED_WEIGHT"],
                    },
                    {
                        "region": "JPN",
                        "dataset_id": "near_miss_rescue_corr_breaker_vneut",
                        "expression": "ts_decay_linear(fnd109_quantitative_target_score, 6)",
                        "failed_codes": ["LOW_DURATION", "IS_LADDER_SHARPE"],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    breaker = FeedbackCircuitBreaker(feedback_path=fb_path, instant_block_threshold=2)
    blocked, reason = breaker.is_blocked("JPN", "fundamental109")
    assert blocked is True
    assert "LOW_DURATION" in reason
    assert breaker.penalty_multiplier("JPN", "fundamental109") == 0.05
    blocked_fake, _ = breaker.is_blocked("JPN", "near_miss_rescue_corr_breaker_vneut")
    assert blocked_fake is False
    assert breaker.penalty_multiplier("JPN", "near_miss_rescue_corr_breaker_vneut") == 1.0
