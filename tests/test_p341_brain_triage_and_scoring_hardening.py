from __future__ import annotations

import math
from pathlib import Path

from worldquant_brain.failed_checks_exporter import _extract_check_codes
from worldquant_brain.improvement_priority import (
    AlphaDisposition,
    PriorityScoreInputs,
    PriorityTier,
    compute_improvement_priority_score,
    evaluate_improvement_priority,
)
from worldquant_brain.iqc_scoring import IQCScoringPolicy, compute_official_fitness


def test_p341_failed_checks_no_self_corr_double_count() -> None:
    codes = _extract_check_codes("FAILED_CHECKS", "IS_CHECK=SELF_CORRELATION=0.78")
    assert "SELF_CORRELATION" in codes
    assert "PROD_CORRELATION" not in codes

    codes_margin = _extract_check_codes("FAILED_CHECKS", "MARGIN_CHECK_OK | LOW_SHARPE")
    assert "LOW_SHARPE" in codes_margin
    assert "LOW_MARGIN" not in codes_margin


def test_p341_improvement_priority_finite_and_budget_guards() -> None:
    score, ypm = compute_improvement_priority_score(
        PriorityScoreInputs(expected_minutes=float("nan"), domain_novelty=0.6)
    )
    assert math.isfinite(score)
    assert math.isfinite(ypm)

    plan = evaluate_improvement_priority(
        {
            "brain_alpha_id": "abc123",
            "metrics_source": " worldquant_brain ",
            "official_simulation_id": "sim_1",
            "sharpe": 1.45,
            "fitness": 1.15,
            "turnover": 0.20,
            "returns": 0.12,
            "margin": 0.002,
            "self_correlation": 0.60,
            "novelty": 0.30,
            "volatility": float("nan"),
            "coverage": "bad_val",
        },
        repairs_used=2,
    )
    assert plan.priority == PriorityTier.P2
    assert plan.disposition == AlphaDisposition.CORRELATION_REPAIR
    assert plan.remaining_budget == 0
    assert plan.allow_simulation_queue is False


def test_p341_iqc_scoring_delay_and_fitness_guards() -> None:
    pol_none = IQCScoringPolicy.for_delay(None)
    assert pol_none.minimum_sharpe == 1.25
    pol_zero = IQCScoringPolicy.for_delay(0)
    assert pol_zero.minimum_sharpe == 2.0

    assert compute_official_fitness(float("nan"), 0.1, 0.2) == 0.0
    assert compute_official_fitness(1.5, None, 0.2) == 0.0
    fit = compute_official_fitness(2.0, 0.08, 0.20)
    assert math.isfinite(fit) and fit > 0.0


def test_p341_target_files_exist() -> None:
    root = Path(__file__).resolve().parent.parent
    assert (root / "worldquant_brain" / "failed_checks_exporter.py").is_file()
    assert (root / "worldquant_brain" / "improvement_priority.py").is_file()
    assert (root / "worldquant_brain" / "iqc_scoring.py").is_file()
