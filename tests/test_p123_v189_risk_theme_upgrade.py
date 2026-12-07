"""P123 tests: v187-v189 2X Risk-Handled Neutralization, Multi-Sigmoid Scoring, Time-Horizon Pairing."""
from __future__ import annotations

from worldquant_brain.consultant_rules import (
    recommend_risk_handled_neutralization,
    score_multi_sigmoid_alpha,
)
from worldquant_brain.two_stage_funnel import (
    generate_time_horizon_field_pairs,
    wrap_after_cost_coverage_hygiene,
)


def test_p123_risk_handled_2x_and_decorr_routing() -> None:
    assert recommend_risk_handled_neutralization("GLB") == "FAST"
    assert recommend_risk_handled_neutralization("ASI") == "CROWDING"
    assert recommend_risk_handled_neutralization("USA", for_decorrelation=True) == "SLOW_AND_FAST"
    assert recommend_risk_handled_neutralization("EUR", thin_margin=True) == "CROWDING"


def test_p123_multi_sigmoid_parsimony_scoring() -> None:
    s_clean = score_multi_sigmoid_alpha(sharpe=2.3, fitness=2.1, turnover=0.14, operator_count=3)
    s_bloat = score_multi_sigmoid_alpha(sharpe=2.3, fitness=2.1, turnover=0.14, operator_count=9)
    s_weak = score_multi_sigmoid_alpha(sharpe=0.7, fitness=0.5, turnover=0.45, operator_count=4)
    assert 0.0 <= s_weak < s_bloat < s_clean <= 1.0


def test_p123_time_horizon_field_pairing_and_backfill() -> None:
    fields = ["anl14_eps_fp1", "anl14_eps_fp2", "anl14_eps_fy1", "anl14_eps_fy2", "anl14_buy_rating"]
    pairs = generate_time_horizon_field_pairs(fields)
    assert ("anl14_eps_fp1", "anl14_eps_fp2") in pairs
    assert ("anl14_eps_fy1", "anl14_eps_fy2") in pairs
    assert all("buy" not in p[0] and "buy" not in p[1] for p in pairs)
    assert wrap_after_cost_coverage_hygiene("fnd6_ebit", data_kind="fundamental") == "ts_backfill(fnd6_ebit, 65)"
    assert wrap_after_cost_coverage_hygiene("snt_score", data_kind="sentiment") == "ts_backfill(snt_score, 10)"
