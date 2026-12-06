"""P116 regression tests: Unified 5-track submission router + formula-aware 3-section descriptions."""
from __future__ import annotations

from worldquant_brain.consultant_rules import (
    build_formula_aware_description,
    classify_alpha_submission_track,
)


def test_p116_combined_power_pool_does_not_route_as_pure() -> None:
    expr = "Ts_target_tvr_decay(ts_decay_linear(group_rank(ts_zscore(ts_delta(common_stock_shares_outstanding_count / cap, 2), 20), subindustry), 5), lambda_min=0, lambda_max=1, target_tvr=0.18)"
    res = classify_alpha_submission_track(
        expr,
        sharpe=1.61,
        fitness=1.01,
        turnover=0.1941,
        margin=0.000784,
        region="USA",
        delay=1,
        power_pool_correlation=0.22,
    )
    assert res["track"] == "POWER_POOL_COMBINED"
    assert res["power_pool_scope"] == "COMBINED"
    assert res["is_power_pool_verify"] is False
    assert res["tags"] == ["PowerPoolSelected"]


def test_p116_pure_power_pool_route_for_low_fitness_low_sharpe() -> None:
    expr = "Group_rank(ts_rank(anl4_afv4_eps_high / cap, 60), industry) * group_rank(ts_rank(anl4_afv4_eps_high / cap, 120), industry)"
    res = classify_alpha_submission_track(
        expr,
        sharpe=1.22,
        fitness=0.68,
        turnover=0.45,
        margin=0.0006,
        region="USA",
        delay=1,
        power_pool_correlation=0.35,
    )
    assert res["track"] == "POWER_POOL_PURE"
    assert res["power_pool_scope"] == "PURE"
    assert res["is_power_pool_verify"] is True
    assert res["tags"] == ["PowerPoolSelected"]


def test_p116_formula_aware_description_contains_exact_fields_and_headers() -> None:
    expr = "Group_rank(ts_rank(anl4_afv4_eps_high / cap, 60), industry) * group_rank(ts_rank(anl4_afv4_eps_high / cap, 120), industry)"
    desc = build_formula_aware_description(expr, region="USA", delay=1, track="POWER_POOL_COMBINED")
    assert desc.startswith("Idea: ")
    assert "\n\nRationale for data used: " in desc
    assert "\n\nRationale for operators used: " in desc
    assert "anl4_afv4_eps_high" in desc
    assert "cap" in desc
    assert "industry" in desc
    assert "ts_rank" in desc
    assert "group_rank" in desc
    assert len(desc) >= 200


def test_p116_superalpha_track() -> None:
    res = classify_alpha_submission_track("rank(close)", sharpe=2.1, fitness=1.4, turnover=0.15, alpha_type="SUPER")
    assert res["track"] == "SUPER"
    assert res["submission_type"] == "SUPER"
