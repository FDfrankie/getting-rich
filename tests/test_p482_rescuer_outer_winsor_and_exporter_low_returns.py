from __future__ import annotations

from worldquant_brain.failed_checks_exporter import REMEDIATION_HINTS, _extract_check_codes
from worldquant_brain.near_miss_rescuer import build_near_miss_rescue_mutations


def test_corr_breaker_vneut_and_tsreg_wrap_outer_winsorize_rank() -> None:
    expr = "ts_decay_linear(group_neutralize(rank(fnd109_quantitative_target_score), subindustry), 6)"
    muts = build_near_miss_rescue_mutations(
        expr,
        sharpe=3.94,
        fitness=7.34,
        turnover=0.16,
        fail_reason="FAILED_CORR;PROD_CORRELATION=0.81;LOW_DURATION=26",
        region="JPN",
        current_neutralization="SUBINDUSTRY",
    )
    by_strat = {m["strategy"]: m for m in muts}

    assert "corr_breaker_vneut" in by_strat
    vneut_expr = by_strat["corr_breaker_vneut"]["expression"]
    assert vneut_expr.startswith("winsorize(zscore(vector_neut(")
    assert vneut_expr.endswith(", std=3.0)")
    assert by_strat["corr_breaker_vneut"]["truncation"] == 0.04

    assert "corr_tsreg_5d_decay6" in by_strat
    tsreg_expr = by_strat["corr_tsreg_5d_decay6"]["expression"]
    assert tsreg_expr.startswith("winsorize(rank(ts_decay_linear(ts_regression(")
    assert tsreg_expr.endswith(", std=3.0)")

    assert "low_duration_decay12" in by_strat
    ld_expr = by_strat["low_duration_decay12"]["expression"]
    assert not ld_expr.startswith("ts_decay_linear(winsorize(rank((ts_decay_linear(")
    assert by_strat["low_duration_decay12"]["decay"] == 12


def test_failed_checks_exporter_parses_low_returns_and_excludes_locked_regions() -> None:
    codes = _extract_check_codes(
        "FAILED_CHECKS",
        "LOW_RETURNS=FAIL (value=0.049); IS_LADDER_SHARPE=FAIL (value=0.0); LOW_DURATION=FAIL (value=84)",
    )
    assert "LOW_RETURNS" in codes
    assert "IS_LADDER_SHARPE" in codes
    assert "LOW_DURATION" in codes
    assert "LOW_RETURNS" in REMEDIATION_HINTS

    prod_hint = REMEDIATION_HINTS["PROD_CORRELATION"]
    for locked in ("KOR", "TWN", "HKG"):
        assert locked not in prod_hint
    assert "GLB" in prod_hint and "JPN" in prod_hint
