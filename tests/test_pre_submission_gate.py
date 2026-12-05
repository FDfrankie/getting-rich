"""Unit tests for P94 official WorldQuant BRAIN Consultant pre-submission cutoffs."""
from __future__ import annotations

from worldquant_brain.pre_submission_gate import (
    ATOM_CUTOFFS,
    OFFICIAL_SUBMISSION_CUTOFFS,
    POWER_POOL_CUTOFFS,
    SUPERALPHA_LIMITS,
    evaluate_atom_submission,
    evaluate_power_pool_submission,
    evaluate_pre_submission,
    evaluate_superalpha_submission,
    guarded_submit,
)


def _base_record(**overrides):
    rec = {
        "brain_alpha_id": "A_P94_TEST",
        "official_simulation_id": "SIM_P94_TEST",
        "metrics_source": "WORLDQUANT_BRAIN",
        "region": "USA",
        "delay": 1,
        "sharpe": 1.75,
        "fitness": 1.15,
        "turnover": 0.18,
        "self_correlation": 0.25,
        "production_correlation": 0.30,
        "max_instrument_weight": 0.05,
        "is_checks_passed": True,
    }
    rec.update(overrides)
    return rec


def test_non_chn_d1_and_d0_strict_cutoffs_and_usa_os_weight(monkeypatch) -> None:
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    # D1 requires strictly > 1.58 Sharpe and > 1.00 Fitness
    assert evaluate_pre_submission(_base_record(sharpe=1.58, fitness=1.10)).eligible is False
    assert evaluate_pre_submission(_base_record(sharpe=1.59, fitness=1.00)).eligible is False
    assert evaluate_pre_submission(_base_record(sharpe=1.59, fitness=1.01)).eligible is True

    # USA OS max instrument weight must be < 8%
    res_os = evaluate_pre_submission(_base_record(os_max_instrument_weight=0.08))
    assert res_os.eligible is False
    assert "USA_OS_MAX_WEIGHT_NOT_PASSED" in res_os.reasons

    # D0 requires strictly > 2.69 Sharpe and > 1.50 Fitness
    assert evaluate_pre_submission(_base_record(delay=0, sharpe=2.69, fitness=1.60)).eligible is False
    assert evaluate_pre_submission(_base_record(delay=0, sharpe=2.70, fitness=1.50)).eligible is False
    assert evaluate_pre_submission(_base_record(delay=0, sharpe=2.70, fitness=1.51)).eligible is True


def test_10pct_sharpe_override_for_regular_vs_strict_power_pool(monkeypatch) -> None:
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    # Regular alpha with self_correlation >= 0.70 passes with >= 1.10x correlated Sharpe
    res_override = evaluate_pre_submission(
        _base_record(self_correlation=0.75, sharpe=2.20, correlated_alpha_sharpe=1.95)
    )
    assert res_override.eligible is True

    res_no_override = evaluate_pre_submission(
        _base_record(self_correlation=0.75, sharpe=2.05, correlated_alpha_sharpe=1.95)
    )
    assert res_no_override.eligible is False
    assert "SELF_CORRELATION_NOT_PASSED" in res_no_override.reasons

    # Power Pool never allows >= 0.50 self-correlation override
    res_pp = evaluate_pre_submission(
        _base_record(
            is_power_pool=True,
            self_correlation=0.50,
            sharpe=3.00,
            correlated_alpha_sharpe=1.50,
        )
    )
    assert res_pp.eligible is False
    assert "SELF_CORRELATION_NOT_PASSED" in res_pp.reasons


def test_chn_d1_d0_glb_and_asi_cutoffs(monkeypatch) -> None:
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    assert OFFICIAL_SUBMISSION_CUTOFFS["chn_d1"]["sharpe_ge"] == 2.08
    assert OFFICIAL_SUBMISSION_CUTOFFS["chn_d0"]["sharpe_ge"] == 3.50

    # CHN D1: Sharpe >= 2.08, Returns >= 8%, Fitness >= 1.0, Robust retention >= 40%
    assert (
        evaluate_pre_submission(
            _base_record(region="CHN", delay=1, sharpe=2.08, returns=0.08, fitness=1.00, robust_retention=0.40)
        ).eligible
        is True
    )
    res_chn_fail = evaluate_pre_submission(
        _base_record(region="CHN", delay=1, sharpe=2.08, returns=0.07, fitness=1.00, robust_retention=0.35)
    )
    assert res_chn_fail.eligible is False
    assert "RETURNS_NOT_PASSED" in res_chn_fail.reasons
    assert "ROBUST_RETENTION_NOT_PASSED" in res_chn_fail.reasons

    # CHN D0: Sharpe >= 3.50, Returns >= 12%, Fitness >= 1.50
    assert (
        evaluate_pre_submission(
            _base_record(region="CHN", delay=0, sharpe=3.50, returns=0.12, fitness=1.50)
        ).eligible
        is True
    )

    # GLB requires AMER/APAC/EMEA >= 1.0 when present
    res_glb = evaluate_pre_submission(
        _base_record(region="GLB", subregion_sharpes={"AMER": 1.2, "APAC": 0.95, "EMEA": 1.1})
    )
    assert res_glb.eligible is False
    assert "GLB_SUBREGION_SHARPE_NOT_PASSED" in res_glb.reasons

    # ASI requires robust retention >= 90% and Japan robust Sharpe >= 1.0
    assert (
        evaluate_pre_submission(
            _base_record(region="ASI", robust_retention=0.90, japan_robust_sharpe=1.00)
        ).eligible
        is True
    )
    res_asi_fail = evaluate_pre_submission(
        _base_record(region="ASI", robust_retention=0.85, japan_robust_sharpe=0.95)
    )
    assert "ROBUST_RETENTION_NOT_PASSED" in res_asi_fail.reasons
    assert "ASI_JAPAN_ROBUST_SHARPE_NOT_PASSED" in res_asi_fail.reasons


def test_atom_power_pool_superalpha_and_frozen_guard(monkeypatch) -> None:
    assert ATOM_CUTOFFS["skips_is_ladder"] is True
    # ATOM D1 normal TO (>= 30%) requires 2.38; low TO (< 30%) gets 0.85x = 2.023
    atom_low_to = evaluate_atom_submission(
        {"delay": 1, "turnover": 0.20, "last_2y_sharpe": 2.05, "datasets": ["fundamental6"], "expression": "rank(assets)"}
    )
    assert atom_low_to["eligible"] is True
    assert atom_low_to["skips_is_ladder"] is True

    # inst_pnl/convert implicitly pull pv1 -> non-pv1 + inst_pnl fails
    atom_pv1_mix = evaluate_atom_submission(
        {
            "delay": 0,
            "turnover": 0.40,
            "last_2y_sharpe": 4.00,
            "datasets": ["fundamental6"],
            "expression": "inst_pnl(rank(assets))",
        }
    )
    assert atom_pv1_mix["eligible"] is False
    assert "ATOM_MIXED_WITH_PV1" in atom_pv1_mix["reasons"]

    # Power Pool requires description >= 100 chars, <= 8 ops, <= 3 fields, corr < 0.50
    long_desc = "Economic intuition: cross-sectional rank of fundamental value signal normalized within industry groups."
    assert len(long_desc) >= POWER_POOL_CUTOFFS["min_description_chars"]
    pp_ok = evaluate_power_pool_submission(
        {
            "sharpe": 1.10,
            "self_correlation": 0.40,
            "expression": "group_neutralize(rank(ts_mean(f1, 10)), industry)",
            "description": long_desc,
        }
    )
    assert pp_ok["eligible"] is True
    pp_short_desc = evaluate_power_pool_submission(
        {"sharpe": 1.10, "self_correlation": 0.40, "expression": "rank(f1)", "description": "too short"}
    )
    assert "POWER_POOL_DESCRIPTION_TOO_SHORT" in pp_short_desc["reasons"]

    # SuperAlpha limits: 2%-40% TO, >= 10 selections, <= 8000 ops, daily cap = 1
    assert SUPERALPHA_LIMITS["daily_cap"] == 1
    sa_ok = evaluate_superalpha_submission(
        {"turnover": 0.15, "selection_limit": 10, "total_ops": 1200, "daily_cap": 1, "daily_submissions_used": 0}
    )
    assert sa_ok["eligible"] is True
    sa_bad = evaluate_superalpha_submission(
        {"turnover": 0.45, "selection_limit": 8, "total_ops": 8500, "daily_cap": 1, "daily_submissions_used": 1}
    )
    assert "SUPERALPHA_TURNOVER_NOT_PASSED" in sa_bad["reasons"]
    assert "SUPERALPHA_SELECTION_LIMIT_NOT_PASSED" in sa_bad["reasons"]
    assert "SUPERALPHA_TOTAL_OPS_EXCEEDED" in sa_bad["reasons"]
    assert "SUPERALPHA_DAILY_CAP_EXCEEDED" in sa_bad["reasons"]

    # Hard SUBMISSION_FROZEN guard when BRAIN_AUTO_SUBMIT_ENABLED != true
    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "false")
    frozen = guarded_submit(_base_record(), lambda r: {"success": True})
    assert frozen["success"] is False
    assert frozen["status"] == "SUBMISSION_FROZEN"
