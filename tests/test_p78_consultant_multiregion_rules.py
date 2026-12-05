"""P78 unit tests for Official Consultant Multi-Region Rules, Value Factor gates, and backwards compatibility."""
from __future__ import annotations

import os
from worldquant_brain.consultant_rules import (
    CONSULTANT_PAYOUT_LIMITS,
    CONSULTANT_REGION_PROFILES,
    CONSULTANT_VALUE_FACTOR_THRESHOLDS,
    count_expression_operators,
    evaluate_consultant_alpha_quality,
    get_region_profile,
    parse_enabled_regions,
    pick_pyramid_region_universe,
    sanitize_regional_sim_settings,
)
from worldquant_brain.multi_sim_client import bronze_max_concurrent_sims, sanitize_sim_settings
from worldquant_brain.alpha_yield_booster import REGION_UNIVERSE_POOL, pick_low_crowding_region_settings
from worldquant_brain.pre_submission_gate import consultant_submission_policy, evaluate_pre_submission


def test_all_11_consultant_regions_registered():
    from worldquant_brain.consultant_rules import GRAND_MASTER_REGION_PROFILES

    expected_gold = {"USA", "GLB", "EUR", "ASI", "JPN", "CHN", "AMR", "IND", "DEU", "GBR"}
    assert expected_gold.issubset(set(CONSULTANT_REGION_PROFILES.keys()))
    assert {"KOR", "TWN", "HKG"} == set(GRAND_MASTER_REGION_PROFILES.keys())
    assert CONSULTANT_PAYOUT_LIMITS["regular_per_day"] == 4
    assert CONSULTANT_PAYOUT_LIMITS["d0_per_month"] == 5
    assert CONSULTANT_PAYOUT_LIMITS["max_concurrent_sims"] == 8


def test_kor_twn_hkg_mandatory_max_trade_on():
    for reg in ("KOR", "TWN", "HKG"):
        sett = sanitize_regional_sim_settings({"region": reg, "maxTrade": "OFF"}, consultant_mode=True)
        assert sett["region"] == reg
        assert sett["maxTrade"] == "ON"


def test_ind_universe_and_turnover_cap():
    prof = get_region_profile("IND")
    assert prof.default_universe == "TOP500"
    assert prof.max_turnover == 0.40
    sett = sanitize_regional_sim_settings({"region": "IND", "universe": "TOP3000"}, consultant_mode=True)
    assert sett["universe"] == "TOP500"
    pol = consultant_submission_policy("IND")
    assert pol.maximum_turnover == 0.70
    assert pol.minimum_margin_bps == 0.0


def test_bronze_mode_forces_usa_and_3_concurrency(monkeypatch):
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "false")
    sett = sanitize_sim_settings({"region": "GLB", "universe": "MINVOL1M", "neutralization": "SLOW_AND_FAST"})
    assert sett["region"] == "USA"
    assert sett["universe"] == "TOP3000"
    assert sett["neutralization"] == "SUBINDUSTRY"
    assert bronze_max_concurrent_sims() == 3


def test_consultant_mode_unlocks_multiregion_quick_and_8_concurrency(monkeypatch):
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.delenv("BRAIN_MAX_CONCURRENT_SIMS", raising=False)
    assert bronze_max_concurrent_sims() == 8
    sett = sanitize_regional_sim_settings(
        {"region": "GLB", "universe": "MINVOL1M", "neutralization": "COUNTRY"},
        consultant_mode=True,
        quick_mode=True,
    )
    assert sett["region"] == "GLB"
    assert sett["universe"] == "MINVOL1M"
    assert sett["simulationMode"] == "QUICK"
    assert sett["visualization"] is False


def test_evaluate_consultant_alpha_quality_value_factor_and_genius():
    good = {
        "region": "USA",
        "delay": 1,
        "sharpe": 2.15,
        "fitness": 1.65,
        "turnover": 0.16,
        "margin": 0.0012,
        "sub_universe_sharpe": 1.72,
        "expression": "group_rank(ts_scale(ts_backfill(anl4_afv4_eps_mean, 5) / cap, 120), subindustry)",
    }
    res = evaluate_consultant_alpha_quality(good)
    assert res["passed_value_factor"] is True
    assert res["operator_count"] == 3
    assert res["genius_simplicity_tier"] == "CONSULTANT_CLEAN"

    bad_kor = {
        "region": "KOR",
        "delay": 1,
        "sharpe": 1.80,
        "fitness": 1.25,
        "turnover": 0.35,
        "margin": 0.0003,
        "settings": {"maxTrade": "OFF"},
        "expression": "rank(close)",
    }
    res_bad = evaluate_consultant_alpha_quality(bad_kor)
    assert res_bad["passed_value_factor"] is False
    assert any("TURNOVER" in r for r in res_bad["reasons"])
    assert any("MARGIN" in r for r in res_bad["reasons"])
    assert any("MAX_TRADE_ON" in r for r in res_bad["reasons"])


def test_consultant_pre_submission_gate_enforces_margin_and_turnover():
    from worldquant_brain.pre_submission_gate import SubmissionGatePolicy

    pol = consultant_submission_policy("USA", delay=1)
    base = {
        "brain_alpha_id": "RReoNlgn",
        "official_simulation_id": "SIM_1",
        "metrics_source": "WORLDQUANT_BRAIN",
        "is_check_status": "PASS",
        "sharpe": 2.20,
        "fitness": 1.80,
        "turnover": 0.15,
        "margin": 0.0010,
        "self_correlation": 0.35,
        "max_instrument_weight": 0.05,
        "delay": 1,
    }
    assert evaluate_pre_submission(base, policy=pol).eligible is True
    vf_pol = SubmissionGatePolicy(
        minimum_sharpe=pol.minimum_sharpe,
        minimum_fitness=pol.minimum_fitness,
        minimum_turnover=pol.minimum_turnover,
        maximum_turnover=0.30,
        minimum_margin_bps=5.0,
        maximum_self_correlation=pol.maximum_self_correlation,
    )
    low_margin = dict(base, margin=0.0002)
    r_low = evaluate_pre_submission(low_margin, policy=vf_pol)
    assert r_low.eligible is False
    assert "MARGIN_BELOW_VALUE_FACTOR_FLOOR" in r_low.reasons


def test_multi_region_picker_and_pool(monkeypatch):
    assert len(REGION_UNIVERSE_POOL) >= 15
    monkeypatch.setenv("BRAIN_ENABLE_MULTI_REGION", "true")
    monkeypatch.setenv("BRAIN_REGIONS", "GLB,ASI,KOR")
    picked = pick_low_crowding_region_settings(enable_multi_region=True)
    assert picked["region"] in {"GLB", "ASI", "KOR"}
    if picked["region"] == "KOR":
        assert picked["maxTrade"] == "ON"
