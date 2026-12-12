"""P79 unit tests: cluster_ladder (+10% Sharpe stepping), Genius rules, V154 KB seeds, and multi-region guardrails."""
from __future__ import annotations

from worldquant_brain.consultant_rules import (
    CONSULTANT_REGION_PROFILES,
    GENIUS_LEVEL_RULES,
    order_candidates_cluster_ladder,
    sanitize_regional_sim_settings,
)
from worldquant_brain.kb_v154_alpha_seeds import V154_KB_SURVEY_ALPHA_SEEDS, get_v154_seeds
from worldquant_brain.pre_submission_gate import consultant_submission_policy, evaluate_pre_submission


def test_cluster_ladder_builds_10pct_ascending_steps_and_best_family_first():
    candidates = [
        # Family A (peak 2.50): 1.70 -> 1.95 (>=1.87) -> 2.50 (>=2.145) => all 3 rungs valid!
        {"alpha_id": "A_mid", "expression": "FAM_A", "sharpe": 1.95, "fitness": 1.30, "turnover": 0.15, "margin": 0.0010},
        {"alpha_id": "A_high", "expression": "FAM_A", "sharpe": 2.50, "fitness": 1.80, "turnover": 0.14, "margin": 0.0012},
        {"alpha_id": "A_low", "expression": "FAM_A", "sharpe": 1.70, "fitness": 1.10, "turnover": 0.16, "margin": 0.0009},
        # Family B (peak 2.10): 1.80 and 1.90 (<1.98, skipped) -> 2.10 (>=1.98) => 2 rungs!
        {"alpha_id": "B_low", "expression": "FAM_B", "sharpe": 1.80, "fitness": 1.20, "turnover": 0.18, "margin": 0.0008},
        {"alpha_id": "B_close", "expression": "FAM_B", "sharpe": 1.90, "fitness": 1.25, "turnover": 0.18, "margin": 0.0008},
        {"alpha_id": "B_high", "expression": "FAM_B", "sharpe": 2.10, "fitness": 1.50, "turnover": 0.17, "margin": 0.0009},
        # Rejected by Value Factor (low margin 2 bps < 5 bps & high turnover 0.45 > 0.30)
        {"alpha_id": "BAD_VF", "expression": "FAM_C", "sharpe": 2.90, "fitness": 1.40, "turnover": 0.45, "margin": 0.0002},
    ]
    ordered = order_candidates_cluster_ladder(
        candidates,
        skeleton_fn=lambda e: e,
        sharpe_step_ratio=1.10,
        require_value_factor=True,
        interleave_families=True,
    )
    ids = [r["alpha_id"] for r in ordered]
    assert "BAD_VF" not in ids
    assert "B_close" not in ids
    # Interleaved: A_low, B_low, A_mid, B_high, A_high
    assert ids == ["A_low", "B_low", "A_mid", "B_high", "A_high"]


def test_cluster_ladder_single_rung_picks_strongest_when_no_10pct_step():
    candidates = [
        {"alpha_id": "X1", "expression": "FAM_X", "sharpe": 1.65, "fitness": 1.10, "turnover": 0.15, "margin": 0.0008},
        {"alpha_id": "X2", "expression": "FAM_X", "sharpe": 1.75, "fitness": 1.25, "turnover": 0.15, "margin": 0.0009},
    ]
    ordered = order_candidates_cluster_ladder(candidates, skeleton_fn=lambda e: e)
    assert [r["alpha_id"] for r in ordered] == ["X2"]


def test_v154_kb_seeds_filter_bronze_vs_consultant_and_regions():
    assert len(V154_KB_SURVEY_ALPHA_SEEDS) >= 20
    usa_bronze = get_v154_seeds(region="USA", consultant_mode=False)
    usa_cons = get_v154_seeds(region="USA", consultant_mode=True)
    assert len(usa_cons) > len(usa_bronze)
    assert all(not s.get("consultant_only") for s in usa_bronze)
    glb_cons = get_v154_seeds(region="GLB", consultant_mode=True)
    assert any("group_cartesian_product" in s["expression"] for s in glb_cons)
    jpn_seeds = get_v154_seeds(region="JPN", consultant_mode=True)
    assert len(jpn_seeds) >= 2
    assert get_v154_seeds(region="KOR", consultant_mode=True) == []


def test_genius_levels_and_regional_sanitization():
    from worldquant_brain.consultant_rules import GRAND_MASTER_REGION_PROFILES

    assert "GENIUS_MASTER" in GENIUS_LEVEL_RULES
    assert GENIUS_LEVEL_RULES["GENIUS_MASTER"]["target_pyramids"] == 30
    assert len(CONSULTANT_REGION_PROFILES) == 10
    assert len(GRAND_MASTER_REGION_PROFILES) == 3
    kor = sanitize_regional_sim_settings({"region": "KOR", "maxTrade": "OFF"}, consultant_mode=True)
    assert kor["maxTrade"] == "ON"
    pol = consultant_submission_policy("USA", delay=1)
    assert pol.minimum_sharpe == 1.58
    assert pol.maximum_turnover == 0.70
    assert pol.minimum_margin_bps == 0.0


def test_power_pool_and_atom_auto_tagger():
    from worldquant_brain.consultant_rules import tag_special_alpha_programs

    res = tag_special_alpha_programs(
        "group_rank(ts_scale(ts_backfill(anl4_afv4_eps_mean, 5) / cap, 120), subindustry)",
        datasets_used=["analyst4"],
        sharpe=2.60,
        self_correlation=0.35,
        region="USA",
        domain="analyst4",
    )
    assert res["atom_eligible"] is True
    assert res["power_pool_eligible"] is True
    assert res["operator_count"] == 2
    assert res["unique_field_count"] == 2
    assert res["power_pool_rationales"] is not None

    trap = tag_special_alpha_programs(
        "rank(inst_pnl() + cashflow_op / cap)",
        datasets_used=["fundamental6"],
        sharpe=1.80,
    )
    assert trap["atom_pv1_trap_detected"] is True
    assert trap["atom_eligible"] is False


def test_pyramid_coverage_superalpha_overfit_and_reserve_porting():
    from worldquant_brain.consultant_rules import (
        build_consultant_overfit_probes,
        build_reserve_activation_and_port_plan,
        build_superalpha_selection_plan,
        compute_pyramid_coverage,
    )

    cov = compute_pyramid_coverage(
        [{"region": "USA", "delay": 1, "domain": "fundamental6"}] * 3
        + [{"region": "GLB", "delay": 1, "domain": "analyst4"}] * 3
    )
    assert cov["filled_pyramids"] == 2
    assert cov["total_blueprint_pyramids"] >= 25
    assert len(cov["missing_targets"]) == cov["total_blueprint_pyramids"] - 2

    reserves = [
        {"alpha_id": "R1", "expression": "group_rank(ts_rank(cashflow_op / cap, 126), subindustry)", "sharpe": 2.40, "fitness": 1.90, "turnover": 0.14, "margin": 0.0012},
        {"alpha_id": "R2", "expression": "group_rank(ts_scale(est_eps / cap, 120), industry)", "sharpe": 2.10, "fitness": 1.65, "turnover": 0.18, "margin": 0.0010},
    ]
    sa = build_superalpha_selection_plan(reserves, skeleton_fn=lambda e: e, combo_mode="low_turnover_fitness")
    assert sa["selected_count"] == 2
    assert sa["combo_expression"] == "1 / turnover"

    probes = build_consultant_overfit_probes("group_rank(cashflow_op / cap, subindustry)", {"region": "USA", "decay": 2})
    assert len(probes) == 4
    assert probes[0]["settings"]["testPeriod"] == "P2Y"

    plan = build_reserve_activation_and_port_plan(reserves, target_regions=("GLB", "AMR", "IND"), skeleton_fn=lambda e: e)
    assert plan["submission_ladder_count"] == 2
    assert plan["cross_region_port_jobs_count"] == 6
    amr_jobs = [j for j in plan["cross_region_port_jobs"] if j["target_region"] == "AMR"]
    assert all(j["settings"]["universe"] == "TOP600" and j["settings"]["simulationMode"] == "QUICK" for j in amr_jobs)
    ind_jobs = [j for j in plan["cross_region_port_jobs"] if j["target_region"] == "IND"]
    assert all(j["settings"]["universe"] == "TOP500" for j in ind_jobs)
    locked_plan = build_reserve_activation_and_port_plan(reserves, target_regions=("GLB", "KOR", "IND"), skeleton_fn=lambda e: e)
    assert not any(j["target_region"] == "KOR" for j in locked_plan["cross_region_port_jobs"])


def test_p79_v2_apply_consultant_quick_vs_full_mode(monkeypatch):
    from worldquant_brain.multi_sim_client import apply_consultant_quick_mode

    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "true")
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    s1 = apply_consultant_quick_mode({"region": "GLB"}, quick_mode=True)
    assert s1["simulationMode"] == "QUICK"
    assert s1["visualization"] is False
    s2 = apply_consultant_quick_mode(s1, quick_mode=False)
    assert s2["simulationMode"] == "FULL"

    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "false")
    s3 = apply_consultant_quick_mode({"region": "USA"}, quick_mode=True)
    assert "simulationMode" not in s3


def test_p79_v2_classify_verdict_consultant_value_factor_vs_bronze(monkeypatch):
    from worldquant_brain.two_stage_funnel import classify_verdict

    sample = {
        "sharpe": 1.38,
        "fitness": 1.12,
        "turnover": 0.42,
        "margin": 0.0011,
        "checks_passed": True,
        "failed_checks": [],
        "settings": {"region": "USA", "delay": 1},
    }
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "false")
    v_brz, _ = classify_verdict(sample)
    assert v_brz == "PASSED"

    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "true")
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    v_con, r_con = classify_verdict(sample)
    assert v_con == "NEAR_MISS"
    assert "SHARPE_BELOW_CONSULTANT_1.58" in r_con
    assert "TURNOVER_ABOVE_VALUE_FACTOR" in r_con

    ind_ok = dict(sample, sharpe=1.65, turnover=0.36, settings={"region": "IND", "delay": 1})
    v_ind, _ = classify_verdict(ind_ok)
    assert v_ind == "PASSED"

    usa_fail_to = dict(sample, sharpe=1.65, turnover=0.36, settings={"region": "USA", "delay": 1})
    v_usa_to, r_usa_to = classify_verdict(usa_fail_to)
    assert v_usa_to == "NEAR_MISS"
    assert "TURNOVER_ABOVE_VALUE_FACTOR" in r_usa_to


def test_p79_v2_alpha_vault_region_migration_and_save(tmp_path):
    from worldquant_brain.alpha_vault import AlphaVault

    db_file = tmp_path / "vault_region.db"
    vault = AlphaVault(str(db_file))
    res = vault.save_alpha(
        name="GLB_REG_TEST",
        expression="group_rank(cashflow_op / cap, industry)",
        sharpe=1.85,
        fitness=1.35,
        turnover=0.18,
        universe="MINVOL1M",
        region="GLB",
        force=True,
    )
    assert res["success"] is True
    rows = vault.list_alphas()
    assert len(rows) == 1
    assert rows[0]["region"] == "GLB"


def test_p79_v2_brain_client_consultant_daily_cap_and_submit_order(monkeypatch):
    from worldquant_brain.brain_client import WorldQuantBrainClient

    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "true")
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.delenv("BRAIN_SUBMIT_ORDER", raising=False)
    monkeypatch.delenv("BRAIN_MAX_DAILY_SUBMISSIONS", raising=False)
    monkeypatch.delenv("BRAIN_ROLLOUT_DAILY_CAP", raising=False)
    assert WorldQuantBrainClient._submit_order_mode() == "cluster_ladder"

    monkeypatch.delenv("BRAIN_EMAIL", raising=False)
    monkeypatch.delenv("BRAIN_PASSWORD", raising=False)
    c2 = WorldQuantBrainClient(email="", password="")
    c2.email = ""
    c2.password = ""
    r4 = c2.submit_alpha("", max_daily_submissions=None)
    assert r4["status"] == "INVALID_ALPHA_ID"

    # Verify default cap switches cleanly between Bronze (2) and Consultant (4) when get_daily_submission_count == 3
    monkeypatch.setattr(c2, "get_daily_submission_count", lambda day_str=None: 3)
    res_cons = c2.submit_alpha("A123", enforce_checks=True)
    assert res_cons["status"] == "OFFLINE"  # Passed daily limit 4 check

    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "false")
    assert WorldQuantBrainClient._submit_order_mode() == "worst_first"
    res_brz = c2.submit_alpha("A123", enforce_checks=True)
    assert res_brz["status"] == "DAILY_QUOTA_REACHED"
    assert res_brz["daily_limit"] == 2


def test_p79_v2_yield_booster_and_miner_multi_region(monkeypatch):
    from worldquant_brain.alpha_miner import ContinuousAlphaMiner
    from worldquant_brain.alpha_yield_booster import generate_smart_settings, precision_repair_near_miss

    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "true")
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.setenv("BRAIN_ENABLE_MULTI_REGION", "true")
    monkeypatch.delenv("BRAIN_REGIONS", raising=False)

    seen_regions = {generate_smart_settings("FUNDAMENTAL")["region"] for _ in range(25)}
    assert len(seen_regions) >= 2

    repairs = precision_repair_near_miss(
        "group_rank(cashflow_op / cap, industry)",
        {"region": "USA", "universe": "TOP3000", "decay": 4, "neutralization": "SUBINDUSTRY"},
        sharpe=1.40,
        fitness=1.10,
        turnover=0.45,
        failed_checks=[],
    )
    reasons = [r["reason"] for r in repairs]
    assert "VALUE_FACTOR_TURNOVER_COMPRESSION" in reasons

    miner = ContinuousAlphaMiner.__new__(ContinuousAlphaMiner)
    miner.EXPLORATION_PROBABILITY = 0.0
    m_regions = {miner.generate_candidate_settings(domain="FUNDAMENTAL", random_seed=i)["region"] for i in range(1, 20)}
    assert len(m_regions) >= 2


def test_p79_v2_kb_v154_seeds_100pct_lint_clean():
    from worldquant_brain.consultant_rules import count_expression_operators
    from worldquant_brain.fastexpr_linter import lint_fastexpr
    from worldquant_brain.kb_v154_alpha_seeds import V154_KB_SURVEY_ALPHA_SEEDS

    assert len(V154_KB_SURVEY_ALPHA_SEEDS) >= 25
    for seed in V154_KB_SURVEY_ALPHA_SEEDS:
        lint = lint_fastexpr(seed["expression"], consultant_mode=bool(seed.get("consultant_only")))
        assert lint["ok"] is True, f"{seed['name']} errors={lint['errors']}"
        assert not lint["warnings"], f"{seed['name']} warnings={lint['warnings']}"
        assert count_expression_operators(seed["expression"], exclude_backfill=True) <= 10, f"{seed['name']} ops>10"


def test_p79_v2_headless_miner_auth_429_backoff(monkeypatch):
    from scripts.headless_brain_miner import authenticate_with_backoff

    class Fake429Client:
        is_authenticated = False

        def __init__(self, fail_times=2):
            self.calls = 0
            self.fail_times = fail_times

        def authenticate(self):
            self.calls += 1
            if self.calls <= self.fail_times:
                raise RuntimeError("429 Client Error: Too Many Requests {\"detail\":\"BIOMETRICS_THROTTLED\"}")
            self.is_authenticated = True
            return True

    sleeps = []
    c_ok = Fake429Client(fail_times=2)
    assert authenticate_with_backoff(c_ok, backoff_schedule=(900, 1800, 3600), sleep_fn=sleeps.append) is True
    assert sleeps == [900.0, 1800.0]

    sleeps_fail = []
    c_fail = Fake429Client(fail_times=10)
    assert authenticate_with_backoff(c_fail, backoff_schedule=(900, 1800, 3600), sleep_fn=sleeps_fail.append) is False
    assert sleeps_fail == [900.0, 1800.0, 3600.0]


def test_p79_v2_action_plans_json_present_and_populated():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    r_plan = json.loads((root / "data_persistence" / "consultant_reserve_port_plan.json").read_text(encoding="utf-8"))
    p_plan = json.loads((root / "data_persistence" / "consultant_pyramid_and_superalpha_plan.json").read_text(encoding="utf-8"))
    cap = json.loads((root / "data_persistence" / "consultant_platform_capabilities.json").read_text(encoding="utf-8"))

    assert r_plan["summary"]["activation_ready_count"] >= 100
    assert r_plan["summary"]["power_pool_eligible_count"] >= 50
    assert r_plan["summary"]["cross_region_port_jobs_count"] >= 50
    assert p_plan["pyramid_coverage"]["total_blueprint_pyramids"] >= 25
    assert p_plan["superalpha_plan"]["selected_count"] >= 8
    assert len(p_plan["top_10_overfit_probes"]) == 10
    assert len(cap["regions_unlocked"]) == 10
    assert len(cap.get("regions_locked_grand_master") or cap.get("regions_locked_grand_master_only", [])) == 3
