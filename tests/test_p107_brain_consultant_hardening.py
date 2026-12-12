"""P107 WorldQuant BRAIN Consultant, Generation, 24/7 API, Prescreener & quant_core Hardening Suite.

100% real execution tests; ZERO .read_text() source-string fake assertions.
All tests run offline with tmp_path DBs and mocked HTTP sessions.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest


def test_p107_region_profile_d0_sharpe_fitness_dp_ladder_atom_superalpha_and_ra(monkeypatch):
    from worldquant_brain.consultant_rules import (
        GRAND_MASTER_REGION_PROFILES,
        RegionProfile,
        assemble_superalpha_candidate_basket,
        build_region_agnostic_payload,
        build_superalpha_selection_plan,
        get_region_profile,
        order_candidates_cluster_ladder,
        tag_special_alpha_programs,
    )

    # 1. RegionProfile min_fitness_d1/d0 & KOR/TWN/HKG D0 Sharpe = 2.69
    usa = get_region_profile("USA")
    assert isinstance(usa, RegionProfile)
    assert usa.min_fitness_d1 == 1.00
    assert usa.min_fitness_d0 == 1.50
    for gm in ("KOR", "TWN", "HKG"):
        rp = GRAND_MASTER_REGION_PROFILES[gm]
        assert rp.min_sharpe_d0 == 2.69
        assert rp.min_fitness_d1 == 1.00
        assert rp.min_fitness_d0 == 1.50

    # 2. Longest +10% increasing subsequence DP in order_candidates_cluster_ladder()
    cands = [
        {"alpha_id": "F1_1", "expression": "FAM1", "sharpe": 1.60, "fitness": 1.20, "turnover": 0.12, "margin": 0.0010},
        {"alpha_id": "F1_2", "expression": "FAM1", "sharpe": 1.77, "fitness": 1.25, "turnover": 0.12, "margin": 0.0010},
        {"alpha_id": "F1_3", "expression": "FAM1", "sharpe": 1.96, "fitness": 1.35, "turnover": 0.12, "margin": 0.0010},
        {"alpha_id": "F1_4", "expression": "FAM1", "sharpe": 2.17, "fitness": 1.45, "turnover": 0.12, "margin": 0.0010},
        {"alpha_id": "F1_NOISE", "expression": "FAM1", "sharpe": 1.85, "fitness": 1.30, "turnover": 0.12, "margin": 0.0010},
    ]
    ordered = order_candidates_cluster_ladder(cands, skeleton_fn=lambda e: e, interleave_families=False)
    assert [r["alpha_id"] for r in ordered] == ["F1_1", "F1_2", "F1_3", "F1_4"]

    # 3. atom_eligible 2Y Sharpe (2.38 D1 / 3.96 D0 * 0.85 when turnover < 0.30)
    atom_pass = tag_special_alpha_programs(
        "group_rank(cashflow_op / cap, subindustry)",
        datasets_used=["fundamental6"],
        sharpe=2.10,
        last_2y_sharpe=2.05,
        turnover=0.20,
        delay=1,
    )
    assert atom_pass["atom_required_2y_sharpe"] == pytest.approx(2.38 * 0.85, rel=1e-4)
    assert atom_pass["atom_eligible"] is True

    atom_fail_d1 = tag_special_alpha_programs(
        "group_rank(cashflow_op / cap, subindustry)",
        datasets_used=["fundamental6"],
        sharpe=2.10,
        last_2y_sharpe=1.95,
        turnover=0.20,
        delay=1,
    )
    assert atom_fail_d1["atom_eligible"] is False

    atom_d0_pass = tag_special_alpha_programs(
        "group_rank(cashflow_op / cap, subindustry)",
        datasets_used=["fundamental6"],
        sharpe=3.50,
        last_2y_sharpe=3.40,
        turnover=0.20,
        delay=0,
    )
    assert atom_d0_pass["atom_required_2y_sharpe"] == pytest.approx(3.96 * 0.85, rel=1e-4)
    assert atom_d0_pass["atom_eligible"] is True

    # 4. SuperAlpha sel_expr locks 0.02-0.40, supports combo_a & GLB COUNTRY
    sa_pool = [
        {
            "alpha_id": "SA1",
            "region": "GLB",
            "category": "fundamental",
            "sharpe": 2.20,
            "fitness": 1.60,
            "turnover": 0.15,
            "margin": 0.0012,
            "expression": "group_rank(cashflow_op / cap, country)",
            "pairwise_corr": {"SA2": 0.10},
        },
        {
            "alpha_id": "SA2",
            "region": "GLB",
            "category": "analyst",
            "sharpe": 2.05,
            "fitness": 1.50,
            "turnover": 0.35,
            "margin": 0.0011,
            "expression": "group_rank(est_eps / close, country)",
            "pairwise_corr": {"SA1": 0.10},
        },
        {
            "alpha_id": "SA_TOO_LOW_TO",
            "region": "GLB",
            "category": "pv",
            "sharpe": 2.50,
            "fitness": 1.80,
            "turnover": 0.015,
            "margin": 0.0012,
            "expression": "rank(close)",
            "pairwise_corr": {"SA1": 0.05, "SA2": 0.05},
        },
    ]
    sa_plan = build_superalpha_selection_plan(sa_pool, skeleton_fn=lambda e: e, combo_mode="combo_a", region="GLB")
    assert "0.02" in sa_plan["selection_expression"] and "0.40" in sa_plan["selection_expression"]
    assert sa_plan["combo_expression"] == "combo_a(alpha, nlength=255, mode='algo1')"
    assert sa_plan["settings"]["region"] == "GLB"
    assert sa_plan["settings"]["neutralization"] == "COUNTRY"
    assert "SA_TOO_LOW_TO" not in sa_plan["selected_alpha_ids"]

    basket = assemble_superalpha_candidate_basket(sa_pool, require_pairwise_corr=True)
    assert "0.02" in basket["selection_expression"] and "0.40" in basket["selection_expression"]
    assert basket["combo_expression"] == "combo_a(alpha, nlength=255, mode='algo1')"
    assert basket["neutralization"] == "COUNTRY"

    # 5. build_region_agnostic_payload single-object POST
    ra_payload = build_region_agnostic_payload(
        "-ts_rank(ts_delta(close, 5) / (ts_std_dev(returns, 20) + 1e-6), 20)",
        decay=4,
    )
    assert isinstance(ra_payload, dict)
    assert ra_payload["type"] == "REGULAR"
    assert ra_payload["settings"]["region"] == "ALL"
    assert "1e-6" not in ra_payload["regular"]
    assert "0.000001" in ra_payload["regular"]


def test_p107_submit_api_consultant_quotas_db_sync_patch_transient_and_superalpha(tmp_path: Path, monkeypatch):
    from worldquant_brain.brain_client import BrainClient

    # 1. Bidirectional sync of db_path / quota_db_path & _quota_db()
    db_a = tmp_path / "vault_a.db"
    db_b = tmp_path / "vault_b.db"
    c = BrainClient(
        email="u@example.com",
        password="pw",
        db_path=db_a,
        cookie_file=tmp_path / "c_main_cookies.json",
        auth_state_file=tmp_path / "c_main_auth.json",
    )
    assert c.db_path == str(db_a)
    assert c.quota_db_path == str(db_a)
    assert c._quota_db() == str(db_a)
    c.db_path = db_b
    assert c.quota_db_path == str(db_b)
    assert c._quota_db() == str(db_b)

    # 2. _record_daily_submission writes submission_type/region/delay/pyramid_category
    c._record_daily_submission(
        "A_D0_1",
        day_str="2026-12-06",
        submission_type="REGULAR",
        region="USA",
        delay=0,
        pyramid_category="option",
    )
    with sqlite3.connect(str(db_b)) as conn:
        row = conn.execute(
            "SELECT submission_type, region, delay, pyramid_category FROM brain_daily_submissions WHERE alpha_id='A_D0_1'"
        ).fetchone()
    assert row == ("REGULAR", "USA", 0, "option")

    # 3. _check_consultant_pool_quotas: D0 5/month
    for i in range(2, 6):
        c._record_daily_submission(
            f"A_D0_{i}",
            day_str="2026-12-06",
            submission_type="REGULAR",
            region="USA",
            delay=0,
            pyramid_category="pv",
        )
    ok_d0, rsn_d0 = c._check_consultant_pool_quotas(region="USA", delay=0, pyramid_category="fundamental", day_str="2026-12-06")
    assert ok_d0 is False and "D0_MONTHLY_QUOTA_REACHED" in rsn_d0

    # 4. Pure/Combined Power Pool 1/day & 10/month/Scope
    c._record_daily_submission("PP_PURE_1", day_str="2026-12-06", submission_type="POWER_POOL_PURE", region="GLB", delay=1, pyramid_category="model")
    ok_pp_day, rsn_pp_day = c._check_consultant_pool_quotas(
        region="EUR", delay=1, pyramid_category="analyst", submission_type="POWER_POOL_PURE", day_str="2026-12-06"
    )
    assert ok_pp_day is False and "POWER_POOL_PURE_DAILY_QUOTA_REACHED" in rsn_pp_day
    ok_pp_comb, _ = c._check_consultant_pool_quotas(
        region="EUR", delay=1, pyramid_category="analyst", submission_type="POWER_POOL_COMBINED", day_str="2026-12-06"
    )
    assert ok_pp_comb is True

    # Monthly 10/month/Scope check: P108 exempts POWER_POOL_COMBINED, caps POWER_POOL_PURE at 10/month
    for d_idx in range(1, 11):
        c._record_daily_submission(
            f"PP_COMB_{d_idx}",
            day_str=f"2026-12-{d_idx:02d}",
            submission_type="POWER_POOL_COMBINED",
            region="GLB",
            delay=1,
            pyramid_category="other",
        )
    ok_pp_comb_mon, _ = c._check_consultant_pool_quotas(
        region="ASI", delay=1, pyramid_category="fundamental", submission_type="POWER_POOL_COMBINED", day_str="2026-12-15"
    )
    assert ok_pp_comb_mon is True
    for d_idx in range(1, 10):
        c._record_daily_submission(
            f"PP_PURE_M_{d_idx}",
            day_str=f"2026-12-{d_idx:02d}",
            submission_type="POWER_POOL_PURE",
            region="USA",
            delay=1,
            pyramid_category="model",
        )
    ok_pp_mon, rsn_pp_mon = c._check_consultant_pool_quotas(
        region="ASI", delay=1, pyramid_category="fundamental", submission_type="POWER_POOL_PURE", day_str="2026-12-15"
    )
    assert ok_pp_mon is False and "POWER_POOL_PURE_MONTHLY_QUOTA_REACHED" in rsn_pp_mon

    # 5. Pyramid <= 30% check & Reserve 4-Gate check
    ok_pyr, rsn_pyr = c._check_consultant_pool_quotas(region="GLB", delay=1, pyramid_category="other", day_str="2026-12-15")
    assert ok_pyr is False and "PYRAMID_CONCENTRATION_CAP_EXCEEDED" in rsn_pyr

    monkeypatch.setenv("BRAIN_ENFORCE_LOCAL_4GATE", "false")
    ok_res_unblocked, _ = c._check_consultant_pool_quotas(
        region="JPN", delay=1, pyramid_category="fundamental", is_consultant_reserve=True, record={}, day_str="2026-12-15"
    )
    assert ok_res_unblocked is True
    monkeypatch.setenv("BRAIN_ENFORCE_LOCAL_4GATE", "true")
    ok_res_fail, rsn_res_fail = c._check_consultant_pool_quotas(
        region="JPN", delay=1, pyramid_category="fundamental", is_consultant_reserve=True, record={}, day_str="2026-12-15"
    )
    assert ok_res_fail is False and "RESERVE_4GATE_NOT_PASSED" in rsn_res_fail
    monkeypatch.setenv("BRAIN_ENFORCE_LOCAL_4GATE", "false")

    # 6. submit_daily_superalpha frozen when BRAIN_AUTO_SUBMIT_ENABLED=false, bypasses regular daily cap when true
    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "false")
    frozen_sa = c.submit_daily_superalpha("SA_ALPHA_1", region="GLB", day_str="2026-12-20")
    assert frozen_sa["status"] == "SUBMISSION_FROZEN"

    # 7. Reserve Sweep runs ONLY in Bronze mode & cluster_ladder admits best representative per skeleton
    db_flush = tmp_path / "flush_cons.db"
    sess = MagicMock()
    sess.post.side_effect = [
        MagicMock(status_code=201),  # auth
        MagicMock(status_code=200, headers={}, content=b'{"status":"COMPLETE"}'),  # submit
    ]
    sess.patch.return_value = MagicMock(status_code=200)
    ok_get = MagicMock(
        status_code=200,
        content=b'{"status":"ACTIVE","regular":{"code":"rank(cashflow_op / cap)"},"settings":{"region":"USA","delay":1},"is":{"sharpe":2.4,"fitness":1.8,"turnover":0.15,"margin":0.0012,"checks":[{"name":"SELF_CORRELATION","result":"PASS"}]}}',
    )
    ok_get.json.return_value = json.loads(ok_get.content.decode("utf-8"))
    sess.get.return_value = ok_get

    c_cons = BrainClient(
        email="u@example.com",
        password="pw",
        session=sess,
        db_path=db_flush,
        cookie_file=tmp_path / "c_cons_cookies.json",
        auth_state_file=tmp_path / "c_cons_auth.json",
    )
    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "true")
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.setenv("BRAIN_RESERVE_PROTECT_ENABLED", "true")
    monkeypatch.setenv("BRAIN_SUBMIT_ORDER", "cluster_ladder")
    monkeypatch.setenv("BRAIN_ELITE_MIN_FITNESS", "1.00")
    monkeypatch.setenv("BRAIN_MAX_DAILY_SUBMISSIONS", "4")

    # Stage weak then strong of same skeleton: cluster_ladder preserves full low-to-high +10% DP ladder
    c_cons.stage_candidate_for_daily_selection(
        "SK_WEAK", "group_rank(ts_rank(cashflow_op / cap, 60), subindustry)", 1.70, 1.15, 0.15, 0.0010, day_str="2026-12-20"
    )
    c_cons.stage_candidate_for_daily_selection(
        "SK_BEST", "group_rank(ts_rank(cashflow_op / cap, 126), subindustry)", 2.40, 1.80, 0.14, 0.0012, day_str="2026-12-20"
    )
    flushed = c_cons.flush_daily_candidates(day_str="2026-12-20", max_daily_submissions=4)
    assert len(flushed) == 2
    assert [r["alpha_id"] for r in flushed] == ["SK_WEAK", "SK_BEST"]
    assert all(r["status"] == "CONSULTANT_POOL_QUOTA_BLOCKED" for r in flushed)

    # 8. Second HTTP 429 & verify_ never delete candidate (SUBMIT_TRANSIENT_ERROR)
    sess_429 = MagicMock()
    sess_429.post.side_effect = [
        MagicMock(status_code=201),
        MagicMock(status_code=429, headers={"Retry-After": "0.1"}, text="rate limit"),
        MagicMock(status_code=429, headers={"Retry-After": "0.1"}, text="still rate limited"),
    ]
    sess_429.get.return_value = ok_get
    sess_429.patch.return_value = MagicMock(status_code=200)
    c_429 = BrainClient(
        email="u@example.com",
        password="pw",
        session=sess_429,
        db_path=tmp_path / "db_429.db",
        cookie_file=tmp_path / "c_429_cookies.json",
        auth_state_file=tmp_path / "c_429_auth.json",
    )
    c_429.stage_candidate_for_daily_selection("A_KEEP", "group_rank(ts_rank(cashflow_op / cap, 60), subindustry)", 2.1, 1.6, 0.15, 0.0012, day_str="2026-12-20")
    res_429 = c_429.submit_alpha("A_KEEP", enforce_checks=True, day_str="2026-12-20")
    assert res_429["status"] == "SUBMIT_TRANSIENT_ERROR"
    with sqlite3.connect(str(c_429.db_path)) as conn:
        st_row = conn.execute("SELECT status FROM brain_candidate_pool WHERE alpha_id='A_KEEP'").fetchone()
    assert st_row is not None and st_row[0] in ("PENDING", "CONSULTANT_RESERVE")

    # verify_ rejection also never deletes candidate
    sess_ver = MagicMock()
    sess_ver.post.side_effect = [
        MagicMock(status_code=201),
        MagicMock(status_code=200, headers={}, content=b'{"status":"COMPLETE"}'),
    ]
    sess_ver.patch.return_value = MagicMock(status_code=200)
    ver_500 = MagicMock(status_code=500, content=b"")
    sess_ver.get.side_effect = [ok_get, ok_get, ver_500]
    c_ver = BrainClient(
        email="u@example.com",
        password="pw",
        session=sess_ver,
        db_path=tmp_path / "db_ver.db",
        cookie_file=tmp_path / "c_ver_cookies.json",
        auth_state_file=tmp_path / "c_ver_auth.json",
    )
    c_ver.stage_candidate_for_daily_selection("A_VERIFY_KEEP", "rank(vwap)", 2.1, 1.6, 0.15, 0.0012, day_str="2026-12-20")
    res_ver = c_ver.submit_alpha("A_VERIFY_KEEP", enforce_checks=True, day_str="2026-12-20")
    assert res_ver["status"] == "SUBMIT_TRANSIENT_ERROR"
    with sqlite3.connect(str(c_ver.db_path)) as conn:
        st_ver = conn.execute("SELECT status FROM brain_candidate_pool WHERE alpha_id='A_VERIFY_KEEP'").fetchone()
    assert st_ver is not None and st_ver[0] in ("PENDING", "CONSULTANT_RESERVE")

    # 9. submit_daily_superalpha bypasses regular 4/day daily cap
    sess_sa = MagicMock()
    sess_sa.post.side_effect = [
        MagicMock(status_code=201),
        MagicMock(status_code=200, headers={}, content=b'{"status":"COMPLETE"}'),
    ]
    sess_sa.get.return_value = ok_get
    sess_sa.patch.return_value = MagicMock(status_code=200)
    db_sa = tmp_path / "db_sa.db"
    c_sa = BrainClient(
        email="u@example.com",
        password="pw",
        session=sess_sa,
        db_path=db_sa,
        cookie_file=tmp_path / "c_sa_cookies.json",
        auth_state_file=tmp_path / "c_sa_auth.json",
    )
    for k in range(4):
        c_sa._record_daily_submission(f"REG_{k}", day_str="2026-12-20", submission_type="REGULAR")
    sa_res = c_sa.submit_daily_superalpha("SA_DAILY_1", region="GLB", day_str="2026-12-20")
    assert sa_res["success"] is True
    assert sa_res["status"] == "SUBMITTED"


def test_p107_osmosis_scopes_and_none_typeerror_resilience():
    from worldquant_brain.consultant_rules import (
        assemble_superalpha_candidate_basket,
        build_superalpha_selection_plan,
        evaluate_consultant_alpha_quality,
        order_candidates_cluster_ladder,
    )
    from worldquant_brain.osmosis_and_superalpha_optimizer import (
        build_superalpha_basket,
        optimize_weekly_osmosis_allocation,
    )
    from worldquant_brain.pre_submission_gate import evaluate_pre_submission
    from worldquant_brain.submission_pipeline import BrainAutoSubmitGate

    # Osmosis >= 10 selections and >= 3 scopes
    cands_1_scope = [
        {"alpha_id": f"U{i}", "region": "USA", "delay": 1, "sharpe": 2.0, "fitness": 1.5, "self_correlation": 0.2, "osmosis_cost_points": 5000}
        for i in range(10)
    ]
    res_bad_scope = optimize_weekly_osmosis_allocation(cands_1_scope)
    assert res_bad_scope["ok"] is False
    assert any("OSMOSIS_UNDER_MIN_SCOPES" in r for r in res_bad_scope["reasons"])

    cands_3_scopes = [
        {"alpha_id": f"M{i}", "region": ["USA", "EUR", "GLB"][i % 3], "delay": 1, "sharpe": 2.0, "fitness": 1.5, "self_correlation": 0.2, "osmosis_cost_points": 5000}
        for i in range(10)
    ]
    res_ok = optimize_weekly_osmosis_allocation(cands_3_scopes)
    assert res_ok["ok"] is True
    assert res_ok["selected_count"] >= 10
    assert res_ok["scope_count"] >= 3

    # None values must never raise TypeError across all hardened modules
    none_record = {
        "alpha_id": "NONE_1",
        "brain_alpha_id": "NONE_1",
        "official_simulation_id": "SIM_N",
        "metrics_source": "WORLDQUANT_BRAIN",
        "sharpe": None,
        "fitness": None,
        "turnover": None,
        "margin": None,
        "delay": None,
        "settings": None,
        "self_correlation": None,
        "osmosis_cost_points": None,
        "n_trials": None,
        "n_obs": None,
        "skew": None,
        "kurt": None,
        "ops_count": None,
        "expression": "rank(close)",
    }
    assert evaluate_consultant_alpha_quality(none_record)["passed_value_factor"] is False
    assert order_candidates_cluster_ladder([none_record], require_value_factor=False)
    assert build_superalpha_selection_plan([none_record])["selected_count"] == 0
    assert assemble_superalpha_candidate_basket([none_record])["selected_count"] == 0
    assert build_superalpha_basket([none_record]).ok is False
    assert optimize_weekly_osmosis_allocation([none_record])["ok"] is False
    assert evaluate_pre_submission(none_record).eligible is False
    ok_gate, _ = BrainAutoSubmitGate().evaluate_alpha({"sharpe": None, "fitness": None, "turnover": None, "margin": None})
    assert ok_gate is False


def test_p107_generation_linter_superalpha_sim_and_funnel(tmp_path: Path, monkeypatch):
    from worldquant_brain.alpha_template_expander import (
        _REGION_AGNOSTIC_FAMILIES,
        generate_diverse_domain_candidate,
        get_region_agnostic_templates,
    )
    from worldquant_brain.brain_client import BrainClient
    from worldquant_brain.fastexpr_linter import _TS_WINDOW_OPS, lint_fastexpr
    from worldquant_brain.multi_sim_client import simulate_multi_alpha
    from worldquant_brain.reserve_retest_engine import ReserveRetestEngine
    from worldquant_brain.two_stage_funnel import (
        GOLD_UNUSED_OP_PROBES,
        TwoStageAlphaFunnel,
        V8_ECONOMIC_HYPOTHESIS_SEEDS,
        build_usa_d0_low_freq_candidates,
        filter_v8_seeds_for_region,
    )

    # 1. ReserveRetestEngine.enqueue_job uses managed_connection (no _connect error)
    rre = ReserveRetestEngine(tmp_path / "rre.db")
    jid = rre.enqueue_job(expression="rank(close)", settings={"region": "USA", "simulationMode": "FULL"})
    assert jid and rre.pending_count() == 1

    # 2. _REGION_AGNOSTIC_FAMILIES uses 0.000001 and is wired into expander schedule
    assert all("1e-6" not in expr and "0.000001" in expr for expr in _REGION_AGNOSTIC_FAMILIES)
    ra_list = get_region_agnostic_templates()
    assert len(ra_list) == 3 and all(item["region"] == "ALL" for item in ra_list)
    ra_cand = generate_diverse_domain_candidate(region="ALL")
    assert ra_cand["domain"] == "REGION_AGNOSTIC_PV"

    # 3. multi_sim_client single-sim path restores out["job_id"]
    fake_client = SimpleNamespace(
        offline_mode=False,
        simulate_alpha=lambda expr, **kw: {"success": True, "status": "COMPLETED", "alpha_id": "A1"},
    )
    single_out = simulate_multi_alpha(
        fake_client,
        [{"expression": "rank(close)", "job_id": "JOB_99", "dataset_id": "pv1", "stage": "STAGE1"}],
        fallback_item_delay=0.0,
    )
    assert single_out[0]["job_id"] == "JOB_99"

    # 4. sim_api.simulate_super_alpha sends type="SUPER", GLB + COUNTRY + combo_a
    bc = BrainClient(email="", password="")
    sa_off = bc.simulate_super_alpha()
    req_payload = sa_off["request"]
    assert req_payload["type"] == "SUPER"
    assert req_payload["settings"]["region"] == "GLB"
    assert req_payload["settings"]["neutralization"] == "COUNTRY"
    assert "combo_a(" in req_payload["combo"]

    # 5. fastexpr_linter FE13 scientific notation prohibition & 29 Gold ts_* window operators
    assert len(_TS_WINDOW_OPS) == 29
    fe13 = lint_fastexpr("rank(close / (cap + 1e-6))", consultant_mode=True)
    assert fe13["ok"] is False and "FE13" in fe13["rules_triggered"]
    fe13_ok = lint_fastexpr("rank(close / (cap + 0.000001))", consultant_mode=True)
    assert fe13_ok["ok"] is True
    fe10_new_op = lint_fastexpr("group_rank(ts_min_diff(close, 0), industry)", consultant_mode=True)
    assert fe10_new_op["ok"] is False and "FE10" in fe10_new_op["rules_triggered"]

    # 6. two_stage_funnel 10-region V8 filter, STAGE1_PROBES lint gate, 25+ Gold ops, USA D0 slot
    assert len(V8_ECONOMIC_HYPOTHESIS_SEEDS) == 69
    for locked in ("KOR", "TWN", "HKG"):
        assert filter_v8_seeds_for_region(locked) == []
    assert len(filter_v8_seeds_for_region("USA")) > 0
    assert len(GOLD_UNUSED_OP_PROBES) >= 25
    d0_cands = build_usa_d0_low_freq_candidates(["cashflow_op", "ebitda"], dataset_id="fundamental6", limit=2)
    assert len(d0_cands) == 2 and all(c["settings"]["delay"] == 0 and c["settings"]["region"] == "USA" for c in d0_cands)

    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    funnel = TwoStageAlphaFunnel(tmp_path / "funnel.db")
    batch = funnel.next_batch({"fundamental6": ["cashflow_op", "ebitda", "sales", "assets"]}, batch_size=6)
    assert len(batch) == 6
    # Homogeneous delay per batch so Multi-Sim never mixes delay=0 and delay=1
    assert len({int((item.get("settings") or {}).get("delay", 1)) for item in batch}) == 1


def test_p107_auth_session_miner_prescreeners_and_quant_core(tmp_path: Path, monkeypatch):
    from quant_core.db import is_transient_sqlite_error, managed_connection
    from quant_core.settings import get_float_env
    from worldquant_brain.auth_session import BrainAuthSessionMixin
    from worldquant_brain.brain_client import BrainClient
    from worldquant_brain.local_alpha_prescreener import (
        LocalPreScreenResult,
        _neutralize_and_truncate,
        assert_not_d1_dominated,
        backtest_local_alpha,
        enrich_panel_with_shared_factors,
        enqueue_prescreened_candidates,
        pop_prescreened_batch,
    )
    from worldquant_brain.local_cs_screener import LocalCrossSectionalScreener
    from worldquant_brain.miner_service import (
        apply_stepwise_cauchy_fwer_gate,
        authenticate_with_backoff,
        maybe_run_daily_super_alpha,
        run_region_agnostic_probe,
        update_aimd_concurrency,
        wait_in_auth_standby,
    )

    # 1. quant_core/settings.py finite float guard
    monkeypatch.setenv("P107_TEST_FLOAT", "nan")
    assert get_float_env("P107_TEST_FLOAT", 1.25) == 1.25
    monkeypatch.setenv("P107_TEST_FLOAT", "inf")
    assert get_float_env("P107_TEST_FLOAT", 1.25) == 1.25
    monkeypatch.setenv("P107_TEST_FLOAT", "2.75")
    assert get_float_env("P107_TEST_FLOAT", 1.25) == 2.75

    # 2. quant_core/db.py busy & COMMIT exponential backoff retry
    assert is_transient_sqlite_error(sqlite3.OperationalError("database is busy")) is True
    db_retry = tmp_path / "retry.db"
    with managed_connection(str(db_retry), immediate_write=True) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS t (id INTEGER PRIMARY KEY)")
        conn.execute("INSERT INTO t (id) VALUES (1)")
    with sqlite3.connect(str(db_retry)) as conn_chk:
        assert conn_chk.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 1

    # 3. auth_session.py preserves signin counters, atomic lock, clears auth & cookies on 403/5xx
    auth_state_p = tmp_path / "brain_auth_state.json"
    cookie_p = tmp_path / "brain_session_cookies.json"
    sess_403 = MagicMock()
    sess_403.cookies = {"t": "stale_cookie"}
    sess_403.get.return_value = MagicMock(status_code=403, text="forbidden", headers={})
    sess_403.post.return_value = MagicMock(status_code=403, text="forbidden", headers={})

    c_auth = BrainClient(
        email="u@example.com",
        password="pw",
        cookie_file=cookie_p,
        auth_state_file=auth_state_p,
    )
    c_auth.authenticated = True
    c_auth._shared_cookies["t"] = "stale_cookie"
    c_auth.session.cookies.update({"t": "stale_cookie"})
    c_auth._consume_local_signin_budget()
    c_auth._check_and_record_auth_attempt()
    persisted = json.loads(auth_state_p.read_text(encoding="utf-8"))
    assert persisted["signin_attempts_today"] == 1
    assert float(persisted["last_signin_epoch"]) > 0.0
    assert persisted["auth_attempts_today"] == 1

    # On 403 GET /users/self or POST failure, authenticated=False and cookies cleared
    c_auth.session = sess_403
    c_auth.authenticated = True
    c_auth._jwt_exp_epoch = 1.0  # force re-validation via GET /users/self
    assert c_auth.authenticate() is False
    assert c_auth.authenticated is False
    assert c_auth._shared_cookies == {}

    # Also verify POST /authentication 500 clears authenticated & cookies
    sess_500 = MagicMock()
    sess_500.cookies = {"t": "stale_post_cookie"}
    sess_500.post.return_value = MagicMock(status_code=500, text="server error", headers={})
    c_post_fail = BrainClient(
        email="u@example.com",
        password="pw",
        session=sess_500,
        cookie_file=tmp_path / "c_post_cookies.json",
        auth_state_file=tmp_path / "c_post_auth.json",
    )
    c_post_fail._shared_cookies["t"] = "stale_post_cookie"
    c_post_fail.authenticated = True
    c_post_fail._jwt_exp_epoch = 1.0
    sess_500.get.return_value = MagicMock(status_code=401, text="expired", headers={})
    with pytest.raises(RuntimeError, match="HTTP 500"):
        c_post_fail.authenticate()
    assert c_post_fail.authenticated is False
    assert c_post_fail._shared_cookies == {}

    # 4. miner_service AIMD, standby_prescreen_fn, hot-wakeup clear, FWER, SuperAlpha & RA probe
    cap, streak = update_aimd_concurrency(8, 0, hit_rate_limit=True, max_cap=8)
    assert (cap, streak) == (4, 0)
    for _ in range(3):
        cap, streak = update_aimd_concurrency(cap, streak, hit_rate_limit=False, max_cap=8)
    assert (cap, streak) == (5, 0)

    standby_calls = []
    assert wait_in_auth_standby(
        (datetime.now(timezone.utc) + timedelta(seconds=10)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        heartbeat_sec=1.0,
        sleep_fn=lambda _: None,
        max_sleep_cycles=1,
        standby_prescreen_fn=lambda: standby_calls.append(1),
    ) is False
    assert len(standby_calls) == 1

    # authenticate_with_backoff clears 429 block & cookies on resume
    cleared = {"blk": 0, "ck": 0}

    class _HotWakeClient:
        is_authenticated = False

        def __init__(self):
            self._blocked = True

        def get_auth_blocked_until_utc(self, now_utc=None):
            return (datetime.now(timezone.utc) + timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ") if self._blocked else None

        def _clear_auth_429_block(self):
            cleared["blk"] += 1
            self._blocked = False

        def _clear_session_cookies(self):
            cleared["ck"] += 1

        def authenticate(self):
            self.is_authenticated = True
            return True

    ck_hot = tmp_path / "hot_ck.json"
    ck_hot.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("BRAIN_SESSION_COOKIES_PATH", str(ck_hot))
    _fake_clock = [datetime.now(timezone.utc)]
    assert authenticate_with_backoff(
        _HotWakeClient(),
        sleep_fn=lambda sec: _fake_clock.__setitem__(0, _fake_clock[0] + timedelta(seconds=max(1.0, float(sec)))),
        now_fn=lambda: _fake_clock[0],
        standby_on_daily_limit=True,
        standby_heartbeat_sec=400.0,
    ) is True
    # P113: standby resume clears 429 block while preserving freshly injected session cookies
    assert cleared["blk"] == 1 and cleared["ck"] == 0

    fwer_out = apply_stepwise_cauchy_fwer_gate([
        {"success": True, "sharpe": 2.20},
        {"success": True, "sharpe": 0.10},
    ])
    assert fwer_out[0]["fwer_passed"] is True
    assert fwer_out[1]["fwer_passed"] is False

    # Daily SuperAlpha & Region-Agnostic probe wiring
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    sa_sess_client = SimpleNamespace(
        offline_mode=False,
        simulate_super_alpha=lambda **kw: {"success": True, "alpha_id": "SA_SIM_1", "sharpe": 2.3, "fitness": 1.7, "turnover": 0.14},
        archive_qualified_alpha=lambda *a, **kw: "CONSULTANT_RESERVE",
        submit_and_poll_simulation=lambda payload: {"success": True, "payload": payload},
    )
    sa_db = tmp_path / "sa_daily.db"
    from worldquant_brain.reserve_retest_engine import ReserveRetestEngine as _RRE
    _eng = _RRE(sa_db)
    _eng.seed_jobs([{"alpha_id": f"R{i}", "expression": f"rank(close + {i})", "sharpe": 2.0, "fitness": 1.5, "region": "USA"} for i in range(10)])
    # Populate archive rows via direct insert into brain_candidate_pool so load_reserve_pool returns >=10
    with managed_connection(str(sa_db), immediate_write=True) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS brain_candidate_pool (alpha_id TEXT PRIMARY KEY, expression TEXT NOT NULL, sharpe REAL, fitness REAL, turnover REAL, margin REAL, score REAL, candidate_date TEXT, status TEXT, created_at TEXT)")
        for i in range(10):
            conn.execute(
                "INSERT INTO brain_candidate_pool VALUES (?, ?, 2.1, 1.5, 0.15, 0.001, 90.0, '2026-12-06', 'CONSULTANT_RESERVE', '2026-12-06T00:00:00Z')",
                (f"R{i}", f"group_rank(ts_zscore(close, {10 + i}), subindustry)"),
            )
    sa_disabled = maybe_run_daily_super_alpha(sa_sess_client, sa_db, day_str="2026-12-06")
    assert sa_disabled["ran"] is False and sa_disabled["reason"] == "SUPERALPHA_DISABLED_UNTIL_EXPERT_PERMISSIONED"
    monkeypatch.setenv("BRAIN_SUPERALPHA_ENABLED", "true")
    sa_run = maybe_run_daily_super_alpha(sa_sess_client, sa_db, day_str="2026-12-06")
    assert sa_run["ran"] is True and sa_run["success"] is True
    sa_cap = maybe_run_daily_super_alpha(sa_sess_client, sa_db, day_str="2026-12-06", max_daily_attempts=1)
    assert sa_cap["ran"] is False and sa_cap["reason"] == "MAX_ATTEMPTS_REACHED_TODAY"
    ra_res = run_region_agnostic_probe(sa_sess_client)
    assert ra_res["ran"] is False and ra_res["reason"] == "REGION_ALL_UNSUPPORTED_FOR_REGULAR"

    # 5. Water-filling normalization (L1=1.000000, net~0), local_cs_screener parity, 900s lease recovery, shared_factors & assert_not_d1_dominated
    rng = np.random.default_rng(123)
    dates = pd.date_range("2025-01-01", periods=80, freq="B")
    cols = [f"S{i}" for i in range(30)]
    raw_1_outlier = pd.DataFrame(rng.normal(0.0, 1.0, size=(20, 30)), index=dates[:20], columns=cols)
    raw_1_outlier.iloc[:, 0] = 5000.0  # 1 extreme outlier: old clip gave net=-0.40; water-fill keeps net=0
    wf_1 = _neutralize_and_truncate(raw_1_outlier, truncation=0.10)
    assert np.allclose(wf_1.sum(axis=1).to_numpy(), 0.0, atol=1e-9)
    assert float(wf_1.abs().max().max()) <= 0.1000001

    raw_outlier = pd.DataFrame(rng.normal(0.0, 1.0, size=(20, 30)), index=dates[:20], columns=cols)
    raw_outlier.iloc[:, :6] = 5000.0  # 6 outliers (feasible 0.5/side under 0.10 cap): exact L1=1.000000 & net=0
    wf = _neutralize_and_truncate(raw_outlier, truncation=0.10)
    assert np.allclose(wf.abs().sum(axis=1).to_numpy(), 1.0, atol=1e-6)
    assert np.allclose(wf.sum(axis=1).to_numpy(), 0.0, atol=1e-9)
    assert float(wf.abs().max().max()) <= 0.1000001

    # Enriched panel + assert_not_d1_dominated
    rets = rng.normal(0.0004, 0.015, size=(80, 30))
    close_df = pd.DataFrame(100.0 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=cols)
    vol_df = pd.DataFrame(rng.uniform(1e5, 5e5, size=(80, 30)), index=dates, columns=cols)
    panel = {
        "close": close_df,
        "open": close_df * 0.999,
        "high": close_df * 1.005,
        "low": close_df * 0.995,
        "volume": vol_df,
        "returns": close_df.pct_change().fillna(0.0),
    }
    ep = enrich_panel_with_shared_factors(panel)
    assert {"signed_amihud", "return_skew", "return_vov", "bench_residual_returns"}.issubset(ep.keys())

    spike_pnl = pd.Series([0.0001] * 49 + [0.50])
    with pytest.raises(AssertionError, match="D1_DOMINATED"):
        assert_not_d1_dominated(spike_pnl)

    screener = LocalCrossSectionalScreener(panel=panel)
    res_sc, pnl_sc = screener._evaluate_one("rank(-ts_delta(close, 5))", panel)
    assert pnl_sc is not None and res_sc.local_turnover is not None

    # 900s lease recovery in pop_prescreened_batch
    q_db = tmp_path / "prescreen_lease.db"
    enqueue_prescreened_candidates(
        q_db,
        [
            LocalPreScreenResult(
                expression="rank(-returns)", expr_hash="h_lease", valid=True,
                local_sharpe=2.0, local_fitness=1.5, local_turnover=0.20, local_max_dd=0.05,
                half1_sharpe=1.8, half2_sharpe=2.1, max_vault_corr=0.1, passed=True, reason="PASS",
            )
        ],
    )
    b1 = pop_prescreened_batch(q_db, batch_size=5, lease_seconds=900)
    assert len(b1) == 1
    assert pop_prescreened_batch(q_db, batch_size=5, lease_seconds=900) == []
    # Expire lease past 900s and verify automatic recovery
    expired_iso = (datetime.now(timezone.utc) - timedelta(seconds=905)).isoformat()
    with sqlite3.connect(str(q_db)) as conn:
        conn.execute("UPDATE local_prescreened_alphas SET leased_until = ? WHERE expr_hash = 'h_lease'", (expired_iso,))
        conn.commit()
    b2 = pop_prescreened_batch(q_db, batch_size=5, lease_seconds=900)
    assert len(b2) == 1 and b2[0]["expr_hash"] == "h_lease"
