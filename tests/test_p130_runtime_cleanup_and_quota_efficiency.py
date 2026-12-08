"""Regression tests for Power Pool Fitness>=0.50, quota state persistence, AMR exclusion, CAC CHN routing, and dead-code cleanup."""
from __future__ import annotations

import json
import pathlib
from datetime import datetime, timezone

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_power_pool_requires_min_fitness_050_and_flags_active_theme() -> None:
    from worldquant_brain.consultant_rules import classify_alpha_submission_track

    expr = "Group_rank(ts_rank(close / adv20, 60), industry) * group_rank(ts_rank(volume / adv20, 120), industry)"
    low_fit = classify_alpha_submission_track(
        expr,
        sharpe=1.25,
        fitness=0.33,
        turnover=0.20,
        margin=0.0008,
        region="USA",
        delay=1,
    )
    assert low_fit["track"] == "INELIGIBLE"
    assert low_fit["eligible"] is False

    asi_pure = classify_alpha_submission_track(
        expr,
        sharpe=1.25,
        fitness=0.68,
        turnover=0.20,
        margin=0.0008,
        region="ASI",
        delay=1,
    )
    assert asi_pure["track"] == "POWER_POOL_PURE"
    assert asi_pure["pp_theme_match"] is True


def test_load_live_gold_catalog_excludes_unavailable_amr_from_accessible_regions() -> None:
    from worldquant_brain.consultant_rules import load_live_gold_catalog

    cat = load_live_gold_catalog()
    assert "AMR" in cat["regions_unavailable"]
    assert "AMR" not in cat["regions_accessible"]
    assert "USA" in cat["regions_accessible"]
    assert "CHN" in cat["regions_accessible"]


def test_flush_daily_candidates_prioritizes_combined_over_pure_and_caches_server_quota(tmp_path, monkeypatch) -> None:
    from worldquant_brain.brain_client import BrainClient

    db_path = tmp_path / "vault.db"
    monkeypatch.setenv("ALPHA_VAULT_DB_PATH", str(db_path))
    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "true")
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.setenv("BRAIN_SUBMIT_ORDER", "cluster_ladder")

    client = BrainClient(email="test@example.com", password="pw")
    client.authenticated = True
    today = client._today_brain_quota_day()

    # Stage: 1 sub-0.50 junk, 1 non-theme USA Pure PP, 1 Regular/Combined PP
    client.stage_candidate_for_daily_selection(
        "A_SUB05", "rank(close / adv20)", sharpe=1.20, fitness=0.33, turnover=0.15, margin=0.001,
        day_str=today, settings={"region": "USA", "delay": 1, "universe": "TOP3000", "simulationMode": "FULL"},
    )
    client.stage_candidate_for_daily_selection(
        "A_PURE_USA", "rank(ts_mean(returns, 20))", sharpe=1.25, fitness=0.65, turnover=0.18, margin=0.001,
        day_str=today, settings={"region": "USA", "delay": 1, "universe": "TOP3000", "simulationMode": "FULL"},
    )
    client.stage_candidate_for_daily_selection(
        "A_COMBINED", "group_rank(ts_scale(close / vwap, 60), subindustry)", sharpe=1.95, fitness=1.40, turnover=0.14, margin=0.0015,
        day_str=today, settings={"region": "USA", "delay": 1, "universe": "TOP3000", "simulationMode": "FULL"},
    )

    attempted: list[str] = []

    def _fake_submit(alpha_id: str, **kwargs):
        attempted.append(alpha_id)
        return {
            "success": False,
            "status": "SUBMISSION_CHECK_FAILED",
            "alpha_id": alpha_id,
            "error": "REGULAR_SUBMISSION=FAIL (value=4)",
        }

    monkeypatch.setattr(client, "submit_alpha", _fake_submit)
    res1 = client.flush_daily_candidates(day_str=today, max_daily_submissions=4)
    assert attempted == ["A_COMBINED"]
    assert res1 and res1[0].get("server_quota_exhausted") is True

    # Second call on the same EST day must short-circuit with zero submit_alpha calls
    attempted.clear()
    res2 = client.flush_daily_candidates(day_str=today, max_daily_submissions=4)
    assert res2 == []
    assert attempted == []


def test_reserve_retest_engine_blocks_amr_and_bad_vars(tmp_path) -> None:
    from worldquant_brain.reserve_retest_engine import ReserveRetestEngine

    db_path = tmp_path / "rre.db"
    eng = ReserveRetestEngine(db_path)
    eng.seed_jobs(
        [
            {"alpha_id": "R1", "expression": "rank(close / vwap)", "sharpe": 1.8, "fitness": 1.3, "region": "USA"},
            {"alpha_id": "R_BAD", "expression": "rank(adj_net_income_median / cap)", "sharpe": 1.9, "fitness": 1.4, "region": "USA"},
        ],
        max_ortho_pairs=0,
    )
    assert eng.enqueue_job(
        expression="rank(close / open)",
        settings={"region": "AMR", "universe": "TOP600", "delay": 1, "simulationMode": "QUICK"},
        job_type="MANUAL_TEST",
        priority=999.0,
    )
    popped = eng.pop_next_batch(batch_size=10)
    assert all((j.get("settings") or {}).get("region") != "AMR" for j in popped)
    assert all("adj_net_income_median" not in str(j.get("expression") or "").lower() for j in popped)


def test_two_stage_funnel_blocks_non_us_kb_runtime_field_mismatch(tmp_path, monkeypatch) -> None:
    from worldquant_brain.two_stage_funnel import TwoStageAlphaFunnel

    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    funnel = TwoStageAlphaFunnel(
        db_path=tmp_path / "funnel.db",
        base_settings={"region": "GBR", "universe": "TOP700", "delay": 1, "decay": 4, "neutralization": "INDUSTRY"},
    )
    ds_fields = {"pv1": ["close", "open", "volume", "vwap", "returns", "cap"], "other": ["oth1_sig"]}
    # Drain primary arms so kb_runtime is reached
    batch = funnel.next_batch(ds_fields, batch_size=20)
    for item in batch:
        if item.get("dataset_id") == "kb_runtime":
            expr = str(item.get("expression") or "").lower()
            assert "liabilities" not in expr
            assert "operating_income" not in expr
            assert "adj_net_income_median" not in expr


def test_dead_files_and_bad_multisim_field_removed() -> None:
    assert not (ROOT / "worldquant_brain" / "alpha_templates" / "price_volume_alpha.py").exists()
    assert not (ROOT / "scripts" / "check_live_testnet.py").exists()
    from worldquant_brain.multi_sim_client import CURATED_DATASET_FIELDS

    assert "adj_net_income_median" not in (CURATED_DATASET_FIELDS.get("analyst4") or ())
