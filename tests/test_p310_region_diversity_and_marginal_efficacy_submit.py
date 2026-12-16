#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

from worldquant_brain import account_telemetry as at


def test_marginal_efficacy_prefers_new_pyramid_and_different_region() -> None:
    gbr_new = at.compute_marginal_efficacy_priority(
        region="GBR",
        delay=1,
        category="analyst",
        sharpe=1.68,
        fitness=1.18,
        turnover=0.21,
        margin=0.0010,
        pyr_submitted_count=0,
        reg_submitted_count=0,
        today_regions={"IND"},
        live_pyr_mult=1.4,
    )
    ind_crowded = at.compute_marginal_efficacy_priority(
        region="IND",
        delay=1,
        category="pv",
        sharpe=2.95,
        fitness=2.12,
        turnover=0.40,
        margin=0.0010,
        pyr_submitted_count=4,
        reg_submitted_count=8,
        today_regions={"IND"},
        live_pyr_mult=1.0,
    )
    assert gbr_new["opens_new_pyramid"] is True
    assert gbr_new["opens_new_region"] is True
    assert gbr_new["track_bonus"] > ind_crowded["track_bonus"] + 50.0
    assert gbr_new["shortlist_bonus"] > ind_crowded["shortlist_bonus"] + 2.0


def test_interleave_candidates_by_region_spreads_regions_and_deprioritizes_today() -> None:
    rows = [
        {"alpha_id": "I1", "region": "IND", "score": 72.0},
        {"alpha_id": "I2", "region": "IND", "score": 70.0},
        {"alpha_id": "I3", "region": "IND", "score": 60.0},
        {"alpha_id": "U1", "region": "USA", "score": 50.0},
        {"alpha_id": "G1", "region": "GBR", "score": 49.0},
        {"alpha_id": "A1", "region": "ASI", "score": 45.0},
    ]
    spread = at.interleave_candidates_by_region(rows)
    assert [r["region"] for r in spread[:4]] == ["IND", "USA", "GBR", "ASI"]

    spread_after_ind = at.interleave_candidates_by_region(rows, today_regions={"IND"})
    assert [r["region"] for r in spread_after_ind[:3]] == ["USA", "GBR", "ASI"]
    assert spread_after_ind[3]["region"] == "IND"


def test_format_elite_list_block_diversifies_regions_in_top_5() -> None:
    pending = {
        "pending_alphas": [
            {"alpha_id": "IND1", "region": "IND", "category": "pv", "sharpe": 2.95, "fitness": 2.12, "turnover": 0.40, "score": 72.3},
            {"alpha_id": "IND2", "region": "IND", "category": "pv", "sharpe": 2.31, "fitness": 1.73, "turnover": 0.27, "score": 70.4},
            {"alpha_id": "IND3", "region": "IND", "category": "pv", "sharpe": 2.33, "fitness": 1.48, "turnover": 0.30, "score": 60.9},
            {"alpha_id": "IND4", "region": "IND", "category": "pv", "sharpe": 2.55, "fitness": 1.47, "turnover": 0.44, "score": 57.9},
            {"alpha_id": "IND5", "region": "IND", "category": "pv", "sharpe": 1.97, "fitness": 1.30, "turnover": 0.31, "score": 51.3},
            {"alpha_id": "USA1", "region": "USA", "category": "model", "sharpe": 1.76, "fitness": 1.42, "turnover": 0.025, "score": 50.8},
            {"alpha_id": "GBR1", "region": "GBR", "category": "analyst", "sharpe": 1.68, "fitness": 1.18, "turnover": 0.216, "score": 49.2},
            {"alpha_id": "ASI1", "region": "ASI", "category": "other", "sharpe": 2.25, "fitness": 1.17, "turnover": 0.138, "score": 40.0},
        ]
    }
    block = at.format_elite_list_block(pending, limit=5)
    assert "[IND" in block
    assert "[USA" in block
    assert "[GBR" in block
    assert "[ASI" in block
    assert "IND1" in block and "USA1" in block and "GBR1" in block and "ASI1" in block


def test_submit_api_wires_p310_region_diversity_and_efficacy() -> None:
    root = Path(__file__).resolve().parent.parent
    src = (root / "worldquant_brain" / "submit_api.py").read_text(encoding="utf-8")
    assert "compute_marginal_efficacy_priority" in src
    assert "interleave_candidates_by_region" in src
    assert "_today_submitted_regions" in src
    assert "_p310_efficacy_slot2_ok" in src
