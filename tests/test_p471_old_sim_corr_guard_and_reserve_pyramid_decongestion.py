"""Unit tests for P471 OLD_SIMULATION corr guard and reserve pyramid decongestion."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest.mock import patch


def test_p471_reserve_retest_decongests_usa_and_hardens_ortho(tmp_path: Path) -> None:
    from worldquant_brain.reserve_retest_engine import ReserveRetestEngine

    db_path = tmp_path / "alpha_vault.db"
    engine = ReserveRetestEngine(db_path)

    sample_alphas = [
        {
            "alpha_id": "USA_A1",
            "expression": "rank(close / vwap)",
            "region": "USA",
            "sharpe": 2.1,
            "fitness": 1.3,
            "turnover": 0.26,
            "settings": {"region": "USA", "delay": 1, "neutralization": "SUBINDUSTRY", "truncation": 0.08, "decay": 2},
        },
        {
            "alpha_id": "USA_A2",
            "expression": "rank(ts_delta(close, 5) / adv20)",
            "region": "USA",
            "sharpe": 2.0,
            "fitness": 1.2,
            "turnover": 0.15,
            "settings": {"region": "USA", "delay": 1, "neutralization": "INDUSTRY", "truncation": 0.08, "decay": 2},
        },
        {
            "alpha_id": "EUR_B1",
            "expression": "rank(close / vwap)",
            "region": "EUR",
            "sharpe": 2.1,
            "fitness": 1.3,
            "turnover": 0.15,
            "settings": {"region": "EUR", "delay": 1, "neutralization": "COUNTRY", "truncation": 0.08, "decay": 4},
        },
    ]

    with patch("worldquant_brain.reserve_retest_engine.load_live_gold_catalog", return_value={"regions_accessible": ["USA", "EUR", "JPN"], "regions_unavailable": []}), \
         patch("worldquant_brain.reserve_retest_engine._is_reserve_expr_region_valid", return_value=True), \
         patch("worldquant_brain.local_alpha_prescreener.is_pure_pv_fastexpr", return_value=True), \
         patch("worldquant_brain.fastexpr_linter.lint_fastexpr", return_value={"ok": True}), \
         patch("worldquant_brain.two_stage_funnel.contains_locked_above_gold_operator", return_value=False), \
         patch("worldquant_brain.multi_sim_client.is_non_numeric_metadata_field", return_value=False):
        inserted = engine.seed_jobs(sample_alphas, unlocked_regions=["USA", "EUR", "JPN"], max_full_retest=3, max_port_sources=3, max_ortho_pairs=2)

    assert inserted > 0

    conn = sqlite3.connect(str(db_path))
    rows = conn.execute(
        "SELECT job_type, target_region, expression, settings_json, priority FROM reserve_retest_queue"
    ).fetchall()
    conn.close()

    usa_full = [r for r in rows if r[0] == "RESERVE_FULL_RETEST" and r[1] == "USA"]
    eur_full = [r for r in rows if r[0] == "RESERVE_FULL_RETEST" and r[1] == "EUR"]
    jpn_port = [r for r in rows if r[0] == "RESERVE_10REGION_PORT" and r[1] == "JPN"]
    usa_ortho = [r for r in rows if r[0] == "RESERVE_ORTHO_EVOLVE" and r[1] == "USA"]

    assert usa_full and eur_full and jpn_port and usa_ortho

    a1_row = [r for r in usa_full if "vwap" in r[2]][0]
    assert "ts_target_tvr_decay(" in a1_row[2]
    a1_sett = json.loads(a1_row[3])
    assert float(a1_sett["truncation"]) <= 0.04
    assert int(a1_sett["decay"]) >= 6

    assert eur_full[0][4] > jpn_port[0][4] > a1_row[4]

    vneut_rows = [r for r in usa_ortho if "vector_neut" in r[2]]
    assert vneut_rows
    for r in vneut_rows:
        assert "winsorize(vector_neut(" in r[2]
        sett = json.loads(r[3])
        assert sett["neutralization"] == "CROWDING"
        assert float(sett["truncation"]) <= 0.04
        assert int(sett["decay"]) >= 6
        assert jpn_port[0][4] > r[4]


def test_p471_submit_api_contains_old_sim_corr_guard() -> None:
    root = Path(__file__).resolve().parent.parent
    src = (root / "worldquant_brain" / "submit_api.py").read_text(encoding="utf-8")
    assert "P471_OLD_SIM_CORR_SKIP" in src
    assert "_p471_has_corr_fail" in src
    assert "PROD_CORRELATION" in src
    assert "SELF_CORRELATION" in src
