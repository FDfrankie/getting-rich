from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from worldquant_brain.near_miss_rescuer import (
    build_near_miss_rescue_mutations,
    load_near_miss_rescue_batch,
)


def test_build_mutations_for_failed_checks_corr_and_high_to_pending() -> None:
    vneut_expr = "group_neutralize(vector_neut(rank(close), rank(volume)), subindustry)"
    check_muts = build_near_miss_rescue_mutations(
        vneut_expr,
        sharpe=4.54,
        fitness=23.72,
        turnover=0.1111,
        fail_reason="FAILED_CHECKS",
        region="USA",
    )
    strategies = {m["strategy"]: m for m in check_muts}
    assert "check_neut_sector_trunc04" in strategies
    assert strategies["check_neut_sector_trunc04"]["neutralization"] == "SECTOR"
    assert strategies["check_neut_sector_trunc04"]["truncation"] == 0.04
    assert "check_winsorize_trunc04" in strategies
    assert "corr_breaker_vneut" not in strategies
    assert not any(str(m["expression"]).startswith("rank(vector_neut(") for m in check_muts)

    corr_expr = "group_neutralize(regression_proj(rank(close), rank(vwap), 60), subindustry)"
    corr_muts = build_near_miss_rescue_mutations(
        corr_expr,
        sharpe=2.31,
        fitness=3.26,
        turnover=0.04,
        fail_reason="FAILED_CORR",
        region="USA",
    )
    corr_strats = {m["strategy"]: m for m in corr_muts}
    assert corr_strats["corr_neut_ortho"]["neutralization"] == "STATISTICAL"
    assert corr_strats["corr_neut_risk_theme"]["neutralization"] == "SLOW_AND_FAST"
    assert "ts_regression(" in corr_strats["corr_tsreg_returns"]["expression"]
    assert "vector_neut(" in corr_strats["corr_breaker_vneut"]["expression"]
    glb_corr_strats = {
        m["strategy"]: m
        for m in build_near_miss_rescue_mutations(corr_expr, sharpe=2.1, fitness=2.8, turnover=0.05, fail_reason="FAILED_CORR", region="GLB")
    }
    assert glb_corr_strats["corr_neut_risk_theme"]["neutralization"] == "FAST"

    high_to_expr = "rank(ts_delta(close, 3))"
    to_muts = build_near_miss_rescue_mutations(
        high_to_expr,
        sharpe=6.97,
        fitness=3.50,
        turnover=0.50,
        fail_reason="PENDING_HIGH_TO",
        region="IND",
    )
    to_strats = {m["strategy"]: m for m in to_muts}
    assert "tvr_decay6" in to_strats
    assert to_strats["tvr_decay8_trunc05"]["decay"] == 8
    assert to_strats["tvr_decay8_trunc05"]["truncation"] == 0.05
    assert "tvr_hump01" in to_strats
    assert "tvr_target15" in to_strats
    assert "vol_regime_gate" not in to_strats


def test_load_rescue_batch_harvests_candidate_pool_with_settings_and_dedupe(tmp_path: Path) -> None:
    db = tmp_path / "alpha_vault.db"
    conn = sqlite3.connect(str(db))
    conn.execute(
        """CREATE TABLE brain_candidate_pool (
            alpha_id TEXT PRIMARY KEY, expression TEXT NOT NULL, sharpe REAL NOT NULL,
            fitness REAL NOT NULL, turnover REAL NOT NULL, status TEXT NOT NULL
        )"""
    )
    conn.execute(
        """CREATE TABLE funnel_reference_db (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            expression TEXT, sharpe REAL, fitness REAL, turnover REAL,
            settings_json TEXT, outcome TEXT, created_at TEXT
        )"""
    )
    usa_expr = "group_neutralize(rank(close / open), subindustry)"
    ind_expr = "rank(ts_delta(vwap, 2))"
    amr_expr = "rank(high - low)"
    conn.executemany(
        "INSERT INTO brain_candidate_pool VALUES (?, ?, ?, ?, ?, ?)",
        [
            ("FC1", usa_expr, 4.10, 18.50, 0.12, "FAILED_CHECKS"),
            ("FR1", usa_expr, 2.25, 3.10, 0.05, "FAILED_CORR"),
            ("HT1", ind_expr, 6.50, 4.20, 0.55, "PENDING"),
            ("AMR1", amr_expr, 3.00, 3.00, 0.10, "FAILED_CHECKS"),
        ],
    )
    conn.executemany(
        "INSERT INTO funnel_reference_db (expression, sharpe, fitness, turnover, settings_json, outcome, created_at) VALUES (?, ?, ?, ?, ?, ?, datetime('now'))",
        [
            (usa_expr, 4.10, 18.50, 0.12, json.dumps({"region": "USA", "universe": "TOP3000", "delay": 1}), "PASSED"),
            (ind_expr, 6.50, 4.20, 0.55, json.dumps({"region": "IND", "universe": "TOP500", "delay": 1}), "PASSED"),
            (amr_expr, 3.00, 3.00, 0.10, json.dumps({"region": "AMR", "universe": "TOP600", "delay": 1}), "PASSED"),
        ],
    )
    conn.commit()
    conn.close()

    jobs = load_near_miss_rescue_batch(db, limit=20, min_sharpe=1.30, min_fitness=0.70)
    assert len(jobs) >= 4
    assert all(j["region"] in ("USA", "IND", "AMR") for j in jobs)
    assert all((j.get("settings") or {}).get("simulationMode") == "FULL" for j in jobs)
    assert any(j["region"] == "IND" and (j.get("settings") or {}).get("universe") == "TOP500" for j in jobs)
    assert any(
        j["region"] == "USA"
        and (j.get("settings") or {}).get("neutralization") in ("SECTOR", "STATISTICAL", "COUNTRY", "CROWDING", "SUBINDUSTRY", "INDUSTRY")
        and float((j.get("settings") or {}).get("truncation") or 1.0) <= 0.05
        for j in jobs
    )

    second = load_near_miss_rescue_batch(db, limit=12, min_sharpe=1.30, min_fitness=0.70)
    assert second == []
