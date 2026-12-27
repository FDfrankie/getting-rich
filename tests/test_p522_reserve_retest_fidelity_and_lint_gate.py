"""Regression tests for P522 ReserveRetestEngine fidelity, D0 decay, FE20/lint gate, and submit_api requeue."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def test_p522_reserve_full_retest_preserves_backfill_d0_decay_and_prevents_fe20(tmp_path: Path) -> None:
    from worldquant_brain.reserve_retest_engine import ReserveRetestEngine

    db_path = tmp_path / "rre_p522.db"
    eng = ReserveRetestEngine(db_path)

    samples = [
        {
            "alpha_id": "D0_PRESERVE",
            "expression": "ts_decay_linear(group_rank(ts_backfill(fnd6_ebitda, 60), subindustry), 4)",
            "region": "USA",
            "sharpe": 2.2,
            "fitness": 1.5,
            "turnover": 0.30,
            "settings": {"region": "USA", "delay": 0, "decay": 0, "truncation": 0.08, "neutralization": "SUBINDUSTRY"},
            "preserve_expression": True,
        },
        {
            "alpha_id": "D1_DEFAULT_STRIP",
            "expression": "group_rank(ts_backfill(fnd6_ebitda, 60), subindustry)",
            "region": "USA",
            "sharpe": 1.9,
            "fitness": 1.3,
            "turnover": 0.15,
            "settings": {"region": "USA", "delay": 1, "decay": 2, "truncation": 0.08, "neutralization": "SUBINDUSTRY"},
        },
    ]

    with patch("worldquant_brain.reserve_retest_engine.load_live_gold_catalog", return_value={"regions_accessible": ["USA"], "regions_unavailable": []}), \
         patch("worldquant_brain.reserve_retest_engine._is_reserve_expr_region_valid", return_value=True), \
         patch("worldquant_brain.fastexpr_linter.lint_fastexpr", return_value={"ok": True}), \
         patch("worldquant_brain.two_stage_funnel.contains_locked_above_gold_operator", return_value=False):
        inserted = eng.seed_jobs(samples, unlocked_regions=["USA"], max_full_retest=5, max_port_sources=0, max_ortho_pairs=0)

    assert inserted == 2
    conn = sqlite3.connect(str(db_path))
    rows = {
        r[0]: (r[1], json.loads(r[2]))
        for r in conn.execute(
            "SELECT source_alpha_id, expression, settings_json FROM reserve_retest_queue WHERE job_type = 'RESERVE_FULL_RETEST'"
        ).fetchall()
    }
    conn.close()

    d0_expr, d0_sett = rows["D0_PRESERVE"]
    assert "ts_backfill(fnd6_ebitda, 60)" in d0_expr
    assert "ts_backfill(fnd6_ebitda, 60)" in d0_expr
    assert int(d0_sett["delay"]) == 0
    assert int(d0_sett["decay"]) == 0

    d1_expr, d1_sett = rows["D1_DEFAULT_STRIP"]
    assert "ts_backfill(" not in d1_expr
    assert int(d1_sett["delay"]) == 1
    assert int(d1_sett["decay"]) >= 6


def test_p522_reserve_full_retest_blocks_lint_failures_and_ortho_respects_unsupported_neut(tmp_path: Path) -> None:
    from worldquant_brain.reserve_retest_engine import ReserveRetestEngine

    db_path = tmp_path / "rre_p522_lint.db"
    eng = ReserveRetestEngine(db_path)

    bad_sample = [
        {
            "alpha_id": "BAD_LINT",
            "expression": "rank(close / vwap)",
            "region": "USA",
            "sharpe": 2.0,
            "fitness": 1.3,
            "turnover": 0.12,
            "settings": {"region": "USA", "delay": 1},
            "preserve_expression": True,
        }
    ]
    with patch("worldquant_brain.reserve_retest_engine.load_live_gold_catalog", return_value={"regions_accessible": ["USA"], "regions_unavailable": []}), \
         patch("worldquant_brain.reserve_retest_engine._is_reserve_expr_region_valid", return_value=True), \
         patch("worldquant_brain.fastexpr_linter.lint_fastexpr", return_value={"ok": False, "errors": ["FE20"]}), \
         patch("worldquant_brain.two_stage_funnel.contains_locked_above_gold_operator", return_value=False):
        inserted = eng.seed_jobs(bad_sample, unlocked_regions=["USA"], max_full_retest=5, max_port_sources=0, max_ortho_pairs=0)
    assert inserted == 0

    ortho_samples = [
        {"alpha_id": "O1", "expression": "rank(close / vwap)", "region": "USA", "sharpe": 2.1, "fitness": 1.3, "turnover": 0.12},
        {"alpha_id": "O2", "expression": "rank(ts_delta(close, 5) / adv20)", "region": "USA", "sharpe": 2.0, "fitness": 1.2, "turnover": 0.12},
    ]
    mock_prof = SimpleNamespace(unsupported_neutralizations=("CROWDING",))
    with patch("worldquant_brain.reserve_retest_engine.load_live_gold_catalog", return_value={"regions_accessible": ["USA"], "regions_unavailable": []}), \
         patch("worldquant_brain.reserve_retest_engine._is_reserve_expr_region_valid", return_value=True), \
         patch("worldquant_brain.reserve_retest_engine.get_region_profile", return_value=mock_prof), \
         patch("worldquant_brain.fastexpr_linter.lint_fastexpr", return_value={"ok": True}), \
         patch("worldquant_brain.two_stage_funnel.contains_locked_above_gold_operator", return_value=False), \
         patch("worldquant_brain.multi_sim_client.is_non_numeric_metadata_field", return_value=False):
        inserted_ortho = eng.seed_jobs(ortho_samples, unlocked_regions=["USA"], max_full_retest=0, max_port_sources=0, max_ortho_pairs=1)

    assert inserted_ortho > 0
    conn = sqlite3.connect(str(db_path))
    neuts = [
        json.loads(r[0]).get("neutralization")
        for r in conn.execute("SELECT settings_json FROM reserve_retest_queue WHERE job_type = 'RESERVE_ORTHO_EVOLVE'").fetchall()
    ]
    conn.close()
    assert neuts and all(str(n).upper() != "CROWDING" for n in neuts)


def test_p522_submit_api_requeue_passes_settings_and_preserve_expression() -> None:
    root = Path(__file__).resolve().parent.parent
    src = (root / "worldquant_brain" / "submit_api.py").read_text(encoding="utf-8")
    assert src.count('"preserve_expression": True') >= 2
    assert '"settings": _qk_sett' in src
    assert '"turnover": safe_float(chk.get("turnover"), 0.0)' in src
