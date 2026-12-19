from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest.mock import patch

from worldquant_brain.alpha_factory_v2 import AlphaFactoryV2, _sanitize_settings
from worldquant_brain.fastexpr_linter import lint_fastexpr
from worldquant_brain.near_miss_rescuer import (
    build_near_miss_rescue_mutations,
    load_near_miss_rescue_batch,
)
from worldquant_brain.reserve_retest_engine import ReserveRetestEngine


def test_calibrated_corr_threshold_enforced_in_afv2_rescuer_and_reserve(tmp_path: Path) -> None:
    af_db = tmp_path / "afv2_cal.db"
    factory = AlphaFactoryV2(af_db)
    sett = _sanitize_settings("USA", neut="SUBINDUSTRY", decay=4, quick_mode=True)

    cal_score = {
        "ok": True,
        "surrogate_active": True,
        "pass_prob": 0.36,
        "corr_risk_prob": 0.18,
        "recommended_corr_threshold": 0.15,
    }
    with patch("worldquant_brain.local_alpha_prescreener.score_alpha_with_surrogate", return_value=cal_score):
        with factory._connect() as conn:
            blocked_s2 = factory._enqueue_item(
                conn,
                queue_type="STAGE2_EXPLOIT",
                expr="rank(ts_delta(close, 5))",
                settings=sett,
                priority=10.0,
                dataset_id="pv1",
                skip_diversity=True,
            )
            allowed_full = factory._enqueue_item(
                conn,
                queue_type="FULL_PROMOTE",
                expr="rank(ts_delta(close, 10))",
                settings=sett,
                priority=10.0,
                dataset_id="pv1",
                skip_diversity=True,
            )
    assert blocked_s2 is False
    assert allowed_full is True

    nm_db = tmp_path / "nm_cal.db"
    conn = sqlite3.connect(str(nm_db))
    conn.execute(
        "CREATE TABLE brain_candidate_pool (alpha_id TEXT, expression TEXT, sharpe REAL, fitness REAL, turnover REAL, status TEXT, is_check_status TEXT)"
    )
    conn.execute(
        "CREATE TABLE funnel_reference_db (expression TEXT, sharpe REAL, fitness REAL, turnover REAL, settings_json TEXT, outcome TEXT, reason TEXT, updated_at TEXT)"
    )
    sjson = json.dumps({"region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "SUBINDUSTRY"})
    conn.execute(
        "INSERT INTO brain_candidate_pool VALUES ('a1', 'rank(ts_delta(close, 5))', 1.65, 1.08, 0.25, 'FAILED_CORR', 'FAIL')"
    )
    conn.execute(
        "INSERT INTO funnel_reference_db VALUES ('rank(ts_delta(close, 5))', 1.65, 1.08, 0.25, ?, 'REJECTED', 'PROD_CORRELATION=0.81', '2026-12-19T12:00:00Z')",
        (sjson,),
    )
    conn.commit()
    conn.close()
    with patch("worldquant_brain.local_alpha_prescreener.score_alpha_with_surrogate", return_value=cal_score):
        assert load_near_miss_rescue_batch(nm_db, limit=5, max_surrogate_corr_risk=0.88) == []

    rr_db = tmp_path / "rr_cal.db"
    eng = ReserveRetestEngine(rr_db)
    conn = sqlite3.connect(str(rr_db))
    conn.execute(
        """
        INSERT INTO reserve_retest_queue
        (job_id, job_type, source_alpha_id, target_region, simulation_mode, expression, settings_json, priority, status, created_at, updated_at)
        VALUES ('j_cal', 'RESERVE_FULL', 'a1', 'USA', 'FULL', 'rank(ts_delta(close, 5))', ?, 20.0, 'PENDING', '2026-12-19T12:00:00Z', '2026-12-19T12:00:00Z')
        """,
        (sjson,),
    )
    conn.commit()
    conn.close()
    with patch("worldquant_brain.local_alpha_prescreener.score_alpha_with_surrogate", return_value=cal_score):
        assert eng.pop_next_batch(batch_size=2, max_surrogate_corr_risk=0.88) == []


def test_fe18_zscore_vneut_fe17_jpn_and_webui_surrogate_badge() -> None:
    expr = "ts_decay_linear(group_neutralize(rank(fnd109_quantitative_target_score), subindustry), 6)"
    muts = build_near_miss_rescue_mutations(
        expr,
        sharpe=3.94,
        fitness=7.34,
        turnover=0.16,
        fail_reason="FAILED_CORR;PROD_CORRELATION=0.81",
        region="JPN",
        current_neutralization="SUBINDUSTRY",
    )
    by_strat = {m["strategy"]: m for m in muts}
    vneut_expr = by_strat["corr_breaker_vneut"]["expression"]
    assert vneut_expr.startswith("winsorize(zscore(vector_neut(")

    res_jpn_on = lint_fastexpr(
        vneut_expr,
        {"region": "JPN", "universe": "TOP1600", "delay": 1, "maxTrade": "ON", "neutralization": "SUBINDUSTRY", "decay": 4, "truncation": 0.04},
        consultant_mode=True,
    )
    assert "FE18" not in (res_jpn_on.get("rules_triggered") or [])
    assert "FE17" not in (res_jpn_on.get("rules_triggered") or [])

    res_jpn_off = lint_fastexpr(
        "rank(ts_delta(close, 10))",
        {"region": "JPN", "universe": "TOP1600", "delay": 1, "maxTrade": "OFF", "neutralization": "SUBINDUSTRY", "decay": 4, "truncation": 0.05},
        consultant_mode=True,
    )
    assert res_jpn_off["ok"] is False
    assert "FE17" in (res_jpn_off.get("rules_triggered") or [])

    js_path = Path(__file__).resolve().parents[1] / "web_ui" / "static" / "js" / "brain_panel.js"
    text = js_path.read_text(encoding="utf-8")
    assert "d.surrogate_model" in text
    assert "Surrogate: ON" in text
