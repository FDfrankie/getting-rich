"""Regression tests for P524 transient requeue parity, testPeriod QUICK promotion, and IND double-decay guard."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path


def test_p524_afv2_releases_daily_limit_and_promotes_testperiod_quick_without_double_decay(tmp_path: Path) -> None:
    from worldquant_brain.alpha_factory_v2 import AlphaFactoryV2

    db_path = tmp_path / "afv2_p524.db"
    af = AlphaFactoryV2(db_path=str(db_path))

    with af._connect() as conn:
        conn.execute(
            """
            INSERT INTO afv2_queue (sim_hash, queue_type, region, universe, dataset_id, archetype, expression, settings_json, priority, status, source_alpha_id, created_at)
            VALUES (?, 'STAGE1', 'USA', 'TOP3000', 'fundamental6', 'A01', 'rank(close)', '{}', 10.0, 'DISPATCHED', '', '2026-12-20T00:00:00+00:00')
            """,
            ("hash_daily_lim_1",),
        )
        conn.commit()
    af._tried_hashes.add("hash_daily_lim_1")

    res_daily = af.ingest_results(
        [
            {
                "success": False,
                "status": "FAILED",
                "error": "DAILY_SIM_LIMIT reached",
                "expression": "rank(close)",
                "dataset_id": "fundamental6",
                "_afv2_sim_hash": "hash_daily_lim_1",
                "settings": {"region": "USA", "delay": 1, "simulationMode": "QUICK"},
            }
        ]
    )
    assert res_daily["failed"] == 1
    assert "hash_daily_lim_1" not in af._tried_hashes
    with af._connect() as conn:
        row_q = conn.execute("SELECT status FROM afv2_queue WHERE sim_hash = 'hash_daily_lim_1'").fetchone()
    assert row_q is not None and row_q["status"] == "PENDING"

    ind_expr = "ts_decay_linear(group_rank(-ts_delta(close, 5) / adv20, subindustry), 6)"
    res_ind = af.ingest_results(
        [
            {
                "success": True,
                "alpha_id": "IND_QK_1",
                "stage": "AI_TUNED_QUICK",
                "dataset_id": "ai_tuned_pool",
                "expression": ind_expr,
                "sharpe": 1.95,
                "fitness": 1.35,
                "turnover": 0.39,
                "margin": 0.0014,
                "settings": {"region": "IND", "delay": 1, "testPeriod": "P2Y0M", "decay": 4, "neutralization": "SECTOR"},
            }
        ]
    )
    assert res_ind["promoted_full"] >= 1

    conn = sqlite3.connect(str(db_path))
    promo_rows = conn.execute(
        "SELECT expression, settings_json FROM afv2_queue WHERE queue_type = 'FULL_PROMOTE' AND source_alpha_id = 'IND_QK_1'"
    ).fetchall()
    conn.close()
    assert promo_rows
    promo_expr, promo_sett_raw = promo_rows[0]
    assert promo_expr.lower().count("ts_decay_linear(") == 1
    assert json.loads(promo_sett_raw).get("simulationMode") == "FULL"


def test_p524_miner_service_requeues_transient_reserve_retest_jobs() -> None:
    root = Path(__file__).resolve().parent.parent
    src = (root / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
    assert '_rre_st = "PENDING" if _rre_transient else "FAILED"' in src
    assert 'reserve_retest_engine.mark_job_done(str(r.get("job_id")), status=_rre_st)' in src
