from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest.mock import patch

from worldquant_brain.alpha_factory_v2 import AlphaFactoryV2, _sanitize_settings
from worldquant_brain.near_miss_rescuer import load_near_miss_rescue_batch


def test_afv2_enqueue_item_blocks_high_corr_and_boosts_high_pass(tmp_path: Path) -> None:
    db_path = tmp_path / "afv2_surrogate.db"
    factory = AlphaFactoryV2(db_path)
    sett = _sanitize_settings("USA", neut="SUBINDUSTRY", decay=4, quick_mode=True)

    with patch(
        "worldquant_brain.local_alpha_prescreener.score_alpha_with_surrogate",
        return_value={"ok": True, "surrogate_active": True, "pass_prob": 0.42, "corr_risk_prob": 0.91},
    ):
        with factory._connect() as conn:
            ok_blocked = factory._enqueue_item(
                conn,
                queue_type="STAGE2_EXPLOIT",
                expr="rank(ts_delta(close, 5))",
                settings=sett,
                priority=10.0,
                dataset_id="pv1",
                skip_diversity=True,
            )
            ok_full_allowed = factory._enqueue_item(
                conn,
                queue_type="FULL_PROMOTE",
                expr="rank(ts_delta(close, 10))",
                settings=sett,
                priority=10.0,
                dataset_id="pv1",
                skip_diversity=True,
            )
            row = conn.execute(
                "SELECT priority FROM afv2_queue WHERE expression = ?",
                ("rank(ts_delta(close, 10))",),
            ).fetchone()

    assert ok_blocked is False
    assert factory.metrics["surrogate_corr_rejected"] == 1
    assert ok_full_allowed is True
    assert row is not None
    assert abs(float(row[0]) - 11.0) < 1e-6


def test_near_miss_rescuer_filters_high_corr_and_attaches_surrogate_scores(tmp_path: Path) -> None:
    db_path = tmp_path / "rescuer_surrogate.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE brain_candidate_pool (
            alpha_id TEXT,
            expression TEXT,
            sharpe REAL,
            fitness REAL,
            turnover REAL,
            status TEXT,
            is_check_status TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE funnel_reference_db (
            expression TEXT,
            sharpe REAL,
            fitness REAL,
            turnover REAL,
            settings_json TEXT,
            outcome TEXT,
            reason TEXT,
            updated_at TEXT
        )
        """
    )
    sett_json = json.dumps({"region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "SUBINDUSTRY"})
    conn.execute(
        """
        INSERT INTO brain_candidate_pool
        (alpha_id, expression, sharpe, fitness, turnover, status, is_check_status)
        VALUES ('a1', 'rank(ts_delta(close, 5))', 1.65, 1.08, 0.25, 'FAILED_CORR', 'FAIL')
        """
    )
    conn.execute(
        """
        INSERT INTO funnel_reference_db
        (expression, sharpe, fitness, turnover, settings_json, outcome, reason, updated_at)
        VALUES ('rank(ts_delta(close, 5))', 1.65, 1.08, 0.25, ?, 'REJECTED', 'PROD_CORRELATION=0.81', '2026-12-19T12:00:00Z')
        """,
        (sett_json,),
    )
    conn.commit()
    conn.close()

    with patch(
        "worldquant_brain.local_alpha_prescreener.score_alpha_with_surrogate",
        return_value={"ok": True, "surrogate_active": True, "pass_prob": 0.31, "corr_risk_prob": 0.93},
    ):
        blocked_jobs = load_near_miss_rescue_batch(
            db_path,
            limit=5,
            max_surrogate_corr_risk=0.88,
        )
    assert blocked_jobs == []

    with patch(
        "worldquant_brain.local_alpha_prescreener.score_alpha_with_surrogate",
        return_value={"ok": True, "surrogate_active": True, "pass_prob": 0.44, "corr_risk_prob": 0.32},
    ):
        kept_jobs = load_near_miss_rescue_batch(
            db_path,
            limit=5,
            max_surrogate_corr_risk=0.88,
        )
    assert len(kept_jobs) >= 1
    assert kept_jobs[0]["surrogate_pass_prob"] == 0.44
    assert kept_jobs[0]["surrogate_corr_risk"] == 0.32


def test_crypto_panel_js_renders_reconciled_partial_fills_count() -> None:
    js_path = Path(__file__).resolve().parents[1] / "web_ui" / "static" / "js" / "crypto_panel.js"
    text = js_path.read_text(encoding="utf-8")
    assert "reconciled_partial_fills_count" in text
    assert "已核銷部分成交" in text
