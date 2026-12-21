"""Regression tests for P539 post_mortem_repair unseen queue_id advancement and EVQ FULL simulationMode preservation."""
from __future__ import annotations

import json
from pathlib import Path

from worldquant_brain.d0_and_ast_engine import SQLiteEVPriorityQueue
from worldquant_brain.miner_service import _pop_kb_ev_priority_batch
from worldquant_brain.post_mortem_repair import run_post_mortem_auto_repair


def test_p539_post_mortem_skips_already_queued_and_advances_to_new_failures(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    fb_path = tmp_path / "failed_checks_feedback.json"
    evq_path = tmp_path / "ev_priority_queue.db"
    vault_path = tmp_path / "vault.json"
    vault_path.write_text("{}", encoding="utf-8")

    fb_payload = {
        "recent_failures": [
            {
                "alpha_id": "old1",
                "region": "USA",
                "expression": "rank(ts_delta(close, 5))",
                "settings": {"region": "USA", "delay": 1, "universe": "TOP3000", "neutralization": "SUBINDUSTRY", "decay": 4, "truncation": 0.04},
                "failed_codes": ["OLD_SIMULATION"],
            },
            {
                "alpha_id": "old2",
                "region": "GLB",
                "expression": "rank(ts_zscore(volume, 20))",
                "settings": {"region": "GLB", "delay": 1, "universe": "TOP3000", "neutralization": "FAST", "decay": 4, "truncation": 0.04},
                "failed_codes": ["OLD_SIMULATION"],
            },
            {
                "alpha_id": "old3",
                "region": "IND",
                "expression": "rank(ts_mean(returns, 20))",
                "settings": {"region": "IND", "delay": 1, "universe": "TOP500", "neutralization": "INDUSTRY", "decay": 6, "truncation": 0.04},
                "failed_codes": ["OLD_SIMULATION"],
            },
        ]
    }
    fb_path.write_text(json.dumps(fb_payload), encoding="utf-8")

    rep1 = run_post_mortem_auto_repair(
        feedback_path=fb_path,
        db_path=tmp_path / "missing_vault.db",
        vault_path=vault_path,
        queue_db_path=evq_path,
        out_report_path=None,
        max_repairs=1,
        max_corr_risk=0.99,
    )
    assert rep1["survivors_count"] == 1
    assert rep1["enqueued_changes"] == 1

    rep2 = run_post_mortem_auto_repair(
        feedback_path=fb_path,
        db_path=tmp_path / "missing_vault.db",
        vault_path=vault_path,
        queue_db_path=evq_path,
        out_report_path=None,
        max_repairs=1,
        max_corr_risk=0.99,
    )
    assert rep2["survivors_count"] == 1
    assert rep2["enqueued_changes"] == 1
    assert rep2["reject_counts"].get("ALREADY_QUEUED", 0) >= 1


def test_p539_evq_pop_preserves_full_mode_and_separates_quick_from_full(tmp_path: Path) -> None:
    qdb = tmp_path / "ev_priority_queue.db"
    q = SQLiteEVPriorityQueue(qdb)
    try:
        q.enqueue_batch([
            {
                "queue_id": "pm_full_1",
                "expression": "rank(ts_delta(close, 5))",
                "region": "USA",
                "delay": 1,
                "universe": "TOP3000",
                "dataset_id": "post_mortem_repair",
                "neutralization": "SUBINDUSTRY",
                "decay": 4,
                "truncation": 0.04,
                "ev_per_sec": 0.90,
                "source": "POST_MORTEM:FIX_OLD_SIM_REFRESH",
                "settings": {
                    "region": "USA",
                    "delay": 1,
                    "universe": "TOP3000",
                    "neutralization": "SUBINDUSTRY",
                    "decay": 4,
                    "truncation": 0.04,
                    "simulationMode": "FULL",
                    "testPeriod": "P0Y0M",
                },
            },
            {
                "queue_id": "ws_quick_1",
                "expression": "rank(ts_zscore(volume, 20))",
                "region": "USA",
                "delay": 1,
                "universe": "TOP3000",
                "dataset_id": "kb_ws_usa",
                "neutralization": "SUBINDUSTRY",
                "decay": 4,
                "truncation": 0.04,
                "ev_per_sec": 0.80,
                "source": "WHITESPACE_KB_USA_D1",
                "settings": {
                    "region": "USA",
                    "delay": 1,
                    "universe": "TOP3000",
                    "neutralization": "SUBINDUSTRY",
                    "decay": 4,
                    "truncation": 0.04,
                    "simulationMode": "QUICK",
                },
            },
        ])
        assert q.existing_queue_ids() == {"pm_full_1", "ws_quick_1"}
    finally:
        q.close()

    batch_full = _pop_kb_ev_priority_batch(limit=8, state_dir=tmp_path, homogeneous_region=True)
    assert len(batch_full) == 1
    assert batch_full[0]["job_id"] == "pm_full_1"
    assert batch_full[0]["stage"] == "POST_MORTEM_FULL_REFRESH"
    assert batch_full[0]["settings"]["simulationMode"] == "FULL"
    assert batch_full[0]["settings"]["testPeriod"] == "P0Y0M"

    batch_quick = _pop_kb_ev_priority_batch(limit=8, state_dir=tmp_path, homogeneous_region=True)
    assert len(batch_quick) == 1
    assert batch_quick[0]["job_id"] == "ws_quick_1"
    assert batch_quick[0]["stage"] == "KB_EV_PRIORITY_QUEUE"
    assert batch_quick[0]["settings"]["simulationMode"] == "QUICK"
    assert "testPeriod" not in batch_quick[0]["settings"]
