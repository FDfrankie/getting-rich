"""Regression tests for P540 EVQ FULL batch cap, POST_MORTEM_FULL_REFRESH transient requeue, and whitespace telemetry persistence."""
from __future__ import annotations

from pathlib import Path

from worldquant_brain.d0_and_ast_engine import SQLiteEVPriorityQueue


def test_p540_evq_homogeneous_full_batch_capped_at_6(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("BRAIN_FULL_SIM_SAFE_BATCH_SIZE", raising=False)
    qdb = tmp_path / "ev_priority_queue.db"
    q = SQLiteEVPriorityQueue(qdb)
    try:
        items = [
            {
                "queue_id": f"pm_full_{i}",
                "expression": f"rank(ts_delta(close, {i + 2}))",
                "region": "USA",
                "delay": 1,
                "universe": "TOP3000",
                "dataset_id": "post_mortem_repair",
                "neutralization": "SUBINDUSTRY",
                "decay": 4,
                "truncation": 0.04,
                "ev_per_sec": 0.90 - i * 0.01,
                "source": "POST_MORTEM:FIX_OLD_SIM_REFRESH",
                "settings": {"region": "USA", "delay": 1, "universe": "TOP3000", "simulationMode": "FULL", "testPeriod": "P0Y0M"},
            }
            for i in range(10)
        ]
        assert q.enqueue_batch(items) == 10
        popped = q.pop_top_slots(n_slots=10, homogeneous_region=True)
        assert len(popped) == 6
        assert q.stats()["queue_by_status"].get("PENDING", 0) == 4
    finally:
        q.close()


def test_p540_miner_service_requeues_post_mortem_full_refresh_and_cfe_keeps_ws_node() -> None:
    root = Path(__file__).resolve().parent.parent
    ms_src = (root / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
    assert '("KB_EV_PRIORITY_QUEUE", "POST_MORTEM_FULL_REFRESH")' in ms_src

    cfe_src = (root / "quant_core" / "continuous_feedback_engine.py").read_text(encoding="utf-8")
    assert '"reason": "EVQ_SUFFICIENT"' in cfe_src
    assert '"skipped": True' in cfe_src
