from __future__ import annotations

from pathlib import Path

from quant_core.multiple_testing import cauchy_combination_pvalue
from worldquant_brain.d0_and_ast_engine import SQLiteEVPriorityQueue


def test_cauchy_one_sided_tail_preserves_strong_signal() -> None:
    assert cauchy_combination_pvalue([1e-6, 1.0]) < 0.01
    assert abs(cauchy_combination_pvalue([0.5, 0.5]) - 0.5) < 1e-6


def test_evq_requeue_ids_restores_popped_rows(tmp_path: Path) -> None:
    db_p = tmp_path / "evq.db"
    q = SQLiteEVPriorityQueue(db_p)
    try:
        q.enqueue_batch([
            {
                "expression": "rank(close)",
                "region": "USA",
                "delay": 1,
                "universe": "TOP3000",
                "dataset_id": "pv1",
                "neutralization": "SUBINDUSTRY",
                "decay": 4,
                "truncation": 0.04,
                "ev_per_sec": 1.0,
                "source": "TEST",
            }
        ])
        popped = q.pop_top_slots(n_slots=1)
        assert len(popped) == 1
        qid = popped[0]["queue_id"]
        assert q.requeue_ids([qid]) == 1
        again = q.pop_top_slots(n_slots=1)
        assert len(again) == 1 and again[0]["queue_id"] == qid
    finally:
        q.close()
