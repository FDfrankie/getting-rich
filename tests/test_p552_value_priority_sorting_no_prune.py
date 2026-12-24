"""Unit tests for P552 value-priority sorting of AI-tuned pool (zero pruning, auto re-sort on additions)."""
from __future__ import annotations

import json
from pathlib import Path

import scripts.consolidate_ai_tuned_pool as consol
import worldquant_brain.ai_tuned_pool_loader as loader


def test_p552_consolidate_keeps_all_items_and_sorts_highest_value_first(tmp_path: Path) -> None:
    pool_dir = tmp_path / "ai_tuned_alphas"
    pool_dir.mkdir(parents=True, exist_ok=True)
    items = [
        {"expression": "rank(close)", "settings": {"region": "USA", "delay": 1}, "priority": 50, "source": "legacy"},
        {"expression": "vector_neut(rank(close), rank(vwap))", "settings": {"region": "GLB", "delay": 1}, "priority": 95, "source": "7gate", "ev_score": 0.8},
        {"expression": "rank(ts_delta(close, 3))", "settings": {"region": "USA", "delay": 0}, "priority": 90, "source": "expert_gap", "ev_score": 0.9},
        {"expression": "rank(open / close)", "settings": {"region": "USA", "delay": 1}, "priority": 80, "source": "power_pool"},
    ]
    (pool_dir / "ai_tuned_batch_20261221_2230.json").write_text(json.dumps(items), encoding="utf-8")
    summary = consol.consolidate_pool(tmp_path, db_path=tmp_path / "missing.db", apply_changes=True)
    assert summary["kept_pending"] == 4
    assert summary["sorted_by_value"] is True
    saved = json.loads((pool_dir / "ai_tuned_batch_master.json").read_text(encoding="utf-8"))
    assert len(saved) == 4
    assert saved[0]["settings"]["region"] == "USA" and saved[0]["settings"]["delay"] == 0
    assert saved[1]["settings"]["region"] == "GLB"
    assert saved[-1]["priority"] == 50


def test_p552_raw_item_value_rank_orders_expert_gap_and_high_ev_first() -> None:
    low = {"expression": "rank(close)", "settings": {"region": "USA", "delay": 1}, "priority": 60, "ev_score": 0.1}
    mid = {"expression": "vector_neut(rank(close), rank(vwap))", "settings": {"region": "EUR", "delay": 1}, "priority": 92, "source": "7gate", "ev_score": 0.7}
    high = {"expression": "rank(ts_delta(close, 2))", "settings": {"region": "USA", "delay": 0}, "priority": 90, "source": "expert_gap", "ev_score": 0.85}
    ranked = sorted([low, mid, high], key=loader._compute_raw_item_value_rank, reverse=True)
    assert ranked[0] is high
    assert ranked[1] is mid
    assert ranked[2] is low
