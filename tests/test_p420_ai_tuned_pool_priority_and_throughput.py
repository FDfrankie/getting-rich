from __future__ import annotations

import json
from pathlib import Path


def test_p420_miner_service_fresh_ai_streak_boost() -> None:
    src = Path("worldquant_brain/miner_service.py").read_text(encoding="utf-8")
    assert "P420_AI_STREAK_BOOST" in src
    assert "_p420_ai_streak_cap = 8 if _has_fresh_ai_batch else 4" in src
    assert "(_producer_rr[\"ai_streak\"] < _p420_ai_streak_cap)" in src


def test_p420_ai_tuned_pool_loader_prioritizes_usa_d0_expert_gap(tmp_path: Path, monkeypatch) -> None:
    from worldquant_brain import ai_tuned_pool_loader as loader

    pool_dir = tmp_path / "ai_tuned_alphas"
    pool_dir.mkdir()
    db_path = tmp_path / "vault.db"

    d1_items = [
        {
            "parent_alpha_id": f"d1_{i}",
            "priority": 100,
            "expression": f"hump(group_neutralize(vector_neut(rank(ts_zscore(close, {10 + i})), rank(returns)), subindustry), hump=0.006)",
            "settings": {
                "region": "USA",
                "universe": "TOP3000",
                "delay": 1,
                "decay": 4,
                "neutralization": "CROWDING",
                "truncation": 0.04,
                "simulationMode": "FULL",
            },
        }
        for i in range(6)
    ]
    d0_signals = [
        "vwap - close",
        "high - low",
        "close - open",
        "volume / (adv20 + 1.0)",
        "(close - low) / (high - low + 0.0001)",
        "(vwap - open) / (close + 0.0001)",
    ]
    d0_items = [
        {
            "parent_alpha_id": f"d0_{i}",
            "priority": 100,
            "expression": f"hump(group_neutralize(vector_neut(rank(ts_zscore({d0_signals[i]}, 15)), rank(returns)), subindustry), hump=0.006)",
            "settings": {
                "region": "USA",
                "universe": "TOP3000",
                "delay": 0,
                "decay": 4,
                "neutralization": "CROWDING",
                "truncation": 0.04,
                "simulationMode": "FULL",
            },
        }
        for i in range(6)
    ]

    (pool_dir / "ai_tuned_batch_20261218_1750.json").write_text(
        json.dumps({"batch_id": "test_mix", "candidates": d1_items + d0_items}),
        encoding="utf-8",
    )

    monkeypatch.setattr(loader, "_LAST_DISPATCHED_REG_BY_DB", {})
    batch = loader.load_ai_tuned_pool_batch(db_path, limit=6, pool_dir=pool_dir)
    assert len(batch) == 6
    assert all(int(x["settings"]["delay"]) == 0 for x in batch)
    assert all(x["settings"]["region"] == "USA" for x in batch)
