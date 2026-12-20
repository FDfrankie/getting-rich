from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from scripts.quant_ops_cli import run_superalpha_baskets
from worldquant_brain.ai_tuned_pool_loader import load_ai_tuned_pool_batch
from worldquant_brain.alpha_factory_v2 import AlphaFactoryV2
from worldquant_brain.crash_guard import SubmoduleCircuitBreaker
from worldquant_brain.d0_and_ast_engine import ASTFamilyPruner, SQLiteEVPriorityQueue
from worldquant_brain.miner_service import _pop_kb_ev_priority_batch


def test_miner_kb_ev_queue_pop_and_breaker(tmp_path: Path) -> None:
    qdb = tmp_path / "ev_priority_queue.db"
    q = SQLiteEVPriorityQueue(qdb)
    q.enqueue_batch([
        {
            "queue_id": f"ev_{i}",
            "expression": f"winsorize(zscore(ts_decay_linear(divide(cashflow_op, assets), {4 + i})), std=3.0)",
            "region": "IND" if i < 3 else "USA",
            "delay": 1,
            "ev_per_sec": 0.05 + 0.01 * i,
        }
        for i in range(6)
    ])
    q.close()

    popped = _pop_kb_ev_priority_batch(limit=4, state_dir=tmp_path, max_per_region=2)
    assert len(popped) == 4
    assert all(it["stage"] == "KB_EV_PRIORITY_QUEUE" for it in popped)
    assert all(it["settings"]["simulationMode"] == "QUICK" for it in popped)
    assert sum(1 for it in popped if it["settings"]["region"] == "USA") == 2
    assert sum(1 for it in popped if it["settings"]["region"] == "IND") == 2

    cb = SubmoduleCircuitBreaker(state_dir=tmp_path, trip_threshold=2, cooldown_sec=60.0)
    cb.record_failure("ai_tuned_pool_loader", reason="boom1", now_ts=100.0)
    assert not cb.is_open("ai_tuned_pool_loader", now_ts=101.0)
    cb.record_failure("ai_tuned_pool_loader", reason="boom2", now_ts=102.0)
    assert cb.is_open("ai_tuned_pool_loader", now_ts=110.0)


def test_ai_tuned_pool_loader_ast_family_pruner(tmp_path: Path) -> None:
    pool_dir = tmp_path / "pool"
    pool_dir.mkdir()
    batch = {
        "batch_id": "20261220_0100",
        "candidates": [
            {
                "expression": "winsorize(zscore(ts_decay_linear(divide(close, volume), 5)), std=3.0)",
                "settings": {"region": "IND", "universe": "TOP500", "delay": 1, "decay": 4, "neutralization": "SUBINDUSTRY", "truncation": 0.04},
            },
            {
                "expression": "winsorize(zscore(ts_decay_linear(divide(open, adv20), 20)), std=3.0)",
                "settings": {"region": "IND", "universe": "TOP500", "delay": 1, "decay": 4, "neutralization": "SUBINDUSTRY", "truncation": 0.04},
            },
            {
                "expression": "group_rank(ts_decay_linear(subtract(cashflow_op, debt), 8), industry)",
                "settings": {"region": "IND", "universe": "TOP500", "delay": 1, "decay": 6, "neutralization": "INDUSTRY", "truncation": 0.04},
            },
        ],
    }
    (pool_dir / "ai_tuned_batch_20261220_0100.json").write_text(json.dumps(batch), encoding="utf-8", newline="\n")
    db = tmp_path / "vault.db"
    pruner = ASTFamilyPruner(max_similarity=0.80)
    out = load_ai_tuned_pool_batch(
        db,
        limit=10,
        pool_dir=pool_dir,
        enable_pre_sim_guard=False,
        enable_ast_pruner=True,
        ast_pruner=pruner,
    )
    assert len(out) == 2
    exprs = [x["expression"] for x in out]
    assert any("group_rank" in e for e in exprs)
    assert sum(1 for e in exprs if "divide(" in e) == 1


def test_alpha_factory_v2_usa_d0_engine_merge(tmp_path: Path) -> None:
    af = AlphaFactoryV2(db_path=tmp_path / "afv2.db", batch_size=9)
    batch = af.build_usa_d0_batch(
        {"pv1": ["close", "open", "high", "low", "volume", "vwap", "returns", "cap", "adv20"]},
        batch_size=9,
    )
    assert len(batch) == 9
    assert all(it["settings"]["region"] == "USA" and it["settings"]["delay"] == 0 for it in batch)
    themes = {it.get("archetype") for it in batch if it.get("_d0_engine")}
    assert "USA_D0_PV" in themes
    assert "USA_D0_FUNDAMENTAL" in themes
    assert "USA_D0_OPTION" in themes


def test_superalpha_baskets_cli(tmp_path: Path) -> None:
    vault = {
        "consultant_reserve": [],
        "submitted": [
            {
                "alpha_id": f"sa_{i}",
                "expression": f"winsorize(zscore(f_{i} / f_{i + 20}), std=3.0)",
                "sharpe": 2.2 + 0.1 * i,
                "fitness": 1.3 + 0.05 * i,
                "turnover": 0.18,
                "settings": {"region": "USA", "universe": "TOP3000", "delay": 1},
            }
            for i in range(20)
        ],
        "bronze_submittable_worst_first": [],
    }
    vp = tmp_path / "vault.json"
    out_p = tmp_path / "sa.json"
    vp.write_text(json.dumps(vault), encoding="utf-8", newline="\n")
    rc = run_superalpha_baskets(["--vault", str(vp), "--out", str(out_p), "--basket-size", "10", "--num-baskets", "2"])
    assert rc == 0
    assert out_p.is_file()
    data = json.loads(out_p.read_text(encoding="utf-8"))
    assert len(data["baskets"]) == 2
