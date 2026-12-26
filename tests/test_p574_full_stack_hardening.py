from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path

from crypto_trading.execution_drift_monitor import compute_implementation_shortfall
from crypto_trading.multi_symbol_runner import MultiSymbolBotManager
from notifications import line_bot_handler as lbh
from worldquant_brain.ai_tuned_pool_loader import (
    _PARSED_BATCH_CACHE,
    _RAW_LARGE_BATCH_CURSOR,
    _iter_batch_files,
    release_unsimulated_ai_tuned,
)
from worldquant_brain.consultant_rules import (
    P120_OFFICIAL_D0_MIN_SHARPE,
    P574_CHN_D0_MIN_SHARPE,
    compute_dynamic_slot_allocation,
    evaluate_consultant_alpha_quality,
)
from worldquant_brain.d0_and_ast_engine import (
    SQLiteEVPriorityQueue,
    _USA_D0_ALLOWED_NEUT,
    generate_usa_d0_candidates,
)
from worldquant_brain.fastexpr_linter import lint_fastexpr
from worldquant_brain.shared_constants import CHN_D0_MIN_SHARPE, OFFICIAL_D0_MIN_SHARPE
from worldquant_brain.underutilized_free_track import UnderutilizedFreeTrackProducer


def test_p574_ai_pool_dated_first_and_release_preserves_cache(tmp_path: Path) -> None:
    (tmp_path / "ai_tuned_batch_master.json").write_text("[]", encoding="utf-8")
    (tmp_path / "ai_tuned_batch_20261224_1000.json").write_text("[]", encoding="utf-8")
    (tmp_path / "ai_tuned_batch_20261223_0900.json").write_text("[]", encoding="utf-8")
    ordered = [p.name for p in _iter_batch_files(tmp_path)]
    assert ordered == [
        "ai_tuned_batch_20261224_1000.json",
        "ai_tuned_batch_20261223_0900.json",
        "ai_tuned_batch_master.json",
    ]
    _PARSED_BATCH_CACHE[("sentinel", 1, 1)] = [{"expression": "rank(close)"}]
    _RAW_LARGE_BATCH_CURSOR[("sentinel", "1")] = 42
    try:
        release_unsimulated_ai_tuned(tmp_path / "missing.db", ["abc"])
        assert ("sentinel", 1, 1) in _PARSED_BATCH_CACHE
        assert _RAW_LARGE_BATCH_CURSOR.get(("sentinel", "1")) == 42
    finally:
        _PARSED_BATCH_CACHE.pop(("sentinel", 1, 1), None)
        _RAW_LARGE_BATCH_CURSOR.pop(("sentinel", "1"), None)


def test_p574_evq_requeues_expired_popped_and_d0_neut_and_fe18(tmp_path: Path) -> None:
    q = SQLiteEVPriorityQueue(tmp_path / "evq.db")
    try:
        item = {
            "queue_id": "evq_test_popped",
            "expression": "rank(close)",
            "region": "USA",
            "delay": 0,
            "dataset_id": "pv1",
            "settings": {"region": "USA", "delay": 0, "decay": 2},
        }
        assert q.enqueue_batch([item]) == 1
        q._conn.execute(
            "UPDATE ev_priority_queue SET status = 'POPPED', created_at_utc = '2026-12-20T00:00:00Z' WHERE queue_id = ?",
            ("evq_test_popped",),
        )
        q._conn.commit()
        assert q.enqueue_batch([item]) == 1
        row = q._conn.execute("SELECT status FROM ev_priority_queue WHERE queue_id = ?", ("evq_test_popped",)).fetchone()
        assert row[0] == "PENDING"
    finally:
        q.close()

    for neut in ("SLOW_AND_FAST", "REVERSION_AND_MOMENTUM", "FAST", "SLOW"):
        assert neut in _USA_D0_ALLOWED_NEUT

    cands = generate_usa_d0_candidates(limit=24)
    assert len(cands) >= 12
    assert all("group_rank(vector_neut(" not in c["expression"] for c in cands)
    assert sum(1 for c in cands if c["theme"] == "option") <= 9

    lr = lint_fastexpr("group_rank(vector_neut(close, adv20), subindustry)", settings={"region": "USA", "delay": 0}, consultant_mode=True)
    assert "FE18" in lr.get("rules_triggered", []) or any("FE18" in w for w in lr.get("warnings", []))


def test_p574_d0_constants_turnover_and_slot_reserve() -> None:
    assert P120_OFFICIAL_D0_MIN_SHARPE == OFFICIAL_D0_MIN_SHARPE == 2.69
    assert P574_CHN_D0_MIN_SHARPE == CHN_D0_MIN_SHARPE == 3.49
    res_d0 = evaluate_consultant_alpha_quality(
        {
            "region": "USA",
            "delay": 0,
            "sharpe": 2.90,
            "fitness": 1.60,
            "turnover": 0.55,
            "margin": 0.001,
            "expression": "rank(close)",
        }
    )
    assert res_d0["max_turnover_allowed"] == 0.70
    assert not any("TURNOVER_OUT_OF_VALUE_FACTOR_RANGE" in r for r in res_d0["reasons"])

    alloc = compute_dynamic_slot_allocation([], unlocked_regions=["USA", "CHN", "EUR", "ASI"], total_slots=8)
    d0_slots = [s for s in alloc["exploration_slots"] if s.get("region") == "USA" and int(s.get("delay", 1)) == 0]
    assert len(d0_slots) >= 2


def test_p574_drift_monitor_filters_since_and_symbols(tmp_path: Path) -> None:
    dbp = tmp_path / "sys.db"
    conn = sqlite3.connect(str(dbp))
    conn.execute("CREATE TABLE idempotent_orders (exchange_order_id TEXT, symbol TEXT, side TEXT, order_type TEXT, price REAL)")
    conn.execute("CREATE TABLE orders (exchange_order_id TEXT, symbol TEXT, price REAL, amount REAL, cost REAL, fee REAL, status TEXT, timestamp TEXT)")
    conn.execute("INSERT INTO idempotent_orders VALUES ('old_sol', 'SOL/USDT', 'BUY', 'MARKET', 100.0)")
    conn.execute("INSERT INTO orders VALUES ('old_sol', 'SOL/USDT', 101.0, 1.0, 101.0, 0.1, 'FILLED', '2026-12-20T00:00:00Z')")
    conn.execute("INSERT INTO idempotent_orders VALUES ('new_eth', 'ETH/USDT', 'BUY', 'LIMIT', 2000.0)")
    conn.execute("INSERT INTO orders VALUES ('new_eth', 'ETH/USDT', 2000.0, 0.1, 200.0, 0.04, 'FILLED', '2026-12-24T00:00:00Z')")
    conn.commit()
    conn.close()

    rep = compute_implementation_shortfall(dbp, since_utc="2026-12-23T00:00:00Z", symbols=["ETH/USDT"])
    assert rep["ok"] is True
    assert rep["matched_orders"] == 1
    assert "ETH/USDT" in rep["top_symbols"]
    assert "SOL/USDT" not in rep["top_symbols"]


def test_p574_underutil_partial_advances_cursor_and_line_viable_empty(tmp_path: Path) -> None:
    cat = {
        "updated_at_utc": "2026-12-24T00:00:00+00:00",
        "excluded_regions": ["DEU", "GBR"],
        "by_region_delay": {"USA_D0": ["u_a"]},
        "by_region_dataset": {
            "USA_D0": {
                "ds_one": [{"id": "u_a", "type": "MATRIX", "coverage": 0.9, "alphaCount": 0}],
                "ds_two": [{"id": "u_a", "type": "MATRIX", "coverage": 0.9, "alphaCount": 0}],
            }
        },
    }
    cp = tmp_path / "cat.json"
    cp.write_text(json.dumps(cat), encoding="utf-8")
    prod = UnderutilizedFreeTrackProducer(catalog_path=cp)
    b = prod.next_batch(batch_size=10, preferred_region="USA", preferred_delay=0)
    assert 0 < len(b) < 10
    assert prod._ds_cursor.get("USA|D0") == 1

    elites = lbh._filter_consultant_elites({
        "miner_stats": {"last_flush_summary": {"stage": "VIABLE_EMPTY", "attempted": 0}},
        "pending_alphas": [
            {"alpha_id": "E1", "sharpe": 2.2, "fitness": 1.6, "turnover": 0.12, "score": 72.0, "region": "USA"}
        ],
    })
    assert len(elites) == 1
    assert elites[0]["alpha_id"] == "E1"


def test_p574_corr_immune_wiring_uses_should_block_candidate() -> None:
    from worldquant_brain.corr_immune import CorrImmuneTracker

    assert hasattr(CorrImmuneTracker, "should_block_candidate")
    assert not hasattr(CorrImmuneTracker, "is_blocked")

    repo_root = Path(__file__).resolve().parents[1]
    for rel in (
        "worldquant_brain/post_mortem_repair.py",
        "worldquant_brain/whitespace_discovery.py",
    ):
        txt = (repo_root / rel).read_text(encoding="utf-8")
        assert ".should_block_candidate(" in txt, rel
        assert ".is_blocked(" not in txt, rel
        if rel.endswith("post_mortem_repair.py"):
            assert "_logger." not in txt, rel
