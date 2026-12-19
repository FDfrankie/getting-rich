from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from crypto_trading.execution_drift_monitor import (
    compute_implementation_shortfall,
    simulate_maker_fill_sensitivity,
)
from scripts.kb_hypothesis_factory import classify_kb_record, run_kb_hypothesis_factory
from worldquant_brain.crash_guard import SubmoduleCircuitBreaker, record_structured_crash
from worldquant_brain.d0_and_ast_engine import (
    ASTFamilyPruner,
    SQLiteEVPriorityQueue,
    build_superalpha_basket_candidates,
    canonical_ast_skeleton,
    family_similarity,
    generate_usa_d0_candidates,
    validate_usa_d0_expression,
)


def test_crash_guard_and_circuit_breaker(tmp_path: Path) -> None:
    try:
        raise RuntimeError("synthetic miner failure")
    except RuntimeError as exc:
        evt = record_structured_crash(
            exc,
            state_dir=tmp_path,
            component="miner_unit",
            trip_threshold=3,
            cooldown_sec=60.0,
        )
    assert evt["exc_type"] == "RuntimeError"
    assert evt["traceback_line_count"] >= 1
    assert evt["traceback_line_count"] <= 50
    assert (tmp_path / "miner_crash_events.jsonl").is_file()

    breaker = SubmoduleCircuitBreaker(state_dir=tmp_path, trip_threshold=3, cooldown_sec=60.0)
    assert not breaker.is_open("sub_a", now_ts=100.0)
    breaker.record_failure("sub_a", reason="e1", now_ts=100.0)
    breaker.record_failure("sub_a", reason="e2", now_ts=101.0)
    assert not breaker.is_open("sub_a", now_ts=102.0)
    breaker.record_failure("sub_a", reason="e3", now_ts=103.0)
    assert breaker.is_open("sub_a", now_ts=120.0)
    assert not breaker.is_open("sub_a", now_ts=200.0)
    breaker.record_success("sub_a", now_ts=201.0)
    assert not breaker.is_open("sub_a", now_ts=202.0)


def test_usa_d0_engine_validation_and_generation() -> None:
    cands = generate_usa_d0_candidates(18)
    assert len(cands) == 18
    themes = {c["theme"] for c in cands}
    assert themes == {"pv", "fundamental", "option"}
    for c in cands:
        res = validate_usa_d0_expression(c["expression"], c["settings"])
        assert res["ok"], f"{c['id']} failed: {res['issues']}"

    bad = validate_usa_d0_expression(
        "fnd6_oancf",
        {"region": "USA", "delay": 0, "decay": 0, "truncation": 0.12, "neutralization": "MARKET"},
    )
    assert not bad["ok"]
    assert any("fnd6_oancf" in msg for msg in bad["issues"])
    assert any("truncation_above_0.05" in msg for msg in bad["issues"])
    assert any("neutralization_not_allowed" in msg for msg in bad["issues"])


def test_ast_family_pruner_and_similarity() -> None:
    e1 = "winsorize(zscore(ts_decay_linear(divide(close, volume), 5)), std=3.0)"
    e2 = "winsorize(zscore(ts_decay_linear(divide(open, adv20), 20)), std=3.0)"
    e3 = "group_rank(subtract(cashflow_op, debt), industry)"
    assert canonical_ast_skeleton(e1) == canonical_ast_skeleton(e2)
    assert family_similarity(e1, e2) == 1.0
    assert family_similarity(e1, e3) < 0.5

    pruner = ASTFamilyPruner(max_similarity=0.80)
    pruner.seed_failed([e1], prefix="FB")
    kept, pruned, stats = pruner.prune_batch(
        [{"expression": e2, "id": "dup"}, {"expression": e3, "id": "novel"}]
    )
    assert len(kept) == 1 and kept[0]["id"] == "novel"
    assert len(pruned) == 1 and pruned[0]["id"] == "dup"
    assert stats["pruned"] == 1


def test_superalpha_basket_builder_and_ev_queue(tmp_path: Path) -> None:
    vault = {
        "consultant_reserve": [
            {
                "alpha_id": f"a_{i}",
                "expression": f"winsorize(zscore(field_{i} / field_{i + 10}), std=3.0)",
                "sharpe": 2.0 + 0.1 * i,
                "fitness": 1.2 + 0.05 * i,
                "turnover": 0.18 + 0.01 * i,
                "settings": {"region": ["USA", "EUR", "IND", "JPN"][i % 4], "delay": 1},
            }
            for i in range(12)
        ],
        "submitted": [],
        "bronze_submittable_worst_first": [],
    }
    vp = tmp_path / "vault.json"
    out_p = tmp_path / "baskets.json"
    vp.write_text(json.dumps(vault), encoding="utf-8", newline="\n")
    res = build_superalpha_basket_candidates(vp, out_path=out_p, basket_size=6, num_baskets=2, max_weight=0.25)
    assert out_p.is_file()
    assert len(res["baskets"]) == 2
    assert all(m["weight"] <= 0.2501 for m in res["baskets"][0]["members"])

    q = SQLiteEVPriorityQueue(tmp_path / "evq.db")
    q.enqueue_batch([
        {"queue_id": f"id_{i}", "expression": f"rank(f_{i})", "region": "USA" if i < 6 else "IND", "ev_per_sec": float(i + 1) * 0.01}
        for i in range(10)
    ])
    popped = q.pop_top_slots(n_slots=4, max_per_region=2)
    assert len(popped) == 4
    ind_cnt = sum(1 for r in popped if r["region"] == "IND")
    usa_cnt = sum(1 for r in popped if r["region"] == "USA")
    assert ind_cnt == 2 and usa_cnt == 2
    q.record_negative("h1", "TEST", "LINT_FAIL", expression="close", region="USA")
    st = q.stats()
    assert st["negative_hypotheses"] == 1
    assert st["queue_by_status"]["POPPED"] == 4
    q.close()


def test_execution_drift_monitor_and_maker_sensitivity(tmp_path: Path) -> None:
    sens = simulate_maker_fill_sensitivity(turnover_events=100, notional_per_event=1000.0, gross_pnl_usdt=500.0, base_equity=5000.0)
    assert sens["optimal_fill_prob"] == 1.0
    assert sens["max_savings_vs_taker_usdt"] > 0.0

    db = tmp_path / "sys.db"
    conn = sqlite3.connect(str(db))
    conn.executescript(
        """
        CREATE TABLE idempotent_orders (exchange_order_id TEXT, symbol TEXT, side TEXT, order_type TEXT, price REAL);
        CREATE TABLE orders (exchange_order_id TEXT, symbol TEXT, side TEXT, order_type TEXT, price REAL, amount REAL, cost REAL, fee REAL, status TEXT, timestamp TEXT);
        CREATE TABLE trade_logs (pnl REAL);
        INSERT INTO idempotent_orders VALUES ('ex1', 'BTC/USDT', 'BUY', 'MARKET', 100.0);
        INSERT INTO orders VALUES ('ex1', 'BTC/USDT', 'BUY', 'MARKET', 100.1, 10.0, 1001.0, 0.5, 'FILLED', '2026-12-20T00:00:00Z');
        INSERT INTO trade_logs VALUES (20.0);
        """
    )
    conn.commit()
    conn.close()
    res = compute_implementation_shortfall(db, slippage_alert_bps=5.0)
    assert res["ok"] is True
    assert res["matched_orders"] == 1
    assert round(res["implementation_shortfall"]["mean_bps"], 2) == 10.0
    assert any("HIGH_IMPLEMENTATION_SHORTFALL" in a for a in res["alerts"])


def test_kb_hypothesis_factory_routing(tmp_path: Path) -> None:
    assert classify_kb_record({"track": "CRYPTO", "title": "funding rate arb"}) == "CRYPTO_DERIVATIVES"
    assert classify_kb_record({"track": "BRAIN", "title": "equity accruals factor"}) == "BRAIN_EQUITY"

    kdir = tmp_path / "kb"
    kdir.mkdir()
    digest = {
        "distilled_fastexpr_and_rules_top120": [
            {
                "id": "d1",
                "track": "BRAIN",
                "domain": "IND equity",
                "formula_or_rule": "winsorize(zscore(ts_decay_linear(divide(cashflow_op, assets), 6)), std=3.0)",
            },
            {
                "id": "d2",
                "track": "BRAIN",
                "domain": "USA equity",
                "formula_or_rule": "bad_unknown_op((unbalanced",
            },
            {
                "id": "d3",
                "track": "CRYPTO",
                "domain": "perpetual funding rate",
                "formula_or_rule": "short high funding when oi rises",
            },
        ]
    }
    (kdir / "brain_quant_kb_ai_digest.json").write_text(json.dumps(digest), encoding="utf-8", newline="\n")
    rep = run_kb_hypothesis_factory(
        kb_dir=kdir,
        queue_db_path=tmp_path / "evq.db",
        feedback_path=tmp_path / "missing_fb.json",
        vault_path=tmp_path / "missing_vault.json",
        out_report_path=tmp_path / "rep.json",
        max_per_shard=10,
    )
    assert rep["crypto_rules_seen"] == 1
    assert rep["extracted_fastexpr"] >= 1
    assert (tmp_path / "rep.json").is_file()
