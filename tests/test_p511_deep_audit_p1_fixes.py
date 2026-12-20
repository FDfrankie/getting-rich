from __future__ import annotations

import sqlite3
from pathlib import Path

from crypto_trading.execution_drift_monitor import compute_implementation_shortfall
from worldquant_brain.account_telemetry import compute_telemetry_submission_bonus
from worldquant_brain.fastexpr_linter import _extract_func_calls, _split_top_args, lint_fastexpr
from worldquant_brain.pre_sim_guard import PreSimSevenGateGuard


def test_p511_fastexpr_quote_aware_and_nested_fe12() -> None:
    calls = _extract_func_calls('bucket(rank(cap), range="0.1,1,0.1")', "bucket")
    assert len(calls) == 1
    args = _split_top_args(calls[0])
    assert len(args) == 2
    assert args[1] == 'range="0.1,1,0.1"'

    res = lint_fastexpr(
        "group_rank(ts_delta(ts_backfill(capex, 60) / cap, 2), subindustry)",
        settings={"region": "USA", "delay": 1, "decay": 0, "neutralization": "SUBINDUSTRY"},
        consultant_mode=True,
    )
    assert "FE12" in res["rules_triggered"]


def test_p511_pre_sim_guard_nested_short_window() -> None:
    guard = PreSimSevenGateGuard(vault_path=None, feedback_path=None)
    res = guard.evaluate(
        "group_rank(ts_delta(ts_backfill(capex, 60) / cap, 2), subindustry)",
        settings={"region": "USA", "delay": 1, "decay": 0, "truncation": 0.05},
    )
    assert res["passed"] is False
    assert res["blocked_gate"] == "HIGH_TURNOVER_D1_DIFF"


def test_p511_account_telemetry_exact_category_match() -> None:
    tel = {"pyramid_missing_themes": ["USA D0 pv"]}
    hit = compute_telemetry_submission_bonus(
        region="USA", delay=0, category="pv", telemetry=tel
    )
    assert hit["pyramid_gap_hit"] is True
    miss = compute_telemetry_submission_bonus(
        region="USA", delay=0, category="us", telemetry=tel
    )
    assert miss["pyramid_gap_hit"] is False


def test_p511_execution_drift_dedups_orders_join(tmp_path: Path) -> None:
    dbp = tmp_path / "sys.db"
    conn = sqlite3.connect(str(dbp))
    try:
        conn.execute(
            "CREATE TABLE idempotent_orders (exchange_order_id TEXT, symbol TEXT, side TEXT, order_type TEXT, price REAL)"
        )
        conn.execute(
            "CREATE TABLE orders (exchange_order_id TEXT, price REAL, amount REAL, cost REAL, fee REAL, status TEXT, timestamp TEXT)"
        )
        conn.execute(
            "INSERT INTO idempotent_orders VALUES ('OID1', 'ETH/USDT', 'BUY', 'LIMIT', 2000.0)"
        )
        conn.execute(
            "INSERT INTO orders VALUES ('OID1', 2000.0, 1.0, 2000.0, 0.4, 'FILLED', '2026-12-20T00:00:00Z')"
        )
        conn.execute(
            "INSERT INTO orders VALUES ('OID1', 2000.0, 1.0, 2000.0, 0.4, 'FILLED', '2026-12-20T00:00:00Z')"
        )
        conn.commit()
    finally:
        conn.close()
    rep = compute_implementation_shortfall(dbp)
    assert rep["ok"] is True
    assert rep["matched_orders"] == 1
