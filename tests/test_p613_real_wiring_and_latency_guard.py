from __future__ import annotations

import ast
import math
import pathlib
from datetime import datetime, timezone

import pytest

from crypto_trading.execution_core import (
    BoundedEventLog,
    CancelResult,
    InstrumentSpec,
    OrderIntent,
    OrderState,
    RebalanceDecision,
    build_core_cancel_result,
    build_core_order_intent,
    build_core_order_state,
    build_cycle_latency_report,
    build_startup_heartbeat,
    evaluate_rebalance_decision,
    finite_positive,
)
from crypto_trading.reconciliation_service import ReconciliationService
from worldquant_brain.submission_ledger import read_quota_snapshot


def _count_real_calls(path: pathlib.Path, symbols: list[str]) -> dict[str, int]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    parent_map: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[child] = parent
    counts = {s: 0 for s in symbols}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else (
                node.func.attr if isinstance(node.func, ast.Attribute) else ""
            )
            if name in counts:
                parent = parent_map.get(node)
                if isinstance(parent, ast.Expr):
                    continue
                counts[name] += 1
    return counts


def test_anti_fake_wiring_ast_guard() -> None:
    root = pathlib.Path(__file__).resolve().parents[1]
    contracts = {
        "worldquant_brain/submit_api.py": ["_sl_read_quota_snapshot", "_sl_summarize_breakdown"],
        "worldquant_brain/miner_service.py": ["_ds_compute_weights", "_ds_extract_osmosis_gaps"],
        "notifications/line_bot_handler.py": [
            "_lv2_classify_command",
            "_lv2_format_quota_summary",
            "_lv2_format_today_submissions_lines",
            "_lv2_resolve_regular_count",
        ],
        "crypto_trading/reconciliation_service.py": ["_CoreCancelResult"],
        "crypto_trading/bot_runner.py": [
            "_ec_build_order_intent",
            "_ec_eval_rebalance_decision",
            "_ec_finite_positive",
        ],
        "crypto_trading/multi_symbol_runner.py": ["_ec_lat_rep"],
        "scripts/headless_crypto_bot.py": ["_ec_build_startup_hb"],
    }
    for rel, syms in contracts.items():
        counts = _count_real_calls(root / rel, syms)
        for s, c in counts.items():
            assert c >= 1, f"Fake/unused import detected in {rel}: {s} has {c} value-consuming Call nodes"


def test_execution_core_submodules_and_latency_budget() -> None:
    hb = build_startup_heartbeat(pid=12345, trading_mode="TradingMode.BINANCE_TESTNET", symbols=["BTC/USDT"])
    assert hb["status"] == "STARTING"
    assert hb["pid"] == 12345
    assert hb["cycle"] == 0
    assert hb["latency_breakdown_ms"]["budget_exceeded"] is False

    rep_fast = build_cycle_latency_report(
        total_ms=1450.0,
        sync_pos_ms=120.0,
        ohlcv_ms=400.0,
        book_ticker_ms=180.0,
        open_orders_ms=90.0,
        compute_ms=310.0,
        budget_ms=15000.0,
    )
    assert rep_fast["breakdown"]["fetch_ms"] == 790.0
    assert rep_fast["breakdown"]["exec_ms"] == 350.0
    assert rep_fast["breakdown"]["budget_exceeded"] is False

    rep_slow = build_cycle_latency_report(
        total_ms=20450.0,
        sync_pos_ms=1500.0,
        ohlcv_ms=12000.0,
        book_ticker_ms=1200.0,
        open_orders_ms=1069.0,
        compute_ms=2262.0,
        budget_ms=15000.0,
    )
    assert rep_slow["breakdown"]["budget_exceeded"] is True

    dec = evaluate_rebalance_decision(
        action="REBALANCE",
        current_weight=0.1,
        target_weight=0.2,
        equity_usdt=1000.0,
        mark_price=100.0,
        reason="test",
    )
    assert isinstance(dec, RebalanceDecision)
    assert dec.side == "BUY"
    assert math.isclose(dec.qty, 1.0, rel_tol=1e-9)
    assert finite_positive(float("nan"), 0.0) == 0.0
    assert finite_positive(2.5) == 2.5

    oi = build_core_order_intent(symbol="ETH/USDT", side="SELL", qty=0.5, price=2000.0, reduce_only=True)
    assert isinstance(oi, OrderIntent) and oi.reduce_only is True
    os_obj = build_core_order_state(order_id="o1", symbol="ETH/USDT", side="SELL", target_qty=0.5, filled_qty=0.5, status="FILLED")
    assert isinstance(os_obj, OrderState) and os_obj.remaining_qty == 0.0
    cr = build_core_cancel_result(success=True, order_id="o1", status="CANCELLED", reason="ok")
    assert isinstance(cr, CancelResult) and cr.success is True

    svc = ReconciliationService()
    svc.reconcile(
        local_balance=1000.0,
        remote_balance=1000.0,
        local_positions={},
        remote_positions={},
        local_orders=[],
        remote_orders=[{"id": "rm1", "status": "canceled", "symbol": "BTC/USDT"}],
    )
    assert len(svc._last_cancel_results) == 1
    assert isinstance(svc._last_cancel_results[0], CancelResult)
    assert svc._last_cancel_results[0].order_id == "rm1"


def test_submission_ledger_prod_schema_compatibility(tmp_path: pathlib.Path) -> None:
    import sqlite3

    db_p = tmp_path / "alpha_vault.db"
    with sqlite3.connect(db_p) as con:
        con.execute("CREATE TABLE brain_daily_quota_state (quota_day TEXT PRIMARY KEY, exhausted_regular INTEGER, exhausted_power_pool INTEGER)")
        con.execute("INSERT INTO brain_daily_quota_state VALUES ('2026-12-30', 1, 0)")
        con.execute("CREATE TABLE brain_daily_submissions (alpha_id TEXT PRIMARY KEY, submitted_date TEXT, submission_type TEXT)")
        con.executemany(
            "INSERT INTO brain_daily_submissions VALUES (?, ?, ?)",
            [("A1", "2026-12-30", "REGULAR"), ("A2", "2026-12-30", "POWER_POOL_PURE")],
        )
        con.commit()
    snap = read_quota_snapshot(db_p, day_est="2026-12-30")
    assert snap.exhausted_regular is True
    assert snap.regular_remaining == 0
    assert snap.power_pool_submitted == 1
    assert snap.power_pool_remaining == 1
