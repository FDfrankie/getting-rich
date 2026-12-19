from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from notifications.line_bot_handler import _build_deep_diagnostic_report


def test_p478_miner_service_preserves_adaptive_cooled_regions_during_fast_drain() -> None:
    src = Path("worldquant_brain/miner_service.py").read_text(encoding="utf-8")
    assert "_adaptive_cooled_regs: list[str] = []" in src
    assert "elif _p434_fast_drain or _p426_drain_old_turn:\n                                        _eff_ai_excl = list(_adaptive_cooled_regs)" in src
    assert "if (not _ai_tuned_b) and _eff_ai_excl:" in src
    assert "exclude_regions=_fb_excl" in src


def test_p478_line_deep_diagnostic_honors_ledger_reconciliation_log(tmp_path: Path) -> None:
    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)

    (dp / "brain_pending_status.json").write_text(
        json.dumps({"miner_stats": {"mined": 100, "completed": 90, "near_miss": 10, "accepted": 2, "submitted": 1}, "pyramid_coverage": {"filled_pyramids": 3, "total_blueprint_pyramids": 31}}),
        encoding="utf-8",
    )
    (dp / "crypto_pnl_status.json").write_text(
        json.dumps({"exchange": {"monitored_symbols": ["XRP/USDT", "SOL/USDT"]}, "reconciliation": {"partial_fill_qty_mismatches": 1, "sqlite_clean_realized_pnl_usdt": -137.4, "exchange_recent_net_usdt": 162.86}}),
        encoding="utf-8",
    )

    db_p = state_dir / "system_state.db"
    conn = sqlite3.connect(str(db_p))
    conn.execute("CREATE TABLE orders (exchange_order_id TEXT, amount REAL, status TEXT)")
    conn.execute("CREATE TABLE idempotent_orders (exchange_order_id TEXT, amount REAL, state TEXT)")
    conn.execute("CREATE TABLE ledger_reconciliation_log (reconcile_key TEXT, action TEXT, exchange_order_id TEXT, details_json TEXT)")
    conn.execute("INSERT INTO orders VALUES ('1086608323', 101.44, 'filled')")
    conn.execute("INSERT INTO idempotent_orders VALUES ('1086608323', 275.88, 'filled')")
    conn.execute("INSERT INTO ledger_reconciliation_log VALUES ('partial_fill:1086608323', 'MARK_PARTIALLY_FILLED', '1086608323', '{}')")
    conn.commit()
    conn.close()

    report = _build_deep_diagnostic_report(tmp_path, state_dir)
    assert "0 異常" in report
