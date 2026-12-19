from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from crypto_trading.execution_drift_monitor import compute_implementation_shortfall
from scripts.kb_hypothesis_factory import _default_settings, run_kb_hypothesis_factory
from worldquant_brain.crash_guard import SubmoduleCircuitBreaker


def test_p490_kb_factory_region_universes_and_missing_guard_isolation(tmp_path: Path) -> None:
    assert _default_settings("ASI", 1)["universe"] == "MINVOL1M"
    assert _default_settings("GLB", 1)["universe"] == "TOP3000"
    assert _default_settings("CHN", 1)["universe"] == "TOP2000U"
    assert _default_settings("CHN", 1)["maxTrade"] == "ON"
    assert _default_settings("EUR", 1)["universe"] == "TOP2500"
    assert _default_settings("AMR", 1)["universe"] == "TOP600"
    assert _default_settings("DEU", 1)["universe"] == "TOP300"

    kdir = tmp_path / "kb"
    kdir.mkdir()
    digest = {
        "distilled_fastexpr_and_rules_top120": [
            {
                "id": "d_asi",
                "track": "BRAIN",
                "domain": "ASI equity",
                "formula_or_rule": "winsorize(zscore(ts_decay_linear(divide(cashflow_op, assets), 6)), std=3.0)",
            }
        ]
    }
    (kdir / "brain_quant_kb_ai_digest.json").write_text(json.dumps(digest), encoding="utf-8", newline="\n")
    rep = run_kb_hypothesis_factory(
        kb_dir=kdir,
        queue_db_path=tmp_path / "evq.db",
        feedback_path=tmp_path / "nonexistent_fb.json",
        vault_path=tmp_path / "nonexistent_vault.json",
        out_report_path=tmp_path / "rep.json",
        max_per_shard=10,
    )
    assert rep["extracted_fastexpr"] == 1
    assert rep["survivors_count"] == 1
    assert rep["top_survivors_preview"][0]["settings"]["universe"] == "MINVOL1M"
    assert rep["top_survivors_preview"][0]["settings"]["maxTrade"] == "ON"


def test_p490_crash_guard_thread_safe_concurrent_failures(tmp_path: Path) -> None:
    breaker = SubmoduleCircuitBreaker(state_dir=tmp_path, trip_threshold=3, cooldown_sec=60.0)
    errors: list[Exception] = []

    def _worker(idx: int) -> None:
        try:
            breaker.record_failure("worker_sub", reason=f"err_{idx}", now_ts=100.0 + idx)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    st = breaker.status(now_ts=120.0)
    assert st["worker_sub"]["total_failures"] == 6
    assert st["worker_sub"]["currently_open"] is True


def test_p490_execution_drift_filters_unit_test_and_paper_rows(tmp_path: Path) -> None:
    db = tmp_path / "sys.db"
    conn = sqlite3.connect(str(db))
    conn.executescript(
        """
        CREATE TABLE idempotent_orders (exchange_order_id TEXT, symbol TEXT, side TEXT, order_type TEXT, price REAL);
        CREATE TABLE orders (exchange_order_id TEXT, symbol TEXT, side TEXT, order_type TEXT, price REAL, amount REAL, cost REAL, fee REAL, status TEXT, timestamp TEXT);
        CREATE TABLE trade_logs (action TEXT, pnl REAL, reason TEXT, exchange_order_id TEXT);
        INSERT INTO idempotent_orders VALUES ('ex1', 'XRP/USDT', 'BUY', 'LIMIT', 1.0);
        INSERT INTO orders VALUES ('ex1', 'XRP/USDT', 'BUY', 'LIMIT', 1.0, 100.0, 100.0, 10.0, 'FILLED', '2026-12-20T00:00:00Z');
        INSERT INTO trade_logs VALUES ('CLOSE_LONG', 20.0, 'tp', 'ex1');
        INSERT INTO trade_logs VALUES ('CLOSE_LONG', 9999.0, 'unit_test', 'ex_t');
        INSERT INTO trade_logs VALUES ('CLOSE_LONG', 9999.0, 'paper', 'PAPER_1');
        """
    )
    conn.commit()
    conn.close()

    res = compute_implementation_shortfall(db, slippage_alert_bps=5.0, fee_ratio_alert=0.35)
    assert res["ok"] is True
    assert any("HIGH_FEE_TO_ABS_PNL:0.500" in a for a in res["alerts"])
