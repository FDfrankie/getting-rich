from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from notifications import line_bot_handler
from scripts.sweep_all_unsubmitted_alphas_v3 import _is_hard_blocked
from web_ui.telemetry_reader import TelemetryReaderMixin
from worldquant_brain.whitespace_discovery import run_whitespace_discovery


def test_sweep_is_hard_blocked_catches_old_sim_and_cluster_error() -> None:
    ok_old, r_old = _is_hard_blocked({"OLD_SIMULATION": {"result": "FAIL"}}, is_pure_pp=True)
    assert ok_old is True and r_old == "OLD_SIMULATION"
    ok_ct, r_ct = _is_hard_blocked({"CLUSTER_TEST": {"result": "ERROR"}}, is_pure_pp=False)
    assert ok_ct is True and r_ct == "CLUSTER_TEST=ERROR"
    ok_clean, r_clean = _is_hard_blocked({"CONCENTRATED_WEIGHT": {"result": "PASS"}}, is_pure_pp=False)
    assert ok_clean is False and r_clean == ""


def test_whitespace_discovery_skips_existing_evq_queue_ids(tmp_path: Path) -> None:
    vp = tmp_path / "vault.json"
    sp = tmp_path / "seeds.json"
    qdb = tmp_path / "evq.db"
    vp.write_text(json.dumps({"submitted": [], "consultant_reserve": []}), encoding="utf-8")
    expr = "rank(close / vwap)"
    sp.write_text(
        json.dumps({"seeds": [{"expression": expr, "region": "GLB", "delay": 1, "dataset_id": "pv1"}]}),
        encoding="utf-8",
    )
    first = run_whitespace_discovery(
        vault_json=vp, seeds_json=sp, ev_queue_db=qdb, max_per_deficit=2, max_total_enqueue=4,
    )
    assert first["enqueued"] >= 1
    c = sqlite3.connect(str(qdb))
    first_ids = {r[0] for r in c.execute("SELECT queue_id FROM ev_priority_queue").fetchall()}
    c.execute("UPDATE ev_priority_queue SET status = 'POPPED'")
    c.commit()
    c.close()
    second = run_whitespace_discovery(
        vault_json=vp, seeds_json=sp, ev_queue_db=qdb, max_per_deficit=2, max_total_enqueue=4,
    )
    c = sqlite3.connect(str(qdb))
    second_ids = {r[0] for r in c.execute("SELECT queue_id FROM ev_priority_queue WHERE status = 'PENDING'").fetchall()}
    c.close()
    assert second["enqueued"] == len(second_ids)
    assert first_ids.isdisjoint(second_ids)


def test_srm_system_health_ttl_cache_avoids_reread(tmp_path: Path) -> None:
    class _Dummy(TelemetryReaderMixin):
        base_dir = tmp_path

    d = _Dummy()
    r1 = d.get_srm_system_health(cache_ttl_sec=60.0)
    r2 = d.get_srm_system_health(cache_ttl_sec=60.0)
    assert r1 == r2 and "ok" in r1


def test_line_bg_refresh_single_flight() -> None:
    import threading

    started = threading.Event()
    release = threading.Event()

    def _slow(**_kw):
        started.set()
        release.wait(timeout=2.0)
        return {"live_fetched": True}

    with patch("worldquant_brain.account_telemetry.refresh_brain_account_telemetry", side_effect=_slow):
        first = line_bot_handler._launch_bg_account_telemetry_refresh(Path("."), Path("."), object())
        assert started.wait(timeout=1.0)
        second = line_bot_handler._launch_bg_account_telemetry_refresh(Path("."), Path("."), object())
        release.set()
    assert first is True
    assert second is False


def test_multi_symbol_runner_step_all_passes_risk_metrics() -> None:
    from crypto_trading.multi_symbol_runner import MultiSymbolBotManager

    mgr = MultiSymbolBotManager.__new__(MultiSymbolBotManager)
    mgr.exchange_adapter = None
    mgr.statarb_symbols = set()
    calls = []

    class _FakeBot:
        def __init__(self, sym: str):
            self.symbol = sym
            self.position_side = "FLAT"
            self.position = 0.0
            self.balance_usdt = 1000.0
            self.exec_timeframe = "4h"
            self.strategy = None
            self.risk_manager = None
            self._last_signal_dir = 0
            closes = np.linspace(100.0, 120.0, 50) + np.sin(np.arange(50))
            self._last_exec_df = pd.DataFrame({"close": closes})

    class _Gate:
        allowed = False
        reason = "TEST_STOP"
        approved_notional_usdt = 0.0

    mgr.bots = {"ETH/USDT": _FakeBot("ETH/USDT"), "XRP/USDT": _FakeBot("XRP/USDT")}
    mgr.sync_external_positions = lambda: None
    mgr._bot_mark_equity = lambda b, _mp: b.balance_usdt

    def _fake_gate(sym, requested_notional_usdt=0.0, **kw):
        calls.append((sym, requested_notional_usdt, kw))
        return _Gate()

    mgr.evaluate_portfolio_gate = _fake_gate
    mgr.step_all()
    assert len(calls) == 2
    for _sym, _req, kw in calls:
        assert kw["realized_ann_vol"] is not None and kw["realized_ann_vol"] > 0.0
        assert kw["daily_drawdown_pct"] is not None and kw["daily_drawdown_pct"] == 0.0
        assert kw["avg_pairwise_corr"] is not None and kw["avg_pairwise_corr"] > 0.9
