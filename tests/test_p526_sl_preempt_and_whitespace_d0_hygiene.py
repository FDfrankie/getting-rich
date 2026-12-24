from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from crypto_trading.bot_runner import CryptoTradingBot
from worldquant_brain.d0_and_ast_engine import generate_usa_d0_candidates, validate_usa_d0_expression
from worldquant_brain.whitespace_discovery import run_whitespace_discovery


def test_p526_pending_limit_preempted_when_live_price_breaches_stop_loss() -> None:
    cancel_calls: list[str] = []

    class _PreemptAdapter:
        is_connected = True
        mock_mode = False

        def fetch_order(self, oid, sym):
            return {"id": oid, "symbol": sym, "status": "open", "filled": 0.0}

        def fetch_ticker(self, sym):
            return {"symbol": sym, "last": 1735.0, "markPrice": 1735.0}

        def cancel_order(self, order_id=None, symbol=None, client_order_id=None):
            cancel_calls.append(str(order_id))
            return {"id": order_id, "status": "canceled", "filled": 0.0}

    bot = CryptoTradingBot(
        symbol="ETH/USDT",
        exec_timeframe="4h",
        exchange_adapter=_PreemptAdapter(),
        execution_mode="BINANCE_TESTNET",
    )
    bot.position = 0.898
    bot.position_side = "SHORT"
    bot.entry_price = 1564.3
    bot.active_stop_loss = 1730.74
    bot.pending_limit_order = {
        "client_order_id": "cid_p526_sl",
        "exchange_order_id": "ex_p526_sl",
        "side": "BUY",
        "amount": 0.4,
        "limit_price": 1500.0,
        "reduce_only": True,
        "state": "ACKNOWLEDGED",
        "limit_timeout_minutes": 15.0,
        "created_at": (datetime.now(timezone.utc) - timedelta(seconds=60)).isoformat(),
        "reason": "分批止盈 50%",
    }

    skip = bot._reconcile_pending_limit_order()
    assert skip is False
    assert cancel_calls == ["ex_p526_sl"]
    assert bot.pending_limit_order is None


def test_p526_pending_limit_respects_ttl_when_stop_loss_not_breached() -> None:
    cancel_calls: list[str] = []

    class _SafeAdapter:
        is_connected = True
        mock_mode = False

        def fetch_order(self, oid, sym):
            return {"id": oid, "symbol": sym, "status": "open", "filled": 0.0}

        def fetch_ticker(self, sym):
            return {"symbol": sym, "last": 1550.0, "markPrice": 1550.0}

        def cancel_order(self, order_id=None, symbol=None, client_order_id=None):
            cancel_calls.append(str(order_id))
            return {"id": order_id, "status": "canceled", "filled": 0.0}

    bot = CryptoTradingBot(
        symbol="ETH/USDT",
        exec_timeframe="4h",
        exchange_adapter=_SafeAdapter(),
        execution_mode="BINANCE_TESTNET",
    )
    bot.position = 0.898
    bot.position_side = "SHORT"
    bot.entry_price = 1564.3
    bot.active_stop_loss = 1730.74
    bot.pending_limit_order = {
        "client_order_id": "cid_p526_safe",
        "exchange_order_id": "ex_p526_safe",
        "side": "BUY",
        "amount": 0.4,
        "limit_price": 1500.0,
        "reduce_only": True,
        "state": "ACKNOWLEDGED",
        "limit_timeout_minutes": 15.0,
        "created_at": (datetime.now(timezone.utc) - timedelta(seconds=60)).isoformat(),
        "reason": "分批止盈 50%",
    }

    skip = bot._reconcile_pending_limit_order()
    assert skip is True
    assert cancel_calls == []
    assert bot.pending_limit_order is not None


def test_p526_usa_d0_candidates_cap_decay_at_4() -> None:
    cands = generate_usa_d0_candidates(limit=18)
    assert len(cands) == 18
    for cand in cands:
        sett = cand["settings"]
        assert sett["region"] == "USA"
        assert sett["delay"] == 0
        assert 2 <= int(sett["decay"]) <= 4
        assert validate_usa_d0_expression(cand["expression"], sett)["ok"] is True


def test_p526_whitespace_discovery_untrusted_surrogate_and_ind_neut_guard(tmp_path: Path) -> None:
    vp = tmp_path / "vault.json"
    sp = tmp_path / "seeds.json"
    qdb = tmp_path / "evq.db"
    vp.write_text(json.dumps({"submitted": [], "consultant_reserve": []}), encoding="utf-8")
    sp.write_text(
        json.dumps(
            {
                "seeds": [
                    {
                        "expression": "winsorize(zscore(ts_rank(divide(volume, add(adv20, 1.0)), 20)), std=3.0)",
                        "settings": {
                            "region": "IND",
                            "delay": 1,
                            "universe": "TOP500",
                            "neutralization": "STATISTICAL",
                            "decay": 4,
                        },
                        "dataset_id": "pv1",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    fake_score = {
        "surrogate_active": True,
        "corr_gate_trusted": False,
        "pass_prob": 0.42,
        "corr_risk_prob": 0.99,
    }
    with patch("worldquant_brain.local_alpha_prescreener.score_alpha_with_surrogate", return_value=fake_score):
        rep = run_whitespace_discovery(
            vault_json=vp,
            seeds_json=sp,
            ev_queue_db=qdb,
            max_per_deficit=2,
            max_total_enqueue=12,
        )

    assert rep["ok"] is True
    assert "IND_D1" in rep["by_target"]
    conn = sqlite3.connect(str(qdb))
    try:
        rows = conn.execute("SELECT region, neutralization, decay FROM ev_priority_queue WHERE region = 'IND'").fetchall()
        assert len(rows) == 1
        assert rows[0][1] != "STATISTICAL"
        d0_rows = conn.execute("SELECT decay FROM ev_priority_queue WHERE region = 'USA' AND delay = 0").fetchall()
        assert d0_rows
        assert all(int(r[0]) <= 4 for r in d0_rows)
    finally:
        conn.close()
