from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from scripts.query_kb_index import list_kb_sections, search_kb


def test_query_kb_index_or_fallback_and_list_sections(tmp_path: Path) -> None:
    db = tmp_path / "kb.sqlite"
    conn = sqlite3.connect(str(db))
    conn.execute(
        """CREATE TABLE kb_docs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_kb TEXT NOT NULL,
            section_key TEXT NOT NULL,
            title TEXT NOT NULL,
            tags TEXT NOT NULL,
            formula TEXT NOT NULL,
            body TEXT NOT NULL
        )"""
    )
    conn.execute(
        """CREATE VIRTUAL TABLE kb_fts USING fts5(
            title, tags, formula, body, content='kb_docs', content_rowid='id'
        )"""
    )
    docs = [
        ("crypto", "funding_basis_and_carry", "Funding Squeeze", "funding", "", "Perpetual funding divergence and squeeze fuel"),
        ("crypto", "crash_regime_and_trend", "Donchian 4h CTA", "donchian", "", "Volatility-managed 4h Donchian trend sizing"),
        ("brain", "v259_weight", "Improve Weight Factor", "weight", "", "Target ASI GLB Power Pool high Margin"),
    ]
    for src, sec, tit, tg, fm, bd in docs:
        cur = conn.execute(
            "INSERT INTO kb_docs (source_kb, section_key, title, tags, formula, body) VALUES (?, ?, ?, ?, ?, ?)",
            (src, sec, tit, tg, fm, bd),
        )
        conn.execute(
            "INSERT INTO kb_fts (rowid, title, tags, formula, body) VALUES (?, ?, ?, ?, ?)",
            (cur.lastrowid, tit, tg, fm, bd),
        )
    conn.commit()
    conn.close()

    hits = search_kb("donchian funding crash floor", kb="crypto", top=3, index_path=db)
    assert len(hits) == 2
    secs = list_kb_sections(kb="crypto", index_path=db)
    assert {s["section_key"] for s in secs} == {"funding_basis_and_carry", "crash_regime_and_trend"}


def test_bot_runner_reconciles_phantom_position_on_reduceonly_2022(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace
    from crypto_trading.bot_runner import CryptoTradingBot

    monkeypatch.setenv("QUANT_LOCAL_STATE_DIR", str(tmp_path))
    bot = CryptoTradingBot.__new__(CryptoTradingBot)
    bot.symbol = "BTC/USDT"
    bot.position = 0.01
    bot.position_side = "LONG"
    bot.entry_price = 50000.0
    bot.entry_fee_usdt = 0.1
    bot.partial_tp_taken = False
    bot.pyramided = False
    bot.strategy = SimpleNamespace(enable_pyramiding=False)
    bot.logs = []
    bot.log = lambda msg: bot.logs.append(msg)
    bot.manual_controller = SimpleNamespace(is_symbol_locked=lambda sym: False)
    bot.risk_manager = SimpleNamespace(evaluate_order=lambda **kwargs: SimpleNamespace(allowed=True, reasons=[]))
    bot.reconciliation_service = None
    bot.sync = SimpleNamespace(
        record_order=lambda **kwargs: None,
        update_position=lambda **kwargs: None,
    )
    bot.exchange_adapter = SimpleNamespace(
        mock_mode=True,
        is_connected=True,
        get_position=lambda sym: {"contracts": 0.0},
    )
    bot.order_manager = SimpleNamespace(
        has_unknown_orders=lambda sym: False,
        execute_with_idempotency=lambda **kwargs: {
            "success": False,
            "error": 'binance {"code":-2022,"msg":"ReduceOnly Order is rejected."}',
        },
    )

    ok = bot.execute_order("SELL", 0.01, 50000.0, "exit", reduce_only=True, prefer_maker=False)
    assert ok is False
    assert bot.position == 0.0
    assert bot.position_side == "FLAT"
