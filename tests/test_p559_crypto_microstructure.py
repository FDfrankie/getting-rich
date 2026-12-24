import json
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from crypto_trading.bot_runner import CryptoTradingBot
from scripts import export_crypto_pnl_to_drive as pnl_exp


def _make_stub_bot(adapter=None, symbol="BTC/USDT"):
    bot = CryptoTradingBot.__new__(CryptoTradingBot)
    bot.symbol = symbol
    bot.exchange_adapter = adapter
    bot.maker_fee_pct = 0.0002
    bot.taker_fee_pct = 0.0005
    bot.balance_usdt = 5000.0
    bot.position = 0.0
    bot.position_side = "FLAT"
    bot.entry_price = 0.0
    bot.entry_fee_usdt = 0.0
    bot.active_stop_loss = 0.0
    bot.active_take_profit = 0.0
    bot.partial_tp_taken = False
    bot.pyramided = False
    bot.trade_logs = []
    bot.last_order_info = {}
    bot.pending_limit_order = None
    bot._last_bar_ts = "2026-12-23T00:00:00+00:00"
    bot._entry_bar_ts = None
    bot._bars_held = 0
    bot._peak_favorable_px = 0.0
    bot._closed_trade_outcomes = []
    bot._maker_fills_count = 0
    bot._taker_fills_count = 0
    bot._filled_notional_usdt = 0.0
    bot._filled_fee_usdt = 0.0
    bot.max_stop_loss_pct = 0.015
    bot.strategy = MagicMock(max_stop_loss_pct=0.015)
    bot.strategy_execution_mode = ""
    bot.manual_controller = MagicMock()
    bot.manual_controller.is_symbol_locked.return_value = False
    bot.risk_manager = MagicMock()
    bot.risk_manager.evaluate_order.return_value = MagicMock(allowed=True, reasons=[])
    bot.order_manager = MagicMock()
    bot.order_manager.has_unknown_orders.return_value = False
    bot.sync = MagicMock()
    bot.sync.has_order.return_value = False
    return bot


def test_real_fill_maker_false_booked_as_taker_with_actual_fee():
    bot = _make_stub_bot()
    is_mk, fee, src = bot._resolve_real_fill_fee_and_maker(
        order_payload={
            "success": True,
            "order": {
                "status": "closed",
                "maker": False,
                "fee": {"cost": 1.2345, "currency": "USDT"},
            },
        },
        notional=2000.0,
        order_type="limit",
        post_only=True,
        time_in_force="GTX",
        order_id="1001",
    )
    assert is_mk is False
    assert fee == pytest.approx(1.2345)
    assert "order_maker" in src
    assert "order_fee" in src


def test_real_fill_info_commission_and_trades_fallback():
    bot = _make_stub_bot()
    is_mk, fee, _ = bot._resolve_real_fill_fee_and_maker(
        order_payload={"info": {"maker": "false", "commission": "-0.88"}},
        notional=2200.0,
        order_type="limit",
        post_only=True,
        order_id="1002",
    )
    assert is_mk is False
    assert fee == pytest.approx(0.88)

    adapter = MagicMock()
    adapter.fetch_my_trades.return_value = [
        {"order": "2001", "maker": True, "fee": {"cost": 0.2}},
        {"order": "2001", "maker": False, "info": {"commission": "0.5"}},
        {"order": "9999", "maker": True, "fee": {"cost": 9.9}},
    ]
    bot2 = _make_stub_bot(adapter=adapter)
    is_mk2, fee2, src2 = bot2._resolve_real_fill_fee_and_maker(
        order_payload={"status": "closed"},
        notional=2000.0,
        order_type="limit",
        post_only=True,
        order_id="2001",
    )
    assert is_mk2 is False
    assert fee2 == pytest.approx(0.7)
    assert "fetch_my_trades" in src2


def test_real_fill_fallback_when_exchange_omits_fields():
    bot = _make_stub_bot()
    is_mk, fee, _ = bot._resolve_real_fill_fee_and_maker(
        order_payload={"status": "closed", "timeInForce": "GTX"},
        notional=1000.0,
        order_type="limit",
        post_only=True,
        order_id="3001",
    )
    assert is_mk is True
    assert fee == pytest.approx(0.2)

    is_mk_t, fee_t, _ = bot._resolve_real_fill_fee_and_maker(
        order_payload={"status": "closed", "maker": False},
        notional=1000.0,
        order_type="limit",
        post_only=True,
        order_id="3002",
    )
    assert is_mk_t is False
    assert fee_t == pytest.approx(0.5)


def test_execute_order_books_real_taker_limit_fill(monkeypatch):
    monkeypatch.setenv("CRYPTO_ENFORCE_APPROVED_WHITELIST", "false")
    adapter = MagicMock()
    adapter.mock_mode = True
    adapter.fetch_ticker.return_value = {"bid": 50000.0, "ask": 50001.0}
    bot = _make_stub_bot(adapter=adapter)
    bot.order_manager.execute_with_idempotency.return_value = {
        "success": True,
        "exchange_order_id": "EX_9001",
        "state": "FILLED",
        "filled_qty": 0.05,
        "order": {
            "status": "closed",
            "avgPrice": 50000.0,
            "maker": False,
            "fee": {"cost": 0.99, "currency": "USDT"},
        },
    }
    ok = bot.execute_order("BUY", 0.05, 50000.0, "test entry", prefer_maker=True)
    assert ok is True
    stats = bot.get_fee_execution_stats()
    assert stats["maker_fills"] == 0
    assert stats["taker_fills"] == 1
    assert stats["total_filled_fee_usdt"] == pytest.approx(0.99)
    assert bot.sync.record_order.call_args.kwargs["fee"] == pytest.approx(0.99)


def test_apply_remote_pending_order_no_double_count():
    bot = _make_stub_bot()
    pend = {
        "symbol": "BTC/USDT",
        "side": "BUY",
        "amount": 0.02,
        "limit_price": 45000.0,
        "reduce_only": False,
        "reason": "entry",
    }
    remote = {
        "status": "filled",
        "average": 45000.0,
        "filled": 0.02,
        "maker": False,
        "fee": {"cost": 0.41},
    }
    handled, skip_bar = bot._apply_remote_pending_order_status(pend, remote, cid="c1", ex_oid="EX_1")
    assert handled is True and skip_bar is False
    assert bot._taker_fills_count == 1
    assert bot._maker_fills_count == 0
    assert bot._filled_fee_usdt == pytest.approx(0.41)

    bot.sync.has_order.return_value = True
    bot.position_side = "FLAT"
    bot._apply_remote_pending_order_status(pend, remote, cid="c1", ex_oid="EX_1")
    assert bot._taker_fills_count == 1
    assert bot._filled_fee_usdt == pytest.approx(0.41)


@pytest.mark.parametrize(
    "reason,expected",
    [
        ("CONTINUOUS_REBALANCE_CLOSE", False),
        ("CONTINUOUS_MAKER_REBALANCE(cur=0.100->tgt=0.200)", False),
        ("deadband trim", False),
        ("signal flip exit", False),
        ("max_hold_bars exit", False),
        ("持倉超時平倉 (24/24 bars)", False),
        ("達到多頭 2.0x ATR 分批止盈 50% (Maker)", False),
        ("達到多頭策略目標停利 (50000)", False),
        ("策略通道離場信號 (Donchian Exit)", False),
        ("策略反向空頭信號確認平多 (Maker-First 反手)", False),
        ("low liquidity take profit", False),
        ("post-crash normal tp", False),
        ("enforced deadband rebalance", False),
        ("P107 分層全平止損 (base_sl=55.00)", True),
        ("P104 緊急強平保護減倉 (liq)", True),
        ("觸發多頭棘輪停損 (44000)", True),
        ("CONTINUOUS_EMERGENCY_EXIT", True),
        ("CONTINUOUS_DD_HALT", True),
        ("risk_breaker_flatten", True),
        ("hard_sl triggered", True),
        ("stop_loss_hit", True),
        ("liquidation protection", True),
    ],
)
def test_is_urgent_exit_reason(reason, expected):
    assert CryptoTradingBot._is_urgent_exit_reason(reason) is expected


def test_dpeg_passive_repricing_flag(monkeypatch):
    adapter = MagicMock()
    adapter.fetch_ticker.return_value = {
        "bid": 100.0,
        "ask": 100.3,
        "bidVolume": 10.0,
        "askVolume": 50.0,
    }
    bot = _make_stub_bot(adapter=adapter)

    monkeypatch.setenv("CRYPTO_DPEG_PASSIVE_REPRICE_ENABLED", "false")
    px_off = bot._compute_passive_bbo_price(order_side="BUY", fallback_price=100.2, tick_size=0.1)
    assert px_off == pytest.approx(100.0)

    monkeypatch.setenv("CRYPTO_DPEG_PASSIVE_REPRICE_ENABLED", "true")
    monkeypatch.setenv("CRYPTO_DPEG_IMBALANCE_THRESHOLD", "0.25")
    px_on_buy = bot._compute_passive_bbo_price(order_side="BUY", fallback_price=100.2, tick_size=0.1)
    assert px_on_buy == pytest.approx(99.9)
    assert px_on_buy < 100.3

    adapter.fetch_ticker.return_value = {
        "bid": 100.0,
        "ask": 100.3,
        "bidVolume": 50.0,
        "askVolume": 10.0,
    }
    px_on_sell = bot._compute_passive_bbo_price(order_side="SELL", fallback_price=100.1, tick_size=0.1)
    assert px_on_sell == pytest.approx(100.4)
    assert px_on_sell > 100.0

    px_fav_buy = bot._compute_passive_bbo_price(order_side="BUY", fallback_price=100.2, tick_size=0.1)
    assert px_fav_buy == pytest.approx(100.0)

    adapter.fetch_ticker.return_value = {"bid": 100.0, "ask": 100.1}
    adapter.fetch_order_book.return_value = {"bids": [[100.0, 5.0]], "asks": [[100.1, 40.0]]}
    px_ob_buy = bot._compute_passive_bbo_price(order_side="BUY", fallback_price=100.1, tick_size=0.1)
    assert px_ob_buy == pytest.approx(99.9)
    assert px_ob_buy < 100.1


def test_export_crypto_pnl_telemetry_fields(tmp_path: Path):
    hb_path = tmp_path / "crypto_bot_heartbeat.json"
    hb_path.write_text(
        json.dumps(
            {
                "updated_at_utc": "2026-12-23T00:00:00+00:00",
                "total_equity_usdt": 5000.0,
                "pnl_usdt": 10.0,
                "symbols": [
                    {
                        "symbol": "ETH/USDT",
                        "strategy": "VolSqueezeFundingStrategy",
                        "position_side": "SHORT",
                        "position": 0.9,
                        "entry_price": 1500.0,
                        "balance_usdt": 4990.0,
                        "equity_usdt": 5000.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    hb = pnl_exp.read_paper_heartbeat(hb_path)
    assert hb is not None
    assert hb["notional_leverage"] < 0.35
    assert hb["idle_below_035x"] is True
    assert hb["free_balance_ratio_pct"] == pytest.approx(99.8)

    db_path = tmp_path / "test_state.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE orders (id INTEGER PRIMARY KEY, exchange_order_id TEXT, symbol TEXT, side TEXT, order_type TEXT, price REAL, amount REAL, cost REAL, fee REAL, status TEXT, reason TEXT, timestamp TEXT)"
    )
    conn.executemany(
        "INSERT INTO orders (exchange_order_id, symbol, side, order_type, price, amount, cost, fee, status, reason, timestamp) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("O1", "BTC/USDT", "BUY", "LIMIT", 45123.0, 0.05, 2256.15, 0.45, "FILLED", "entry", "2026-12-22T00:00:00Z"),
            ("O2", "BTC/USDT", "SELL", "LIMIT", 45200.0, 0.05, 2260.0, 0.45, "PARTIALLY_FILLED", "exit", "2026-12-22T01:00:00Z"),
            ("O3", "SOL/USDT", "BUY", "MARKET", 57.1, 10.0, 571.0, 0.28, "FILLED", "sl", "2026-12-22T02:00:00Z"),
            ("O4", "SOL/USDT", "SELL", "MARKET", 57.2, 10.0, 572.0, 0.0, "ORDER_REJECTED", "rej", "2026-12-22T03:00:00Z"),
        ],
    )
    conn.commit()
    conn.close()

    sq = pnl_exp.read_sqlite_pnl_summary(db_path)
    assert sq["rolling_maker_fills"] == 2
    assert sq["rolling_taker_fills"] == 1
    assert sq["rolling_maker_ratio_pct"] == pytest.approx(66.67)
    assert sq["rolling_fill_source"] == "sqlite_orders_order_type_proxy"

    out_json = tmp_path / "out.json"
    out_md = tmp_path / "out.md"
    payload = pnl_exp.export_crypto_pnl_to_drive(
        json_path=out_json,
        md_path=out_md,
        db_path=db_path,
        heartbeat_path=hb_path,
        exchange_override={
            "trading_mode": "BINANCE_TESTNET",
            "connected": True,
            "total_equity_usdt": 0.0,
            "free_balance_usdt": 0.0,
            "open_positions": [],
        },
    )
    assert payload["exchange"]["idle_below_035x"] is True
    assert payload["exchange"]["free_balance_ratio_pct"] == 0.0
    assert payload["telemetry"]["rolling_maker_fills"] == 2
    assert payload["telemetry"]["rolling_taker_fills"] == 1
    assert payload["telemetry"]["rolling_maker_ratio_pct"] == pytest.approx(66.67)
    assert payload["telemetry"]["rolling_fill_source"] == "sqlite_orders_order_type_proxy"
    written = json.loads(out_json.read_text(encoding="utf-8"))
    assert written["telemetry"]["idle_below_035x"] is True
    assert written["telemetry"]["free_balance_ratio_pct"] == 0.0
