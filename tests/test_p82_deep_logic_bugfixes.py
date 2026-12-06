"""P82 Deep Production Logic Bugfixes Verification Suite (100% offline/mocked)."""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_p82_risk_manager_daily_pnl_and_utc_midnight_reset():
    from crypto_trading.bot_runner import CryptoTradingBot
    from crypto_trading.risk_manager import RiskManager

    t_day1 = datetime.now(timezone.utc).replace(hour=18, minute=0, second=0, microsecond=0)
    t_day2 = t_day1 + timedelta(days=1)

    rm = RiskManager(initial_capital=10000.0)
    assert rm.record_realized_pnl(-300.0, now=t_day1) == -300.0
    assert rm.record_realized_pnl(-250.0, now=t_day1) == -550.0

    # 5% daily loss limit (-500) breached below principal -> opening order must be rejected
    rm.update_capital(9400.0)
    dec = rm.evaluate_order(
        symbol="ETH/USDT",
        side="BUY",
        order_type="MARKET",
        amount=0.1,
        price=3000.0,
        is_reduce_only=False,
        context={
            "data_source": "LIVE",
            "data_timestamp": datetime.now(timezone.utc).isoformat(),
            "data_quality_passed": True,
            "reconciliation_fresh": True,
            "has_unknown_orders": False,
            "exchange_connected": True,
        },
    )
    assert dec.allowed is False
    assert any("Daily loss limit reached" in r for r in dec.reasons)

    # UTC midnight rollover resets daily_pnl cleanly
    assert rm.record_realized_pnl(10.0, now=t_day2) == 10.0
    assert rm.daily_pnl_utc_date == t_day2.strftime("%Y-%m-%d")

    # Bot paper close wires realized PnL into RiskManager.daily_pnl
    bot = CryptoTradingBot(symbol="ETH/USDT", exec_timeframe="4h")
    bot.risk_manager.daily_pnl = 0.0
    bot.execute_paper_order("BUY", 1.0, 2000.0, "test_open", reduce_only=False, prefer_maker=True)
    bot.execute_paper_order("SELL", 1.0, 1900.0, "test_close_loss", reduce_only=True, prefer_maker=False)
    assert bot.risk_manager.daily_pnl < -99.0


def test_p82_testnet_timeout_transitions_to_order_state_unknown(tmp_path: Path):
    from crypto_trading.order_manager import OrderManager, OrderState
    from crypto_trading.testnet_client import BinanceTestnetClient

    client = BinanceTestnetClient.__new__(BinanceTestnetClient)
    client.is_real_testnet = True
    client.settlement = "USDT"
    client.market_type = "future"
    client.mock_mode = False
    client.is_connected = True
    client.exchange = MagicMock()
    client.exchange.fapiPrivatePostOrder.side_effect = TimeoutError("binance -1007 recvWindow timed out")

    res_timeout = client.create_order(symbol="ETH/USDT", side="BUY", order_type="MARKET", amount=0.1)
    assert res_timeout["success"] is False
    assert res_timeout["ambiguous_timeout"] is True

    om = OrderManager(db_path=str(tmp_path / "orders.db"))
    om_res = om.execute_with_idempotency(client, "ETH/USDT", "BUY", "MARKET", 0.1, client_tag="t_timeout")
    assert om_res["success"] is False
    assert om_res["state"] == OrderState.UNKNOWN.value
    stored = om.get_order(om_res["client_order_id"])
    assert stored is not None and stored["state"] == OrderState.UNKNOWN.value

    # Explicit exchange rejection (-2019 margin insufficient) still enters REJECTED
    client.exchange.fapiPrivatePostOrder.side_effect = ValueError("binance -2019 Margin is insufficient")
    res_rej = client.create_order(symbol="ETH/USDT", side="BUY", order_type="MARKET", amount=0.1)
    assert res_rej["success"] is False
    assert res_rej["ambiguous_timeout"] is False

    om_res_rej = om.execute_with_idempotency(client, "ETH/USDT", "BUY", "MARKET", 0.1, client_tag="t_reject")
    assert om_res_rej["state"] == OrderState.REJECTED.value


def test_p82_live_partial_close_prorates_entry_fee_without_double_counting(tmp_path: Path):
    from crypto_trading.bot_runner import CryptoTradingBot
    from crypto_trading.order_manager import OrderManager

    mock_adapter = MagicMock()
    mock_adapter.create_order.side_effect = [
        {"success": True, "exchange_order_id": "EX_CLOSE_1", "order": {"average": 110.0, "status": "closed"}},
        {"success": True, "exchange_order_id": "EX_CLOSE_2", "order": {"average": 111.0, "status": "closed"}},
    ]

    bot = CryptoTradingBot(symbol="SOL/USDT", exchange_adapter=mock_adapter, exec_timeframe="4h")
    bot.order_manager = OrderManager(db_path=str(tmp_path / "orders_partial.db"))
    bot.position = 10.0
    bot.position_side = "LONG"
    bot.entry_price = 100.0
    bot.entry_fee_usdt = 10.0
    bot.risk_manager.daily_pnl = 0.0

    # Close 50% (5.0 contracts): should deduct 5.0 of entry_fee_usdt, leaving 5.0
    bot.execute_order("SELL", 5.0, 110.0, "TP1_50%", reduce_only=True, prefer_maker=True)
    assert abs(bot.position - 5.0) < 1e-9
    assert abs(bot.entry_fee_usdt - 5.0) < 1e-9

    # Close remaining 50%: total realized fee subtracted across both closes equals 10.0 + exit fees
    bot.execute_order("SELL", 5.0, 111.0, "TP2_FINAL", reduce_only=True, prefer_maker=True)
    assert bot.position == 0.0
    assert bot.entry_fee_usdt == 0.0
    # Gross PnL = 5*(110-100) + 5*(111-100) = 105; total entry fees deducted = 10.0 (no double count!)
    exit_fee_1 = bot._compute_order_fee(5.0 * 110.0, order_type="LIMIT", post_only=True)
    exit_fee_2 = bot._compute_order_fee(5.0 * 111.0, order_type="LIMIT", post_only=True)
    expected_total_net = 105.0 - 10.0 - exit_fee_1 - exit_fee_2
    assert abs(bot.risk_manager.daily_pnl - expected_total_net) < 1e-6


def test_p82_local_paper_8h_funding_accrual():
    from crypto_trading.bot_runner import CryptoTradingBot

    bot = CryptoTradingBot(symbol="ETH/USDT", exec_timeframe="4h")
    bot.exchange_adapter = None
    bot.balance_usdt = 10000.0
    bot.position = 2.0
    bot.position_side = "LONG"
    bot.entry_price = 2000.0

    row = pd.Series({"FUNDING_RATE_8H": 0.001, "Close": 2000.0})
    # Initial bar at 03:59 UTC establishes slot -> 0 accrual
    f0 = bot._accrue_paper_funding_if_due(pd.Timestamp("2026-12-04T03:59:00Z"), 2000.0, row)
    assert f0 == 0.0
    # Same 8h window at 07:30 UTC -> 0 accrual
    f1 = bot._accrue_paper_funding_if_due(pd.Timestamp("2026-12-04T07:30:00Z"), 2000.0, row)
    assert f1 == 0.0
    # Crosses 08:00 UTC boundary -> 1 period deducted for LONG (notional 4000 * 0.001 = -4.0 USDT)
    f2 = bot._accrue_paper_funding_if_due(pd.Timestamp("2026-12-04T08:00:00Z"), 2000.0, row)
    assert abs(f2 - (-4.0)) < 1e-9
    assert abs(bot.balance_usdt - 9996.0) < 1e-9

    # SHORT position receives positive funding on next boundary (16:00 UTC)
    bot.position_side = "SHORT"
    f3 = bot._accrue_paper_funding_if_due(pd.Timestamp("2026-12-04T16:00:00Z"), 2000.0, row)
    assert abs(f3 - 4.0) < 1e-9
    assert abs(bot.balance_usdt - 10000.0) < 1e-9


def test_p82_brain_job_queue_wal_resilience_and_consultant_defaults(tmp_path: Path, monkeypatch):
    from worldquant_brain.brain_job_queue import (
        BrainJobQueue,
        BrainSimulationJob,
        resolve_default_simulation_settings,
    )

    jq_src = (ROOT / "worldquant_brain" / "brain_job_queue.py").read_text(encoding="utf-8")
    for fn_name in ("def _init_persistence", "def _restore_jobs", "def _lookup_simulation_cache"):
        chunk = jq_src.split(fn_name, 1)[1].split("\n    def ", 1)[0]
        assert "sqlite3.connect(" not in chunk
        assert "execute_with_sqlite_retry" in chunk

    db_file = tmp_path / "jobs_wal.db"
    jq = BrainJobQueue(brain_client=SimpleNamespace(offline_mode=True), db_path=str(db_file), autostart=False)
    job, is_new = jq.create_job("rank(close - open)")
    assert is_new is True and job.job_id
    jq_reloaded = BrainJobQueue(brain_client=SimpleNamespace(offline_mode=True), db_path=str(db_file), autostart=False)
    assert job.job_id in jq_reloaded._jobs

    # Consultant mode resolves non-USA region & universe via consultant_rules instead of hardcoded USA/TOP3000
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.delenv("BRAIN_DEFAULT_REGION", raising=False)
    monkeypatch.setenv("BRAIN_REGIONS", "ASI,EUR,JPN")
    c_settings = resolve_default_simulation_settings()
    assert c_settings["region"] == "ASI"
    assert c_settings["universe"] == "MINVOL1M"

    monkeypatch.setenv("BRAIN_REGIONS", "JPN")
    k_settings = resolve_default_simulation_settings()
    assert k_settings["region"] == "JPN"
    assert k_settings["maxTrade"] == "ON"

    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "false")
    b_job = BrainSimulationJob("id1", "key1", "rank(close)")
    assert b_job.settings["region"] == "USA"
    assert b_job.settings["universe"] == "TOP3000"


def test_p82_multi_symbol_runner_btc_benchmark_ttl_cache():
    from crypto_trading.multi_symbol_runner import MultiSymbolBotManager

    mgr = MultiSymbolBotManager(symbols=["ETH/USDT", "SOL/USDT"], exec_timeframe="4h")
    for b in mgr.bots.values():
        b.step = MagicMock()

    btc_df = pd.DataFrame(
        {
            "Open": [95000.0] * 10,
            "High": [95500.0] * 10,
            "Low": [94500.0] * 10,
            "Close": [95200.0] * 10,
            "Volume": [100.0] * 10,
        }
    )

    with patch("crypto_trading.data_loader.CryptoDataLoader") as mock_loader_cls:
        mock_loader_cls.return_value.fetch_ohlcv.return_value = btc_df
        with patch("crypto_trading.multi_symbol_runner.time.monotonic", side_effect=[1000.0, 1010.0, 1300.0]):
            mgr.step_all()
            mgr.step_all()
            assert mock_loader_cls.return_value.fetch_ohlcv.call_count == 1
            mgr.step_all()
            assert mock_loader_cls.return_value.fetch_ohlcv.call_count == 2
