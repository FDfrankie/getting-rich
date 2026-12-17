from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from crypto_trading.bot_runner import CryptoTradingBot
from crypto_trading.config import DEFAULT_SETTLEMENT_CURRENCY
from crypto_trading.multi_symbol_runner import MultiSymbolBotManager
from crypto_trading.strategies.cross_sectional_crypto_alpha import CrossSectionalStatArbRunner


class _FakeAdapter:
    mock_mode = False
    is_connected = True

    def __init__(self, positions, tickers=None):
        self._positions = positions
        self._tickers = tickers or {}
        self.orders = []

    def fetch_positions(self):
        return list(self._positions)

    def fetch_ticker(self, symbol):
        return dict(self._tickers.get(symbol, {}))

    def place_order(self, **kwargs):
        self.orders.append(dict(kwargs))
        return {
            "success": True,
            "order_id": f"P398_{len(self.orders)}",
            "average": kwargs.get("price") or 1.0,
            "fee": {"cost": 0.05},
        }


def test_statarb_check_and_cut_losers_derives_mark_from_upnl_and_ticker(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("QUANT_LOCAL_STATE_DIR", str(tmp_path))
    runner = CrossSectionalStatArbRunner(
        state_path=tmp_path / "statarb_p398.json",
        leg_stop_loss_pct=0.025,
        leg_take_profit_pct=0.10,
        max_leg_loss_usdt=12.0,
    )
    adapter = _FakeAdapter(
        positions=[
            {
                "symbol": "DOT/USDT:USDT",
                "side": "SHORT",
                "contracts": 573.8,
                "entry_price": 0.5332,
                "unrealized_pnl": -15.17,
            },
            {
                "symbol": "NEAR/USDT:USDT",
                "side": "SHORT",
                "position_amt": -98.0,
                "entry_price": 2.492,
            },
            {
                "symbol": "SUI/USDT:USDT",
                "side": "LONG",
                "contracts": 337.0,
                "entryPrice": 0.5919,
                "markPrice": float("nan"),
            },
        ],
        tickers={
            "NEAR/USDT": {"last": 2.10},
        },
    )

    cuts = runner.check_and_cut_losers(adapter=adapter, account_equity=5097.26, mode_str="BINANCE_TESTNET")
    by_sym = {c["symbol"]: c for c in cuts}
    assert set(by_sym.keys()) == {"DOT/USDT", "NEAR/USDT"}
    assert by_sym["DOT/USDT"]["trigger"] == "stop_loss"
    assert by_sym["DOT/USDT"]["side"] == "BUY"
    assert by_sym["NEAR/USDT"]["trigger"] == "take_profit"
    assert by_sym["NEAR/USDT"]["side"] == "BUY"
    assert all(o["reduce_only"] is True for o in adapter.orders)


def test_webui_default_settlement_and_external_pid_and_bot_sync(tmp_path: Path, monkeypatch) -> None:
    import web_ui.server as srv

    assert DEFAULT_SETTLEMENT_CURRENCY == "USDT"
    assert srv.DEFAULT_SETTLEMENT_CURRENCY == "USDT"
    server_src = Path(srv.__file__).read_text(encoding="utf-8")
    assert 'BinanceTestnetClient(settlement="USDC")' not in server_src
    assert 'BinanceTestnetClient(settlement=DEFAULT_SETTLEMENT_CURRENCY)' in server_src

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setattr(srv, "DATA_DIR", str(tmp_path), raising=False)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setenv("WEBUI_EMBEDDED_BOT", "false")

    state_obj = srv.QuantAppContext.__new__(srv.QuantAppContext)
    state_obj._state_lock = __import__("threading").RLock()
    state_obj.active_bot = SimpleNamespace(symbol="BTC/USDT", balance_usdt=10000.0, position=0.0, position_side="FLAT", entry_price=0.0)
    sol_bot = SimpleNamespace(symbol="SOL/USDT", balance_usdt=10000.0, position=0.0, position_side="FLAT", entry_price=0.0)
    state_obj.bot_manager = SimpleNamespace(bots={"BTC/USDT": state_obj.active_bot, "SOL/USDT": sol_bot})

    hb_path = tmp_path / "crypto_bot_heartbeat.json"
    ts_4m = (datetime.now(timezone.utc) - timedelta(seconds=240)).isoformat().replace("+00:00", "Z")
    hb_path.write_text(
        json.dumps(
            {
                "updated_at_utc": ts_4m,
                "total_equity_usdt": 5097.26,
                "symbols": [
                    {"symbol": "BTC/USDT", "position": 0.019, "position_side": "SHORT", "entry_price": 44142.7},
                    {"symbol": "SOL/USDT", "position": 92.84, "position_side": "SHORT", "entry_price": 56.6041},
                ],
            }
        ),
        encoding="utf-8",
    )
    assert state_obj._is_external_crypto_headless_active() is True
    synced_eq = state_obj._sync_from_external_crypto_heartbeat()
    assert synced_eq == 5097.26
    assert state_obj.active_bot.position_side == "SHORT"
    assert state_obj.active_bot.position == 0.019
    assert sol_bot.balance_usdt == 5097.26
    assert sol_bot.position == 92.84
    assert sol_bot.entry_price == 56.6041

    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(15)"])
    try:
        stale_ts = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat().replace("+00:00", "Z")
        hb_path.write_text(json.dumps({"updated_at_utc": stale_ts, "pid": proc.pid}), encoding="utf-8")
        assert state_obj._is_external_crypto_headless_active() is True
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_bot_runner_level0_short_enables_trailing_and_breakeven(monkeypatch) -> None:
    bot = CryptoTradingBot.__new__(CryptoTradingBot)
    bot.symbol = "SOL/USDT"
    bot.strategy = SimpleNamespace(
        name="dummy_cta_4h",
        direct_vol_sizing=True,
        enable_pyramiding=True,
        enable_crash_short_pyramider=True,
        sl_atr_mult=3.0,
        max_stop_loss_pct=0.045,
        tp_atr_mult=0.0,
        trail_atr_mult=0.0,
        breakeven_trigger_atr=1.3,
        bypass_external_regime_filter=True,
        min_history_bars=5,
        generate_signals=lambda df, **kw: df.assign(signal=-1.0, exit_signal=0, ATR=1.0),
    )
    bot.balance_usdt = 5000.0
    bot.position = 50.0
    bot.position_side = "SHORT"
    bot.entry_price = 57.17
    bot.active_stop_loss = 59.7426
    bot.active_take_profit = 0.0
    bot.partial_tp_taken = False
    bot.pyramided = False
    bot.pyramid_managed_stop = True
    bot.pyramid_level = 0
    bot.pyramid_last_trigger_px = 57.17
    bot.pyramid_initial_equity = 5000.0
    bot._pyramid_state = None
    bot.exchange_adapter = None
    bot.is_paper = True
    bot.execution_mode = "PAPER"
    bot.exchange_name = "binance"
    bot.risk_manager = SimpleNamespace(
        current_capital=5000.0,
        initial_capital=5000.0,
        is_halted=False,
        defensive_mode=False,
        calculate_position_size=lambda px, atr: {
            "stop_loss_long": px * 0.96,
            "stop_loss_short": px * 1.045,
            "take_profit_long": px * 1.08,
            "take_profit_short": px * 0.92,
        },
        update_capital=lambda *a, **k: None,
    )
    bot.reconciliation_service = None
    bot.order_manager = None
    bot.pending_limit_order = None
    bot._post_exit_cooldown = 0
    bot._last_entry_bar_ts = "2026-12-17T00:00:00Z"
    bot._last_bar_ts = "2026-12-17T00:00:00Z"
    bot._entry_bar_ts = "2026-12-16T20:00:00Z"
    bot._bcave_last_bar_ts = None
    bot._cached_exec_df = None
    bot._cached_ls_df = None
    bot._cached_oi_df = None
    bot.last_price = 53.64
    bot._locked_dir_until_reset = 0
    bot._bars_held = 3
    bot._peak_favorable_px = 57.17
    bot._external_committed_margin_usdt = 0.0
    bot.last_bcave_status = {}
    bot.bcave_detector = SimpleNamespace(update=lambda r: {})
    bot._closed_trade_outcomes = []
    bot.exec_timeframe = "4h"
    bot.manual_controller = SimpleNamespace(is_symbol_locked=lambda s: False)
    bot.regime_filter = None
    bot.log = lambda msg: None
    bot.get_equity = lambda px: bot.balance_usdt + (bot.entry_price - px) * bot.position
    bot._accrue_paper_funding_if_due = lambda *a, **k: None
    bot.execute_order = lambda *a, **k: False

    idx = pd.date_range("2026-12-16", periods=6, freq="4h", tz="UTC")
    df = pd.DataFrame(
        {
            "Open": [57.2, 57.0, 56.5, 55.8, 54.8, 54.2],
            "High": [57.5, 57.3, 56.8, 56.0, 55.0, 54.5],
            "Low": [56.8, 56.4, 55.6, 54.6, 53.8, 53.64],
            "Close": [57.17, 56.6, 55.8, 54.9, 54.1, 53.64],
            "Volume": np.full(6, 1000.0),
        },
        index=idx,
    )
    bot.loader = SimpleNamespace(fetch_ohlcv=lambda **kw: df)
    bot.step(max_notional_usdt=15000.0, free_balance_usdt=5000.0)

    assert bot.pyramid_managed_stop is False
    assert bot.active_stop_loss < bot.entry_price
    assert bot.active_stop_loss <= 53.64 + 1.5 * 1.0 + 1e-6


def test_multi_symbol_runner_flat_entry_disables_pyramid_leverage() -> None:
    mgr = MultiSymbolBotManager.__new__(MultiSymbolBotManager)
    strat = SimpleNamespace(enable_pyramiding=True, min_history_bars=5)
    flat_bot = SimpleNamespace(
        symbol="SOL/USDT",
        strategy=strat,
        position_side="FLAT",
        position=0.0,
        balance_usdt=5000.0,
        pyramid_level=0,
        _pyramid_state=SimpleNamespace(addon_qty=0.0),
        _last_signal_dir=-1,
        exec_timeframe="4h",
        step=lambda **kw: None,
    )
    pyr_bot = SimpleNamespace(
        symbol="BTC/USDT",
        strategy=strat,
        position_side="SHORT",
        position=0.1,
        balance_usdt=5000.0,
        pyramid_level=1,
        _pyramid_state=SimpleNamespace(addon_qty=0.05),
        _last_signal_dir=-1,
        exec_timeframe="4h",
        step=lambda **kw: None,
    )
    mgr.bots = {"SOL/USDT": flat_bot, "BTC/USDT": pyr_bot}
    mgr.statarb_symbols = set()
    mgr.external_positions_notional = {}
    mgr._last_ext_sync_ts = 0.0
    mgr.exchange_adapter = None
    mgr.reconciliation_service = None
    mgr._btc_df_ttl_cache = {}
    mgr._refresh_account_snapshots = lambda m: (5000.0, 4000.0)
    mgr._fetch_mark_prices = lambda: {"SOL/USDT": 53.6, "BTC/USDT": 44000.0}
    mgr._bot_mark_equity = lambda b, m: 5000.0
    mgr._portfolio_gross_and_net = lambda m: (0.0, 0.0, 0, {})
    mgr.get_open_positions_count = lambda: 0

    calls = []

    def _cap_gate(sym, **kw):
        calls.append((sym, kw))
        return SimpleNamespace(allowed=True, approved_notional_usdt=2250.0, reason="OK")

    mgr.evaluate_portfolio_gate = _cap_gate
    mgr.step_all()

    by_sym = {s: kw for s, kw in calls}
    assert by_sym["SOL/USDT"]["allow_pyramid_leverage"] is False
    assert by_sym["SOL/USDT"]["requested_notional_usdt"] <= 5000.0 * 0.50
    assert by_sym["BTC/USDT"]["allow_pyramid_leverage"] is True
