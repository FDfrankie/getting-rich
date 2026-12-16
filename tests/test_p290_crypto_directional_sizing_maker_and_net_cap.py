from __future__ import annotations

import types

import pandas as pd

from crypto_trading.bot_runner import CryptoTradingBot
from crypto_trading.floating_profit_pyramider import FloatingProfitPyramider, PyramidState
from crypto_trading.multi_symbol_runner import MultiSymbolBotManager
from crypto_trading.strategies.donchian_trend_4h_strategy import DonchianTrend4hStrategy


class _FakeDecision:
    def __init__(self, allowed: bool = True) -> None:
        self.allowed = allowed
        self.reasons = [] if allowed else ["BLOCKED"]


class _CaptureRiskManager:
    def __init__(self, capital: float = 5000.0) -> None:
        self.current_capital = capital
        self.initial_capital = capital
        self.is_halted = False
        self.defensive_mode = False
        self.last_ctx = None
        self.last_amount = None

    def compute_kl_shrunk_kelly_fraction(self, **kwargs):
        return 0.05

    def update_capital(self, *args, **kwargs):
        return None

    def evaluate_order(self, **kwargs):
        self.last_ctx = kwargs.get("context")
        self.last_amount = kwargs.get("amount")
        return _FakeDecision(True)


class _DummyStrategy:
    def __init__(self, entry_style: str = "taker_ioc_crash", raw_sig: float = -3.0) -> None:
        self.name = "dummy_cta"
        self.direct_vol_sizing = True
        self.enable_pyramiding = True
        self.enable_crash_short_pyramider = True
        self.max_leverage_scale = 0.82
        self.fast_crash_base_leverage = 3.0
        self.sl_atr_mult = 3.0
        self.max_stop_loss_pct = 0.045
        self.tp_atr_mult = 0.0
        self.entry_style = entry_style
        self.bypass_external_regime_filter = True
        self.min_history_bars = 5
        self._raw_sig = raw_sig

    def generate_signals(self, df: pd.DataFrame, **kwargs) -> pd.DataFrame:
        out = df.copy()
        out["signal"] = self._raw_sig
        out["ATR"] = 1.4
        out["entry_style"] = self.entry_style
        out["expected_edge"] = 0.08
        out["meta_prob"] = 0.65
        return out


def _make_bare_bot(strategy=None, balance: float = 5000.0) -> CryptoTradingBot:
    bot = CryptoTradingBot.__new__(CryptoTradingBot)
    bot.symbol = "SOL/USDT"
    bot.strategy = strategy or _DummyStrategy()
    bot.balance_usdt = balance
    bot.position = 0.0
    bot.position_side = "FLAT"
    bot.entry_price = 0.0
    bot.active_stop_loss = 0.0
    bot.active_take_profit = 0.0
    bot.partial_tp_taken = False
    bot.pyramided = False
    bot.pyramid_managed_stop = False
    bot.exchange_adapter = None
    bot.is_paper = True
    bot.execution_mode = "PAPER"
    bot.exchange_name = "binance"
    bot.risk_manager = _CaptureRiskManager(balance)
    bot.reconciliation_service = None
    bot.order_manager = None
    bot.pending_limit_order = None
    bot._post_exit_cooldown = 0
    bot._last_entry_bar_ts = None
    bot._last_bar_ts = None
    bot._bcave_last_bar_ts = None
    bot._cached_exec_df = None
    bot._cached_ls_df = None
    bot._cached_oi_df = None
    bot.last_price = 0.0
    bot._entry_bar_ts = None
    bot._locked_dir_until_reset = 0
    bot._bars_held = 0
    bot._peak_favorable_px = 0.0
    bot._manager_open_positions_count = 0
    bot._portfolio_other_gross_notional_usdt = 0.0
    bot._portfolio_other_net_notional_usdt = 0.0
    bot._external_committed_margin_usdt = 0.0
    bot.last_bcave_status = {}
    bot.bcave_detector = types.SimpleNamespace(update=lambda r: {})
    bot._closed_trade_outcomes = []
    bot.exec_timeframe = "4h"
    bot.manual_controller = types.SimpleNamespace(is_symbol_locked=lambda s: False)
    bot.regime_filter = None
    bot.logs = []
    bot.log = lambda msg: bot.logs.append(msg)
    bot.get_equity = lambda px: bot.balance_usdt
    bot._accrue_paper_funding_if_due = lambda *a, **k: None
    return bot


def test_donchian_defaults_capped():
    strat = DonchianTrend4hStrategy(timeframe="4h")
    assert strat.fast_crash_base_leverage <= 1.0
    assert strat.max_stop_loss_pct <= 0.045
    strat_hi = DonchianTrend4hStrategy(timeframe="4h", fast_crash_base_leverage=3.0)
    assert strat_hi.fast_crash_base_leverage <= 1.5


def test_bot_runner_net_exposure_cap_scales_and_allows_hedge():
    bot = _make_bare_bot(balance=5000.0)
    bot._portfolio_other_gross_notional_usdt = 4000.0
    bot._portfolio_other_net_notional_usdt = -4000.0
    captured = {}

    def _paper_exec(side, amount, price, reason, reduce_only=False, prefer_maker=True):
        captured["side"] = side
        captured["amount"] = amount
        captured["prefer_maker"] = prefer_maker
        return True

    bot.execute_paper_order = _paper_exec
    ok = bot.execute_order("SELL", 50.0, 50.0, reason="short_test", reduce_only=False, prefer_maker=True)
    assert ok is True
    assert captured["amount"] <= 20.0001
    assert bot.risk_manager.last_ctx["total_exposure_notional"] == 4000.0

    bot._portfolio_other_net_notional_usdt = -5500.0
    blocked = bot.execute_order("SELL", 20.0, 50.0, reason="over_cap_short", reduce_only=False, prefer_maker=True)
    assert blocked is False

    hedged = bot.execute_order("BUY", 30.0, 50.0, reason="hedge_long", reduce_only=False, prefer_maker=True)
    assert hedged is True
    assert captured["amount"] == 30.0


def test_entry_sizing_risk_cap_and_maker_guard():
    bot = _make_bare_bot(strategy=_DummyStrategy(entry_style="taker_ioc_crash", raw_sig=-3.0), balance=5000.0)
    recorded = {}

    def _capture_exec(side, amount, price, reason="", reduce_only=False, prefer_maker=True, **kwargs):
        recorded["side"] = side
        recorded["amount"] = amount
        recorded["prefer_maker"] = prefer_maker
        return False

    bot.execute_order = _capture_exec
    df_mild = pd.DataFrame(
        {
            "Open": [57.2, 57.2, 57.2, 57.2, 57.5],
            "High": [57.8, 57.8, 57.8, 57.8, 57.9],
            "Low": [56.8, 56.8, 56.8, 56.8, 57.0],
            "Close": [57.1, 57.1, 57.1, 57.1, 57.17],
            "Volume": [1000.0] * 5,
        }
    )
    bot.loader = types.SimpleNamespace(fetch_ohlcv=lambda **kw: df_mild)
    bot.step(max_notional_usdt=15000.0, free_balance_usdt=5000.0)
    assert recorded["side"] == "SELL"
    assert recorded["prefer_maker"] is True
    assert recorded["amount"] * 57.17 <= 5000.0
    assert recorded["amount"] * (57.17 * 0.045) <= 5000.0 * 0.025 + 1e-6

    recorded.clear()
    df_crash = pd.DataFrame(
        {
            "Open": [57.2, 57.2, 57.2, 57.2, 60.0],
            "High": [57.8, 57.8, 57.8, 57.8, 60.1],
            "Low": [56.8, 56.8, 56.8, 56.8, 57.0],
            "Close": [57.1, 57.1, 57.1, 57.1, 57.17],
            "Volume": [1000.0] * 5,
        }
    )
    bot.loader = types.SimpleNamespace(fetch_ohlcv=lambda **kw: df_crash)
    bot.step(max_notional_usdt=15000.0, free_balance_usdt=5000.0)
    assert recorded["side"] == "SELL"
    assert recorded["prefer_maker"] is False


def test_multi_symbol_runner_preserves_statarb_and_uses_margin_not_notional():
    mgr = MultiSymbolBotManager.__new__(MultiSymbolBotManager)
    mgr.bots = {"SOL/USDT": _make_bare_bot(balance=4925.0)}
    mgr.statarb_symbols = {"ADA/USDT", "AVAX/USDT"}
    mgr.external_positions_notional = {}
    mgr._last_ext_sync_ts = 0.0
    mgr.exchange_adapter = types.SimpleNamespace(
        get_open_positions=lambda: [
            {"symbol": "ADA/USDT", "contracts": -2000.0, "markPrice": 1.0, "side": "SHORT"},
            {"symbol": "AVAX/USDT", "contracts": -2400.0, "markPrice": 1.0, "side": "SHORT"},
        ]
    )
    ext = mgr.sync_external_positions(force=True)
    assert "ADA/USDT" in ext and "AVAX/USDT" in ext
    assert abs(sum(ext.values()) - (-4400.0)) < 1e-6

    committed_margin = 4400.0 / 5.0
    pyramider = FloatingProfitPyramider()
    pstate = PyramidState(level=0, initial_equity=4925.0, last_trigger_px=57.17, peak_favorable_px=57.17, base_qty=48.0)
    dec = pyramider.evaluate(
        mark_px=57.17,
        avg_entry_px=57.17,
        qty=48.0,
        realized_balance=4925.0,
        state=pstate,
        committed_margin_usdt=committed_margin,
    )
    assert dec["action"] != "DELEVERAGE"
