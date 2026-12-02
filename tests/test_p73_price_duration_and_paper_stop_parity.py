"""P73 regression tests: KB v51 Price-Duration intensity scaling, Paper STOP_MARKET fill parity, and Profit-Locked Pyramiding."""

from __future__ import annotations

import pathlib
from types import SimpleNamespace

import numpy as np
import pandas as pd

from crypto_trading.bot_runner import CryptoTradingBot
from crypto_trading.strategies.fib_condprob_kline_strategy import FibCondProbKLineStrategy


def _make_ohlcv(close: np.ndarray, *, spread: float = 0.001, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(close)
    idx = pd.date_range("2026-12-01 00:00:00+00:00", periods=n, freq="5min")
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * (1.0 - spread)
    vol = rng.uniform(400.0, 1200.0, size=n)
    return pd.DataFrame(
        {
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": vol,
            "TakerBuyBaseVol": vol * 0.55,
        },
        index=idx,
    )


def test_p73_price_duration_strictly_causal_and_scales_active_vs_chop():
    # First 90 bars move actively (+0.45% steps -> price_dur <= 4 -> 1.15x),
    # next 40 bars sit dead flat (< 0.1% oscillation -> price_dur >= 20 -> 0.65x)
    active = 100.0 * np.exp(np.cumsum(np.full(90, 0.0045)))
    chop = np.full(40, active[-1]) + np.tile([0.02, -0.02], 20)
    close = np.concatenate([active, chop])
    df = _make_ohlcv(close, spread=0.0008)

    strat = FibCondProbKLineStrategy(timeframe="5m", maker_mode=True)
    full_out = strat.generate_signals(df)
    assert "price_duration" in full_out.columns
    assert "price_dur_mult" in full_out.columns

    for cut in (60, 100, 120):
        pref_out = strat.generate_signals(df.iloc[:cut])
        np.testing.assert_allclose(pref_out["price_duration"].to_numpy(), full_out["price_duration"].iloc[:cut].to_numpy(), atol=1e-12)
        np.testing.assert_allclose(pref_out["price_dur_mult"].to_numpy(), full_out["price_dur_mult"].iloc[:cut].to_numpy(), atol=1e-12)

    assert float(full_out["price_duration"].iloc[50]) <= 4.0
    assert abs(float(full_out["price_dur_mult"].iloc[50]) - 1.15) < 1e-12
    assert float(full_out["price_duration"].iloc[-1]) >= 20.0
    assert abs(float(full_out["price_dur_mult"].iloc[-1]) - 0.65) < 1e-12


def _make_paper_bot(tmp_path: pathlib.Path, monkeypatch, strat: object, *, timeframe: str = "3m") -> tuple[CryptoTradingBot, list[dict]]:
    monkeypatch.setenv("TRADING_MODE", "LOCAL_PAPER")
    monkeypatch.setenv("STATE_DB_PATH", str(tmp_path / "p73_state.db"))
    bot = CryptoTradingBot(symbol="SOL/USDT", strategy=strat, exec_timeframe=timeframe)
    bot.regime_filter = SimpleNamespace(
        detect_regime=lambda d: {"regime": "SHORT", "sizing_multiplier": 1.0},
        filter_micro_signal=lambda s, r: s,
    )
    orders: list[dict] = []
    orig_exec = bot.execute_paper_order

    def _rec(side, amount, current_price, reason="", reduce_only=False, prefer_maker=True):
        orders.append({"side": side, "amount": float(amount), "price": float(current_price), "reason": reason, "reduce_only": reduce_only, "prefer_maker": prefer_maker})
        return orig_exec(side, amount, current_price, reason=reason, reduce_only=reduce_only, prefer_maker=prefer_maker)

    bot.execute_order = _rec  # type: ignore[assignment]
    return bot, orders


def _set_df(bot: CryptoTradingBot, df_exec: pd.DataFrame) -> None:
    bot.loader = SimpleNamespace(
        fetch_ohlcv_result=lambda limit=1000, timeframe="3m", allow_synthetic=False, allow_cache=False: SimpleNamespace(
            is_synthetic=False,
            source=SimpleNamespace(value="EXCHANGE"),
            df=df_exec,
        )
    )


def test_p73_paper_stop_market_fills_near_stop_level_and_handles_gap_open(tmp_path: pathlib.Path, monkeypatch):
    class _DummyStrat:
        preferred_timeframe = "3m"
        partial_tp_atr_mult = 2.0
        sl_atr_mult = 1.6
        tp_atr_mult = 4.2
        hold_until_sl_tp = True
        cost_gated = True
        enable_pyramiding = False

        def generate_signals(self, df: pd.DataFrame, btc_df=None) -> pd.DataFrame:
            out = df.copy()
            out["ATR_PCT"] = 0.0025
            out["signal"] = 0.0
            return out

    bot, orders = _make_paper_bot(tmp_path, monkeypatch, _DummyStrat())
    idx = pd.date_range("2026-12-03 00:00:00+00:00", periods=40, freq="3min")
    df = pd.DataFrame(
        {
            "Open": np.full(40, 71.90),
            "High": np.full(40, 71.95),
            "Low": np.full(40, 71.75),
            "Close": np.full(40, 71.85),
            "Volume": np.full(40, 500.0),
        },
        index=idx,
    )
    # Case 1: SHORT entered at 71.78 with hard SL=72.07; bar opens below SL (71.90) and closes well above (72.22).
    # Realistic STOP_MARKET fill must be near 72.07 * 1.0003 (~72.09), NOT 72.22!
    bot.position_side = "SHORT"
    bot.position = 48.51
    bot.entry_price = 71.78
    bot.entry_fee_usdt = 0.70
    bot.active_stop_loss = 72.07
    bot.active_take_profit = 70.90
    bot._entry_bar_ts = idx[38]

    df.loc[idx[39], "Open"] = 71.90
    df.loc[idx[39], "High"] = 72.25
    df.loc[idx[39], "Close"] = 72.22
    _set_df(bot, df)
    bot.step()

    assert len(orders) == 1
    assert orders[0]["prefer_maker"] is False
    assert abs(orders[0]["price"] - 72.07 * 1.0003) < 1e-4
    assert orders[0]["price"] < 72.12
    assert bot.position_side == "FLAT"

    # Case 2: True gap open PAST SL on LONG (Open=97.50 <= SL=98.40) -> fills at bar Open 97.50
    bot2, orders2 = _make_paper_bot(tmp_path / "gap", monkeypatch, _DummyStrat())
    bot2.regime_filter = SimpleNamespace(detect_regime=lambda d: {"regime": "LONG", "sizing_multiplier": 1.0}, filter_micro_signal=lambda s, r: s)
    bot2.position_side = "LONG"
    bot2.position = 10.0
    bot2.entry_price = 100.0
    bot2.entry_fee_usdt = 0.20
    bot2.active_stop_loss = 98.40
    bot2.active_take_profit = 104.20
    bot2._entry_bar_ts = idx[38]

    df2 = df.copy()
    df2.loc[idx[39], "Open"] = 97.50
    df2.loc[idx[39], "High"] = 98.60
    df2.loc[idx[39], "Low"] = 97.30
    df2.loc[idx[39], "Close"] = 98.50
    _set_df(bot2, df2)
    bot2.step()

    assert len(orders2) == 1
    assert abs(orders2[0]["price"] - 97.50) < 1e-6


def test_p73_profit_locked_pyramiding_requires_breakeven_and_averages_entry(tmp_path: pathlib.Path, monkeypatch):
    class _PyrStrat:
        preferred_timeframe = "3m"
        partial_tp_atr_mult = 2.5
        sl_atr_mult = 1.6
        tp_atr_mult = 5.0
        hold_until_sl_tp = True
        cost_gated = True
        enable_pyramiding = True
        pyramid_add_fraction = 0.50

        def __init__(self):
            self.sig_val = 0.0

        def generate_signals(self, df: pd.DataFrame, btc_df=None) -> pd.DataFrame:
            out = df.copy()
            out["ATR_PCT"] = 0.01  # ATR = 1.0 around price 100
            out["signal"] = self.sig_val
            return out

    strat = _PyrStrat()
    bot, orders = _make_paper_bot(tmp_path, monkeypatch, strat)
    bot.regime_filter = SimpleNamespace(detect_regime=lambda d: {"regime": "LONG", "sizing_multiplier": 1.0}, filter_micro_signal=lambda s, r: s)
    idx = pd.date_range("2026-12-03 01:00:00+00:00", periods=45, freq="3min")
    df = pd.DataFrame(
        {
            "Open": np.full(45, 100.0),
            "High": np.full(45, 100.3),
            "Low": np.full(45, 99.8),
            "Close": np.full(45, 100.0),
            "Volume": np.full(45, 500.0),
        },
        index=idx,
    )

    # Hold LONG @ 100.0, initial SL = 98.4 (not Break-Even locked yet) -> confirming signal=1.0 must NOT pyramid
    bot.position_side = "LONG"
    bot.position = 20.0
    bot.entry_price = 100.0
    bot.entry_fee_usdt = 0.40
    bot.active_stop_loss = 98.40
    bot.active_take_profit = 105.0
    bot._entry_bar_ts = idx[38]
    strat.sig_val = 1.0
    _set_df(bot, df.iloc[:40])
    bot.step()
    assert len(orders) == 0
    assert bot.pyramided is False

    # Next bar rallies to High=101.7 (>= 1.6*ATR) -> Break-Even SL locks >= 100.06, same-bar or next-bar signal=1.0 triggers +50% pyramid (qty=10)
    df.loc[idx[40], "Open"] = 101.0
    df.loc[idx[40], "High"] = 101.7
    df.loc[idx[40], "Close"] = 101.5
    _set_df(bot, df.iloc[:41])
    bot.step()
    assert len(orders) == 1
    assert "Profit-Locked Pyramid" in orders[0]["reason"]
    assert orders[0]["prefer_maker"] is True
    assert abs(orders[0]["amount"] - 10.0) < 1e-6
    assert bot.pyramided is True
    assert abs(bot.position - 30.0) < 1e-6
    # Weighted avg entry = (20*100.0 + 10*101.5) / 30 = 100.50; SL re-locked >= 100.50 * 1.0004
    assert abs(bot.entry_price - 100.50) < 1e-4
    assert bot.active_stop_loss >= bot.entry_price * 1.0004 - 1e-6

    # Subsequent bar holding above Break-Even SL (below 2.5x ATR partial TP) with confirming signal must NOT pyramid a second time
    df.loc[idx[41], "Open"] = 101.5
    df.loc[idx[41], "High"] = 102.0
    df.loc[idx[41], "Low"] = 101.2
    df.loc[idx[41], "Close"] = 101.8
    _set_df(bot, df.iloc[:42])
    bot.step()
    assert len(orders) == 1
    assert bot.position_side == "LONG"
    assert abs(bot.position - 30.0) < 1e-6
