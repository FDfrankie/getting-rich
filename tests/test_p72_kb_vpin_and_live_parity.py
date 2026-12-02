"""P72 regression tests: Crypto KB VPIN + TFI adverse-selection filter and bot_runner live-vs-backtest parity."""

from __future__ import annotations

import pathlib
from types import SimpleNamespace

import numpy as np
import pandas as pd

from crypto_trading.bot_runner import CryptoTradingBot
from crypto_trading.strategies.fib_condprob_kline_strategy import FibCondProbKLineStrategy


def _make_trend_ohlcv(n: int = 240, *, with_tbv: bool = True, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-12-01 00:00:00+00:00", periods=n, freq="3min")
    steps = 0.00025 + rng.normal(0.0, 0.0012, size=n)
    close = 100.0 * np.exp(np.cumsum(steps))
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.0005, 0.0025, size=n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.0005, 0.0025, size=n))
    vol = rng.uniform(500.0, 2000.0, size=n)
    data = {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}
    if with_tbv:
        data["TakerBuyBaseVol"] = vol * rng.uniform(0.25, 0.75, size=n)
    return pd.DataFrame(data, index=idx)


def test_p72_vpin_and_tfi_strictly_causal_prefix_invariant():
    df = _make_trend_ohlcv(240, with_tbv=True)
    strat = FibCondProbKLineStrategy(timeframe="3m", maker_mode=True)
    full_out = strat.generate_signals(df)

    for col in ("vpin_20", "tfi_16", "vpin_toxic_block"):
        assert col in full_out.columns

    for cut in (120, 180, 210):
        pref_out = strat.generate_signals(df.iloc[:cut])
        np.testing.assert_allclose(pref_out["vpin_20"].to_numpy(), full_out["vpin_20"].iloc[:cut].to_numpy(), atol=1e-12)
        np.testing.assert_allclose(pref_out["tfi_16"].to_numpy(), full_out["tfi_16"].iloc[:cut].to_numpy(), atol=1e-12)
        np.testing.assert_array_equal(pref_out["vpin_toxic_block"].to_numpy(), full_out["vpin_toxic_block"].iloc[:cut].to_numpy())
        np.testing.assert_allclose(pref_out["signal"].to_numpy(), full_out["signal"].iloc[:cut].to_numpy(), atol=1e-12)
        np.testing.assert_array_equal(pref_out["ambush_dir"].to_numpy(), full_out["ambush_dir"].iloc[:cut].to_numpy())


def test_p72_vpin_toxic_counterflow_blocks_ambush_and_signal():
    df = _make_trend_ohlcv(220, with_tbv=True, seed=7)
    # Build steady uptrend so cur_reg == 1 and fib_618 ambush would normally arm, then inject extreme sell VPIN shock
    idx = df.index
    close = np.linspace(100.0, 108.0, len(df))
    open_ = close - 0.10
    high = close + 0.15
    low = close - 0.35
    # Create one sharp pullback bar into Fib 0.618 zone with heavy taker-sell volume (TakerBuyBaseVol = 10% of Vol)
    df_tox = pd.DataFrame(
        {
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": np.full(len(df), 1000.0),
            "TakerBuyBaseVol": np.concatenate([np.full(len(df) - 25, 550.0), np.full(25, 100.0)]),
        },
        index=idx,
    )
    strat_block = FibCondProbKLineStrategy(timeframe="3m", maker_mode=True, vpin_toxicity_threshold=0.28, tfi_adverse_threshold=0.15)
    out = strat_block.generate_signals(df_tox)
    tail = out.iloc[-5:]
    assert float(tail["vpin_20"].iloc[-1]) >= 0.28
    assert float(tail["tfi_16"].iloc[-1]) <= -0.15
    # High VPIN + strong negative TFI must block Long ambush/signals when armed, or never permit Long entries
    assert (tail["signal"] <= 0.0).all()
    assert (tail["ambush_dir"] <= 0).all()

    # Fallback without TakerBuyBaseVol must also run cleanly
    df_no_tbv = _make_trend_ohlcv(120, with_tbv=False)
    out_no_tbv = strat_block.generate_signals(df_no_tbv)
    assert np.isfinite(out_no_tbv["vpin_20"].to_numpy()).all()
    assert np.isfinite(out_no_tbv["tfi_16"].to_numpy()).all()


def _make_mock_bot(tmp_path: pathlib.Path, monkeypatch, strat: object, *, timeframe: str = "3m") -> tuple[CryptoTradingBot, list[dict]]:
    monkeypatch.setenv("TRADING_MODE", "LOCAL_PAPER")
    monkeypatch.setenv("STATE_DB_PATH", str(tmp_path / "p72_state.db"))
    bot = CryptoTradingBot(symbol="SOL/USDT", strategy=strat, exec_timeframe=timeframe)
    bot.regime_filter = SimpleNamespace(
        detect_regime=lambda d: {"regime": "LONG", "sizing_multiplier": 1.0},
        filter_micro_signal=lambda s, r: s,
    )
    orders: list[dict] = []
    orig_exec = bot.execute_paper_order

    def _rec(side, amount, current_price, reason="", reduce_only=False, prefer_maker=True):
        orders.append({"side": side, "amount": float(amount), "price": float(current_price), "reason": reason, "reduce_only": reduce_only, "prefer_maker": prefer_maker})
        return orig_exec(side, amount, current_price, reason=reason, reduce_only=reduce_only, prefer_maker=prefer_maker)

    bot.execute_order = _rec  # type: ignore[assignment]
    return bot, orders


def _set_loader(bot: CryptoTradingBot, df_exec: pd.DataFrame) -> None:
    bot.loader = SimpleNamespace(
        fetch_ohlcv_result=lambda limit=1000, timeframe="3m", allow_synthetic=False, allow_cache=False: SimpleNamespace(
            is_synthetic=False,
            source=SimpleNamespace(value="EXCHANGE"),
            df=df_exec,
        )
    )


def test_p72_bot_runner_intrabar_partial_tp_and_entry_bar_guard(tmp_path: pathlib.Path, monkeypatch):
    class _Strat:
        preferred_timeframe = "3m"
        partial_tp_atr_mult = 2.0
        sl_atr_mult = 1.6
        tp_atr_mult = 4.2
        hold_until_sl_tp = True
        max_hold_bars = 80
        cost_gated = True

        def __init__(self):
            self.sigs: dict[pd.Timestamp, float] = {}

        def generate_signals(self, df: pd.DataFrame, btc_df=None) -> pd.DataFrame:
            out = df.copy()
            out["ATR_PCT"] = 0.01  # 1.0% -> ATR = 1.0 at price=100
            out["signal"] = [self.sigs.get(ts, 0.0) for ts in out.index]
            return out

    strat = _Strat()
    bot, orders = _make_mock_bot(tmp_path, monkeypatch, strat, timeframe="3m")
    idx = pd.date_range("2026-12-02 00:00:00+00:00", periods=40, freq="3min")
    df = pd.DataFrame(
        {
            "Open": np.full(40, 100.0),
            "High": np.full(40, 100.2),
            "Low": np.full(40, 99.8),
            "Close": np.full(40, 100.0),
            "Volume": np.full(40, 500.0),
        },
        index=idx,
    )
    # Entry bar has a wild Low=95.0 wick BEFORE entry price=100.0 -> must NOT stop out on same entry bar;
    # and repeat polling of the same entry bar must NOT open a second time
    strat.sigs[idx[38]] = 1.4  # non-unit signal sizing
    df.loc[idx[38], "Low"] = 95.0
    _set_loader(bot, df.iloc[:39])
    bot.step()
    assert len(orders) == 1
    assert bot.position_side == "LONG"
    entry_sz_1 = bot.position

    # Poll again on the exact same candle while FLAT? Even if already FLAT, same entry bar blocked; while LONG, entry bar wick ignored:
    bot.step()
    assert len(orders) == 1
    assert bot.position_side == "LONG"

    # Next candle spikes intrabar High=102.3 (>= 102.0 = entry + 2*ATR) then closes back at 100.8 (< 102.0):
    # Live runner MUST trigger 50% Maker partial TP at 102.0 & lock Break-Even SL!
    df.loc[idx[39], "High"] = 102.3
    df.loc[idx[39], "Close"] = 100.8
    _set_loader(bot, df.iloc[:40])
    bot.step()
    assert len(orders) == 2
    assert orders[1]["reduce_only"] is True
    assert orders[1]["prefer_maker"] is True
    assert orders[1]["price"] >= 102.0
    assert abs(orders[1]["price"] - 102.016) < 1e-4
    assert abs(bot.position - entry_sz_1 * 0.5) < 0.05
    assert bot.partial_tp_taken is True
    assert bot.active_stop_loss >= 100.0 * 1.0006 - 1e-9


def test_p72_bot_runner_cooldown_ambush_penetration_sizing_and_max_hold(tmp_path: pathlib.Path, monkeypatch):
    class _Strat:
        preferred_timeframe = "3m"
        partial_tp_atr_mult = 2.0
        sl_atr_mult = 1.6
        tp_atr_mult = 4.2
        hold_until_sl_tp = True
        max_hold_bars = 3
        cost_gated = True

        def __init__(self):
            self.sig_val = 0.0
            self.ambush = (0, 0.0, 1.0)

        def generate_signals(self, df: pd.DataFrame, btc_df=None) -> pd.DataFrame:
            out = df.copy()
            out["ATR_PCT"] = 0.01
            out["signal"] = self.sig_val
            out["ambush_dir"] = 0
            out["ambush_limit_price"] = 0.0
            out["ambush_size"] = 0.0
            if self.ambush[0] != 0 and len(out) >= 2:
                out.iloc[-2, out.columns.get_loc("ambush_dir")] = self.ambush[0]
                out.iloc[-2, out.columns.get_loc("ambush_limit_price")] = self.ambush[1]
                out.iloc[-2, out.columns.get_loc("ambush_size")] = self.ambush[2]
            return out

    strat = _Strat()
    bot, orders = _make_mock_bot(tmp_path, monkeypatch, strat, timeframe="3m")
    idx = pd.date_range("2026-12-02 01:00:00+00:00", periods=50, freq="3min")
    df = pd.DataFrame(
        {
            "Open": np.full(50, 100.0),
            "High": np.full(50, 100.1),
            "Low": np.full(50, 100.0),
            "Close": np.full(50, 100.0),
            "Volume": np.full(50, 500.0),
        },
        index=idx,
    )

    # 1. Exact touch (Low == 100.0 == ambush_px) must NOT fill (2bps penetration required); Low=99.97 DOES fill
    strat.ambush = (1, 100.0, 1.2)
    _set_loader(bot, df.iloc[:20])
    bot.step()
    assert len(orders) == 0

    df.loc[idx[20], "Low"] = 99.97
    _set_loader(bot, df.iloc[:21])
    bot.step()
    assert len(orders) == 1
    assert "Fib 0.618" in orders[0]["reason"]
    assert bot.position_side == "LONG"

    # 2. Advance max_hold_bars=3 new candles -> timeout exit
    strat.ambush = (0, 0.0, 0.0)
    for k in (22, 23, 24):
        _set_loader(bot, df.iloc[:k])
        bot.step()
    assert bot.position_side == "FLAT"
    assert "持倉超時平倉" in orders[-1]["reason"]
    assert bot._post_exit_cooldown == 15  # 3m cooldown = 15 bars

    # 3. Immediate fresh opposite/same signal during cooldown must be blocked
    strat.sig_val = 1.5
    _set_loader(bot, df.iloc[:25])
    bot.step()
    assert bot.position_side == "FLAT"

    # 4. After 15 new bars + signal reset to 0 then new signal 1.8 -> opens with 1.8x continuous scaling
    strat.sig_val = 0.0
    for k in range(26, 41):
        _set_loader(bot, df.iloc[:k])
        bot.step()
    assert bot._post_exit_cooldown == 0
    assert bot._locked_dir_until_reset == 0

    bot_unit, orders_unit = _make_mock_bot(tmp_path / "unit", monkeypatch, _Strat(), timeframe="3m")
    bot_unit.strategy.sig_val = 1.0  # type: ignore[attr-defined]
    _set_loader(bot_unit, df.iloc[:41])
    bot_unit.step()

    strat.sig_val = 1.8
    _set_loader(bot, df.iloc[:41])
    bot.step()
    assert len(orders_unit) == 1
    assert bot.position_side == "LONG"
    assert orders[-1]["amount"] > orders_unit[0]["amount"] * 1.5
