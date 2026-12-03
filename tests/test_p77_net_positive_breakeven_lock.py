"""P77 regression tests: Net-positive +-12bps Stage-1 Break-Even Lock parity (covers Maker+Taker+stop slippage)."""

from __future__ import annotations

import pathlib
from types import SimpleNamespace

import numpy as np
import pandas as pd

from crypto_trading.bot_runner import CryptoTradingBot


def _run_breakeven_stopout_case(side: str, tmp_path: pathlib.Path, monkeypatch) -> tuple[float, float]:
    monkeypatch.setenv("TRADING_MODE", "LOCAL_PAPER")
    monkeypatch.setenv("STATE_DB_PATH", str(tmp_path / f"p77_{side}.db"))

    class _DummyStrat:
        preferred_timeframe = "3m"
        partial_tp_atr_mult = 2.5
        sl_atr_mult = 1.6
        tp_atr_mult = 5.0
        hold_until_sl_tp = True
        cost_gated = True
        enable_pyramiding = False

        def generate_signals(self, df: pd.DataFrame, btc_df=None) -> pd.DataFrame:
            out = df.copy()
            out["ATR_PCT"] = 0.01  # ATR = 1.0 around 100
            out["signal"] = 0.0
            return out

    bot = CryptoTradingBot(symbol="SOL/USDT", strategy=_DummyStrat(), exec_timeframe="3m")
    bot.regime_filter = SimpleNamespace(
        detect_regime=lambda d: {"regime": side, "sizing_multiplier": 1.0},
        filter_micro_signal=lambda s, r: s,
    )
    bot.loader = SimpleNamespace(
        fetch_ohlcv_result=lambda limit=1000, timeframe="3m", allow_synthetic=False, allow_cache=False: SimpleNamespace(
            is_synthetic=False,
            source=SimpleNamespace(value="EXCHANGE"),
            df=_df_holder["df"],
        )
    )

    idx = pd.date_range("2026-12-04 00:00:00+00:00", periods=45, freq="3min")
    df = pd.DataFrame(
        {
            "Open": np.full(45, 100.0),
            "High": np.full(45, 100.2),
            "Low": np.full(45, 99.8),
            "Close": np.full(45, 100.0),
            "Volume": np.full(45, 500.0),
        },
        index=idx,
    )
    _df_holder = {"df": df.iloc[:40]}

    # Enter cleanly via Maker order (0.02% entry fee)
    start_balance = float(bot.balance_usdt)
    entry_side = "BUY" if side == "LONG" else "SELL"
    bot.execute_paper_order(entry_side, 30.0, 100.0, reason="Test Maker Entry", prefer_maker=True)
    bot._entry_bar_ts = idx[38]
    bot._init_or_ratchet_stops(side, 100.0, 1.0)

    # Bar 40 reaches 1.7x ATR favorable excursion (< 2.5x partial TP) -> Stage 1 Break-Even Lock activates at +-12bps
    if side == "LONG":
        df.loc[idx[40], ["Open", "High", "Low", "Close"]] = [100.5, 101.7, 100.4, 101.4]
    else:
        df.loc[idx[40], ["Open", "High", "Low", "Close"]] = [99.5, 99.6, 98.3, 98.6]
    _df_holder["df"] = df.iloc[:41]
    bot.step()

    expected_be = 100.0 * (1.0012 if side == "LONG" else 0.9988)
    assert bot.position_side == side
    assert abs(bot.active_stop_loss - expected_be) < 1e-6

    # Bar 41 reverses through the Break-Even stop -> fills via Paper STOP_MARKET (3bps slip + 5bps Taker fee)
    if side == "LONG":
        df.loc[idx[41], ["Open", "High", "Low", "Close"]] = [100.5, 100.6, 99.5, 99.7]
    else:
        df.loc[idx[41], ["Open", "High", "Low", "Close"]] = [99.5, 100.5, 99.4, 100.3]
    _df_holder["df"] = df.iloc[:42]
    bot.step()

    assert bot.position_side == "FLAT"
    net_pnl = float(bot.balance_usdt) - start_balance
    return float(expected_be), net_pnl


def test_p77_breakeven_lock_closes_net_positive_for_long_and_short(tmp_path: pathlib.Path, monkeypatch):
    _, pnl_long = _run_breakeven_stopout_case("LONG", tmp_path, monkeypatch)
    _, pnl_short = _run_breakeven_stopout_case("SHORT", tmp_path, monkeypatch)
    assert pnl_long > 0.0
    assert pnl_short > 0.0
