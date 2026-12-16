"""P79 Regression Tests: 4h Jump-Guard Deadlock Fix, 0.20 Signal Activation & Direct Vol-Target Sizing."""
from __future__ import annotations

import pathlib
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crypto_trading.bot_runner import CryptoTradingBot
from crypto_trading.strategies.donchian_trend_4h_strategy import DonchianTrend4hStrategy
from data_persistence.gdrive_sync import LocalPersistenceService


def _make_stub_bot(tmp_path: pathlib.Path, monkeypatch, *, sig_val: float, close_px: float = 100.0):
    monkeypatch.setenv("TRADING_MODE", "LOCAL_PAPER")
    monkeypatch.setenv("CRYPTO_STRATEGY_PROFILE", "cta_trend_4h")
    bot = CryptoTradingBot(symbol="ETH/USDT", exec_timeframe="4h")
    bot.sync = LocalPersistenceService(db_path=str(tmp_path / "p79_test.db"))

    class _StubCta(DonchianTrend4hStrategy):
        def generate_signals(self, df: pd.DataFrame, *, btc_df=None) -> pd.DataFrame:
            out = df.copy()
            out["ATR"] = float(df["Close"].iloc[-1]) * 0.03
            out["ATR_PCT"] = 0.03
            out["exit_signal"] = 0
            out["signal"] = 0.0
            out.iloc[-1, out.columns.get_loc("signal")] = sig_val
            return out

    bot.strategy = _StubCta(timeframe="4h")
    idx = pd.date_range("2026-12-01 00:00:00+00:00", periods=40, freq="4h")
    df_holder = {
        "df": pd.DataFrame(
            {
                "Open": np.full(40, close_px),
                "High": np.full(40, close_px * 1.01),
                "Low": np.full(40, close_px * 0.99),
                "Close": np.full(40, close_px),
                "Volume": np.full(40, 1000.0),
            },
            index=idx,
        )
    }
    bot.loader = SimpleNamespace(
        fetch_ohlcv_result=lambda limit=1000, timeframe="4h", allow_synthetic=False, allow_cache=False: SimpleNamespace(
            is_synthetic=False,
            source=SimpleNamespace(value="EXCHANGE"),
            df=df_holder["df"],
        )
    )
    return bot, df_holder, idx


def test_p79_jump_guard_allows_4h_11pct_bar_and_recovers_from_30pct_shock(tmp_path: pathlib.Path, monkeypatch):
    bot, df_holder, _ = _make_stub_bot(tmp_path, monkeypatch, sig_val=0.0, close_px=100.0)
    bot.step()
    assert bot.last_price == 100.0

    df_holder["df"].iloc[-1, df_holder["df"].columns.get_loc("Close")] = 111.5
    bot.step()
    assert abs(bot.last_price - 111.5) < 1e-9

    df_holder["df"].iloc[-1, df_holder["df"].columns.get_loc("Close")] = 150.5
    bot.step()
    assert abs(bot.last_price - 111.5) < 1e-9
    bot.step()
    assert abs(bot.last_price - 150.5) < 1e-9


def test_p79_signal_020_not_dropped_and_direct_vol_sizing_matches_backtest(tmp_path: pathlib.Path, monkeypatch):
    bot_low, _, _ = _make_stub_bot(tmp_path / "low", monkeypatch, sig_val=0.20, close_px=100.0)
    bot_low.step()
    assert bot_low.position_side == "LONG"
    notional_low = bot_low.position * bot_low.entry_price
    assert 1950.0 <= notional_low <= 2050.0

    bot_mid, _, _ = _make_stub_bot(tmp_path / "mid", monkeypatch, sig_val=0.44, close_px=100.0)
    bot_mid.step()
    assert bot_mid.position_side == "LONG"
    notional_mid = bot_mid.position * bot_mid.entry_price
    assert 4350.0 <= notional_mid <= 4450.0, f"Expected ~$4,400 direct vol-target notional, got {notional_mid}"

    bot_cap, _, _ = _make_stub_bot(tmp_path / "cap", monkeypatch, sig_val=0.44, close_px=100.0)
    bot_cap.step(max_notional_usdt=3000.0)
    assert bot_cap.position_side == "LONG"
    assert abs(bot_cap.position * bot_cap.entry_price - 3000.0) <= 50.0

    bot_halt, _, _ = _make_stub_bot(tmp_path / "halt", monkeypatch, sig_val=0.44, close_px=100.0)
    bot_halt.risk_manager.is_halted = True
    bot_halt.step()
    assert bot_halt.position_side == "FLAT"
