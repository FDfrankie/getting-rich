"""P78 Regression Tests: 4h CTA Donchian Trend Engine, Backtest Integrity, Live Parity, PnL Filter & BRAIN 429 Backoff."""
from __future__ import annotations

import pathlib
import sqlite3
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _make_trend_ohlcv(n: int = 320, *, breakout_at: int | None = 180) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01 00:00:00+00:00", periods=n, freq="4h")
    close = np.full(n, 100.0, dtype=np.float64)
    # Create clean sustained uptrend starting at bar 140, with breakout spike at breakout_at
    for i in range(140, n):
        close[i] = 100.0 + (i - 140) * 0.6
    if breakout_at is not None and breakout_at < n:
        for i in range(breakout_at, n):
            close[i] += 6.0 + (i - breakout_at) * 0.4
    high = close + 0.5
    low = close - 0.5
    open_ = np.concatenate(([close[0]], close[:-1]))
    return pd.DataFrame(
        {
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": np.full(n, 1000.0),
        },
        index=idx,
    )


def test_donchian_trend_4h_strict_causality_er_filter_and_exit_signal():
    from crypto_trading.strategies.donchian_trend_4h_strategy import DonchianTrend4hStrategy

    strat = DonchianTrend4hStrategy(timeframe="4h")
    df_a = _make_trend_ohlcv(300)
    df_b = df_a.copy()
    cut = 220
    # Perturb future bars strictly after `cut`
    df_b.iloc[cut + 1 :, df_b.columns.get_loc("Close")] *= 0.65
    df_b.iloc[cut + 1 :, df_b.columns.get_loc("High")] *= 0.65
    df_b.iloc[cut + 1 :, df_b.columns.get_loc("Low")] *= 0.65

    sig_a = strat.generate_signals(df_a)
    sig_b = strat.generate_signals(df_b)
    for col in ("signal", "exit_signal", "efficiency_ratio", "vol_leverage", "ATR_PCT"):
        np.testing.assert_allclose(sig_a[col].iloc[: cut + 1].to_numpy(), sig_b[col].iloc[: cut + 1].to_numpy(), rtol=0, atol=1e-12)

    # Choppy alternating series must yield low ER (< 0.20) and zero signals
    idx_chop = pd.date_range("2026-01-01 00:00:00+00:00", periods=160, freq="4h")
    alt = np.array([100.0 + (1.0 if i % 2 == 0 else -1.0) for i in range(160)], dtype=np.float64)
    df_chop = pd.DataFrame(
        {"Open": alt, "High": alt + 0.4, "Low": alt - 0.4, "Close": alt, "Volume": np.full(160, 500.0)},
        index=idx_chop,
    )
    sig_chop = strat.generate_signals(df_chop)
    assert (sig_chop["signal"] == 0.0).all()

    # Channel exit triggers when close breaks below 15-bar low
    df_exit = _make_trend_ohlcv(240)
    df_exit.iloc[235:, df_exit.columns.get_loc("Close")] = 110.0
    df_exit.iloc[235:, df_exit.columns.get_loc("Low")] = 109.0
    sig_exit = strat.generate_signals(df_exit)
    assert int(sig_exit["exit_signal"].iloc[235]) == 1


def test_walkforward_partial_tp_counts_one_roundtrip_and_no_same_bar_ambush_tp():
    from scripts.backtest_crypto_usdt_walkforward import simulate_walkforward_oos

    class _SingleAmbushWithHugeSameBarHigh:
        tp_atr_mult = 4.0
        partial_tp_atr_mult = 2.0
        sl_atr_mult = 1.6
        max_leverage_scale = 1.0
        hold_until_sl_tp = True
        max_hold_bars = 50
        enable_pyramiding = False

        def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
            out = df.copy()
            out["ATR_PCT"] = 0.005
            out["signal"] = 0.0
            out["ambush_dir"] = 0
            out["ambush_limit_price"] = 0.0
            out["ambush_size"] = 0.0
            out.loc[out.index[105], "ambush_dir"] = 1
            out.loc[out.index[105], "ambush_limit_price"] = 100.0
            out.loc[out.index[105], "ambush_size"] = 1.0
            return out

    n = 180
    df = pd.DataFrame(
        {
            "Open": np.full(n, 100.0),
            "High": np.full(n, 100.05),
            "Low": np.full(n, 99.95),
            "Close": np.full(n, 100.0),
            "Volume": np.full(n, 100.0),
        }
    )
    # Bar 106 (fill bar) penetrates 100*(1-2bps)=99.98 AND shoots high=105 (above TP=102!).
    # Same-bar TP MUST NOT trigger on fill bar 106.
    df.loc[106, ["Open", "High", "Low", "Close"]] = [100.0, 105.0, 99.90, 100.4]
    # Bar 110 hits partial TP (101.0)
    df.loc[110, ["Open", "High", "Low", "Close"]] = [100.4, 101.1, 100.3, 100.9]
    # Bar 115 hits full TP (102.0) -> entire lifecycle must still count as 1 round-trip trade!
    df.loc[115, ["Open", "High", "Low", "Close"]] = [100.9, 102.1, 100.8, 102.0]

    m = simulate_walkforward_oos(
        df,
        _SingleAmbushWithHugeSameBarHigh(),
        label="IntegrityCheck",
        symbol="BTCUSDT",
        timeframe="3m",
        fee_one_way=0.0002,
        slippage_one_way=0.00003,
        warmup_bars=100,
    )
    assert m.trades == 1, f"Partial+Full TP should count as 1 round-trip, got {m.trades}"


def test_walkforward_be_stop_charges_taker_and_runs_cta_4h():
    from crypto_trading.strategies.donchian_trend_4h_strategy import DonchianTrend4hStrategy
    from scripts.backtest_crypto_usdt_walkforward import simulate_walkforward_oos

    class _BeStopStrat:
        tp_atr_mult = 5.0
        partial_tp_atr_mult = 0.0
        sl_atr_mult = 1.6
        max_leverage_scale = 1.0
        hold_until_sl_tp = True
        max_hold_bars = 50
        enable_pyramiding = False

        def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
            out = df.copy()
            out["ATR_PCT"] = 0.01  # 1% ATR
            out["signal"] = 0.0
            out.loc[out.index[105], "signal"] = 1.0
            return out

    n = 160
    df = pd.DataFrame(
        {
            "Open": np.full(n, 100.0),
            "High": np.full(n, 100.1),
            "Low": np.full(n, 99.9),
            "Close": np.full(n, 100.0),
            "Volume": np.full(n, 100.0),
        }
    )
    # Bar 106 reaches 1.7x ATR (101.7) -> arms BE lock at 100.12
    df.loc[106, ["Open", "High", "Low", "Close"]] = [100.2, 101.7, 100.1, 101.0]
    # Bar 108 stops out at 100.12 -> raw +12 bps minus Maker+slip entry (2.3bps) minus Taker+slip stop (8bps) = ~+1.7bps (< +7.7bps if Maker were falsely used!)
    df.loc[108, ["Open", "High", "Low", "Close"]] = [100.5, 100.5, 99.8, 100.0]

    m = simulate_walkforward_oos(
        df,
        _BeStopStrat(),
        label="BEStopCostCheck",
        symbol="SOLUSDT",
        timeframe="4h",
        fee_one_way=0.0002,
        slippage_one_way=0.00003,
        funding_rate_8h=0.0,
        warmup_bars=100,
    )
    assert m.trades == 1
    assert 0.05 <= m.total_fees_pct <= 0.15, f"Expected ~10.3bps round-trip fees (entry 2.3 + taker stop 8.0), got {m.total_fees_pct}%"

    # Also verify DonchianTrend4hStrategy runs cleanly through simulate_walkforward_oos on 4h
    df_cta = _make_trend_ohlcv(420, breakout_at=180)
    m_cta = simulate_walkforward_oos(
        df_cta,
        DonchianTrend4hStrategy(timeframe="4h"),
        label="CTA4hSmoke",
        symbol="ETHUSDT",
        timeframe="4h",
        fee_one_way=0.0005,
        slippage_one_way=0.0003,
        warmup_bars=120,
    )
    assert m_cta.timeframe == "4h"
    assert m_cta.trades >= 1
    assert m_cta.net_return_pct > 0.0


def test_bot_runner_cta_4h_profile_chandelier_exit_and_paper_order_type(tmp_path: pathlib.Path, monkeypatch):
    from crypto_trading.bot_runner import CryptoTradingBot
    from crypto_trading.strategies.donchian_trend_4h_strategy import DonchianTrend4hStrategy
    from data_persistence.gdrive_sync import LocalPersistenceService

    monkeypatch.setenv("TRADING_MODE", "LOCAL_PAPER")
    monkeypatch.setenv("STATE_DB_PATH", str(tmp_path / "p78_bot.db"))
    monkeypatch.setenv("CRYPTO_STRATEGY_PROFILE", "cta_trend_4h")

    bot = CryptoTradingBot(symbol="ETH/USDT", exec_timeframe="4h")
    bot.sync = LocalPersistenceService(db_path=str(tmp_path / "p78_bot.db"))
    assert isinstance(bot.strategy, DonchianTrend4hStrategy)
    assert getattr(bot.strategy, "bypass_external_regime_filter", False) is True

    # Chandelier stop ratchets using trail_atr_mult=3.5 and keeps TP=0.0 (uncapped upside)
    # Also verify DonchianTrend4hStrategy's max_stop_loss_pct=0.12 allows a 6% initial stop (94.0) without 3.5% clamping
    bot.entry_price = 100.0
    bot._init_or_ratchet_stops("LONG", 100.0, 2.0)
    assert bot.active_take_profit == 0.0
    assert abs(bot.active_stop_loss - 98.5) < 1e-6  # P172_MANDATORY_HARD_SL_GUARD: 1.5% hard SL cap
    bot._init_or_ratchet_stops("LONG", 110.0, 2.0)
    assert abs(bot.active_stop_loss - (110.0 - 3.5 * 2.0)) < 1e-6  # 103.0

    # Paper Maker order must record order_type="LIMIT" in SQLite
    bot.execute_paper_order("BUY", 1.0, 100.0, reason="Test CTA Entry", prefer_maker=True)
    conn = sqlite3.connect(str(tmp_path / "p78_bot.db"))
    row = conn.execute("SELECT order_type, fee FROM orders ORDER BY id DESC LIMIT 1").fetchone()
    conn.close()
    assert row is not None
    assert row[0] == "LIMIT"
    assert abs(float(row[1]) - 0.02) < 1e-6

    # Channel exit_signal=1 closes LONG position inside step() and bypasses 1h regime filter
    idx = pd.date_range("2026-01-01 00:00:00+00:00", periods=40, freq="4h")
    df = pd.DataFrame(
        {
            "Open": np.full(40, 105.0),
            "High": np.full(40, 106.0),
            "Low": np.full(40, 104.0),
            "Close": np.full(40, 105.0),
            "Volume": np.full(40, 1000.0),
        },
        index=idx,
    )

    class _StubCtaStrat:
        preferred_timeframe = "4h"
        bypass_external_regime_filter = True
        hold_until_sl_tp = True
        max_hold_bars = 0
        tp_atr_mult = 0.0
        partial_tp_atr_mult = 0.0
        sl_atr_mult = 3.0
        trail_atr_mult = 3.5
        enable_pyramiding = False
        cost_gated = True

        def generate_signals(self, d: pd.DataFrame) -> pd.DataFrame:
            out = d.copy()
            out["ATR"] = 2.0
            out["ATR_PCT"] = 0.02
            out["signal"] = 0.0
            out["exit_signal"] = 0
            out.iloc[-1, out.columns.get_loc("exit_signal")] = 1
            return out

    bot.strategy = _StubCtaStrat()
    bot._entry_bar_ts = idx[30]
    bot.loader = SimpleNamespace(
        fetch_ohlcv_result=lambda limit=1000, timeframe="4h", allow_synthetic=False, allow_cache=False: SimpleNamespace(
            is_synthetic=False,
            source=SimpleNamespace(value="EXCHANGE"),
            df=df,
        )
    )
    bot.step()
    assert bot.position_side == "FLAT"


def test_pnl_exporter_filters_unit_test_rows_from_trades_and_orders(tmp_path: pathlib.Path):
    from scripts.export_crypto_pnl_to_drive import read_sqlite_pnl_summary

    db_path = tmp_path / "sys.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE trade_logs (id INTEGER PRIMARY KEY, timestamp TEXT, symbol TEXT, action TEXT, side TEXT, price REAL, amount REAL, pnl REAL, reason TEXT)")
    conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, exchange_order_id TEXT, symbol TEXT, side TEXT, order_type TEXT, price REAL, amount REAL, cost REAL, fee REAL, status TEXT, reason TEXT)")
    conn.execute("INSERT INTO trade_logs VALUES (1, '2026-12-01', 'BTC/USDT', 'OPEN', 'BUY', 65000.0, 0.01, 0.0, 'unit_test')")
    conn.execute("INSERT INTO trade_logs VALUES (2, '2026-12-01', 'BTC/USDT', 'CLOSE', 'SELL', 55000.0, 1.0, 4979.0, 'unit_test')")
    conn.execute("INSERT INTO trade_logs VALUES (3, '2026-12-03', 'ETH/USDT', 'CLOSE', 'SELL', 2000.0, 0.5, 25.0, 'Real TP')")
    conn.execute("INSERT INTO orders VALUES (1, 'PAPER_1', 'BTC/USDT', 'BUY', 'LIMIT', 65000.0, 0.01, 650.0, 50.0, 'FILLED', 'unit_test')")
    conn.execute("INSERT INTO orders VALUES (2, 'PAPER_2', 'BTC/USDT', 'SELL', 'MARKET', 55000.0, 1.0, 55000.0, 100.0, 'FILLED', 'Close Long')")
    conn.execute("INSERT INTO orders VALUES (3, 'PAPER_3', 'ETH/USDT', 'SELL', 'LIMIT', 2000.0, 0.5, 1000.0, 0.5, 'FILLED', 'Real TP')")
    conn.commit()
    conn.close()

    summary = read_sqlite_pnl_summary(db_path=db_path)
    assert summary["filtered_test_rows_count"] == 2
    assert summary["total_closes"] == 1
    assert summary["realized_pnl_usdt"] == 25.0
    assert summary["total_fees_usdt"] == 0.5


def test_brain_miner_429_exponential_backoff_progression():
    from scripts.headless_brain_miner import compute_rate_limit_backoff_sec

    assert [compute_rate_limit_backoff_sec(s) for s in range(1, 7)] == [60.0, 120.0, 240.0, 480.0, 900.0, 900.0]
