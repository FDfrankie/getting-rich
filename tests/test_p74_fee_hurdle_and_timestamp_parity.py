"""P74 regression tests: Net-of-cost 6.0x fee hurdle, dead-chop Price-Duration gate (>= 24), and Timestamp/DatetimeIndex parity."""

from __future__ import annotations

import numpy as np
import pandas as pd

from crypto_trading.strategies.fib_condprob_kline_strategy import FibCondProbKLineStrategy


def _make_ohlcv_df(n: int = 200, *, step_scale: float = 0.0025, spread: float = 0.0018, seed: int = 19) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-12-01 00:00:00+00:00", periods=n, freq="3min")
    steps = 0.0004 + rng.normal(0.0, step_scale, size=n)
    close = 100.0 * np.exp(np.cumsum(steps))
    open_ = np.concatenate(([close[0]], close[:-1]))
    lo_sp = min(0.0002, spread * 0.5)
    high = np.maximum(open_, close) * (1.0 + rng.uniform(lo_sp, spread, size=n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(lo_sp, spread, size=n))
    vol = rng.uniform(500.0, 1500.0, size=n)
    tbv = vol * rng.uniform(0.30, 0.70, size=n)
    return pd.DataFrame(
        {
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": vol,
            "TakerBuyBaseVol": tbv,
        },
        index=idx,
    )


def test_p74_timestamp_column_and_datetimeindex_parity():
    df_dt = _make_ohlcv_df(200)
    df_col = df_dt.reset_index().rename(columns={"index": "Timestamp"})
    strat = FibCondProbKLineStrategy(timeframe="3m", maker_mode=True)

    out_dt = strat.generate_signals(df_dt)
    out_col = strat.generate_signals(df_col)

    np.testing.assert_allclose(out_dt["qh_ofi_bias"].to_numpy(), out_col["qh_ofi_bias"].to_numpy(), atol=1e-12)
    np.testing.assert_allclose(out_dt["signal"].to_numpy(), out_col["signal"].to_numpy(), atol=1e-12)
    np.testing.assert_array_equal(out_dt["ambush_dir"].to_numpy(), out_col["ambush_dir"].to_numpy())
    assert np.any(np.abs(out_col["qh_ofi_bias"].iloc[75:].to_numpy()) > 1e-6)


def test_p74_fee_hurdle_and_dead_chop_gate():
    strat = FibCondProbKLineStrategy(timeframe="3m", maker_mode=True)
    assert strat.min_edge_to_fee_mult == 6.0
    assert strat.ambush_atr_fee_mult == 6.0
    assert strat.price_dur_block_bars == 24

    # 1. Dead sideways chop tail (price_duration >= 24) must block both direct signals and Fib ambushes
    active = 100.0 * np.exp(np.cumsum(np.full(100, 0.003)))
    chop = np.full(40, active[-1]) + np.tile([0.02, -0.02], 20)
    close = np.concatenate([active, chop])
    idx = pd.date_range("2026-12-01 00:00:00+00:00", periods=len(close), freq="3min")
    open_ = np.concatenate(([close[0]], close[:-1]))
    df_chop = pd.DataFrame(
        {
            "Open": open_,
            "High": np.maximum(open_, close) + 0.03,
            "Low": np.minimum(open_, close) - 0.03,
            "Close": close,
            "Volume": np.full(len(close), 1000.0),
            "TakerBuyBaseVol": np.full(len(close), 600.0),
        },
        index=idx,
    )
    out_chop = strat.generate_signals(df_chop)
    dead = out_chop[out_chop["price_duration"] >= 24]
    assert len(dead) >= 10
    assert (dead["signal"] == 0.0).all()
    assert (dead["ambush_dir"] == 0).all()

    # 2. Ultra-low ATR series (< 24 bps = 6.0 * 4 bps roundtrip) must never arm Fib ambushes
    low_atr_df = _make_ohlcv_df(160, step_scale=0.0002, spread=0.0003, seed=5)
    out_low = strat.generate_signals(low_atr_df)
    low_bars = out_low.iloc[70:]
    low_atr_mask = (low_bars["ATR_PCT"] * 10000.0) < 24.0
    assert low_atr_mask.any()
    assert (low_bars.loc[low_atr_mask, "ambush_dir"] == 0).all()


def test_p74_strictly_causal_prefix_invariance():
    df = _make_ohlcv_df(220)
    df_col = df.reset_index().rename(columns={"index": "Timestamp"})
    strat = FibCondProbKLineStrategy(timeframe="3m", maker_mode=True)
    full_out = strat.generate_signals(df_col)

    for cut in (110, 160, 195):
        pref_out = strat.generate_signals(df_col.iloc[:cut])
        np.testing.assert_allclose(pref_out["qh_ofi_bias"].to_numpy(), full_out["qh_ofi_bias"].iloc[:cut].to_numpy(), atol=1e-12)
        np.testing.assert_allclose(pref_out["price_duration"].to_numpy(), full_out["price_duration"].iloc[:cut].to_numpy(), atol=1e-12)
        np.testing.assert_allclose(pref_out["signal"].to_numpy(), full_out["signal"].iloc[:cut].to_numpy(), atol=1e-12)
        np.testing.assert_array_equal(pref_out["ambush_dir"].to_numpy(), full_out["ambush_dir"].iloc[:cut].to_numpy())
