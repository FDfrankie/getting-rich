"""P76 regression tests: KB v57 causal Short-Squeeze and Waterfall V-Reversal Guard (3.0x ATR)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from crypto_trading.strategies.fib_condprob_kline_strategy import FibCondProbKLineStrategy


def _make_ohlcv_from_close(close: np.ndarray, *, spread: float = 0.0020, tbv_ratio: float = 0.50) -> pd.DataFrame:
    n = len(close)
    idx = pd.date_range("2026-12-03 00:00:00+00:00", periods=n, freq="3min")
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * (1.0 - spread)
    vol = np.full(n, 1000.0)
    return pd.DataFrame(
        {
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": vol,
            "TakerBuyBaseVol": vol * tbv_ratio,
        },
        index=idx,
    )


def test_p76_squeeze_guard_strictly_causal_prefix_invariance():
    rng = np.random.default_rng(76)
    steps = rng.normal(0.0, 0.0035, size=220)
    close = 100.0 * np.exp(np.cumsum(steps))
    df = _make_ohlcv_from_close(close, spread=0.0018)

    strat = FibCondProbKLineStrategy(timeframe="3m", maker_mode=True)
    full_out = strat.generate_signals(df)
    assert "squeeze_block" in full_out.columns

    for cut in (110, 165, 195):
        pref_out = strat.generate_signals(df.iloc[:cut])
        np.testing.assert_array_equal(pref_out["squeeze_block"].to_numpy(), full_out["squeeze_block"].iloc[:cut].to_numpy())
        np.testing.assert_allclose(pref_out["signal"].to_numpy(), full_out["signal"].iloc[:cut].to_numpy(), atol=1e-12)
        np.testing.assert_array_equal(pref_out["ambush_dir"].to_numpy(), full_out["ambush_dir"].iloc[:cut].to_numpy())


def test_p76_short_squeeze_blocks_shorts_and_waterfall_blocks_longs():
    strat = FibCondProbKLineStrategy(timeframe="3m", maker_mode=True)
    assert strat.squeeze_ema_span == 8
    assert strat.squeeze_ret_bars == 6
    assert strat.squeeze_atr_mult == 3.0

    # 1. Downtrend followed by violent >= 3.5x ATR V-shaped Short Squeeze (+0.85% per bar over last 7 bars while slow EMA24<EMA96 lags)
    down = 100.0 * np.exp(np.cumsum(np.full(130, -0.0018)))
    squeeze = down[-1] * np.exp(np.cumsum(np.full(7, 0.0085)))
    close_sq = np.concatenate([down, squeeze])
    df_sq = _make_ohlcv_from_close(close_sq, spread=0.0015, tbv_ratio=0.52)
    out_sq = strat.generate_signals(df_sq)
    tail_sq = out_sq.iloc[-4:]
    assert (tail_sq["signal"] >= 0.0).all()
    assert (tail_sq["ambush_dir"] >= 0).all()

    # 2. Symmetrical Uptrend followed by violent >= 3.5x ATR Waterfall Dump (-0.85% per bar over last 7 bars while slow EMA24>EMA96 lags)
    up = 100.0 * np.exp(np.cumsum(np.full(130, 0.0018)))
    waterfall = up[-1] * np.exp(np.cumsum(np.full(7, -0.0085)))
    close_wf = np.concatenate([up, waterfall])
    df_wf = _make_ohlcv_from_close(close_wf, spread=0.0015, tbv_ratio=0.48)
    out_wf = strat.generate_signals(df_wf)
    tail_wf = out_wf.iloc[-4:]
    assert (tail_wf["signal"] <= 0.0).all()
    assert (tail_wf["ambush_dir"] <= 0).all()
