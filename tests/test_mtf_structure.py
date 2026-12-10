"""P87 tests: strictly causal Multi-Timeframe structure engine + Donchian/Fib integration."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from crypto_trading.mtf_structure import (
    MTF_OUTPUT_COLUMNS,
    build_causal_htf_features,
    build_htf_table,
    compute_mtf_alignment_multiplier,
    normalize_htf_rule,
)
from crypto_trading.strategies.donchian_trend_4h_strategy import DonchianTrend4hStrategy
from crypto_trading.strategies.fib_condprob_kline_strategy import FibCondProbKLineStrategy


def _make_ohlcv(n: int, freq: str, *, seed: int = 7, start: str = "2025-01-01", drift: float = 0.0, vol: float = 0.01,
                index_mode: str = "datetime") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # Regime-switching drift so trends, walls and pullbacks all occur
    regime = np.sign(np.sin(np.arange(n) / max(n / 7.0, 1.0))) * (drift if drift else vol * 0.25)
    rets = regime + rng.normal(0.0, vol, n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.concatenate(([close[0]], close[:-1])) * (1.0 + rng.normal(0.0, vol * 0.2, n))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, vol * 0.6, n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, vol * 0.6, n)))
    volume = rng.uniform(800.0, 1600.0, n)
    idx = pd.date_range(start, periods=n, freq=freq, tz="UTC").as_unit("ns")
    df = pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume,
         "TakerBuyBaseVol": volume * rng.uniform(0.3, 0.7, n)},
        index=idx,
    )
    if index_mode == "opentime_ms":
        df = df.reset_index(drop=True)
        df["OpenTime"] = (idx.asi8 // 1_000_000).astype("int64")
    elif index_mode == "opentime_s":
        df = df.reset_index(drop=True)
        df["OpenTime"] = (idx.asi8 // 1_000_000_000).astype("int64")
    elif index_mode == "timestamp":
        df = df.reset_index(drop=True)
        df["Timestamp"] = idx
    return df


def _mutate_future(df: pd.DataFrame, t: int, seed: int = 99) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    mod = df.copy()
    m = len(mod) - (t + 1)
    shock = np.exp(rng.normal(0.0, 0.25, m))
    for col in ("Open", "High", "Low", "Close"):
        mod.iloc[t + 1:, mod.columns.get_loc(col)] = mod[col].to_numpy()[t + 1:] * shock
    hi = mod[["Open", "High", "Low", "Close"]].max(axis=1).to_numpy()
    lo = mod[["Open", "High", "Low", "Close"]].min(axis=1).to_numpy()
    mod.iloc[t + 1:, mod.columns.get_loc("High")] = hi[t + 1:] * 1.03
    mod.iloc[t + 1:, mod.columns.get_loc("Low")] = lo[t + 1:] * 0.97
    mod.iloc[t + 1:, mod.columns.get_loc("Volume")] = rng.uniform(1.0, 1e6, m)
    mod.iloc[t + 1:, mod.columns.get_loc("TakerBuyBaseVol")] = rng.uniform(0.0, 1.0, m)
    return mod


def _assert_prefix_identical(a: pd.DataFrame, b: pd.DataFrame, cols, t: int) -> None:
    for col in cols:
        va = a[col].to_numpy()[: t + 1]
        vb = b[col].to_numpy()[: t + 1]
        if va.dtype.kind == "f" or vb.dtype.kind == "f":
            np.testing.assert_array_equal(va.astype(np.float64), vb.astype(np.float64), err_msg=f"lookahead leak in {col}")
        else:
            np.testing.assert_array_equal(va, vb, err_msg=f"lookahead leak in {col}")


# ---------------------------------------------------------------------------
# 1. Strict causality
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rule", ["1h", "4h", "1D"])
@pytest.mark.parametrize("index_mode", ["datetime", "opentime_ms", "opentime_s", "timestamp"])
def test_mtf_features_future_mutation_leaves_prefix_bit_identical(rule: str, index_mode: str) -> None:
    df = _make_ohlcv(6000, "15min", index_mode=index_mode, vol=0.004)
    base = build_causal_htf_features(df, rule)
    assert list(base.columns) == list(MTF_OUTPUT_COLUMNS)
    assert base["htf_ready"].any(), "HTF features never became ready"
    # t chosen mid-bucket (e.g. 12:15 inside an open 4h / 1D bucket) and at a bucket boundary
    for t in (4000 + 1, 4000 + 17, 4096):
        mod = _mutate_future(df, t)
        res = build_causal_htf_features(mod, rule)
        _assert_prefix_identical(base, res, MTF_OUTPUT_COLUMNS, t)


def test_open_bucket_sees_only_previous_completed_htf_bar() -> None:
    df = _make_ohlcv(3000, "15min", vol=0.004)
    feats = build_causal_htf_features(df, "4h", min_htf_bars=20)
    table = build_htf_table(df, "4h", min_htf_bars=20)
    # Manually recompute 4h bars and verify bar 12:15 maps to the [08:00, 12:00) completed 4h bar
    raw_4h = df.resample("4h", closed="left", label="left").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    ).dropna(subset=["Close"])
    sr_high_unshifted = raw_4h["High"].rolling(20, min_periods=20).max()
    probe = df.index[(df.index.hour == 12) & (df.index.minute == 15)][10]
    pos = df.index.get_loc(probe)
    prev_bucket = probe.floor("4h") - pd.Timedelta(hours=4)  # [08:00, 12:00)
    assert feats["htf_ready"].iloc[pos]
    assert feats["htf_sr_high"].iloc[pos] == pytest.approx(float(sr_high_unshifted.loc[prev_bucket]))
    assert table.loc[probe.floor("4h"), "htf_sr_high"] == pytest.approx(float(sr_high_unshifted.loc[prev_bucket]))
    # The execution bar exactly at bucket open (12:00) also sees the just-completed [08:00, 12:00) bar
    pos_open = df.index.get_loc(probe.floor("4h"))
    assert feats["htf_sr_high"].iloc[pos_open] == feats["htf_sr_high"].iloc[pos]


def test_htf_df_source_is_causal_for_target_bars() -> None:
    exec_df = _make_ohlcv(900, "4h", vol=0.02)
    daily = exec_df.resample("1D", closed="left", label="left").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    )
    a = build_causal_htf_features(daily, "1D", target=exec_df)
    b = build_causal_htf_features(exec_df, "1D")
    assert a["htf_ready"].any()
    for col in MTF_OUTPUT_COLUMNS:
        np.testing.assert_array_equal(a[col].to_numpy(), b[col].to_numpy())


def test_donchian_signals_future_mutation_prefix_identical() -> None:
    df = _make_ohlcv(900, "4h", vol=0.022, seed=3)
    strat = DonchianTrend4hStrategy(enable_mtf_structure=True)
    base = strat.generate_signals(df)
    assert {"mtf_1d_dir", "mtf_1d_rsi", "mtf_align_mult"} <= set(base.columns)
    assert (base["signal"] != 0.0).any()
    assert (base["mtf_1d_dir"] != 0).any()
    max_cap = (
        max(strat.max_leverage_scale, getattr(strat, "fast_crash_base_leverage", strat.max_leverage_scale))
        if getattr(strat, "enable_pyramiding", False)
        else strat.max_leverage_scale
    )
    assert np.all(np.abs(base["signal"].to_numpy()) <= max_cap + 1e-12)
    for t in (600, 611, 750):
        mod = _mutate_future(df, t)
        res = strat.generate_signals(mod)
        _assert_prefix_identical(base, res, ["signal", "mtf_1d_dir", "mtf_1d_rsi", "mtf_align_mult", "exit_signal"], t)


def test_fib_signals_future_mutation_prefix_identical() -> None:
    df = _make_ohlcv(4200, "3min", vol=0.0025, seed=11)
    strat = FibCondProbKLineStrategy(timeframe="3m", enable_mtf_structure=True)
    base = strat.generate_signals(df)
    assert {"mtf_1h_dir", "mtf_4h_dir", "mtf_align_mult"} <= set(base.columns)
    assert (base["mtf_4h_dir"] != 0).any()
    m = base["mtf_align_mult"].to_numpy()
    assert np.all(np.isfinite(m)) and np.all((m >= 0.45 - 1e-12) & (m <= 1.15 + 1e-12))
    max_cap = (
        max(strat.max_leverage_scale, getattr(strat, "fast_crash_base_leverage", strat.max_leverage_scale))
        if getattr(strat, "enable_pyramiding", False)
        else strat.max_leverage_scale
    )
    assert np.all(np.abs(base["signal"].to_numpy()) <= max_cap + 1e-12)
    assert np.all(base["ambush_size"].to_numpy() <= strat.max_leverage_scale + 1e-12)
    for t in (3000, 3037):
        mod = _mutate_future(df, t)
        res = strat.generate_signals(mod)
        _assert_prefix_identical(
            base, res, ["signal", "ambush_size", "ambush_dir", "mtf_1h_dir", "mtf_4h_dir", "mtf_align_mult"], t
        )


def test_mtf_toggle_off_matches_neutral_multiplier() -> None:
    df = _make_ohlcv(900, "4h", vol=0.022, seed=3)
    off = DonchianTrend4hStrategy(enable_mtf_structure=False).generate_signals(df)
    assert np.all(off["mtf_align_mult"].to_numpy() == 1.0)
    on = DonchianTrend4hStrategy(enable_mtf_structure=True).generate_signals(df)
    # Signals only differ where the MTF multiplier is not neutral
    diff = on["signal"].to_numpy() != off["signal"].to_numpy()
    assert np.all(on["mtf_align_mult"].to_numpy()[diff] != 1.0)


# ---------------------------------------------------------------------------
# 2. Anti-Wall resistance / support dampening
# ---------------------------------------------------------------------------

_NEUTRAL = dict(htf_trend_dir=0, htf_sr_high=110.0, htf_sr_low=90.0, htf_atr=4.0, htf_rsi=50.0,
                htf_bear_div=False, htf_bull_div=False)


def test_anti_wall_long_below_resistance_dampened() -> None:
    # Band = 0.35 * 4 = 1.4 -> [108.6, 110]
    assert compute_mtf_alignment_multiplier(1, 109.0, **_NEUTRAL) == pytest.approx(0.60)
    assert compute_mtf_alignment_multiplier(1, 110.0, **_NEUTRAL) == pytest.approx(0.60)
    assert compute_mtf_alignment_multiplier(1, 108.0, **_NEUTRAL) == pytest.approx(1.0)
    assert compute_mtf_alignment_multiplier(1, 111.0, **_NEUTRAL) == pytest.approx(1.0)  # clean breakout above wall
    # Shorts are not affected by resistance wall
    assert compute_mtf_alignment_multiplier(-1, 109.0, **_NEUTRAL) == pytest.approx(1.0)


def test_anti_wall_short_above_support_dampened() -> None:
    assert compute_mtf_alignment_multiplier(-1, 91.0, **_NEUTRAL) == pytest.approx(0.60)
    assert compute_mtf_alignment_multiplier(-1, 90.0, **_NEUTRAL) == pytest.approx(0.60)
    assert compute_mtf_alignment_multiplier(-1, 92.0, **_NEUTRAL) == pytest.approx(1.0)
    assert compute_mtf_alignment_multiplier(-1, 89.0, **_NEUTRAL) == pytest.approx(1.0)
    assert compute_mtf_alignment_multiplier(1, 91.0, **_NEUTRAL) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 3. Counter-trend and RSI extreme / divergence dampening
# ---------------------------------------------------------------------------

def test_counter_and_aligned_trend_multipliers() -> None:
    bull = {**_NEUTRAL, "htf_trend_dir": 1}
    bear = {**_NEUTRAL, "htf_trend_dir": -1}
    assert compute_mtf_alignment_multiplier(1, 100.0, **bull) == pytest.approx(1.10)
    assert compute_mtf_alignment_multiplier(-1, 100.0, **bull) == pytest.approx(0.50)
    assert compute_mtf_alignment_multiplier(-1, 100.0, **bear) == pytest.approx(1.10)
    assert compute_mtf_alignment_multiplier(1, 100.0, **bear) == pytest.approx(0.50)


def test_rsi_extreme_and_divergence_dampening() -> None:
    assert compute_mtf_alignment_multiplier(1, 100.0, **{**_NEUTRAL, "htf_rsi": 82.0}) == pytest.approx(0.60)
    assert compute_mtf_alignment_multiplier(1, 100.0, **{**_NEUTRAL, "htf_bear_div": True}) == pytest.approx(0.60)
    assert compute_mtf_alignment_multiplier(-1, 100.0, **{**_NEUTRAL, "htf_rsi": 18.0}) == pytest.approx(0.60)
    assert compute_mtf_alignment_multiplier(-1, 100.0, **{**_NEUTRAL, "htf_bull_div": True}) == pytest.approx(0.60)
    # Overheat does not dampen shorts, oversold does not dampen longs
    assert compute_mtf_alignment_multiplier(-1, 100.0, **{**_NEUTRAL, "htf_rsi": 82.0}) == pytest.approx(1.0)
    assert compute_mtf_alignment_multiplier(1, 100.0, **{**_NEUTRAL, "htf_rsi": 18.0}) == pytest.approx(1.0)
    # Stacked: counter-trend long into resistance while overheated
    stacked = {**_NEUTRAL, "htf_trend_dir": -1, "htf_rsi": 85.0}
    assert compute_mtf_alignment_multiplier(1, 109.5, **stacked) == pytest.approx(0.50 * 0.60 * 0.60)


def test_causal_divergence_flags_present_and_boolean() -> None:
    df = _make_ohlcv(8000, "15min", vol=0.005, seed=21)
    feats = build_causal_htf_features(df, "1h")
    assert feats["htf_bear_div"].dtype == bool and feats["htf_bull_div"].dtype == bool
    assert feats["htf_bear_div"].any() or feats["htf_bull_div"].any()
    assert not (feats["htf_bear_div"] & ~feats["htf_ready"]).any()


# ---------------------------------------------------------------------------
# 4. Short-history / degenerate graceful fallback
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [
    dict(htf_atr=0.0), dict(htf_atr=float("nan")), dict(htf_atr=-1.0), dict(htf_atr=float("inf")),
])
def test_multiplier_fallback_on_insufficient_warmup(bad) -> None:
    kw = {**_NEUTRAL, "htf_trend_dir": -1, "htf_rsi": 90.0, **bad}
    assert compute_mtf_alignment_multiplier(1, 109.0, **kw) == 1.0
    assert compute_mtf_alignment_multiplier(0, 100.0, **_NEUTRAL) == 1.0
    assert compute_mtf_alignment_multiplier(1, float("nan"), **_NEUTRAL) == 1.0


def test_short_history_features_neutral_no_nan_inf() -> None:
    df = _make_ohlcv(40, "15min")
    feats = build_causal_htf_features(df, "4h")
    assert not feats["htf_ready"].any()
    assert (feats["htf_trend_dir"] == 0).all()
    assert np.all(feats["htf_rsi"].to_numpy() == 50.0)
    assert not feats["htf_bear_div"].any() and not feats["htf_bull_div"].any()
    # Empty and timestamp-less frames fall back gracefully
    assert len(build_causal_htf_features(df.iloc[0:0], "1D")) == 0
    no_ts = df.reset_index(drop=True)
    assert not build_causal_htf_features(no_ts, "1D")["htf_ready"].any()


def test_short_history_strategies_neutral_multiplier() -> None:
    d_short = _make_ohlcv(40, "4h", vol=0.02)
    d_out = DonchianTrend4hStrategy().generate_signals(d_short)
    assert np.all(d_out["mtf_align_mult"].to_numpy() == 1.0)
    assert np.all(np.isfinite(d_out["signal"].to_numpy()))
    d_mid = _make_ohlcv(120, "4h", vol=0.02)  # past strategy warmup but < 30 completed days
    d_mid_out = DonchianTrend4hStrategy().generate_signals(d_mid)
    assert np.all(d_mid_out["mtf_align_mult"].to_numpy() == 1.0)
    assert np.all(np.isfinite(d_mid_out["signal"].to_numpy()))

    f_tiny = _make_ohlcv(20, "3min")
    f_out = FibCondProbKLineStrategy(timeframe="3m").generate_signals(f_tiny)
    assert np.all(f_out["mtf_align_mult"].to_numpy() == 1.0)
    f_short = _make_ohlcv(400, "3min", vol=0.003)  # < 30 completed 1h / 4h bars
    f_out2 = FibCondProbKLineStrategy(timeframe="3m").generate_signals(f_short)
    assert np.all(f_out2["mtf_align_mult"].to_numpy() == 1.0)
    for col in ("signal", "ambush_size"):
        assert np.all(np.isfinite(f_out2[col].to_numpy()))


def test_normalize_rule_aliases() -> None:
    assert normalize_htf_rule("1d") == "1D"
    assert normalize_htf_rule("1D") == "1D"
    assert normalize_htf_rule("4H") == "4h"
    assert normalize_htf_rule("1h") == "1h"
    assert normalize_htf_rule("15m") == "15min"
    with pytest.raises(ValueError):
        normalize_htf_rule("abc1")
    assert math.isfinite(1.0)
