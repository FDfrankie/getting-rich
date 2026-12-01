"""P66 tests: BRAIN-style causal alpha score in FibCondProbKLineStrategy & Multi-Fold Pre-Judgment Gate."""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

from crypto_trading.prejudge_gate import build_strategy_for_profile, prejudge_strategy, write_prejudge_report
from crypto_trading.strategies.fib_condprob_kline_strategy import FibCondProbKLineStrategy


def _make_ohlcv(n: int = 900, *, trend_bias: float = 0.00018, seed: int = 42, choppy: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-11-01 00:00:00+00:00", periods=n, freq="3min")
    if choppy:
        rets = rng.normal(-0.0002, 0.006, size=n)
    else:
        wave = 0.0012 * np.sin(np.arange(n) / 14.0)
        rets = trend_bias + wave + rng.normal(0.0, 0.0014, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.concatenate(([close[0]], close[:-1]))
    spread = np.abs(rng.normal(0.0012, 0.0004, size=n)) * close
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    volume = rng.uniform(50.0, 300.0, size=n)
    return pd.DataFrame(
        {
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": volume,
        },
        index=idx,
    )


def test_brain_alpha_score_is_strictly_causal_and_bounded():
    df = _make_ohlcv(500, seed=7)
    btc = _make_ohlcv(500, trend_bias=0.0001, seed=11)
    strat = FibCondProbKLineStrategy(timeframe="3m")

    full = strat.generate_signals(df, btc_df=btc)
    assert "brain_alpha_score" in full.columns
    assert full["brain_alpha_score"].between(-1.0, 1.0).all()

    cutoff = 350
    sub_df = df.iloc[:cutoff].copy()
    sub_btc = btc.iloc[:cutoff].copy()
    sub = strat.generate_signals(sub_df, btc_df=sub_btc)

    assert np.allclose(full["brain_alpha_score"].iloc[:cutoff], sub["brain_alpha_score"], atol=1e-12)
    assert np.allclose(full["signal"].iloc[:cutoff], sub["signal"], atol=1e-12)
    assert np.allclose(full["ambush_limit_price"].iloc[:cutoff], sub["ambush_limit_price"], atol=1e-12)


def test_prejudge_gate_runs_multifold_and_exports_reports(tmp_path: pathlib.Path):
    df_trend = _make_ohlcv(950, trend_bias=0.00025, seed=19)
    df_choppy = _make_ohlcv(950, choppy=True, seed=99)

    rep_good = prejudge_strategy(
        df_trend,
        lambda: build_strategy_for_profile("fib_condprob", timeframe="3m")[0],
        strategy_name="fib_condprob_3m",
        symbol="BTCUSDT",
        timeframe="3m",
        warmup_bars=180,
        n_folds=3,
    )
    rep_bad = prejudge_strategy(
        df_choppy,
        lambda: build_strategy_for_profile("condprob", timeframe="3m", maker_mode=False)[0],
        strategy_name="condprob_taker_3m",
        symbol="TESTUSDT",
        timeframe="3m",
        fee_one_way=0.0005,
        slippage_one_way=0.0001,
        execution_mode="TAKER",
        warmup_bars=180,
        n_folds=3,
    )

    assert rep_good.folds_total == 3
    assert len(rep_good.folds) == 3
    assert rep_good.verdict in ("PROMOTE", "PAPER_ONLY", "REJECT")
    assert isinstance(rep_good.crypto_fitness, float)
    # Taker in choppy regime should be rejected
    assert rep_bad.verdict == "REJECT"

    json_p, md_p = write_prejudge_report([rep_good, rep_bad], tmp_path)
    assert json_p.exists() and md_p.exists()
    md_text = md_p.read_text(encoding="utf-8")
    assert "Crypto Strategy Pre-Judgment Gate Report" in md_text
    assert "condprob_taker_3m" in md_text
