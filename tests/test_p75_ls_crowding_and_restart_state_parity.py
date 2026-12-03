"""P75 regression tests: TOP_LS_ZSCORE contrarian crowding scaler, 5m derivatives backtest enrichment, and full restart state persistence."""

from __future__ import annotations

import pathlib
from types import SimpleNamespace

import numpy as np
import pandas as pd

from crypto_trading.strategies.fib_condprob_kline_strategy import FibCondProbKLineStrategy
from scripts.headless_crypto_bot import build_pnl_snapshot, restore_paper_state_from_heartbeat


def _make_ohlcv_with_ls(n: int = 200, *, ls_z: np.ndarray | None = None, seed: int = 29) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-12-01 00:00:00+00:00", periods=n, freq="5min")
    steps = 0.0005 + rng.normal(0.0, 0.0030, size=n)
    close = 100.0 * np.exp(np.cumsum(steps))
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.001, 0.003, size=n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.001, 0.003, size=n))
    vol = rng.uniform(600.0, 1800.0, size=n)
    data = {
        "Open": open_,
        "High": high,
        "Low": low,
        "Close": close,
        "Volume": vol,
        "TakerBuyBaseVol": vol * rng.uniform(0.35, 0.70, size=n),
    }
    if ls_z is not None:
        data["TOP_LS_ZSCORE"] = ls_z
    return pd.DataFrame(data, index=idx)


def test_p75_ls_crowding_scaler_causal_and_behaves_correctly():
    n = 220
    ls_z = np.sin(np.linspace(0, 10, n)) * 2.5
    df = _make_ohlcv_with_ls(n, ls_z=ls_z)
    strat = FibCondProbKLineStrategy(timeframe="5m", maker_mode=True)

    assert abs(strat._ls_crowd_multiplier(1, 2.0) - 0.75) < 1e-12
    assert abs(strat._ls_crowd_multiplier(1, -2.0) - 1.15) < 1e-12
    assert abs(strat._ls_crowd_multiplier(-1, -2.0) - 0.75) < 1e-12
    assert abs(strat._ls_crowd_multiplier(-1, 2.0) - 1.15) < 1e-12
    assert abs(strat._ls_crowd_multiplier(1, 0.5) - 1.0) < 1e-12

    full_out = strat.generate_signals(df)
    assert "ls_crowd_mult" in full_out.columns
    for cut in (110, 160, 190):
        pref_out = strat.generate_signals(df.iloc[:cut])
        np.testing.assert_allclose(pref_out["ls_crowd_mult"].to_numpy(), full_out["ls_crowd_mult"].iloc[:cut].to_numpy(), atol=1e-12)
        np.testing.assert_allclose(pref_out["signal"].to_numpy(), full_out["signal"].iloc[:cut].to_numpy(), atol=1e-12)
        np.testing.assert_array_equal(pref_out["ambush_dir"].to_numpy(), full_out["ambush_dir"].iloc[:cut].to_numpy())

    # Without TOP_LS_ZSCORE column, ls_crowd_mult cleanly defaults to 1.0
    df_no_ls = _make_ohlcv_with_ls(120, ls_z=None)
    out_no_ls = strat.generate_signals(df_no_ls)
    assert np.allclose(out_no_ls["ls_crowd_mult"].to_numpy(), 1.0)


def test_p75_heartbeat_snapshot_and_restore_preserves_full_execution_state(tmp_path: pathlib.Path):
    bot_btc = SimpleNamespace(
        symbol="BTC/USDT",
        position_side="LONG",
        position=0.15,
        entry_price=60000.0,
        last_price=60400.0,
        balance_usdt=9980.0,
        active_stop_loss=60036.0,
        active_take_profit=61200.0,
        entry_fee_usdt=1.80,
        partial_tp_taken=True,
        pyramided=True,
        _bars_held=17,
        _post_exit_cooldown=0,
        _locked_dir_until_reset=0,
        strategy=FibCondProbKLineStrategy(timeframe="5m"),
        get_equity=lambda px: 9980.0 + (px - 60000.0) * 0.15,
    )
    bot_sol = SimpleNamespace(
        symbol="SOL/USDT",
        position_side="FLAT",
        position=0.0,
        entry_price=0.0,
        last_price=72.5,
        balance_usdt=9939.3,
        active_stop_loss=0.0,
        active_take_profit=0.0,
        entry_fee_usdt=0.0,
        partial_tp_taken=False,
        pyramided=False,
        _bars_held=0,
        _post_exit_cooldown=11,
        _locked_dir_until_reset=-1,
        strategy=FibCondProbKLineStrategy(timeframe="3m"),
        get_equity=lambda px: 9939.3,
    )
    mgr_src = SimpleNamespace(
        bots={"BTC/USDT": bot_btc, "SOL/USDT": bot_sol},
        status_summary=lambda: [
            {"symbol": "BTC/USDT", "balance_usdt": 9980.0, "position": 0.15, "entry_price": 60000.0, "position_side": "LONG", "equity_usdt": 10040.0},
            {"symbol": "SOL/USDT", "balance_usdt": 9939.3, "position": 0.0, "entry_price": 0.0, "position_side": "FLAT", "equity_usdt": 9939.3},
        ],
    )
    snap = build_pnl_snapshot(mgr_src, initial_total_equity=10000.0, cycle=42, trading_mode="TradingMode.LOCAL_PAPER")
    hb_path = tmp_path / "hb.json"
    import json
    hb_path.write_text(json.dumps(snap), encoding="utf-8")

    fresh_btc = SimpleNamespace(balance_usdt=10000.0, position_side="FLAT", position=0.0, entry_price=0.0, active_stop_loss=0.0, active_take_profit=0.0, entry_fee_usdt=0.0, partial_tp_taken=False, pyramided=False, _bars_held=0, _post_exit_cooldown=0, _locked_dir_until_reset=0)
    fresh_sol = SimpleNamespace(balance_usdt=10000.0, position_side="FLAT", position=0.0, entry_price=0.0, active_stop_loss=0.0, active_take_profit=0.0, entry_fee_usdt=0.0, partial_tp_taken=False, pyramided=False, _bars_held=0, _post_exit_cooldown=0, _locked_dir_until_reset=0)
    mgr_dst = SimpleNamespace(bots={"BTC/USDT": fresh_btc, "SOL/USDT": fresh_sol})

    restored_eq = restore_paper_state_from_heartbeat(mgr_dst, hb_path, "TradingMode.LOCAL_PAPER")
    assert restored_eq == 10000.0
    assert fresh_btc.position_side == "LONG"
    assert fresh_btc.pyramided is True
    assert fresh_btc._bars_held == 17
    assert fresh_btc._post_exit_cooldown == 0
    assert fresh_sol.position_side == "FLAT"
    assert fresh_sol.pyramided is False
    assert fresh_sol._post_exit_cooldown == 11
    assert fresh_sol._locked_dir_until_reset == -1


def test_p75_walkforward_5m_enriches_with_derivatives():
    src = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "backtest_crypto_usdt_walkforward.py"
    text = src.read_text(encoding="utf-8")
    assert 'fetch_binance_usdt_klines(sym, "5m"' in text
    idx = text.index('fetch_binance_usdt_klines(sym, "5m"')
    snippet = text[max(0, idx - 120) : idx + 200]
    assert "enrich_ohlcv_with_derivatives(" in snippet
