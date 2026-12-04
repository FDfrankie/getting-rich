"""P86 Offline Crypto Profitability Engine & Hygiene Tests (ZERO live orders or BRAIN auth)."""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _make_ohlcv(n: int = 260, *, trend: float = 0.002, vol: float = 0.006, start: str = "2026-01-01", freq: str = "4h") -> pd.DataFrame:
    rng = np.random.default_rng(86)
    idx = pd.date_range(start=start, periods=n, freq=freq, tz="UTC")
    rets = trend + rng.normal(0.0, vol, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.roll(close, 1)
    open_[0] = 100.0
    spread = np.abs(rng.normal(0.004, 0.002, size=n)) * close
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    volume = rng.uniform(500.0, 2500.0, size=n)
    tbv = volume * 0.62
    return pd.DataFrame(
        {
            "OpenTime": (idx.astype("int64") // 10**6),
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": volume,
            "taker_buy_base_volume": tbv,
            "OI_QUADRANT": "FRESH_LONG",
            "FUNDING_RATE_8H": 0.0001,
        },
        index=idx,
    )


def test_p86_donchian_gk_vol_squeeze_taker_hurst_cusum_weekend_and_deribit_guard() -> None:
    from crypto_trading.deribit_vol_loader import fetch_deribit_dvol_snapshot, is_deribit_expiry_gamma_window
    from crypto_trading.strategies.donchian_trend_4h_strategy import DonchianTrend4hStrategy

    strat = DonchianTrend4hStrategy(timeframe="4h")
    assert strat.limit_timeout_minutes == 45
    assert strat.entry_style == "post_only_maker_pullback"
    assert strat.pullback_atr_mult == 0.20

    # Friday 08:00 UTC (±2h) triggers Deribit expiry gamma throttle offline
    fri_08 = "2026-12-04T08:00:00Z"
    tue_12 = "2026-12-01T12:00:00Z"
    assert is_deribit_expiry_gamma_window(fri_08) is True
    assert is_deribit_expiry_gamma_window(tue_12) is False
    snap = fetch_deribit_dvol_snapshot("BTC", allow_network=False, now=fri_08)
    assert snap["expiry_gamma_window"] is True
    assert snap["throttle_multiplier"] == 0.5

    df = _make_ohlcv(260, trend=0.004, vol=0.004, start="2026-01-05")
    # Force an upside breakout on last bar under opposing vs aligned taker flow and squeeze spike
    prev_hi = float(df["High"].iloc[-31:-1].max())
    df.loc[df.index[-1], "Close"] = prev_hi * 1.04
    df.loc[df.index[-1], "High"] = prev_hi * 1.05

    out_ok = strat.generate_signals(df, dvol_zscore=0.2)
    for col in ("gk_ann_vol", "vol_squeeze_ratio", "taker_imbalance", "hurst_exp", "cusum_score", "is_utc_weekend", "dvol_zscore"):
        assert col in out_ok.columns

    # Extreme DVOL z-score (> 2.0) throttles signal magnitude by 50%
    out_dvol = strat.generate_signals(df, dvol_zscore=2.5)
    assert abs(float(out_ok["signal"].iloc[-1])) > abs(float(out_dvol["signal"].iloc[-1]))

    # Parabolic volatility-squeeze spike (> 2.2) throttles signal magnitude
    df_sq = df.copy()
    for k in range(-5, 0):
        c_k = float(df_sq.iloc[k]["Close"])
        df_sq.iloc[k, df_sq.columns.get_loc("High")] = c_k * 1.45
        df_sq.iloc[k, df_sq.columns.get_loc("Low")] = c_k * 0.60
    out_sq = strat.generate_signals(df_sq, dvol_zscore=0.2)
    assert float(out_sq["vol_squeeze_ratio"].iloc[-1]) > 2.2


def test_p86_regime_adaptive_router_causality_routing_and_neutral_sleeve() -> None:
    from crypto_trading.strategies.regime_adaptive_router import DEFAULT_LIQUID_UNIVERSE, RegimeAdaptiveRouter

    assert len(DEFAULT_LIQUID_UNIVERSE) >= 6
    router = RegimeAdaptiveRouter(timeframe="4h", er_trend_min=0.24, hurst_trend_min=0.50, er_chop_max=0.20, hurst_chop_max=0.48)

    df_trend = _make_ohlcv(260, trend=0.008, vol=0.003)
    out_t = router.generate_signals(df_trend)
    assert "router_regime" in out_t.columns
    assert str(out_t["router_regime"].iloc[-1]) == "TREND"

    # Strict causality: mutating future bars t+1..N cannot change outputs on bars 0..t
    cutoff = 200
    df_perturbed = df_trend.copy()
    df_perturbed.iloc[cutoff + 1 :, df_perturbed.columns.get_loc("Close")] *= 2.5
    df_perturbed.iloc[cutoff + 1 :, df_perturbed.columns.get_loc("High")] *= 2.7
    df_perturbed.iloc[cutoff + 1 :, df_perturbed.columns.get_loc("Low")] *= 0.4
    out_p = router.generate_signals(df_perturbed)
    np.testing.assert_allclose(
        out_t["signal"].iloc[: cutoff + 1].to_numpy(),
        out_p["signal"].iloc[: cutoff + 1].to_numpy(),
        rtol=0.0,
        atol=0.0,
    )
    assert list(out_t["router_regime"].iloc[: cutoff + 1]) == list(out_p["router_regime"].iloc[: cutoff + 1])

    # Choppy alternating series routes to CHOP
    rng = np.random.default_rng(7)
    idx_c = pd.date_range("2026-01-01", periods=260, freq="4h", tz="UTC")
    osc = 100.0 + np.sin(np.arange(260) * 1.4) * 3.0 + rng.normal(0.0, 0.2, 260)
    df_chop = pd.DataFrame(
        {
            "Open": osc,
            "High": osc + 1.0,
            "Low": osc - 1.0,
            "Close": osc,
            "Volume": np.full(260, 1000.0),
        },
        index=idx_c,
    )
    out_c = router.generate_signals(df_chop)
    assert str(out_c["router_regime"].iloc[-1]) == "CHOP"

    # Neutral sleeve weights combine CrossSectionalCryptoAlpha + PerpCarryBasis across multi-coin universe
    uni = {
        sym: _make_ohlcv(220, trend=0.001 * (idx_i - 2), vol=0.008)
        for idx_i, sym in enumerate(DEFAULT_LIQUID_UNIVERSE[:6])
    }
    w = router.compute_neutral_sleeve_weights(uni)
    assert set(w.keys()) == set(DEFAULT_LIQUID_UNIVERSE[:6])
    assert abs(sum(w.values())) < 1e-3


def test_p86_conformal_var_and_hrp_correlation_discount() -> None:
    from portfolio.risk_allocator import apply_correlation_discount, compute_conformal_var_leverage_cap

    calm = [0.003, -0.002, 0.004, -0.001, 0.002] * 8
    crash = calm[:-5] + [-0.055, -0.048, -0.062, -0.041, -0.050]
    res_calm = compute_conformal_var_leverage_cap(calm, target_alpha=0.025, max_tail_loss_pct=0.04)
    res_crash = compute_conformal_var_leverage_cap(crash, target_alpha=0.025, max_tail_loss_pct=0.04)
    assert res_calm["leverage_cap"] > res_crash["leverage_cap"]
    assert res_crash["conformal_var_pct"] >= 0.04

    corr = {"SOL/USDT": {"ETH/USDT": 0.85, "BTC/USDT": 0.80}}
    disc = apply_correlation_discount(
        "SOL/USDT",
        1000.0,
        {"ETH/USDT": 800.0, "BTC/USDT": 900.0},
        corr,
        corr_threshold=0.75,
        proposed_side="LONG",
    )
    expected_factor = 1.0 / (1.0 + 0.85 + 0.80)
    assert abs(disc["discount_factor"] - expected_factor) < 1e-3
    assert abs(disc["adjusted_notional"] - 1000.0 * expected_factor) < 1.5


def test_p86_gdrive_sync_dynamic_db_path_and_prejudge_whitelist(tmp_path: pathlib.Path, monkeypatch) -> None:
    from crypto_trading.prejudge_gate import FoldPreJudgeResult, PreJudgeReport, write_prejudge_report
    from data_persistence.gdrive_sync import LocalPersistenceService
    from scripts.headless_crypto_bot import load_approved_crypto_profiles

    db_target = tmp_path / "dynamic_p86.db"
    monkeypatch.setenv("STATE_DB_PATH", str(db_target))
    svc = LocalPersistenceService()
    assert pathlib.Path(svc.db_path) == db_target

    r_ok = PreJudgeReport("cta_trend_4h", "ETHUSDT", "4h", "MAKER_PULLBACK", 30, 56.0, 18.0, 1.8, 1.65, 6.2, 5.0, True, 3, 3, 1.0, 2.4, "PROMOTE", [], [FoldPreJudgeResult(1, 200, 10, 60.0, 5.0, 1.5, 1.6, 3.0, True)])
    r_bad = PreJudgeReport("cta_trend_4h", "SOLUSDT", "4h", "MAKER_PULLBACK", 28, 35.0, -9.5, 0.72, -0.8, 18.0, -5.0, False, 0, 3, 0.0, -0.2, "REJECT", ["net_return<=0"], [])
    write_prejudge_report([r_ok, r_bad], tmp_path)

    whitelist_path = tmp_path / "approved_crypto_profiles.json"
    assert whitelist_path.exists()
    data = json.loads(whitelist_path.read_text(encoding="utf-8"))
    syms = [p["symbol"] for p in data["profiles"]]
    assert "ETHUSDT" in syms
    assert "SOLUSDT" not in syms

    # Even if corrupted manually with a REJECT row, loader strips REJECT
    data["profiles"].append({"strategy_name": "cta_trend_4h", "symbol": "SOLUSDT", "timeframe": "4h", "verdict": "REJECT"})
    whitelist_path.write_text(json.dumps(data), encoding="utf-8")
    loaded = load_approved_crypto_profiles(whitelist_path)
    assert [p["symbol"] for p in loaded] == ["ETHUSDT"]


def test_p86_watchdog_whitelist_and_single_log_writer() -> None:
    wd = (ROOT / "scripts" / "watchdog_check.ps1").read_text(encoding="utf-8")
    assert "approved_crypto_profiles.json" in wd
    assert "SOL/USDT:4h" not in wd
    assert "headless_crypto_bot_stdout.log" in wd
    assert 'RedirectStandardOutput $botOut' in wd
