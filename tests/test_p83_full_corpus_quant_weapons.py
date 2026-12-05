"""P83 Full-Corpus Quant Weapons Verification Suite (100% offline/mocked, zero live auth/network calls)."""
from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _make_breakout_4h_df(
    n: int = 90,
    *,
    start_ts: str = "2026-11-16 00:00:00",  # Monday UTC -> final bar ~Monday/Tuesday
    weekend_last: bool = False,
    choppy_tail: bool = False,
) -> pd.DataFrame:
    if weekend_last:
        # Make final index Saturday 12:00 UTC
        end_dt = pd.Timestamp("2026-12-05 12:00:00", tz="UTC")
    else:
        # Make final index Wednesday 12:00 UTC (outside Friday expiry & weekend)
        end_dt = pd.Timestamp("2026-12-02 12:00:00", tz="UTC")
    idx = pd.date_range(end=end_dt, periods=n, freq="4h")
    base = np.linspace(100.0, 125.0, n)
    if choppy_tail:
        # Alternating sharp reversals in last 60 bars while still breaking slightly higher on final bar
        wobble = np.array([((-1) ** i) * 3.5 for i in range(n)])
        wobble[-1] = 8.0
        close = base + wobble
    else:
        close = base.copy()
        close[-1] = base[-2] + 6.0  # Strong breakout above shifted Donchian(30)
    open_px = np.roll(close, 1)
    open_px[0] = close[0]
    high = np.maximum(open_px, close) * 1.006
    low = np.minimum(open_px, close) * 0.994
    vol = np.full(n, 1000.0)
    tbv = np.full(n, 750.0)  # Default positive taker imbalance (+0.5)
    return pd.DataFrame(
        {
            "Open": open_px,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": vol,
            "taker_buy_base_volume": tbv,
            "OI_QUADRANT": ["FRESH_LONG"] * n,
            "FUNDING_RATE_8H": [0.0001] * n,
        },
        index=idx,
    )


def test_p83_donchian_4h_gk_vol_taker_imbalance_hurst_cusum_and_weekend_throttle():
    from crypto_trading.strategies.donchian_trend_4h_strategy import DonchianTrend4hStrategy

    strat = DonchianTrend4hStrategy()

    # 1. Baseline weekday positive taker imbalance breakout
    df_base = _make_breakout_4h_df(weekend_last=False)
    out_base = strat.generate_signals(df_base, dvol_zscore=0.0)
    for col in ("gk_ann_vol", "taker_imbalance", "hurst_exp", "cusum_score", "is_utc_weekend"):
        assert col in out_base.columns
    assert float(out_base["gk_ann_vol"].iloc[-1]) > 0.0
    assert float(out_base["taker_imbalance"].iloc[-1]) > 0.4
    assert bool(out_base["is_utc_weekend"].iloc[-1]) is False
    sig_base = float(out_base["signal"].iloc[-1])
    assert sig_base > 0.0

    # 2. Opposing taker flow (net seller imbalance on LONG breakout) halves signal
    df_opp = df_base.copy()
    df_opp["taker_buy_base_volume"] = 200.0  # 2*(0.2) - 1 = -0.6
    out_opp = strat.generate_signals(df_opp, dvol_zscore=0.0)
    sig_opp = float(out_opp["signal"].iloc[-1])
    assert 0.0 < sig_opp <= sig_base * 0.85  # Scaled down under P103 sqrt(raw_pen * meta_probs) attenuation

    # 3. Extreme Deribit DVOL spike (dvol_zscore=2.5 > 2.0) halves breakout signal
    out_dvol = strat.generate_signals(df_base, dvol_zscore=2.5)
    assert abs(float(out_dvol["signal"].iloc[-1]) - sig_base * (0.5 ** 0.5)) < 1e-6

    # 4. UTC Weekend without taker+FRESH confirmation throttles size; confirmed (FRESH_LONG + taker_imbalance > 0) keeps full size
    df_wknd_conf = _make_breakout_4h_df(weekend_last=True)
    out_wknd_conf = strat.generate_signals(df_wknd_conf, dvol_zscore=0.0)
    assert bool(out_wknd_conf["is_utc_weekend"].iloc[-1]) is True
    assert abs(float(out_wknd_conf["signal"].iloc[-1]) - sig_base) < 1e-6

    df_wknd_unconf = df_wknd_conf.copy()
    df_wknd_unconf["OI_QUADRANT"] = "NEUTRAL"  # Lacks FRESH_LONG confirmation
    out_wknd = strat.generate_signals(df_wknd_unconf, dvol_zscore=0.0)
    assert 0.0 < float(out_wknd["signal"].iloc[-1]) <= sig_base * 0.80

    # 5. Choppy mean-reverting Hurst < 0.46 detection
    df_chop = _make_breakout_4h_df(choppy_tail=True)
    out_chop = strat.generate_signals(df_chop, dvol_zscore=0.0)
    assert float(out_chop["hurst_exp"].iloc[-1]) < 0.46
    assert float(out_chop["cusum_score"].max()) > 0.5


def test_p83_deribit_dvol_loader_expiry_window_and_offline_fallback():
    from crypto_trading.deribit_vol_loader import (
        _DVOL_CACHE,
        fetch_deribit_dvol_snapshot,
        is_friday_expiry_gamma_window,
    )

    # Friday 08:00 UTC ±2h -> True (2026-12-04 is Friday!)
    assert is_friday_expiry_gamma_window(datetime(2026, 12, 4, 7, 30, tzinfo=timezone.utc)) is True
    assert is_friday_expiry_gamma_window(datetime(2026, 12, 4, 9, 30, tzinfo=timezone.utc)) is True
    assert is_friday_expiry_gamma_window(datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)) is False
    # Wednesday 08:00 UTC -> False
    assert is_friday_expiry_gamma_window(datetime(2026, 12, 2, 8, 0, tzinfo=timezone.utc)) is False

    _DVOL_CACHE.clear()
    snap = fetch_deribit_dvol_snapshot(
        "BTC",
        allow_network=False,
        now=datetime(2026, 12, 4, 8, 15, tzinfo=timezone.utc),
    )
    assert snap["offline_fallback"] is True
    assert snap["dvol_zscore"] == 0.0
    assert snap["expiry_gamma_window"] is True
    assert snap["throttle_multiplier"] == 0.5


def test_p83_portfolio_conformal_var_hrp_and_nested_oos_gate():
    from portfolio.risk_allocator import (
        PortfolioRiskAllocator,
        apply_correlation_discount,
        compute_conformal_var_leverage_cap,
    )
    from scripts.backtest_crypto_usdt_walkforward import (
        WalkForwardMetrics,
        evaluate_double_oos_nested_gate,
    )

    calm_rets = [0.005, 0.004, -0.003, 0.006, 0.002, -0.004, 0.005, 0.003] * 4
    storm_rets = calm_rets[:12] + [-0.06, -0.075, -0.055, -0.08, 0.02, -0.065]
    cvar_calm = compute_conformal_var_leverage_cap(calm_rets)
    cvar_storm = compute_conformal_var_leverage_cap(storm_rets)
    assert cvar_calm["leverage_cap"] > cvar_storm["leverage_cap"]
    assert cvar_storm["conformal_var_pct"] >= 0.05

    corr_mat = {
        "ETH/USDT": {"SOL/USDT": 0.85, "AVAX/USDT": 0.80},
        "SOL/USDT": {"ETH/USDT": 0.85},
    }
    disc = apply_correlation_discount(
        "ETH/USDT",
        requested_notional=1000.0,
        active_positions={"SOL/USDT": 1000.0, "AVAX/USDT": 500.0},
        corr_matrix=corr_mat,
        corr_threshold=0.75,
    )
    expected_factor = 1.0 / (1.0 + 0.85 + 0.80)
    assert abs(disc["discount_factor"] - round(expected_factor, 4)) < 1e-4
    assert disc["adjusted_notional"] < 400.0

    alloc = PortfolioRiskAllocator(total_equity_usdt=10000.0, max_single_symbol_pct=0.50)
    dec = alloc.evaluate_allocation(
        "ETH/USDT",
        2000.0,
        {"SOL/USDT": 1000.0},
        corr_matrix=corr_mat,
        returns_series=storm_rets,
    )
    assert dec.allowed is True
    assert dec.approved_notional_usdt < 1200.0

    # Double-OOS Nested Walk-Forward Gate: PROMOTE stable vs REJECT_OVERFIT degraded
    inner_ok = WalkForwardMetrics("test", "ETHUSDT", "4h", "MAKER", 2.0, 500, 30, 55.0, 12.0, 14.0, 2.0, 0.0, 1.8, 2.5, 6.0, 3.0, True, [])
    outer_ok = WalkForwardMetrics("test", "ETHUSDT", "4h", "MAKER", 2.0, 500, 25, 52.0, 9.0, 11.0, 2.0, 0.0, 1.6, 2.0, 7.0, 2.0, True, [])
    outer_overfit = WalkForwardMetrics("test", "ETHUSDT", "4h", "MAKER", 2.0, 500, 20, 40.0, 1.0, 3.0, 2.0, 0.0, 1.1, 0.8, 12.0, 2.0, False, ["sharpe<1.0"])
    assert evaluate_double_oos_nested_gate(inner_ok, outer_ok)["verdict"] == "PROMOTE"
    assert evaluate_double_oos_nested_gate(inner_ok, outer_overfit)["verdict"] == "REJECT_OVERFIT"


def test_p83_brain_v154_6_new_global_families_pass_consultant_lint():
    from worldquant_brain.alpha_template_expander import _TEMPLATE_FAMILIES
    from worldquant_brain.fastexpr_linter import lint_fastexpr
    from worldquant_brain.kb_v154_alpha_seeds import V154_KB_SURVEY_ALPHA_SEEDS

    expected_families = (
        "LOTTERY_MAX_EFFECT",
        "IDIOSYNCRATIC_VOL_IVOL",
        "AMIHUD_ILLIQUIDITY",
        "HIGHER_MOMENTS_SKEWNESS",
        "ACCRUALS_X_REVISION",
        "VECTOR_BACKFILL_COVERAGE",
    )
    for fam in expected_families:
        assert fam in _TEMPLATE_FAMILIES
        for builder in _TEMPLATE_FAMILIES[fam]:
            name, expr = builder()
            res = lint_fastexpr(expr, consultant_mode=True)
            assert res["ok"] is True, f"{name} failed lint: {res}"

    p83_seeds = [s for s in V154_KB_SURVEY_ALPHA_SEEDS if s.get("p83_family")]
    assert len(p83_seeds) == 6
    for seed in p83_seeds:
        assert len(seed["regions"]) == 11
        res = lint_fastexpr(seed["expression"], settings={"neutralization": seed.get("neutralization")}, consultant_mode=True)
        assert res["ok"] is True, f"{seed['name']} failed lint: {res}"


def test_p83_orthogonal_reserve_clustering_deduplicates_by_value_factor_x_dsr():
    from worldquant_brain.alpha_miner import extract_expression_skeleton
    from worldquant_brain.consultant_rules import cluster_orthogonal_reserve_alphas

    records = [
        {
            "alpha_id": "A1_BEST",
            "region": "USA",
            "dataset_id": "fundamental6",
            "expression": "group_rank(ts_backfill(cashflow_op / cap, 60), subindustry)",
            "sharpe": 2.4,
            "fitness": 1.8,
            "turnover": 0.15,
            "margin": 0.0012,
            "dsr": 0.95,
        },
        {
            "alpha_id": "A2_SECOND",
            "region": "USA",
            "dataset_id": "fundamental6",
            "expression": "group_rank(ts_backfill(cashflow_op / cap, 40), subindustry)",
            "sharpe": 2.1,
            "fitness": 1.5,
            "turnover": 0.16,
            "margin": 0.0011,
            "dsr": 0.80,
        },
        {
            "alpha_id": "A3_DUP_DROPPED",
            "region": "USA",
            "dataset_id": "fundamental6",
            "expression": "group_rank(ts_backfill(cashflow_op / cap, 20), subindustry)",
            "sharpe": 1.7,
            "fitness": 1.1,
            "turnover": 0.18,
            "margin": 0.0009,
            "dsr": 0.50,
        },
        {
            "alpha_id": "B1_ORTHO_OPT",
            "region": "EUR",
            "dataset_id": "pv1",
            "expression": "-rank(ts_max(returns, 20))",
            "sharpe": 1.9,
            "fitness": 1.3,
            "turnover": 0.22,
            "margin": 0.0008,
            "dsr": 0.88,
        },
    ]

    res = cluster_orthogonal_reserve_alphas(
        records,
        max_per_cluster=2,
        jaccard_threshold=0.55,
        skeleton_fn=extract_expression_skeleton,
    )
    assert res["input_count"] == 4
    assert res["orthogonal_cluster_count"] == 2
    assert res["selected_count"] == 3
    selected_ids = {r["alpha_id"] for r in res["selected"]}
    assert selected_ids == {"A1_BEST", "A2_SECOND", "B1_ORTHO_OPT"}
    assert "A3_DUP_DROPPED" not in selected_ids
    for r in res["selected"]:
        assert r["orthogonal_cluster_id"].startswith("ORTHO_")
