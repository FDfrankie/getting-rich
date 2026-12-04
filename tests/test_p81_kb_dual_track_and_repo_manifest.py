"""P81 Dual-Track KB Integration, Derivatives Alias Normalization, DSR Gate, and PROJECT_MANIFEST tests.

100% offline/mocked; ZERO live /authentication or external exchange network calls.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def _sample_ohlcv(n: int = 160, base_px: float = 100.0, trend: float = 0.002, with_derivs: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rets = trend + rng.normal(0.0, 0.004, size=n)
    closes = base_px * np.cumprod(1.0 + rets)
    highs = closes * 1.004
    lows = closes * 0.996
    opens = closes * (1.0 - 0.001)
    vols = np.full(n, 5000.0)
    open_times = np.arange(1_700_000_000_000, 1_700_000_000_000 + n * 14_400_000, 14_400_000, dtype=np.int64)
    df = pd.DataFrame(
        {
            "OpenTime": open_times,
            "Open": opens,
            "High": highs,
            "Low": lows,
            "Close": closes,
            "Volume": vols,
        }
    )
    if with_derivs:
        df["FUNDING_RATE_8H"] = 0.0001
        df["OPEN_INTEREST"] = 1_000_000.0 * (1.0 + np.linspace(0.0, 0.5, n))
        df["OI_QUADRANT"] = "FRESH_LONG"
        df["TOP_LS_ZSCORE"] = 0.2
    return df


def test_derivative_column_alias_normalization_and_strategy_usage():
    from crypto_trading.derivatives_data_loader import normalize_derivative_columns
    from crypto_trading.strategies.cross_sectional_crypto_alpha import CrossSectionalCryptoAlpha
    from crypto_trading.strategies.perp_carry_basis_strategy import PerpCarryBasisStrategy

    raw_upper = _sample_ohlcv(200, with_derivs=True)
    norm_u = normalize_derivative_columns(raw_upper)
    assert "funding_rate" in norm_u.columns and "FUNDING_RATE_8H" in norm_u.columns
    assert "open_interest" in norm_u.columns and "OPEN_INTEREST" in norm_u.columns
    assert np.allclose(norm_u["funding_rate"], norm_u["FUNDING_RATE_8H"])

    # PerpCarryBasisStrategy must recognize FUNDING_RATE_8H without proxy fallback
    est = PerpCarryBasisStrategy.estimate_funding_and_basis(raw_upper)
    assert bool(est["funding_is_proxy"].iloc[-1]) is False

    # Reverse alias check: lowercase -> uppercase
    raw_lower = _sample_ohlcv(200, with_derivs=False)
    raw_lower["funding_rate"] = 0.0002
    raw_lower["open_interest"] = 2_500_000.0
    norm_l = normalize_derivative_columns(raw_lower)
    assert "FUNDING_RATE_8H" in norm_l.columns and "OPEN_INTEREST" in norm_l.columns

    # CrossSectionalCryptoAlpha handles uppercase-only inputs cleanly via normalization
    panel = {
        "BTC/USDT": _sample_ohlcv(200, base_px=60000.0, trend=0.001, with_derivs=True),
        "ETH/USDT": _sample_ohlcv(200, base_px=3000.0, trend=0.002, with_derivs=True),
        "SOL/USDT": _sample_ohlcv(200, base_px=150.0, trend=-0.001, with_derivs=True),
    }
    weights = CrossSectionalCryptoAlpha().compute_target_weights(panel)
    assert set(weights.keys()) == {"BTC/USDT", "ETH/USDT", "SOL/USDT"}


def test_donchian_4h_cta_oi_funding_btc_filter_and_maker_metadata():
    from crypto_trading.strategies.donchian_trend_4h_strategy import DonchianTrend4hStrategy

    strat = DonchianTrend4hStrategy(timeframe="4h")
    assert strat.requires_derivatives is True
    assert strat.entry_style == "post_only_maker_pullback"
    assert strat.pullback_atr_mult == 0.20
    assert strat.limit_timeout_minutes in (25, 45)

    df_alt = _sample_ohlcv(140, base_px=100.0, trend=0.004, with_derivs=True)
    # Force an upside breakout on last bar under SHORT_COVER + high funding vs FRESH_LONG + neutral funding
    df_alt.loc[df_alt.index[-1], "Close"] = df_alt["High"].iloc[-31:-1].max() * 1.05
    df_alt.loc[df_alt.index[-1], "High"] = df_alt["Close"].iloc[-1] * 1.005

    df_fresh = df_alt.copy()
    df_fresh["OI_QUADRANT"] = "FRESH_LONG"
    df_fresh["FUNDING_RATE_8H"] = 0.00008

    df_crowd = df_alt.copy()
    df_crowd["OI_QUADRANT"] = "SHORT_COVER"
    df_crowd["FUNDING_RATE_8H"] = 0.00040

    btc_bull = _sample_ohlcv(140, base_px=60000.0, trend=0.003, with_derivs=False)
    btc_bear = _sample_ohlcv(140, base_px=60000.0, trend=-0.004, with_derivs=False)

    res_fresh_bull = strat.generate_signals(df_fresh, btc_df=btc_bull)
    res_crowd_bear = strat.generate_signals(df_crowd, btc_df=btc_bear)

    assert "entry_style" in res_fresh_bull.columns
    assert str(res_fresh_bull["entry_style"].iloc[-1]) == "post_only_maker_pullback"
    assert 0.0 <= float(res_fresh_bull["meta_prob"].iloc[-1]) <= 1.0
    assert int(res_fresh_bull["btc_trend_align"].iloc[-1]) == 1
    assert int(res_crowd_bear["btc_trend_align"].iloc[-1]) == -1
    assert abs(float(res_fresh_bull["signal"].iloc[-1])) > abs(float(res_crowd_bear["signal"].iloc[-1])) * 1.5


def test_bailey_lopez_de_prado_dsr_gate_and_cluster_tiebreak():
    from worldquant_brain.consultant_rules import order_candidates_cluster_ladder
    from worldquant_brain.pre_submission_gate import compute_deflated_sharpe_ratio

    dsr_single = compute_deflated_sharpe_ratio(sharpe=2.10, n_trials=1, n_obs=1260)
    dsr_many = compute_deflated_sharpe_ratio(sharpe=2.10, n_trials=500, n_obs=1260)
    assert 0.0 < dsr_many["dsr_prob"] < dsr_single["dsr_prob"] <= 1.0
    assert dsr_many["expected_max_sr"] > dsr_single["expected_max_sr"]

    # When two families tie on peak Sharpe, lower-n_trials (higher DSR) ranks first
    cands = [
        {"alpha_id": "OVER_TRIAL", "expression": "rank(a / b)", "sharpe": 2.00, "fitness": 1.60, "turnover": 0.15, "margin": 0.001, "n_trials": 500},
        {"alpha_id": "CLEAN_TRIAL", "expression": "group_rank(c / d, industry)", "sharpe": 2.00, "fitness": 1.50, "turnover": 0.15, "margin": 0.001, "n_trials": 2},
    ]
    ordered = order_candidates_cluster_ladder(cands, skeleton_fn=lambda e: e)
    assert ordered[0]["alpha_id"] == "CLEAN_TRIAL"


def test_kb_v154_new_templates_lint_clean_and_under_5_ops():
    from worldquant_brain.alpha_template_expander import _TEMPLATE_FAMILIES
    from worldquant_brain.consultant_rules import count_expression_operators
    from worldquant_brain.fastexpr_linter import lint_fastexpr
    from worldquant_brain.kb_v154_alpha_seeds import V154_KB_SURVEY_ALPHA_SEEDS

    assert len(V154_KB_SURVEY_ALPHA_SEEDS) >= 28
    for s in V154_KB_SURVEY_ALPHA_SEEDS:
        res = lint_fastexpr(s["expression"], consultant_mode=bool(s.get("consultant_only")))
        assert res["ok"] is True and not res["warnings"], f"{s['name']}: {res}"
        assert count_expression_operators(s["expression"], exclude_backfill=True) < 5

    for dom in ("PEER_SUPPLY_CHAIN_LEADLAG", "INTRADAY_OVERNIGHT_DECOMP", "OPTIONS_IV_SKEW_VRP_PEAD"):
        assert dom in _TEMPLATE_FAMILIES
        for builder in _TEMPLATE_FAMILIES[dom]:
            name, expr = builder()
            res = lint_fastexpr(expr, consultant_mode=True)
            assert res["ok"] is True and not res["warnings"], f"{name}: {res}"
            assert count_expression_operators(expr, exclude_backfill=True) < 5, f"{name} ops>=5: {expr}"


def test_project_manifest_json_valid_and_under_8kb():
    root = Path(__file__).resolve().parent.parent
    mp = root / "PROJECT_MANIFEST.json"
    assert mp.exists()
    assert mp.stat().st_size < 8192
    data = json.loads(mp.read_text(encoding="utf-8"))
    for key in (
        "active_tracks",
        "active_entrypoints",
        "active_strategies",
        "legacy_strategies",
        "hot_state_paths",
        "cloud_telemetry_paths",
        "active_kb_snapshots",
        "canonical_pytest_command",
        "auth_429_guard_state_path",
    ):
        assert key in data, f"Missing key in PROJECT_MANIFEST.json: {key}"
