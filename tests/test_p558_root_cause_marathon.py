from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from crypto_trading.strategies.vol_target_tsmom_strategy import VolTargetTSMOMStrategy
from worldquant_brain.alpha_factory_v2 import AlphaFactoryV2
from worldquant_brain.local_alpha_prescreener import score_alpha_with_surrogate


def test_web_ui_bot_disabled_by_default() -> None:
    srv_path = Path("web_ui/server.py")
    src = srv_path.read_text(encoding="utf-8")
    assert 'os.getenv("CRYPTO_DISABLE_WEB_UI_BOT", "true")' in src


def test_alpha_factory_usa_d0_exempt_when_deficit_and_zero_pass() -> None:
    af_path = Path("worldquant_brain/alpha_factory_v2.py")
    src = af_path.read_text(encoding="utf-8")
    assert "d0_deficit > 0" in src
    assert "d0_pass == 0" in src
    assert "d0_exempt" in src


def test_vol_target_tsmom_supports_gk_and_yz_estimators() -> None:
    rng = np.random.default_rng(42)
    n = 360
    rets = rng.normal(0.0005, 0.02, size=n)
    close = 100.0 * np.cumprod(1.0 + rets)
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.001, 0.015, size=n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.001, 0.015, size=n))
    df = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close})

    s_c2c = VolTargetTSMOMStrategy(timeframe="4h", lookback_bars=60, vol_window_bars=30, vol_estimator="c2c").generate_signals(df)
    s_gk = VolTargetTSMOMStrategy(timeframe="4h", lookback_bars=60, vol_window_bars=30, vol_estimator="gk").generate_signals(df)
    s_yz = VolTargetTSMOMStrategy(timeframe="4h", lookback_bars=60, vol_window_bars=30, vol_estimator="yz").generate_signals(df)

    for out in (s_c2c, s_gk, s_yz):
        assert "target_weight" in out.columns
        assert np.isfinite(out["target_weight"].to_numpy(dtype=float)).all()
    assert not np.allclose(s_c2c["ann_vol"].dropna().to_numpy()[-50:], s_yz["ann_vol"].dropna().to_numpy()[-50:])
    assert not np.allclose(s_c2c["ann_vol"].dropna().to_numpy()[-50:], s_gk["ann_vol"].dropna().to_numpy()[-50:])


def test_crypto_walkforward_report_p558_invariants() -> None:
    rpt_path = Path("data_persistence/CRYPTO_WALKFORWARD_PROFITABILITY_REPORT.json")
    assert rpt_path.is_file()
    rpt = json.loads(rpt_path.read_text(encoding="utf-8"))
    assert rpt.get("live_order_entry_approved") is False
    raw = json.dumps(rpt)
    assert "UNIUSDT" in raw and "LTCUSDT" in raw and "NEARUSDT" in raw


def test_p558_new_batches_present_and_linted() -> None:
    usa_p = Path("ai_tuned_alphas/ai_tuned_batch_20261223_usa_d0_p558.json")
    chn_p = Path("ai_tuned_alphas/ai_tuned_batch_20261223_chn_cac2026_p558.json")
    assert usa_p.is_file() and chn_p.is_file()
    usa = json.loads(usa_p.read_text(encoding="utf-8"))
    chn = json.loads(chn_p.read_text(encoding="utf-8"))
    assert len(usa) >= 60
    assert len(chn) >= 60
    assert all(x["settings"]["region"] == "USA" and x["settings"]["delay"] == 0 and x["settings"]["decay"] <= 4 for x in usa)
    assert all(x["settings"]["region"] == "CHN" and x["settings"]["universe"] == "TOP2000U" and x["settings"]["maxTrade"] == "ON" for x in chn)


def test_surrogate_scorer_returns_valid_probs() -> None:
    prev = os.environ.get("QUANT_LOCAL_STATE_DIR")
    try:
        res = score_alpha_with_surrogate(
            "group_neutralize(winsorize(rank(ts_zscore(divide(close, vwap), 20)), std=3.0), subindustry)",
            region="USA",
            dataset_id="pv",
            delay=0,
            model_dir=r"C:\quant_envs\state\models",
        )
        assert "pass_prob" in res and "corr_risk_prob" in res
        assert 0.0 <= float(res["pass_prob"]) <= 1.0
        assert 0.0 <= float(res["corr_risk_prob"]) <= 1.0
    finally:
        if prev is not None:
            os.environ["QUANT_LOCAL_STATE_DIR"] = prev


def test_alpha_factory_v2_module_importable() -> None:
    assert AlphaFactoryV2 is not None
