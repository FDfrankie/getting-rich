"""Real-object unit tests for P431 directional OI meta-labeling and pyramider guards."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from crypto_trading.floating_profit_pyramider import FloatingProfitPyramider, PyramiderConfig, PyramidState
from crypto_trading.meta_labeling import compute_4h_meta_label_probability


def test_meta_labeling_directional_oi_alignment_and_carry() -> None:
    df = pd.DataFrame(
        [
            {"OI_QUADRANT": "FRESH_LONG", "FUNDING_RATE_8H": 0.0, "TOP_LS_ZSCORE": 0.0, "efficiency_ratio": 0.35, "btc_trend_align": 1, "signal": 1},
            {"OI_QUADRANT": "FRESH_SHORT", "FUNDING_RATE_8H": 0.0, "TOP_LS_ZSCORE": 0.0, "efficiency_ratio": 0.35, "btc_trend_align": 1, "signal": 1},
            {"OI_QUADRANT": "FRESH_SHORT", "FUNDING_RATE_8H": 0.0, "TOP_LS_ZSCORE": 0.0, "efficiency_ratio": 0.35, "btc_trend_align": 1, "signal": -1},
            {"OI_QUADRANT": "NEUTRAL", "FUNDING_RATE_8H": -0.0006, "TOP_LS_ZSCORE": 0.0, "efficiency_ratio": 0.35, "btc_trend_align": 1, "signal": 1},
            {"OI_QUADRANT": "NEUTRAL", "FUNDING_RATE_8H": 0.0, "TOP_LS_ZSCORE": 0.0, "efficiency_ratio": 0.35, "btc_trend_align": 1, "signal": 1},
        ]
    )
    probs = compute_4h_meta_label_probability(
        df,
        model_path=REPO_ROOT / "nonexistent_weights.joblib",
        manifest_path=REPO_ROOT / "nonexistent_manifest.json",
    )
    assert probs.iloc[0] > probs.iloc[1] + 0.15
    assert probs.iloc[2] > probs.iloc[1] + 0.15
    assert round(float(probs.iloc[3] - probs.iloc[4]), 4) == 0.05


def test_pyramider_blocks_crowded_short_negative_funding() -> None:
    pyr = FloatingProfitPyramider(PyramiderConfig())
    st = PyramidState(level=0, initial_equity=1000.0, last_trigger_px=100.0, peak_favorable_px=95.0, base_qty=30.0)
    blocked = pyr.evaluate(
        mark_px=94.0,
        avg_entry_px=100.0,
        qty=30.0,
        realized_balance=1000.0,
        state=st,
        funding_rate_8h=-0.0008,
    )
    assert blocked["action"] == "HOLD"
    assert blocked["reason"] == "CROWDED_SHORT_FUNDING_GUARD"


def test_pyramider_blocks_low_liq_buffer_before_add() -> None:
    cfg = PyramiderConfig(emergency_delev_liq_pct=0.10, min_liq_buffer_pct=0.135)
    pyr = FloatingProfitPyramider(cfg)
    st = PyramidState(level=1, initial_equity=1000.0, last_trigger_px=100.0, peak_favorable_px=95.0, base_qty=30.0)
    res = pyr.evaluate(
        mark_px=95.0,
        avg_entry_px=100.0,
        qty=85.0,
        realized_balance=570.0,
        state=st,
        funding_rate_8h=0.0,
    )
    assert res["action"] == "HOLD"
    assert res["reason"] == "LOW_LIQ_BUFFER_GUARD"


def test_pyramider_post_add_liq_buffer_reported() -> None:
    cfg = PyramiderConfig()
    pyr = FloatingProfitPyramider(cfg)
    st = PyramidState(level=0, initial_equity=1000.0, last_trigger_px=100.0, peak_favorable_px=95.0, base_qty=30.0)
    res = pyr.evaluate(
        mark_px=94.0,
        avg_entry_px=100.0,
        qty=30.0,
        realized_balance=1000.0,
        state=st,
        funding_rate_8h=0.0001,
    )
    assert res["action"] == "ADD_SHORT"
    assert res["delta_qty"] > 0.0
    assert res["post_liq_buffer_pct"] >= cfg.min_liq_buffer_pct


def run_all() -> None:
    test_meta_labeling_directional_oi_alignment_and_carry()
    test_pyramider_blocks_crowded_short_negative_funding()
    test_pyramider_blocks_low_liq_buffer_before_add()
    test_pyramider_post_add_liq_buffer_reported()
