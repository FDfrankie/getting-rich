from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant_core.multiple_testing import cauchy_combination_pvalue
from quant_core.pre_screen import regime_split_sharpe_gate
from quant_core.turnover_control import trade_when_mask


def test_trade_when_mask_handles_duplicate_trigger_and_exit_index() -> None:
    sig_idx = pd.date_range("2026-01-01", periods=4, freq="1h", tz="UTC")
    signal = pd.Series([1.0, 2.0, 3.0, 4.0], index=sig_idx)
    dup_idx = pd.DatetimeIndex([sig_idx[0], sig_idx[0], sig_idx[2], sig_idx[3]])
    trigger = pd.Series([False, True, False, True], index=dup_idx)
    exit_trigger = pd.Series([False, False, True, False], index=dup_idx)
    out = trade_when_mask(trigger, signal, exit_trigger=exit_trigger)
    assert len(out) == 4
    assert float(out.iloc[0]) == 1.0
    assert float(out.iloc[1]) == 1.0
    assert float(out.iloc[2]) == 0.0
    assert float(out.iloc[3]) == 4.0


def test_regime_split_sharpe_gate_handles_duplicate_indices() -> None:
    base_idx = pd.date_range("2026-01-01", periods=48, freq="1h", tz="UTC")
    dup_idx = base_idx.insert(5, base_idx[5])
    ret = pd.Series([0.002 if i % 2 == 0 else -0.0005 for i in range(len(dup_idx))], index=dup_idx)
    vol = pd.Series([0.01 if i < 24 else 0.03 for i in range(len(dup_idx))], index=dup_idx)
    res = regime_split_sharpe_gate(ret, vol, min_regime_sharpe=0.1)
    assert isinstance(res["passed"], bool)
    assert math.isfinite(float(res["low_vol_sharpe"]))
    assert math.isfinite(float(res["high_vol_sharpe"]))


def test_cauchy_combination_pvalue_accepts_labeled_series_weights() -> None:
    pvals = pd.Series([0.001, 0.02, 0.50], index=["alpha_a", "alpha_b", "alpha_c"])
    weights = pd.Series([0.6, 0.3, 0.1], index=["alpha_a", "alpha_b", "alpha_c"])
    comb = cauchy_combination_pvalue(pvals, weights=weights)
    assert 0.0 <= comb <= 1.0
    assert comb < 0.05
