from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from quant_core.bcave_detector import BCaveChangePointDetector
from quant_core.multiple_testing import cauchy_combination_pvalue, stepwise_cauchy_fwer
from quant_core.pre_screen import regime_split_sharpe_gate, triple_barrier_outcomes


def test_multiple_testing_rejects_string_and_handles_large_weights() -> None:
    assert cauchy_combination_pvalue("0.01") == 1.0
    assert cauchy_combination_pvalue(b"0.01") == 1.0
    assert stepwise_cauchy_fwer("0.01", alpha=0.05) == []
    assert stepwise_cauchy_fwer(b"0.01", alpha=0.05) == []

    p_overflow = cauchy_combination_pvalue([1e-10, 1e-10], weights=[1e308, 1e308])
    assert math.isfinite(p_overflow)
    assert p_overflow < 1e-8

    p_str_weights = cauchy_combination_pvalue([0.001, 0.001], weights="12")
    assert math.isfinite(p_str_weights)
    assert p_str_weights < 0.01


def test_pre_screen_events_guard_and_empty_regime_rejection() -> None:
    idx = pd.date_range("2026-01-01", periods=50, freq="D")
    close = pd.Series(np.linspace(100.0, 130.0, 50), index=idx)
    vol = pd.Series(np.full(50, 0.02), index=idx)

    assert triple_barrier_outcomes(close, "2026-01-01", vol=vol).empty
    assert triple_barrier_outcomes(close, 12345, vol=vol).empty
    gen_events = (ts for ts in idx[:5])
    out_gen = triple_barrier_outcomes(close, gen_events, vol=vol, pt_mult=1.0, sl_mult=1.0, max_horizon=10)
    assert len(out_gen) == 5

    rets = pd.Series(np.linspace(0.001, 0.005, 60), index=pd.date_range("2026-01-01", periods=60, freq="D"))
    const_vol = pd.Series(np.full(60, 0.02), index=rets.index)
    gate_const = regime_split_sharpe_gate(rets, const_vol, min_regime_sharpe=0.0)
    assert gate_const["passed"] is False
    assert math.isfinite(gate_const["low_vol_sharpe"])
    assert math.isfinite(gate_const["high_vol_sharpe"])

    split_vol = pd.Series(np.linspace(0.01, 0.05, 60), index=rets.index)
    gate_ok = regime_split_sharpe_gate(rets, split_vol, min_regime_sharpe=0.5)
    assert gate_ok["passed"] is True
    assert gate_ok["low_vol_sharpe"] >= 0.5
    assert gate_ok["high_vol_sharpe"] >= 0.5


def test_bcave_detector_extreme_magnitude_stability() -> None:
    det = BCaveChangePointDetector(window=10, threshold_z=3.0, drift=0.5)
    for _ in range(10):
        res = det.update(1e308)
        assert math.isfinite(res["z"])
    res_same = det.update(1e308)
    assert math.isfinite(res_same["z"])
    assert res_same["z"] == 0.0
    assert res_same["alarm"] is False

    det2 = BCaveChangePointDetector(window=10, threshold_z=3.0, drift=0.5)
    for i in range(10):
        det2.update(100.0 + (0.1 if i % 2 == 0 else -0.1))
    spike = det2.update(200.0)
    assert spike["alarm"] is True
    assert spike["direction"] == 1
    assert Path("quant_core/bcave_detector.py").name == "bcave_detector.py"
