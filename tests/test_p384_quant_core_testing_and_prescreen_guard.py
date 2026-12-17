from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core.multiple_testing import cauchy_combination_pvalue, stepwise_cauchy_fwer
from quant_core.pre_screen import regime_split_sharpe_gate, triple_barrier_outcomes


def test_p384_multiple_testing_handles_none_and_non_iterable() -> None:
    assert cauchy_combination_pvalue(None) == 1.0
    assert cauchy_combination_pvalue(0.05) == 1.0
    assert stepwise_cauchy_fwer(None) == []
    assert stepwise_cauchy_fwer(0.01) == []
    p = cauchy_combination_pvalue([0.001, 0.5, float("nan")], weights=1.0)
    assert 0.0 <= p < 0.05
    accepted = stepwise_cauchy_fwer([0.0001, 0.8, 0.0002], alpha=0.05)
    assert accepted == [0, 2]


def test_p384_pre_screen_handles_none_and_valid_series() -> None:
    assert triple_barrier_outcomes(None, pd.Index([]), vol=None).empty
    res_bad = regime_split_sharpe_gate(None, None)
    assert res_bad == {"passed": False, "low_vol_sharpe": 0.0, "high_vol_sharpe": 0.0}
    idx = pd.date_range("2026-01-01", periods=60, freq="D", tz="UTC")
    close = pd.Series(100.0 * np.cumprod(1.0 + np.full(60, 0.005)), index=idx)
    vol = pd.Series(0.01, index=idx)
    out = triple_barrier_outcomes(close, idx[:3], vol=vol, pt_mult=1.5, sl_mult=1.0, max_horizon=10)
    assert (out == 1).all()
    ret = pd.Series(0.002 + 0.0005 * np.sin(np.arange(60)), index=idx)
    mkt_vol = pd.Series(np.linspace(0.01, 0.03, 60), index=idx)
    gate = regime_split_sharpe_gate(ret, mkt_vol, min_regime_sharpe=0.5)
    assert gate["passed"] is True
