from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant_core.cross_domain_signals import hump_deadband_weights
from quant_core.shared_factors import benchmark_beta_residual, signed_amihud


def test_signed_amihud_window_one_does_not_raise() -> None:
    idx = pd.date_range("2026-01-01", periods=5, freq="1h", tz="UTC")
    close = pd.Series([100.0, 102.0, 101.0, 105.0, 104.0], index=idx)
    vol = pd.Series([1000.0, 1200.0, 900.0, 1500.0, 1100.0], index=idx)
    out = signed_amihud(close, vol, window=1)
    assert len(out) == 5
    assert bool(np.all(np.isfinite(out.to_numpy(dtype=float))))


def test_benchmark_beta_residual_handles_empty_df_and_dup_bench_index() -> None:
    idx = pd.date_range("2026-01-01", periods=10, freq="1h", tz="UTC")
    asset = pd.Series([0.01 * ((i % 3) - 1) for i in range(10)], index=idx)
    empty_bench = pd.DataFrame(index=idx)
    res_empty = benchmark_beta_residual(asset, empty_bench, window=6)
    assert len(res_empty) == 10
    assert bool(np.all(np.isfinite(res_empty.to_numpy(dtype=float))))

    dup_idx = idx.insert(2, idx[2])
    dup_bench = pd.Series([0.005 * ((i % 4) - 1.5) for i in range(len(dup_idx))], index=dup_idx)
    res_dup = benchmark_beta_residual(asset, dup_bench, window=6)
    assert len(res_dup) == 10
    assert bool(np.all(np.isfinite(res_dup.to_numpy(dtype=float))))


def test_hump_deadband_weights_handles_none() -> None:
    assert hump_deadband_weights(None, hump=0.05) == []
    assert hump_deadband_weights([0.2, 0.21, 0.3], hump=0.05) == [0.2, 0.2, 0.3]
