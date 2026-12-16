from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core.cross_domain_signals import hump_deadband_weights, ts_zscore_series
from quant_core.shared_factors import benchmark_beta_residual, signed_amihud


def test_hump_deadband_weights_accepts_ndarray_and_series() -> None:
    arr = np.array([0.1, 0.11, 0.25, 0.26, 0.0])
    out_arr = hump_deadband_weights(arr, hump=0.05)
    assert out_arr == [0.1, 0.1, 0.25, 0.25, 0.0]
    ser = pd.Series([0.2, 0.21, 0.0])
    out_ser = hump_deadband_weights(ser, hump=0.05)
    assert out_ser == [0.2, 0.2, 0.0]


def test_ts_zscore_series_suppresses_floating_noise_on_flat_series() -> None:
    s = pd.Series([100.0, 100.0, 100.0 + 1e-14, 100.0, 100.0])
    z = ts_zscore_series(s, window=4)
    assert (z == 0.0).all()


def test_shared_factors_dedup_mismatched_duplicate_indices_and_columns() -> None:
    idx1 = pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05", "2026-01-06", "2026-01-07"])
    idx2 = pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-03", "2026-01-04", "2026-01-05", "2026-01-06", "2026-01-07"])
    close = pd.Series([10.0, 10.1, 10.2, 10.3, 10.4, 10.5, 10.6, 10.7], index=idx1)
    vol = pd.Series([100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0, 170.0], index=idx2)
    amihud = signed_amihud(close, vol, window=4)
    assert amihud.index.is_unique

    panel = pd.DataFrame(
        [[0.01, -0.01, 0.02], [0.02, 0.01, -0.01], [-0.01, 0.02, 0.01], [0.01, 0.01, 0.0], [0.02, -0.01, 0.01], [-0.02, 0.01, -0.01], [0.01, 0.02, 0.01], [0.0, 0.01, -0.02]],
        index=idx1,
        columns=["BTC", "BTC", "ETH"],
    )
    bench = pd.Series([0.01, 0.015, -0.005, 0.01, 0.005, -0.01, 0.01, 0.002], index=idx2)
    resid = benchmark_beta_residual(panel, bench, window=6)
    assert resid.index.is_unique
    assert list(resid.columns) == ["BTC", "ETH"]
