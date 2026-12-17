from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core.cross_domain_signals import (
    hump_deadband_weights,
    ts_rank_series,
    ts_zscore_series,
    winsorize_series,
)
from quant_core.shared_factors import (
    benchmark_beta_residual,
    rolling_skewness_and_vov,
    signed_amihud,
)


def test_p386_cross_domain_signals_handles_none_list_and_scalar() -> None:
    assert winsorize_series(None).empty
    assert ts_rank_series(None).empty
    assert ts_zscore_series(None).empty
    assert hump_deadband_weights(0.25) == []
    w = winsorize_series([1.0, 2.0, 3.0, 100.0], std=1.5)
    assert len(w) == 4 and np.isfinite(w.to_numpy()).all()
    z = ts_zscore_series([1.0, 2.0, 3.0, 4.0, 5.0], window=4)
    assert len(z) == 5 and np.isfinite(z.to_numpy()).all()


def test_p386_shared_factors_handles_none_and_duplicate_columns() -> None:
    assert signed_amihud(None, None).empty
    assert benchmark_beta_residual(None, None).empty
    sk_empty, vov_empty = rolling_skewness_and_vov(None)
    assert sk_empty.empty and vov_empty.empty
    idx = pd.date_range("2026-01-01", periods=12, freq="D", tz="UTC")
    df_c = pd.DataFrame(
        np.column_stack([np.linspace(10, 15, 12), np.linspace(20, 25, 12), np.linspace(30, 35, 12)]),
        index=idx,
        columns=["BTC", "BTC", "ETH"],
    )
    df_v = pd.DataFrame(np.full((12, 3), 1000.0), index=idx, columns=["BTC", "BTC", "ETH"])
    am = signed_amihud(df_c, df_v, window=4)
    assert list(am.columns) == ["BTC", "ETH"]
    assert np.isfinite(am.to_numpy()).all()
    sk, vov = rolling_skewness_and_vov(df_c.pct_change().fillna(0.0), window=6)
    assert list(sk.columns) == ["BTC", "ETH"]
    assert list(vov.columns) == ["BTC", "ETH"]
