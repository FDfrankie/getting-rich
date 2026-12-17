from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core.regime_overlay import causal_mtf_align, ts_decay_linear, vol_regime_damper, vol_scaled_decay
from quant_core.shared_factors import rolling_skewness_and_vov, signed_amihud
from quant_core.turnover_control import hump_deadband, trade_when_mask


def test_turnover_control_handles_lists_arrays_and_scalars() -> None:
    out_list = hump_deadband([0.0, 0.02, 0.10, 0.12, 0.0], hump=0.05)
    assert isinstance(out_list, pd.Series)
    assert len(out_list) == 5
    assert float(out_list.iloc[1]) == 0.0
    assert float(out_list.iloc[2]) == 0.10
    assert float(out_list.iloc[3]) == 0.10
    assert float(out_list.iloc[4]) == 0.0

    out_arr = hump_deadband(np.array([0.0, 0.08, 0.09]), hump=0.05)
    assert isinstance(out_arr, pd.Series)
    assert float(out_arr.iloc[1]) == 0.08
    assert float(out_arr.iloc[2]) == 0.08

    assert hump_deadband(123, hump=0.05).empty
    assert hump_deadband("bad", hump=0.05).empty

    tw = trade_when_mask([True, False, False, True], [1.0, 2.0, 3.0, 4.0], [False, False, True, False])
    assert isinstance(tw, pd.Series)
    assert list(tw.values) == [1.0, 1.0, 0.0, 4.0]
    assert trade_when_mask([True], "bad").empty
    assert trade_when_mask("bad", [1.0, 2.0]).tolist() == [0.0, 0.0]


def test_regime_overlay_handles_arrays_null_mtf_and_dup_columns() -> None:
    dec = ts_decay_linear([1.0, 2.0, 3.0, 4.0], window=3)
    assert isinstance(dec, pd.Series)
    assert len(dec) == 4
    assert np.isfinite(dec.values).all()

    vsd = vol_scaled_decay(
        np.array([1.0, 1.0, 1.0, 1.0, 1.0]),
        np.array([0.01, -0.01, 0.02, -0.02, 0.01]),
        decay_window=3,
        vol_window=4,
    )
    assert isinstance(vsd, pd.Series)
    assert len(vsd) == 5
    assert np.isfinite(vsd.values).all()

    damper = vol_regime_damper(np.array([0.01, -0.02, 0.01, -0.01, 0.03]), vol_window=3, rank_window=5, floor=0.25)
    assert isinstance(damper, pd.Series)
    assert ((damper >= 0.25) & (damper <= 1.0)).all()
    assert ts_decay_linear("invalid").empty

    ltf_idx = pd.date_range("2026-01-01", periods=4, freq="1h", tz="UTC")
    empty_null = causal_mtf_align(ltf_idx, None)
    assert isinstance(empty_null, pd.DataFrame)
    assert len(empty_null) == 4

    htf_idx = pd.date_range("2026-01-01", periods=3, freq="2h", tz="UTC")
    htf_dup = pd.DataFrame([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]], index=htf_idx, columns=["f", "f"])
    aligned = causal_mtf_align(ltf_idx, htf_dup, shift_bars=1)
    assert list(aligned.columns) == ["f"]
    assert float(aligned["f"].iloc[2]) == 10.0


def test_shared_factors_mixed_frame_series_and_inf_guard() -> None:
    idx = pd.date_range("2026-01-01", periods=6, freq="1D")
    close_df = pd.DataFrame({"BTC": [100.0, 102.0, 101.0, 105.0, 104.0, 108.0], "ETH": [10.0, 10.5, 10.2, 10.8, 10.7, 11.0]}, index=idx)
    vol_series = pd.Series([1000.0, 1200.0, 1100.0, 1500.0, 1300.0, 1600.0], index=idx)
    amihud_df = signed_amihud(close_df, vol_series, window=4)
    assert isinstance(amihud_df, pd.DataFrame)
    assert list(amihud_df.columns) == ["BTC", "ETH"]
    assert np.isfinite(amihud_df.values).all()
    assert float(amihud_df.abs().sum().sum()) > 0.0

    amihud_rev = signed_amihud(close_df["BTC"], pd.DataFrame({"BTC": vol_series, "ETH": vol_series * 2.0}, index=idx), window=4)
    assert isinstance(amihud_rev, pd.DataFrame)
    assert list(amihud_rev.columns) == ["BTC", "ETH"]
    assert np.isfinite(amihud_rev.values).all()

    extreme_ret = pd.Series([1e-15, 1e-15, 1e-15, 1e-15, 1e-15, 1e150, -1e150, 0.0, 0.0, 0.0], index=pd.date_range("2026-01-01", periods=10, freq="1D"))
    skew, vov = rolling_skewness_and_vov(extreme_ret, window=5)
    assert np.isfinite(skew.values).all()
    assert np.isfinite(vov.values).all()
