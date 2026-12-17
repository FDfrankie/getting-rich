from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core.regime_overlay import vol_regime_damper, vol_scaled_decay
from quant_core.turnover_control import hump_deadband, trade_when_mask


def test_p383_regime_overlay_dedups_columns_and_handles_none() -> None:
    idx = pd.date_range("2026-01-01", periods=10, freq="D", tz="UTC")
    sig = pd.DataFrame(
        [[1.0, 2.0, 3.0]] * 10,
        index=idx,
        columns=["BTC", "BTC", "ETH"],
    )
    ret = pd.Series(np.linspace(-0.02, 0.03, 10), index=idx)
    scaled = vol_scaled_decay(sig, ret, decay_window=3, vol_window=4)
    assert list(scaled.columns) == ["BTC", "ETH"]
    assert np.isfinite(scaled.to_numpy()).all()
    damper = vol_regime_damper(sig * 0.01, vol_window=3, rank_window=5)
    assert list(damper.columns) == ["BTC", "ETH"]
    assert ((damper >= 0.25) & (damper <= 1.0)).all().all()
    empty = vol_scaled_decay(None, None)
    assert empty.empty


def test_p383_turnover_control_handles_none_and_panel_triggers() -> None:
    assert hump_deadband(None).empty
    assert trade_when_mask(None, None).empty
    idx = pd.date_range("2026-01-01", periods=4, freq="D", tz="UTC")
    weights = pd.DataFrame(
        [[0.10, 0.50, 0.20], [0.11, 0.51, 0.21], [0.30, 0.60, 0.40], [0.0, 0.0, 0.0]],
        index=idx,
        columns=["SOL", "SOL", "BTC"],
    )
    out_w = hump_deadband(weights, hump=0.05)
    assert list(out_w.columns) == ["SOL", "BTC"]
    assert np.isclose(out_w.iloc[1]["SOL"], 0.50)
    assert np.isclose(out_w.iloc[3]["BTC"], 0.0)
    sig = pd.Series([1.0, 2.0, 3.0, 4.0], index=idx)
    trig = pd.DataFrame([[True, False], [False, True], [False, False], [True, False]], index=idx, columns=["A", "B"])
    exit_trig = pd.DataFrame([[False, False], [False, False], [True, False], [False, True]], index=idx, columns=["A", "B"])
    masked = trade_when_mask(trig, sig, exit_trig)
    assert isinstance(masked, pd.DataFrame)
    assert list(masked.columns) == ["A", "B"]
    assert np.isclose(masked.loc[idx[2], "A"], 0.0)
    assert np.isclose(masked.loc[idx[3], "B"], 0.0)
