from __future__ import annotations

import numpy as np
import pandas as pd

from quant_core.regime_overlay import vol_regime_damper, vol_scaled_decay
from quant_core.turnover_control import trade_when_mask


def test_vol_scaled_decay_broadcasts_series_returns_across_panel_rows() -> None:
    idx = pd.date_range("2026-01-01", periods=30, freq="D")
    panel_sig = pd.DataFrame({"BTC": np.ones(30), "ETH": np.full(30, 2.0)}, index=idx)
    mkt_ret = pd.Series(np.linspace(-0.02, 0.02, 30), index=idx)
    out = vol_scaled_decay(panel_sig, mkt_ret, decay_window=3, vol_window=10)
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == ["BTC", "ETH"]
    assert out.index.equals(idx)
    assert float(out.iloc[-1]["BTC"]) > 0.0
    assert float(out.iloc[-1]["ETH"]) > float(out.iloc[-1]["BTC"])


def test_vol_regime_damper_handles_duplicate_index() -> None:
    idx = pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05"])
    ret = pd.Series([0.01, -0.02, 0.015, -0.01, 0.02, -0.005], index=idx)
    damper = vol_regime_damper(ret, vol_window=2, rank_window=4, floor=0.25)
    assert damper.index.is_unique
    assert ((damper >= 0.25) & (damper <= 1.0)).all()


def test_trade_when_mask_handles_float_triggers_and_duplicate_columns() -> None:
    idx = pd.date_range("2026-01-01", periods=4, freq="D")
    sig = pd.DataFrame([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [10.0, 11.0, 12.0]], index=idx, columns=["A", "A", "B"])
    trig = pd.Series([0.0, 0.5, 0.0, 1.0], index=idx)
    exit_trig = pd.Series([0.0, 0.0, 0.25, 0.0], index=idx)
    out = trade_when_mask(trig, sig, exit_trigger=exit_trig)
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == ["A", "B"]
    assert float(out.iloc[1]["A"]) == 5.0
    assert float(out.iloc[2]["A"]) == 0.0
    assert float(out.iloc[3]["B"]) == 12.0
