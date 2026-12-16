from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant_core.regime_overlay import causal_mtf_align, ts_decay_linear, vol_scaled_decay
from quant_core.turnover_control import trade_when_mask
from web_ui.sse_hub import SSEHub


def test_p342_regime_overlay_coerces_non_numeric_and_handles_dup_and_empty() -> None:
    s_obj = pd.Series(["1.0", "bad", np.inf, "4.0"], dtype=object)
    decayed = ts_decay_linear(s_obj, window=3)
    assert len(decayed) == 4
    assert np.isfinite(decayed.iloc[-1])

    idx_dup = pd.to_datetime(["2026-01-01", "2026-01-01", "2026-01-02", "2026-01-03"])
    sig = pd.Series([0.5, 1.0, -0.5, 0.8], index=idx_dup)
    ret = pd.Series([0.01, -0.02, 0.015, 0.005], index=idx_dup)
    scaled = vol_scaled_decay(sig, ret, decay_window=2, vol_window=2)
    assert scaled.index.is_unique
    assert np.all(np.isfinite(scaled.to_numpy()))

    ltf_idx = pd.date_range("2026-01-01", periods=3, freq="1h", tz="UTC")
    empty_htf = pd.DataFrame(columns=["trend", "vol"])
    aligned = causal_mtf_align(ltf_idx, empty_htf, shift_bars=1)
    assert list(aligned.columns) == ["trend", "vol"]
    assert aligned.index.equals(ltf_idx)
    assert aligned.isna().all().all()


def test_p342_turnover_control_dup_index_and_none_trigger() -> None:
    idx_dup = pd.to_datetime(["2026-01-01", "2026-01-01", "2026-01-02"])
    sig = pd.Series([1.0, 2.0, -1.5], index=idx_dup)
    out_none = trade_when_mask(None, sig)
    assert out_none.index.is_unique
    assert (out_none == 0.0).all()

    trig = pd.Series([True, False, True], index=idx_dup)
    out_dup = trade_when_mask(trig, sig)
    assert out_dup.index.is_unique
    assert float(out_dup.iloc[0]) == 0.0
    assert float(out_dup.iloc[-1]) == -1.5
    trig2 = pd.Series([False, True, True], index=idx_dup)
    out_dup2 = trade_when_mask(trig2, sig)
    assert float(out_dup2.iloc[0]) == 2.0


def test_p342_sse_hub_sanitizes_numpy_ndarray_with_nan() -> None:
    hub = SSEHub(ring_size=16, max_clients=4)
    q = hub.subscribe(0)
    arr = np.array([1.25, np.nan, np.inf, -2.5], dtype=float)
    seq = hub.publish("metrics", {"equity_curve": arr, "scalar": np.float64(3.5)})
    assert seq == 1
    frame = q.get_nowait()
    data_line = [ln for ln in frame.splitlines() if ln.startswith("data: ")][0]
    parsed = json.loads(data_line[6:])
    assert parsed["equity_curve"] == [1.25, None, None, -2.5]
    assert parsed["scalar"] == 3.5
