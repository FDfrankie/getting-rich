from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from portfolio.risk_allocator import PortfolioRiskAllocator
from quant_core.regime_overlay import causal_mtf_align, vol_regime_damper, vol_scaled_decay


def test_causal_mtf_align_handles_duplicate_ltf_and_nat() -> None:
    htf_idx = pd.date_range("2026-01-01 00:00:00", periods=4, freq="4h", tz="UTC")
    htf_df = pd.DataFrame({"trend": [1.0, 2.0, 3.0, 4.0]}, index=htf_idx)
    ltf_idx = pd.DatetimeIndex(
        [
            "2026-01-01 00:00:00+00:00",
            "2026-01-01 04:00:00+00:00",
            "2026-01-01 04:00:00+00:00",
            "2026-01-01 08:00:00+00:00",
            pd.NaT,
        ]
    )
    aligned = causal_mtf_align(ltf_idx, htf_df, shift_bars=1)
    assert len(aligned) == len(ltf_idx)
    assert math.isnan(float(aligned.iloc[0]["trend"]))
    assert float(aligned.iloc[1]["trend"]) == 1.0
    assert float(aligned.iloc[2]["trend"]) == 1.0
    assert float(aligned.iloc[3]["trend"]) == 2.0
    assert math.isnan(float(aligned.iloc[4]["trend"]))


def test_vol_scaled_decay_and_damper_coerce_object_dtype() -> None:
    idx = pd.date_range("2026-01-01", periods=30, freq="1h", tz="UTC")
    sig = pd.Series([str(i * 0.1) if i % 5 != 0 else "bad" for i in range(30)], index=idx, dtype="object")
    ret = pd.Series([str(0.01 * ((i % 4) - 1.5)) for i in range(30)], index=idx, dtype="object")
    scaled = vol_scaled_decay(sig, ret, decay_window=4, vol_window=10)
    damper = vol_regime_damper(ret, vol_window=10, rank_window=20, floor=0.25)
    assert len(scaled) == 30
    assert np.all(np.isfinite(scaled.to_numpy(dtype=float)))
    assert len(damper) == 30
    assert bool(((damper >= 0.25) & (damper <= 1.0)).all())


def test_risk_allocator_blocks_empty_symbol() -> None:
    alloc = PortfolioRiskAllocator(total_equity_usdt=10000.0)
    for bad_sym in ("", "   "):
        dec = alloc.evaluate_allocation(bad_sym, 500.0, {})
        assert dec.allowed is False
        assert dec.approved_notional_usdt == 0.0
        assert dec.reason == "EMPTY_SYMBOL"
    ok_dec = alloc.evaluate_allocation("BTC/USDT", 500.0, {})
    assert ok_dec.allowed is True
    assert ok_dec.approved_notional_usdt == 500.0
