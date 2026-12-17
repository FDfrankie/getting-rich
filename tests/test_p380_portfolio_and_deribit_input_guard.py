from __future__ import annotations

import numpy as np
import pandas as pd

from crypto_trading.deribit_vol_loader import (
    _DVOL_CACHE,
    _SKEW_CACHE,
    fetch_deribit_25d_skew_snapshot,
    fetch_deribit_dvol_snapshot,
)
from portfolio.risk_allocator import compute_hrp_herc_weights


def test_p380_hrp_weights_accepts_ndarray_and_series() -> None:
    matrix = {
        "BTC/USDT": np.array([0.01, -0.02, 0.015, 0.005, -0.01, 0.02], dtype=float),
        "ETH/USDT": pd.Series([0.02, -0.03, 0.025, 0.01, -0.015, 0.03]),
    }
    weights = compute_hrp_herc_weights(matrix)
    assert set(weights.keys()) == {"BTC/USDT", "ETH/USDT"}
    assert abs(sum(weights.values()) - 1.0) <= 1e-5
    assert weights["BTC/USDT"] > weights["ETH/USDT"]


def test_p380_deribit_snapshots_survive_invalid_now() -> None:
    _DVOL_CACHE.clear()
    _SKEW_CACHE.clear()
    for bad_now in ("not-a-timestamp", float("nan"), True):
        dvol = fetch_deribit_dvol_snapshot("BTC", allow_network=False, now=bad_now)
        skew = fetch_deribit_25d_skew_snapshot("ETH", allow_network=False, now=bad_now)
        assert dvol["currency"] == "BTC"
        assert dvol["offline_fallback"] is True
        assert skew["currency"] == "ETH"
        assert skew["offline_fallback"] is True
