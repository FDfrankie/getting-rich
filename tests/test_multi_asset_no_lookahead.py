"""
Tests for causal cross-asset alignment: ensuring no backward fill (bfill)
and that future data does not leak into the past.
"""

import numpy as np
import pandas as pd

from crypto_trading.feature_engineer import CryptoFeatureEngineer


def test_no_bfill_lookahead_leak():
    dates = pd.date_range("2026-01-01", periods=10, freq="1h")
    df_a = pd.DataFrame(
        {
            "Open": [100.0] * 10,
            "High": [105.0] * 10,
            "Low": [95.0] * 10,
            "Close": [100.0 + i for i in range(10)],
            "Volume": [1000.0] * 10,
        },
        index=dates,
    )

    df_b = pd.DataFrame(
        {
            "Open": [50.0] * 7,
            "High": [55.0] * 7,
            "Low": [45.0] * 7,
            "Close": [50.0 + i for i in range(7)],
            "Volume": [500.0] * 7,
        },
        index=dates[3:],
    )

    fe = CryptoFeatureEngineer()
    cross_df = fe.compute_multi_asset_cross_features({"BTC/USDT": df_a, "ETH/USDT": df_b})

    assert pd.isna(cross_df.iloc[0]["ETH_corr_BTC_24"]) or cross_df.iloc[0]["ETH_corr_BTC_24"] == 0.0


def test_target_direction_tail_is_pd_na():
    dates = pd.date_range("2026-01-01", periods=15, freq="1h")
    df = pd.DataFrame(
        {
            "Open": [100.0] * 15,
            "High": [105.0] * 15,
            "Low": [95.0] * 15,
            "Close": [100.0 + i for i in range(15)],
            "Volume": [1000.0] * 15,
        },
        index=dates,
    )

    fe = CryptoFeatureEngineer(forward_horizons=[1, 3])
    feats = fe.compute_features(df)

    assert pd.isna(feats["target_fwd_ret_1"].iloc[-1])
    assert pd.isna(feats["target_direction_1"].iloc[-1])

    for idx in (-1, -2, -3):
        assert pd.isna(feats["target_fwd_ret_3"].iloc[idx])
        assert pd.isna(feats["target_direction_3"].iloc[idx])


def test_obv_slope_10_is_rolling_ratio():
    dates = pd.date_range("2026-01-01", periods=20, freq="1h")
    df = pd.DataFrame(
        {
            "Open": [100.0 + i for i in range(20)],
            "High": [105.0 + i for i in range(20)],
            "Low": [95.0 + i for i in range(20)],
            "Close": [100.0 + i for i in range(20)],
            "Volume": [100.0] * 20,
        },
        index=dates,
    )

    fe = CryptoFeatureEngineer()
    feats = fe.compute_features(df)
    val = feats["obv_slope_10"].iloc[-1]
    assert np.isclose(val, 1.0)
