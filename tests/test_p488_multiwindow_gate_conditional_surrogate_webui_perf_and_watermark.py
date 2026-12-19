from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from crypto_trading.prejudge_gate import (
    compute_risk_parity_portfolio,
    prejudge_strategy_multi_window,
)
from scripts.export_crypto_pnl_to_drive import sync_exchange_income_watermark
from web_ui.server import AppAPIHandler
from web_ui.telemetry_reader import TelemetryReader
from worldquant_brain.ai_tuned_pool_loader import compute_candidate_ev_score
from worldquant_brain.local_alpha_prescreener import (
    _compute_brier_and_ece,
    _regional_metrics,
    extract_alpha_surrogate_features,
    train_brain_surrogate_models,
)


class _SimpleAlwaysLongStrategy:
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        sig = np.where(np.arange(len(df)) % 20 < 10, 1.0, -1.0)
        out["signal"] = sig
        return out


def test_p488_shrinkage_sharpe_risk_parity_caps_fragile_low_vol_leg() -> None:
    idx = pd.date_range("2025-01-01", periods=300, freq="D", tz="UTC")
    rng = np.random.default_rng(7)
    low_vol_weak = pd.Series(rng.normal(0.00005, 0.003, size=300), index=idx)
    strong_4h = pd.Series(rng.normal(0.0020, 0.015, size=300), index=idx)

    rp_inv = compute_risk_parity_portfolio(
        {"LOW_VOL": low_vol_weak, "STRONG_4H": strong_4h},
        use_shrinkage_sharpe=False,
        max_single_weight=1.0,
    )
    rp_shr = compute_risk_parity_portfolio(
        {"LOW_VOL": low_vol_weak, "STRONG_4H": strong_4h},
        use_shrinkage_sharpe=True,
        shrinkage_k=180.0,
        max_single_weight=0.65,
    )
    assert rp_inv["weights"]["LOW_VOL"] > 0.75
    assert rp_shr["weighting_mode"] == "SHRINKAGE_SHARPE_RISK_PARITY"
    assert rp_shr["weights"]["LOW_VOL"] <= 0.65
    assert rp_shr["weights"]["STRONG_4H"] <= 0.65
    assert rp_shr["weights"]["STRONG_4H"] > rp_inv["weights"]["STRONG_4H"]


def test_p488_multi_window_gate_rejects_low_trades_and_fee_stress() -> None:
    idx = pd.date_range("2025-01-01", periods=600, freq="4h", tz="UTC")
    prices = 100.0 + np.linspace(0.0, 2.0, 600)
    df = pd.DataFrame(
        {"Open": prices, "High": prices + 0.5, "Low": prices - 0.5, "Close": prices, "Volume": 1000.0},
        index=idx,
    )
    res = prejudge_strategy_multi_window(
        df,
        lambda: _SimpleAlwaysLongStrategy(),
        strategy_name="dummy_4h",
        symbol="TESTUSDT",
        timeframe="4h",
        fee_one_way=0.001,
        slippage_one_way=0.0005,
        windows=(300, 600),
        min_trades=200,
        fee_stress_multipliers=(1.5, 2.0),
        n_folds=2,
    )
    assert res["verdict"] == "REJECT"
    assert any(r.startswith("LOW_TRADES(") for r in res["reject_reasons"])
    assert len(res["windows_evaluated"]) == 2
    assert len(res["fee_stress"]) == 2


def test_p488_conditional_corr_model_features_and_calibration(tmp_path: Path) -> None:
    f_pv = extract_alpha_surrogate_features("winsorize(rank(ts_delta(close, 20)), std=3.0)", "USA", "pv1", 1)
    assert f_pv["op_entropy"] > 0.0
    assert f_pv["window_max"] == 20.0
    assert f_pv["has_outer_winsor_or_rank"] == 1.0
    assert f_pv["field_crowding_ratio"] == 1.0

    brier, ece = _compute_brier_and_ece(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
    assert 0.0 <= brier <= 0.05
    assert 0.0 <= ece <= 0.20
    rm = _regional_metrics(
        np.array([0, 1] * 10),
        np.linspace(0.0, 1.0, 20),
        ["USA"] * 20,
    )
    assert "USA" in rm and rm["USA"]["n"] == 20

    db_p = tmp_path / "alpha_vault.db"
    conn = sqlite3.connect(str(db_p))
    conn.execute(
        "CREATE TABLE funnel_reference_db (expression TEXT, settings_json TEXT, dataset_id TEXT, outcome TEXT, reason TEXT, updated_at TEXT)"
    )
    rows = []
    for i in range(180):
        reg = "USA" if i % 2 == 0 else "IND"
        ts = f"2026-12-{(i % 19) + 1:02d} 00:00:00"
        if i % 3 == 0:
            rows.append((f"rank(ts_zscore(close, {10 + (i % 15)}))", json.dumps({"region": reg, "delay": 1}), "pv1", "SUBMIT_FAILED", "PROD_CORRELATION=0.81", ts))
        elif i % 3 == 1:
            rows.append((f"vector_neut(group_rank(fnd6_ebit, industry), rank(returns))", json.dumps({"region": reg, "delay": 1}), "fundamental6", "PASSED", "OK", ts))
        else:
            rows.append((f"ts_delta(volume, {5 + (i % 7)})", json.dumps({"region": reg, "delay": 1}), "pv1", "REJECTED", "LOW_SHARPE", ts))
    conn.executemany("INSERT INTO funnel_reference_db VALUES (?, ?, ?, ?, ?, ?)", rows)
    conn.commit()
    conn.close()

    res = train_brain_surrogate_models(db_p, model_dir=tmp_path / "models", min_auc_to_save=0.0)
    assert res["ok"] is True
    assert res["corr_model_conditional"] is True
    assert res["corr_train_rows"] + res["corr_val_rows"] == 120
    assert 0.45 <= res["recommended_corr_threshold"] <= 0.90
    assert "pass" in res["regional_metrics"] and "corr" in res["regional_metrics"]


def test_p488_webui_fast_address_and_ttl_cache(tmp_path: Path, monkeypatch) -> None:
    handler = object.__new__(AppAPIHandler)
    handler.client_address = ("127.0.0.1", 54321)
    assert handler.address_string() == "127.0.0.1"

    st = tmp_path / "state"
    dp = tmp_path / "data_persistence"
    st.mkdir(parents=True, exist_ok=True)
    dp.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("QUANT_LOCAL_STATE_DIR", str(st))
    (dp / "approved_crypto_profiles.json").write_text(
        json.dumps({"live_order_entry_approved": False, "profiles": []}),
        encoding="utf-8",
    )
    reader = TelemetryReader()
    reader.base_dir = tmp_path
    first = reader.get_crypto_portfolio_overview(force_refresh=True, cache_ttl_sec=60.0)
    second = reader.get_crypto_portfolio_overview(force_refresh=False, cache_ttl_sec=60.0)
    assert first["success"] is True and second["success"] is True
    assert second == first


def test_p488_ev_score_and_exchange_income_watermark_pagination(tmp_path: Path) -> None:
    ev_low = compute_candidate_ev_score(0.10, 0.50, 1.0, 1.0)
    ev_high = compute_candidate_ev_score(0.30, 0.10, 3.0, 1.5)
    assert ev_high > ev_low * 10.0

    cutoff = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    base_ms = int(cutoff.timestamp() * 1000)
    pages = [
        [
            {"tranId": str(i), "symbol": "SOLUSDT", "incomeType": "REALIZED_PNL", "income": "1.0", "asset": "USDT", "time": base_ms + i * 1000}
            for i in range(1000)
        ],
        [
            {"tranId": str(1000 + i), "symbol": "SOLUSDT", "incomeType": "COMMISSION" if i < 2 else "FUNDING_FEE", "income": "-0.5" if i < 2 else "0.25", "asset": "USDT", "time": base_ms + (1000 + i) * 1000}
            for i in range(5)
        ],
    ]
    calls = {"idx": 0}

    def _fake_income_fn(params):
        st = int(params.get("startTime", 0))
        if st <= base_ms:
            calls["idx"] += 1
            return pages[0]
        return pages[1]

    db_p = tmp_path / "system_state.db"
    agg1 = sync_exchange_income_watermark(db_p, _fake_income_fn, cutoff)
    assert agg1["records_count"] == 1005
    assert agg1["realized_pnl_usdt"] == 1000.0
    assert agg1["commission_usdt"] == -1.0
    assert agg1["funding_fee_usdt"] == 0.75
    assert agg1["net_income_usdt"] == 999.75
    assert agg1["truncated"] is False

    agg2 = sync_exchange_income_watermark(db_p, lambda _p: pages[1], cutoff)
    assert agg2["records_count"] == 1005
    assert agg2["new_events_inserted"] == 0
