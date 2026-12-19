from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from crypto_trading.prejudge_gate import compute_risk_parity_portfolio
from quant_core.continuous_feedback_engine import (
    DEFAULT_STATE_FILENAME,
    _symbol_weights_from_risk_parity,
    run_crypto_feedback_cycle,
)
from web_ui.telemetry_reader import TelemetryReader


def test_p488_telemetry_reader_composite_mtime_cache_and_single_pass_sql(tmp_path: Path, monkeypatch) -> None:
    dp = tmp_path / "data_persistence"
    st = tmp_path / "state"
    (st / "models").mkdir(parents=True, exist_ok=True)
    dp.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("QUANT_LOCAL_STATE_DIR", str(st))

    db_path = st / "alpha_vault.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE funnel_reference_db (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            expression TEXT,
            settings_json TEXT,
            dataset_id TEXT,
            outcome TEXT,
            reason TEXT,
            sharpe REAL,
            updated_at TEXT
        )
        """
    )
    now_utc = datetime.now(timezone.utc)
    recent_ts = (now_utc - timedelta(hours=2)).strftime("%Y-%m-%d %H:%M:%S")
    older_ts = (now_utc - timedelta(days=3)).strftime("%Y-%m-%d %H:%M:%S")
    conn.executemany(
        "INSERT INTO funnel_reference_db (expression, settings_json, dataset_id, outcome, reason, sharpe, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            ("rank(close)", json.dumps({"region": "JPN", "delay": 1}), "fundamental6", "PASSED", "", 2.4, recent_ts),
            ("rank(open)", json.dumps({"region": "JPN", "delay": 1}), "fundamental6", "NEAR_MISS", "PROD_CORR", 2.1, recent_ts),
            ("rank(vwap)", json.dumps({"region": "USA", "delay": 1}), "pv1", "FAILED", "LOW_SHARPE", 0.8, older_ts),
        ],
    )
    conn.commit()
    conn.close()

    reader = TelemetryReader()
    reader.base_dir = tmp_path

    bf1 = reader.get_brain_forensics()
    assert bf1["success"] is True
    assert bf1["surrogate_model"]["active"] is False
    assert bf1["funnel_24h"]["completed"] == 2
    assert bf1["funnel_24h"]["accepted"] == 1
    assert bf1["funnel_24h"]["near_miss"] == 1
    assert len(bf1["dataset_heatmap_7d"]) == 2
    assert len(bf1["region_funnel_24h"]) == 1
    assert bf1["region_funnel_24h"][0]["region"] == "JPN"

    (st / "models" / "brain_surrogate_prescreener.pkl").write_bytes(b"surrogate_stub_v2")
    bf2 = reader.get_brain_forensics()
    assert bf2["surrogate_model"]["active"] is True

    co1 = reader.get_crypto_portfolio_overview()
    assert co1["whitelist_count"] == 0
    (dp / "approved_crypto_profiles.json").write_text(
        json.dumps(
            {
                "live_order_entry_approved": False,
                "profiles": [
                    {"symbol": "XRPUSDT", "timeframe": "4h", "strategy": "vol_squeeze_funding_4h", "verdict": "PROMOTE", "full_trades": 196}
                ],
            }
        ),
        encoding="utf-8",
    )
    co2 = reader.get_crypto_portfolio_overview()
    assert co2["whitelist_count"] == 1


def test_p488_risk_parity_penalizes_sparse_low_trade_leg() -> None:
    idx = pd.date_range("2026-01-01", periods=180, freq="D", tz="UTC")
    rng = np.random.default_rng(42)

    sparse = np.zeros(180, dtype=np.float64)
    active_days = np.arange(0, 180, 10)
    sparse[active_days] = rng.normal(0.008, 0.012, size=len(active_days))

    steady = rng.normal(0.0018, 0.010, size=180)

    res = compute_risk_parity_portfolio(
        {
            "SOLUSDT_15m_fib_condprob_15m": pd.Series(sparse, index=idx),
            "XRPUSDT_4h_vol_squeeze_funding_4h": pd.Series(steady, index=idx),
        },
        profile_trades={
            "SOLUSDT_15m_fib_condprob_15m": 27,
            "XRPUSDT_4h_vol_squeeze_funding_4h": 196,
        },
        max_single_weight=0.65,
    )
    assert res["ok"] is True
    assert res["active_bars_by_profile"]["SOLUSDT_15m_fib_condprob_15m"] == len(active_days)
    assert res["active_bars_by_profile"]["XRPUSDT_4h_vol_squeeze_funding_4h"] == 180
    assert res["trade_confidence_by_profile"]["SOLUSDT_15m_fib_condprob_15m"] < 0.70
    assert res["trade_confidence_by_profile"]["XRPUSDT_4h_vol_squeeze_funding_4h"] == 1.0
    assert res["weights"]["SOLUSDT_15m_fib_condprob_15m"] <= 0.65
    assert res["weights"]["XRPUSDT_4h_vol_squeeze_funding_4h"] > res["weights"]["SOLUSDT_15m_fib_condprob_15m"]


def test_p488_continuous_feedback_caps_stale_weights_and_blocks_low_sample_boost(tmp_path: Path) -> None:
    dp = tmp_path / "data_persistence"
    st = tmp_path / "state"
    dp.mkdir(parents=True, exist_ok=True)
    st.mkdir(parents=True, exist_ok=True)

    capped = _symbol_weights_from_risk_parity(
        {
            "weights": {
                "SOLUSDT_15m_fib_condprob_15m": 0.8085,
                "XRPUSDT_4h_vol_squeeze_funding_4h": 0.1915,
            }
        }
    )
    assert capped["SOL/USDT"] == 0.65
    assert capped["XRP/USDT"] == 0.35

    (dp / "approved_crypto_profiles.json").write_text(
        json.dumps(
            {
                "live_order_entry_approved": False,
                "profiles": [
                    {"symbol": "SOLUSDT", "timeframe": "15m", "strategy": "fib_condprob_15m", "verdict": "PROMOTE", "full_trades": 27},
                    {"symbol": "XRPUSDT", "timeframe": "4h", "strategy": "vol_squeeze_funding_4h", "verdict": "PROMOTE", "full_trades": 196},
                ],
            }
        ),
        encoding="utf-8",
    )
    (dp / "crypto_portfolio_risk_parity.json").write_text(
        json.dumps(
            {
                "weights": {
                    "SOLUSDT_15m_fib_condprob_15m": 0.8085,
                    "XRPUSDT_4h_vol_squeeze_funding_4h": 0.1915,
                },
                "portfolio_sharpe": 0.766,
                "portfolio_max_dd_pct": 1.543,
            }
        ),
        encoding="utf-8",
    )

    out = run_crypto_feedback_cycle(tmp_path, st)
    assert out["risk_parity_symbol_weights"]["SOL/USDT"] == 0.65
    assert out["risk_parity_symbol_weights"]["XRP/USDT"] == 0.35
    assert out["symbol_risk_multipliers"]["SOL/USDT"] == 1.0
    assert "SOL/USDT" in out["low_sample_blocked_boost_symbols"]
    assert DEFAULT_STATE_FILENAME == "continuous_feedback_state.json"
