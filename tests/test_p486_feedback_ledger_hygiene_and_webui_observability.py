from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from quant_core.continuous_feedback_engine import (
    DEFAULT_STATE_FILENAME,
    run_crypto_feedback_cycle,
)
from web_ui.telemetry_reader import TelemetryReader


def test_p486_feedback_engine_filters_test_rows_and_dedups_closes(tmp_path: Path) -> None:
    dp = tmp_path / "data_persistence"
    st = tmp_path / "state"
    dp.mkdir(parents=True, exist_ok=True)
    st.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(st / "system_state.db"))
    conn.execute(
        """
        CREATE TABLE trade_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT,
            action TEXT,
            price REAL,
            amount REAL,
            pnl REAL,
            exchange_order_id TEXT,
            reason TEXT
        )
        """
    )
    conn.executemany(
        "INSERT INTO trade_logs (symbol, action, price, amount, pnl, exchange_order_id, reason) VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            ("BTC/USDT", "CLOSE_LONG", 50000.0, 0.01, -999.0, "PAPER_1", "paper_test"),
            ("BTC/USDT", "CLOSE_LONG", 60000.0, 0.02, -500.0, "EX_TEST", "unit_test"),
            ("SOL/USDT", "CLOSE_LONG", 150.0, 1.0, -20.0, "ORD_DUP_1", "sl"),
            ("SOL/USDT", "CLOSE_LONG", 150.0, 1.0, -20.0, "ORD_DUP_1", "sl"),
            ("SOL/USDT", "CLOSE_LONG", 150.0, 1.0, -20.0, "ORD_DUP_1", "sl"),
            ("ETH/USDT", "CLOSE_LONG", 3000.0, 0.5, 15.0, "ORD_ETH_1", "tp"),
            ("ETH/USDT", "CLOSE_LONG", 3050.0, 0.5, 18.0, "ORD_ETH_2", "tp"),
            ("ETH/USDT", "CLOSE_LONG", 3100.0, 0.5, 12.0, "ORD_ETH_3", "tp"),
        ],
    )
    conn.commit()
    conn.close()

    res = run_crypto_feedback_cycle(tmp_path, st)
    assert res["filtered_test_rows_count"] == 2
    assert res["deduped_close_rows_count"] == 2
    assert "BTC/USDT" not in res["symbol_live_stats"]
    assert res["symbol_live_stats"]["SOL/USDT"]["trades_count"] == 1
    assert res["symbol_live_stats"]["SOL/USDT"]["net_pnl_usdt"] == -20.0
    assert res["symbol_risk_multipliers"]["SOL/USDT"] == 1.0
    assert res["symbol_live_stats"]["ETH/USDT"]["trades_count"] == 3
    assert res["symbol_risk_multipliers"]["ETH/USDT"] > 1.05


def test_p486_webui_telemetry_and_js_surface_continuous_feedback(tmp_path: Path, monkeypatch) -> None:
    dp = tmp_path / "data_persistence"
    st = tmp_path / "state"
    (st / "models").mkdir(parents=True, exist_ok=True)
    dp.mkdir(parents=True, exist_ok=True)
    (st / "models" / "brain_surrogate_prescreener.pkl").write_bytes(b"stub_model_bytes")

    (dp / DEFAULT_STATE_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "updated_at_utc": "2026-12-19T17:15:00+00:00",
                "brain": {
                    "pass_auc": 0.6092,
                    "corr_auc": 0.882,
                    "recommended_corr_threshold": 0.15,
                    "val_corr_recall": 0.24,
                    "val_pass_fp_rate": 0.0166,
                    "cooled_down_regions": ["USA"],
                },
                "crypto": {
                    "symbol_risk_multipliers": {
                        "LTC/USDT": 1.2,
                        "SOL/USDT": 1.1,
                        "SUI/USDT": 0.5543,
                        "XRP/USDT": 1.0,
                    },
                    "risk_parity_symbol_weights": {"SOL/USDT": 0.8085, "XRP/USDT": 0.1915},
                    "portfolio_sharpe": 0.766,
                    "portfolio_max_dd_pct": 1.543,
                    "daily_corr": -0.007,
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("QUANT_LOCAL_STATE_DIR", str(st))

    reader = TelemetryReader()
    reader.base_dir = tmp_path

    bf = reader.get_brain_forensics()
    assert bf["success"] is True
    assert bf["surrogate_model"]["active"] is True
    assert bf["surrogate_model"]["recommended_corr_threshold"] == 0.15
    assert bf["surrogate_model"]["corr_auc"] == 0.882
    assert bf["continuous_feedback"]["cooled_down_regions"] == ["USA"]

    co = reader.get_crypto_portfolio_overview()
    assert co["success"] is True
    assert co["continuous_feedback"]["symbol_risk_multipliers"]["SUI/USDT"] == 0.5543
    assert co["continuous_feedback"]["daily_corr"] == -0.007

    repo_root = Path(__file__).resolve().parents[1]
    brain_js = (repo_root / "web_ui" / "static" / "js" / "brain_panel.js").read_text(encoding="utf-8")
    crypto_js = (repo_root / "web_ui" / "static" / "js" / "crypto_panel.js").read_text(encoding="utf-8")
    assert "recommended_corr_threshold" in brain_js
    assert "corrAUC=" in brain_js
    assert "continuous_feedback" in crypto_js
    assert "symbol_risk_multipliers" in crypto_js
