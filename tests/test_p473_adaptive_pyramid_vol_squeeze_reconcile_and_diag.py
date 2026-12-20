from __future__ import annotations

import os

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from crypto_trading.prejudge_gate import build_strategy_for_profile
from crypto_trading.reconciliation_service import reconcile_sqlite_ledger
from crypto_trading.strategies.vol_squeeze_funding_strategy import VolSqueezeFundingStrategy
from notifications import line_bot_handler as lbh
from web_ui.telemetry_reader import TelemetryReaderMixin
from worldquant_brain.alpha_factory_v2 import (
    AdaptivePyramidFeedbackScheduler,
    compute_adaptive_region_dataset_weights,
    get_regional_margin_targets,
)
from worldquant_brain.two_stage_funnel import get_regional_margin_floor


def test_p473_adaptive_scheduler_cools_saturated_usa_and_boosts_blank_pyramids(tmp_path: Path) -> None:
    db = tmp_path / "alpha_vault.db"
    conn = sqlite3.connect(str(db))
    conn.execute(
        """
        CREATE TABLE funnel_reference_db (
            sim_hash TEXT, expression TEXT, skeleton TEXT, settings_json TEXT,
            dataset_id TEXT, probe TEXT, stage TEXT, alpha_id TEXT,
            outcome TEXT, reason TEXT, sharpe REAL, fitness REAL,
            turnover REAL, margin REAL, updated_at TEXT
        )
        """
    )
    rows = []
    for i in range(200):
        rows.append(
            (
                f"u{i}",
                "vector_neut(rank(close), rank(returns))",
                "s",
                json.dumps({"region": "USA", "delay": 1}),
                "ai_tuned_pool",
                "p",
                "AI_TUNED_RESCUE",
                "",
                "REJECTED",
                "PROD_CORRELATION",
                0.1,
                0.05,
                0.2,
                0.0001,
                "2026-12-19 08:00:00",
            )
        )
    for i in range(10):
        rows.append(
            (
                f"i{i}",
                "group_rank(ts_zscore(fnd2_ebitda, 60), industry)",
                "s",
                json.dumps({"region": "IND", "delay": 1}),
                "fundamental2",
                "p",
                "STAGE2_FULL_PROMOTE",
                f"a{i}",
                "PASSED",
                "QUALIFIED",
                2.5,
                1.8,
                0.18,
                0.0012,
                "2026-12-19 08:00:00",
            )
        )
    conn.executemany(
        "INSERT INTO funnel_reference_db VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        rows,
    )
    conn.commit()
    conn.close()

    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    (dp / "brain_pending_status.json").write_text(
        json.dumps(
            {
                "pyramid_coverage": {
                    "missing_targets": [
                        {"region": "AMR", "delay": 1, "category": "model", "have": 0, "target": 3, "deficit": 3},
                        {"region": "GLB", "delay": 1, "category": "analyst", "have": 0, "target": 3, "deficit": 3},
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    (dp / "failed_checks_feedback.json").write_text(
        json.dumps({"failure_code_counts": {"PROD_CORRELATION": 60, "CLUSTER_TEST": 15, "HIGH_TURNOVER": 10}}),
        encoding="utf-8",
    )

    res = compute_adaptive_region_dataset_weights(
        db_path=db,
        root=tmp_path,
        regions=["USA", "IND", "AMR", "GLB"],
        feedback_path=dp / "failed_checks_feedback.json",
    )
    assert res["region_scores"]["USA"]["cooled_down"] is True
    assert res["region_scores"]["AMR"]["score"] > res["region_scores"]["USA"]["score"]
    assert res["region_scores"]["GLB"]["score"] > res["region_scores"]["USA"]["score"]
    assert any(c["region"] == "USA" and c["dataset_id"] == "ai_tuned_pool" for c in res["cooldown_combos"])
    assert get_regional_margin_targets("USA") == (0.0005, 0.0010)
    assert get_regional_margin_targets("EUR") == (0.0008, 0.0015)
    assert get_regional_margin_floor("USA") == 0.0005
    assert get_regional_margin_floor("EUR") == 0.0008

    sched = AdaptivePyramidFeedbackScheduler(db_path=db, root=tmp_path)
    assert sched.is_combo_cooled_down("USA", "ai_tuned_pool", "orthogonal") is True
    ring = sched.build_weighted_ring(["USA", "IND", "AMR", "GLB"])
    assert ring[0] in ("AMR", "GLB", "IND")


def _make_synth_ohlcv(n: int = 240, *, funding: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    idx = pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC")
    base = np.full(n, 100.0)
    for i in range(1, n):
        step = rng.normal(0.0, 0.05) if i < 140 else (0.75 if i == 140 else rng.normal(0.15, 0.25))
        base[i] = max(10.0, base[i - 1] + step)
    df = pd.DataFrame(
        {
            "Open": base - 0.1,
            "High": base + 0.3,
            "Low": base - 0.3,
            "Close": base + 0.1,
            "Volume": np.where(np.arange(n) >= 138, 2500.0, 800.0),
            "FUNDING_RATE": np.full(n, funding),
            "OPEN_INTEREST": np.linspace(1000.0, 1500.0, n),
        },
        index=idx,
    )
    return df


def test_p473_vol_squeeze_funding_is_causal_and_blocks_crowded_funding() -> None:
    strat, fee, slip, mode = build_strategy_for_profile("vol_squeeze_funding_1h", timeframe="1h")
    assert isinstance(strat, VolSqueezeFundingStrategy)
    assert mode == "MAKER_ENTRY_TAKER_SL"
    assert fee > 0.0 and slip >= 0.0

    df_a = _make_synth_ohlcv(220, funding=-0.0001)
    df_b = df_a.copy()
    df_b.iloc[160:, df_b.columns.get_loc("Close")] *= 2.5
    df_b.iloc[160:, df_b.columns.get_loc("High")] *= 2.5

    sig_a = strat.generate_signals(df_a)
    sig_b = strat.generate_signals(df_b)
    np.testing.assert_allclose(
        sig_a["signal"].iloc[:160].to_numpy(),
        sig_b["signal"].iloc[:160].to_numpy(),
        atol=1e-12,
    )

    df_crowded = _make_synth_ohlcv(220, funding=0.0008)
    sig_crowded = strat.generate_signals(df_crowded)
    assert (sig_crowded["signal"] > 0.0).sum() == 0


def test_p473_reconcile_sqlite_ledger_dry_run_apply_and_idempotency(tmp_path: Path) -> None:
    db = tmp_path / "system_state.db"
    conn = sqlite3.connect(str(db))
    conn.execute(
        "CREATE TABLE orders (id INTEGER PRIMARY KEY, exchange_order_id TEXT, symbol TEXT, side TEXT, amount REAL, status TEXT, fee REAL, timestamp TEXT)"
    )
    conn.execute(
        "CREATE TABLE idempotent_orders (client_order_id TEXT PRIMARY KEY, exchange_order_id TEXT, symbol TEXT, side TEXT, amount REAL, state TEXT, updated_at TEXT)"
    )
    conn.execute(
        "CREATE TABLE trade_logs (id INTEGER PRIMARY KEY, action TEXT, pnl REAL, exchange_order_id TEXT, timestamp TEXT)"
    )
    conn.execute(
        "INSERT INTO orders VALUES (1, 'EOID_1', 'LINK/USDT', 'SELL', 101.44, 'FILLED', 0.16, '2026-12-18 21:33:42')"
    )
    conn.execute(
        "INSERT INTO idempotent_orders VALUES ('CID_1', 'EOID_1', 'LINK/USDT', 'SELL', 275.88, 'FILLED', '2026-12-18 21:33:42')"
    )
    conn.execute(
        "INSERT INTO trade_logs VALUES (1, 'CLOSE', -10.5, '', '2026-12-18 21:33:42')"
    )
    conn.commit()
    conn.close()

    ex_inc = {
        "realized_pnl_usdt": 100.0,
        "commission_usdt": -10.0,
        "funding_fee_usdt": 4.3231,
        "net_income_usdt": 94.3231,
        "records_count": 1000,
        "window_start_utc": "2026-12-11T15:42:00Z",
        "truncated": True,
    }

    dry = reconcile_sqlite_ledger(db, exchange_income=ex_inc, apply=False)
    assert dry["ok"] is True
    assert dry["partial_fill_mismatch_count"] == 1
    assert dry["missing_eoid_closes"] == 1
    assert dry["funding_delta_usdt"] == 4.3231
    assert dry["applied_count"] == 0

    app1 = reconcile_sqlite_ledger(db, exchange_income=ex_inc, apply=True)
    assert app1["applied_count"] == 2

    app2 = reconcile_sqlite_ledger(db, exchange_income=ex_inc, apply=True)
    assert app2["partial_fill_mismatch_count"] == 0
    assert app2["funding_delta_usdt"] == 0.0
    assert app2["applied_count"] == 0


def test_p473_webui_forensics_overview_and_line_diag_command(tmp_path: Path, monkeypatch) -> None:
    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    (dp / "brain_pending_status.json").write_text(
        json.dumps(
            {
                "updated_at_taipei": "2026-12-19 19:00:00+08:00",
                "miner_stats": {"mined": 1000, "completed": 700, "near_miss": 70, "seeds_promoted": 10, "accepted": 2, "submitted": 1},
                "pyramid_coverage": {"filled_pyramids": 3, "total_blueprint_pyramids": 31, "missing_targets": []},
            }
        ),
        encoding="utf-8",
    )
    (dp / "failed_checks_feedback.json").write_text(
        json.dumps({"failure_code_counts": {"PROD_CORRELATION": 55, "HIGH_TURNOVER": 12}}),
        encoding="utf-8",
    )
    (dp / "approved_crypto_profiles.json").write_text(
        json.dumps(
            {
                "live_order_entry_approved": False,
                "profiles": [
                    {"symbol": "SOLUSDT", "timeframe": "15m", "strategy_name": "fib_condprob_15m", "verdict": "PROMOTE"}
                ],
            }
        ),
        encoding="utf-8",
    )
    (dp / "crypto_pnl_status.json").write_text(
        json.dumps(
            {
                "exchange": {"monitored_symbols": ["SOL/USDT"]},
                "reconciliation": {"sqlite_clean_realized_pnl_usdt": -137.4, "exchange_recent_net_usdt": 162.86, "partial_fill_qty_mismatches": 0},
            }
        ),
        encoding="utf-8",
    )
    (dp / "crypto_strategy_correlation.json").write_text(
        json.dumps({"pairwise_correlation": {"a": {"a": 1.0}}, "portfolio_summary": {"avg_sharpe": 2.1}}),
        encoding="utf-8",
    )

    monkeypatch.setenv("QUANT_LOCAL_STATE_DIR", str(tmp_path / "state"))

    class _DummyReader(TelemetryReaderMixin):
        base_dir = tmp_path

    r = _DummyReader()
    bf = r.get_brain_forensics()
    assert bf["success"] is True
    assert bf["pyramid_total"] >= 30
    assert bf["funnel_24h"]["completed"] == 700
    assert bf["funnel_24h"]["near_miss"] == 70

    co = r.get_crypto_portfolio_overview()
    assert co["success"] is True
    assert co["live_order_entry_approved"] is False
    assert co["whitelist_count"] == 1
    assert co["reconciliation"]["in_sync"] is True

    server_src = Path(r"C:\quant\炒幣\web_ui\server.py").read_text(encoding="utf-8")
    assert '"/api/brain/forensics"' in server_src
    assert '"/api/crypto/portfolio_overview"' in server_src

    for alias in ("診斷", "日報", "diag", "funnel"):
        replies: list[list[str]] = []
        out = lbh.handle_line_text_command(
            alias,
            user_id=os.getenv("LINE_USER_ID", ""), reply_token="rt_diag",
            root=tmp_path,
            state_dir=dp,
            replier=lambda _rt, msgs: replies.append(msgs),
        )
        assert out["ok"] is True
        assert out["action"] == "DEEP_DIAGNOSTIC"
        assert replies and "BRAIN 24h 漏斗" in replies[0][0]
        assert "Pyramid" in replies[0][0]
        assert "帳本對帳" in replies[0][0]
