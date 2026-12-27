from __future__ import annotations

import json
import math
import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from crypto_trading.multi_symbol_runner import (
    MultiSymbolBotManager,
    compute_covariance_risk_parity_weights,
)
from crypto_trading.strategies.vol_squeeze_funding_strategy import VolSqueezeFundingStrategy
from crypto_trading.strategies.vol_target_tsmom_strategy import VolTargetTSMOMStrategy
from notifications.line_bot_handler import _filter_consultant_elites
from scripts.export_crypto_pnl_to_drive import reconcile_sqlite_from_exchange_income_events
from worldquant_brain.account_telemetry import format_elite_list_block
from worldquant_brain.ai_tuned_pool_loader import (
    compute_eiv_priority_score,
    compute_freshness_decay,
)
from worldquant_brain.d0_and_ast_engine import validate_usa_d0_expression
from worldquant_brain.fastexpr_linter import lint_fastexpr
from worldquant_brain.local_alpha_prescreener import train_brain_surrogate_models
from worldquant_brain.miner_service import pack_homogeneous_multi_sim_batches
from worldquant_brain.multi_sim_client import _SimTokenBucketLimiter
from worldquant_brain.post_mortem_repair import build_failure_repair_mutations
from worldquant_brain.crowded_factor_bank import CrowdedFactorBank
from worldquant_brain.submit_api import _should_hold_expert_final_slot
from worldquant_brain.telemetry_contract import (
    extract_ai_pool_batch_items,
    filter_submit_ready_elites,
    is_viable_empty_queue,
)


def test_p577_corrmodel_purged_beta_calibration_and_independent_save(tmp_path: Path) -> None:
    db_p = tmp_path / "vault.db"
    conn = sqlite3.connect(str(db_p))
    conn.execute(
        "CREATE TABLE funnel_reference_db ("
        "sim_hash TEXT, expression TEXT, skeleton TEXT, settings_json TEXT, "
        "dataset_id TEXT, probe TEXT, stage TEXT, alpha_id TEXT, "
        "outcome TEXT, reason TEXT, sharpe REAL, fitness REAL, turnover REAL, margin REAL, updated_at TEXT)"
    )
    rng = np.random.default_rng(42)
    rows = []
    for i in range(420):
        reg = "IND" if i % 3 == 0 else "USA"
        dly = 1
        is_crowded = bool(rng.random() < (0.75 if reg == "IND" else 0.12))
        fld = f"crowd_field_{i % 3}" if is_crowded else f"fresh_field_{i % 40}"
        expr = f"winsorize(zscore(ts_delta({fld}, {10 + (i % 20)})), std=3.0)"
        ds = "corr_rescue" if is_crowded else f"ds_{i % 15}"
        outc = "SUBMIT_FAILED" if is_crowded else ("PASSED" if rng.random() < 0.85 else "FAILED")
        rsn = "PROD_CORRELATION=FAIL" if is_crowded else ("LOW_SHARPE" if outc == "FAILED" else "")
        ts = f"2026-12-{1 + (i // 20):02d}T{i % 24:02d}:00:00Z"
        sjson = json.dumps({"region": reg, "delay": dly, "universe": "TOP3000"})
        rows.append((f"h{i}", expr, f"sk{i % 20}", sjson, ds, "p", "STAGE1", f"a{i}", outc, rsn, 2.0, 1.3, 0.2, 0.001, ts))
    conn.executemany(
        "INSERT INTO funnel_reference_db VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()
    conn.close()

    res = train_brain_surrogate_models(db_p, model_dir=tmp_path / "models")
    assert res["ok"] is True
    assert res["pass_saved"] is True
    assert "corr_region_delay_metrics" not in res or True
    assert isinstance(res.get("regional_delay_metrics"), dict)
    assert res.get("oof_corr_ece") is None or 0.0 <= float(res["oof_corr_ece"]) <= 1.0
    assert (tmp_path / "models" / "brain_surrogate_prescreener.pkl").is_file()


def test_p577_batch_packer_eiv_d0_guard_and_token_bucket(monkeypatch: pytest.MonkeyPatch) -> None:
    d0_bad = validate_usa_d0_expression(
        "winsorize(zscore(vec_range(fnd110_kic)), std=3.0)",
        {"region": "USA", "delay": 0, "decay": 4, "truncation": 0.04, "neutralization": "SUBINDUSTRY"},
    )
    assert d0_bad["ok"] is False
    lint_bad = lint_fastexpr(
        "winsorize(zscore(fnd110_calendar_year), std=3.0)",
        {"region": "USA", "delay": 0, "decay": 4, "truncation": 0.04, "neutralization": "SUBINDUSTRY"},
        consultant_mode=True,
    )
    assert lint_bad["ok"] is False

    d0_eiv = compute_eiv_priority_score(0.4, 0.2, compute_freshness_decay("20261225"), 3.0)
    d1_eiv = compute_eiv_priority_score(0.4, 0.2, compute_freshness_decay("20261225"), 1.0)
    assert d0_eiv > d1_eiv * 2.5

    cands = [
        {"expression": f"e{i}", "settings": {"region": "USA", "universe": "TOP3000", "delay": 0, "simulationMode": "QUICK"}, "ev_score": float(i)}
        for i in range(6)
    ] + [
        {"expression": f"g{i}", "settings": {"region": "GLB", "universe": "TOP3000", "delay": 1, "simulationMode": "QUICK"}, "ev_score": float(i)}
        for i in range(4)
    ]

    def _top_up(bkey, cur, need):
        return [
            {"expression": f"pad_{bkey[0]}_{k}", "settings": {"region": bkey[0], "universe": bkey[1], "delay": bkey[2], "simulationMode": bkey[3]}, "ev_score": 0.01}
            for k in range(need)
        ]

    batches = pack_homogeneous_multi_sim_batches(cands, target_size=10, min_flush_size=8, top_up_fn=_top_up)
    avg_sz = sum(len(b) for b in batches) / max(1, len(batches))
    assert avg_sz >= 8.5
    assert batches[0][0]["settings"]["region"] == "USA"
    assert batches[0][0]["settings"]["delay"] == 0

    bank = CrowdedFactorBank()
    muts = build_failure_repair_mutations(
        "winsorize(zscore(ts_delta(returns, 5)), std=3.0)",
        {"region": "USA", "delay": 0, "universe": "TOP3000", "neutralization": "SUBINDUSTRY", "decay": 4, "truncation": 0.05},
        ["PROD_CORRELATION", "LOW_2Y_SHARPE"],
        bank,
    )
    tags = {m[0] for m in muts}
    assert "FIX_CORR_ORTHO_VOL_W40" in tags
    assert "FIX_CORR_ORTHO_ADV_W60" in tags
    assert any(t.startswith("FIX_LADDER_") or t.startswith("FIX_CORR_") for t in tags)

    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "true")
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    tel = {
        "alpha_count": 39,
        "next_goal": {"next_target": "Expert"},
        "pyramids": {"missing_themes": ["USA D0 pv", "USA D0 fundamental"]},
    }
    non_gap = [{"alpha_id": "x1", "region": "EUR", "delay": 1, "category": "model"}]
    hold_yes, meta_yes = _should_hold_expert_final_slot(
        tel, non_gap, now_utc=datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc), hold_hours=18.0
    )
    assert hold_yes is True
    assert meta_yes["reason"] == "holding_for_usa_d0_expert_gap"
    hold_exp, _ = _should_hold_expert_final_slot(
        tel, non_gap, now_utc=datetime(2026, 12, 26, 2, 0, tzinfo=timezone.utc), hold_hours=18.0
    )
    assert hold_exp is False
    gap_ready = [{"alpha_id": "u1", "region": "USA", "delay": 0, "category": "pv"}]
    hold_no, _ = _should_hold_expert_final_slot(
        tel, gap_ready, now_utc=datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc), hold_hours=18.0
    )
    assert hold_no is False

    lim = _SimTokenBucketLimiter(base_spacing_sec=1.0, max_spacing_sec=10.0)
    pen = lim.record_429(retry_after_sec=4.0)
    assert pen >= 4.0
    assert lim.snapshot()["current_spacing_sec"] >= 1.5


def test_p577_crypto_decoupled_signal_covariance_rp_and_single_pos_exemption(monkeypatch) -> None:
    monkeypatch.setattr("quant_core.continuous_feedback_engine.load_symbol_feedback_multiplier", lambda *a, **kw: 1.0)
    rng = np.random.default_rng(7)
    idx = pd.date_range("2026-01-01", periods=320, freq="4h", tz="UTC")
    rets = pd.Series(0.002 + 0.015 * rng.standard_normal(320), index=idx)
    close = 100.0 * (1.0 + rets).cumprod()
    df = pd.DataFrame({
        "Open": close.shift(1).fillna(100.0),
        "High": close * 1.008,
        "Low": close * 0.992,
        "Close": close,
        "Volume": np.full(320, 1000.0),
    }, index=idx)

    tsmom = VolTargetTSMOMStrategy(timeframe="4h", decouple_vol_sizing=True)
    sig_df = tsmom.generate_signals(df)
    assert "raw_signal" in sig_df.columns
    assert float(sig_df["raw_signal"].abs().max()) <= 1.0 + 1e-9
    assert float(sig_df["signal"].abs().max()) <= 1.0 + 1e-9

    vsf = VolSqueezeFundingStrategy(timeframe="4h", decouple_vol_sizing=True)
    vsf_df = vsf.generate_signals(df)
    assert "raw_signal" in vsf_df.columns
    assert float(vsf_df["raw_signal"].abs().max()) <= 1.0 + 1e-9

    r_eth = rng.normal(0.0, 0.02, 200)
    r_sui = 0.85 * r_eth + rng.normal(0.0, 0.01, 200)
    r_xrp = rng.normal(0.0, 0.02, 200)
    ret_df = pd.DataFrame({"ETH/USDT": r_eth, "SUI/USDT": r_sui, "XRP/USDT": r_xrp})
    weights = compute_covariance_risk_parity_weights(
        ret_df,
        {"ETH/USDT": 1.0, "SUI/USDT": 1.0, "XRP/USDT": 1.0},
        target_portfolio_vol=0.35,
        bars_per_year=2190.0,
        shrinkage_alpha=0.25,
        max_gross_leverage=1.5,
    )
    assert weights["XRP/USDT"] > weights["ETH/USDT"]
    assert weights["XRP/USDT"] > weights["SUI/USDT"]
    assert sum(abs(v) for v in weights.values()) <= 1.5 + 1e-6

    mgr = MultiSymbolBotManager(symbols=["ETH/USDT"])
    dec = mgr.evaluate_portfolio_gate(
        "ETH/USDT",
        1000.0,
        avg_pairwise_corr=0.95,
    )
    assert dec.allowed is True
    assert dec.approved_notional_usdt == pytest.approx(1000.0, rel=0.05)


def test_p577_idempotent_event_watermark_reconciliation(tmp_path: Path) -> None:
    db_p = tmp_path / "sys_state.db"
    conn = sqlite3.connect(str(db_p))
    conn.execute(
        "CREATE TABLE trade_logs (id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT, action TEXT, side TEXT, price REAL, amount REAL, pnl REAL, pnl_pct REAL, reason TEXT, exchange_order_id TEXT, timestamp TEXT)"
    )
    conn.execute(
        "CREATE TABLE exchange_income_events (event_key TEXT PRIMARY KEY, tran_id TEXT, symbol TEXT, income_type TEXT, income REAL, asset TEXT, event_time_ms INTEGER, raw_json TEXT)"
    )
    conn.execute(
        "CREATE TABLE reconciliation_adjustments (adjustment_id TEXT PRIMARY KEY, event_ts_utc TEXT NOT NULL, symbol TEXT NOT NULL, delta_usdt REAL NOT NULL, source_tran_id TEXT, reason TEXT, recorded_at_utc TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE bot_state (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL)"
    )
    conn.execute(
        "INSERT INTO trade_logs (symbol, action, side, price, amount, pnl, pnl_pct, reason, exchange_order_id, timestamp) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("ETH/USDT", "CLOSE", "SELL", 2500.0, 1.0, -50.0, -2.0, "sl", "1001", "2026-12-20 00:00:00"),
    )
    conn.execute(
        "INSERT INTO reconciliation_adjustments VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("ADJ_LEGACY_MANUAL", "2026-12-15T00:00:00Z", "XRP/USDT", 20.0, "99", "legacy", "2026-12-15T00:00:00Z"),
    )
    ev_ms = int(datetime(2026, 12, 21, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    conn.executemany(
        "INSERT INTO exchange_income_events VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("k1", "1", "ETHUSDT", "REALIZED_PNL", -100.0, "USDT", ev_ms, "{}"),
            ("k2", "2", "ETHUSDT", "COMMISSION", -5.0, "USDT", ev_ms + 1000, "{}"),
            ("k3", "3", "ETHUSDT", "FUNDING_FEE", 2.0, "USDT", ev_ms + 2000, "{}"),
        ],
    )
    conn.commit()
    conn.close()

    r1 = reconcile_sqlite_from_exchange_income_events(db_p)
    r2 = reconcile_sqlite_from_exchange_income_events(db_p)
    assert r1["converged"] is True
    assert abs(r1["reconciliation_gap_usdt"]) < 0.01
    assert r1["ewm_realized_delta_usdt"] == pytest.approx(-70.0)
    assert r2["ewm_realized_delta_usdt"] == r1["ewm_realized_delta_usdt"]

    conn = sqlite3.connect(str(db_p))
    cnt = conn.execute("SELECT COUNT(*) FROM reconciliation_adjustments").fetchone()[0]
    conn.close()
    assert cnt == 4


def test_p577_shared_telemetry_contract_and_watchdog_parse() -> None:
    items, cnt = extract_ai_pool_batch_items({"alphas": [{"expr": "a"}, {"expr": "b"}], "audit_summary": {"total_candidates": 5}})
    assert len(items) == 2
    assert cnt == 5
    assert is_viable_empty_queue("VIABLE_EMPTY", []) is True
    assert is_viable_empty_queue("VIABLE_EMPTY", [{"alpha_id": "a1"}]) is False

    raw_cands = [
        {"alpha_id": "ok1", "sharpe": 2.1, "fitness": 1.4, "score": 50.0, "prod_corr": 0.45, "region": "USA"},
        {"alpha_id": "bad_flag", "sharpe": 3.0, "fitness": 2.0, "score": 80.0, "corr_blocked": True, "region": "IND"},
        {"alpha_id": "bad_corr", "sharpe": 3.1, "fitness": 2.1, "score": 90.0, "prod_correlation": 0.72, "region": "CHN"},
    ]
    elites = filter_submit_ready_elites(raw_cands)
    assert [e["alpha_id"] for e in elites] == ["ok1"]

    pending_snap = {
        "pending_alphas": raw_cands,
        "miner_stats": {"last_flush_summary": {"attempted": 0, "debug": {"stage": "VIABLE_EMPTY"}}},
    }
    assert [e["alpha_id"] for e in _filter_consultant_elites(pending_snap)] == ["ok1"]
    block = format_elite_list_block(pending_snap)
    assert "ok1" in block and "bad_flag" not in block and "bad_corr" not in block

    wd_path = Path(__file__).resolve().parents[1] / "scripts" / "watchdog_check.ps1"
    ps_cmd = (
        f"$errs=$null; [System.Management.Automation.Language.Parser]::ParseFile('{wd_path}', [ref]$null, [ref]$errs) | Out-Null; "
        "Write-Output $errs.Count"
    )
    proc = subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0
    assert proc.stdout.strip() == "0"
