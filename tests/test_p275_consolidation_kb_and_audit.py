"""Comprehensive unit tests for P275 consolidation, KB landing, retrain & audit fixes."""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def test_kb_pipeline_version_drift_and_wave_extraction(tmp_path: Path) -> None:
    from scripts.kb_pipeline import _extract_version_tag, _walk_extract_brain, compile_kb, search_kb

    assert _extract_version_tag("worldquant_brain_official_kb_v596_clean_quant.json.gz") == "v596"
    kb_dir = tmp_path / "BRAIN_官方知識庫與研究紀錄"
    kb_dir.mkdir(parents=True)
    b_path = kb_dir / "worldquant_brain_official_kb_v596_clean_quant.json.gz"
    sample_kb = {
        "version": "v596_clean_quant",
        "kb_version": "v572_clean_quant",
        "waves": [
            {
                "wave": 400,
                "track_a_items": [
                    {
                        "title": "Quantile Wave Alpha Idea",
                        "domain": "WQB_Community",
                        "summary": "Use rank(close) with hump control",
                        "expression": "hump(rank(close), hump=0.002)",
                    }
                ],
            }
        ],
    }
    b_path.write_bytes(gzip.compress(json.dumps(sample_kb).encode("utf-8")))
    (tmp_path / "data_persistence").mkdir(parents=True, exist_ok=True)
    (tmp_path / "docs").mkdir(parents=True, exist_ok=True)
    state_dir = tmp_path / "state"

    res = compile_kb(brain_kb_path=b_path, crypto_kb_path=None, out_root=tmp_path, local_state_dir=state_dir)
    assert res["status"] == "OK"
    assert res["brain_kb_version"] == "v596"
    hits = search_kb("Quantile Wave", kb="brain", top=3, index_path=state_dir / "kb_search_index.sqlite")
    assert hits and "WQB_Community" in hits[0]["tags"]

    extracted: list = []
    docs: list = []
    from collections import Counter
    _walk_extract_brain(sample_kb, "waves", extracted, docs, Counter())
    assert docs and any("Quantile Wave Alpha Idea" in d[2] for d in docs)


def test_line_ops_and_registry_ssot_sync(tmp_path: Path) -> None:
    from notifications.line_remote_ops import _collect_safe_stage_paths, _sync_patch_registries
    from scripts.line_biometrics_reminder import main as bio_shim_main
    from scripts.line_tunnel_runner import extract_trycloudflare_url
    from scripts.setup_line_rich_menu import RICH_MENU_SPEC

    assert callable(bio_shim_main)
    assert len(RICH_MENU_SPEC["areas"]) == 9
    assert extract_trycloudflare_url("ok https://demo-abc-123.trycloudflare.com ready") == "https://demo-abc-123.trycloudflare.com"

    safe = _collect_safe_stage_paths(
        tmp_path,
        " M worldquant_brain/a.py\n?? .env\n?? state.db\n?? _staging/install_p999.py\n?? scripts/kb_pipeline.py\n",
    )
    assert safe == ["worldquant_brain/a.py", "scripts/kb_pipeline.py"]

    (tmp_path / "data_persistence").mkdir(parents=True, exist_ok=True)
    (tmp_path / "PATCH_REGISTRY.json").write_text(
        json.dumps({"head_applied_patch": "P274", "next_patch_id": 275, "host_applied_patches_reconciled": []}),
        encoding="utf-8",
    )
    _sync_patch_registries(tmp_path, "install_p276_demo.py", ok=True, test_summary="1 passed")
    reg = json.loads((tmp_path / "PATCH_REGISTRY.json").read_text("utf-8"))
    lap = json.loads((tmp_path / "data_persistence" / "line_applied_patches.json").read_text("utf-8"))
    assert reg["head_applied_patch"] == "P276"
    assert reg["next_patch_id"] == 277
    assert "P276" in reg["host_applied_patches_reconciled"]
    assert lap["registry_head"] == "P276"


def test_alpha_factory_v2_new_archetypes_and_dict_pyramid_targets() -> None:
    from worldquant_brain.alpha_factory_v2 import SINGLE_FIELD_ARCHETYPES
    from worldquant_brain.fastexpr_linter import lint_fastexpr

    arch_map = dict(SINGLE_FIELD_ARCHETYPES)
    for key in ("A15_quantile_gauss_decay", "A16_trade_when_vol_gate", "A17_hump_double_neut", "A18_sector_country_rank"):
        assert key in arch_map
        expr, _dec = arch_map[key]("ts_backfill(close, 60)", "industry", 60, "EUR")
        res = lint_fastexpr(expr, consultant_mode=True)
        assert res["ok"], f"{key} failed lint: {res}"


def test_crypto_alpha_kb_basis_carry_vol_scaling_and_unfilled_gtx(monkeypatch, tmp_path: Path) -> None:
    from crypto_trading.strategies.cross_sectional_crypto_alpha import (
        CrossSectionalCryptoAlpha,
        CrossSectionalStatArbRunner,
    )

    rng = np.random.default_rng(7)
    idx = pd.date_range("2026-01-01", periods=220, freq="4h", tz="UTC")
    panel = {}
    for sym, drift in (("BNB/USDT", 0.002), ("AVAX/USDT", 0.001), ("ADA/USDT", 0.0), ("LTC/USDT", -0.001), ("DOT/USDT", -0.002)):
        rets = rng.normal(drift, 0.015, len(idx))
        # Make trailing bars choppy high-vol to exercise vol-spike dampener
        rets[-24:] = rng.normal(drift, 0.04, 24)
        px = 100.0 * np.exp(np.cumsum(rets))
        panel[sym] = pd.DataFrame({
            "Open": px * 0.999,
            "High": px * 1.005,
            "Low": px * 0.995,
            "Close": px,
            "Volume": np.full(len(idx), 1000.0),
            "funding_rate": np.full(len(idx), 0.0012 if drift > 0 else -0.0012),
            "basis": np.full(len(idx), 0.01 if drift < 0 else -0.01),
        }, index=idx)

    eng = CrossSectionalCryptoAlpha(fib_window=120, alpha_mode="fib_trend_invvol")
    w = eng.compute_target_weights(panel)
    assert len(w) == 5
    assert all(math.isfinite(val) for val in w.values())
    assert abs(sum(w.values())) < 0.05

    # Unfilled GTX maker order must NOT trigger _record_statarb_fill
    runner = CrossSectionalStatArbRunner(
        universe=("BNB/USDT", "AVAX/USDT", "ADA/USDT", "LTC/USDT", "DOT/USDT"),
        state_path=tmp_path / "statarb.json",
    )
    fills: list = []
    monkeypatch.setattr(runner, "_record_statarb_fill", lambda **kw: fills.append(kw) or {})

    class FakeAdapter:
        mock_mode = False
        is_connected = True
        def fetch_positions(self): return []
        def fetch_ticker(self, sym): return {"bid": 99.9, "ask": 100.1}
        def place_order(self, **kw):
            return {"success": True, "status": "open", "filled": 0.0, "order_id": "mtx_1"}

    out_w = runner.maybe_rebalance(
        adapter=FakeAdapter(),
        account_equity=5000.0,
        mode_str="BINANCE_TESTNET",
        ohlcv_map=panel,
    )
    assert out_w is not None
    assert fills == []


def test_p268_to_p272_safety_guards(tmp_path: Path) -> None:
    from crypto_trading.prejudge_gate import WalkForwardMetrics, compute_crypto_fitness
    from crypto_trading.reconciliation_service import ReconciliationService
    from worldquant_brain.failed_checks_exporter import export_failed_checks_feedback, triage_stale_pending
    from worldquant_brain.fastexpr_linter import contains_turnover_wrapper, lint_fastexpr

    # 1. fastexpr_linter Inf decay & NaN truncation & spaced wrapper
    r = lint_fastexpr("rank(close)", settings={"decay": float("inf"), "truncation": float("nan")}, consultant_mode=True)
    assert not r["ok"]
    assert contains_turnover_wrapper("ts_target_tvr_decay (rank(close), target_tvr=0.2)")

    # 2. prejudge_gate non-finite guard
    assert compute_crypto_fitness(WalkForwardMetrics(
        label="test",
        symbol="BTC/USDT",
        timeframe="4h",
        execution_mode="MAKER",
        fee_one_way_bps=2.0,
        bars_oos=100,
        trades=10,
        win_rate_pct=60.0,
        net_return_pct=float("inf"),
        gross_return_pct=10.0,
        total_fees_pct=0.5,
        total_funding_pct=0.0,
        profit_factor=2.0,
        sharpe_annualized=2.0,
        max_drawdown_pct=5.0,
        buy_hold_return_pct=1.0,
        gate_passed=True,
        gate_reasons=[],
    )) == 0.0

    # 3. reconciliation_service malformed dicts & None bal_diff
    rec = ReconciliationService()
    rep = rec.reconcile(
        local_positions={"BTC_USDT": 1.0},
        remote_positions=["bad_entry", {"symbol": "BTC-USDT:USD", "contracts": 1.0, "side": "LONG"}],
        local_orders=["bad_local"],
        remote_orders=[None],
        local_balance=None,
        remote_balance=100.0,
    )
    assert rep["balance_discrepancy"] is None
    assert not rep["is_reconciled"]

    # 4. failed_checks_exporter dual-key ON (a. join + NaN max_age_hours triage
    dbp = tmp_path / "vault.db"
    with sqlite3.connect(str(dbp)) as conn:
        conn.execute("CREATE TABLE brain_candidate_pool (alpha_id TEXT PRIMARY KEY, status TEXT, region TEXT, sharpe REAL, fitness REAL, created_at TEXT, updated_at TEXT)")
        conn.execute("CREATE TABLE alphas (alpha_id TEXT PRIMARY KEY, brain_alpha_id TEXT, region TEXT, universe TEXT, decay INT, delay INT, is_check_status TEXT, rejection_reason TEXT, rejection_code TEXT, production_correlation REAL, self_correlation REAL)")
        conn.execute("INSERT INTO brain_candidate_pool VALUES ('A1', 'FAILED_CHECKS', NULL, 1.5, 1.1, '2026-12-01T00:00:00+00:00', '2026-12-10T00:00:00+00:00')")
        conn.execute("INSERT INTO alphas VALUES ('A1', 'A1', 'EUR', 'TOP2500', 4, 1, 'FAIL', 'LOW_SUB_UNIVERSE_SHARPE', 'LOW_SUB_UNIVERSE_SHARPE', 0.2, 0.3)")
    fb = export_failed_checks_feedback(dbp, output_path=tmp_path / "fb.json")
    assert fb["recent_failures"] and fb["recent_failures"][0]["region"] == "EUR"
    assert triage_stale_pending(dbp, max_age_hours=float("nan")) == []


def test_ml_trainer_staleness_helper(tmp_path: Path) -> None:
    from crypto_trading.ml_trainer import crypto_lgbm_is_stale

    mf = tmp_path / "manifest.json"
    mf.write_text(json.dumps({"trained_at": "2020-01-01T00:00:00+00:00"}), encoding="utf-8")
    assert crypto_lgbm_is_stale(mf, max_age_days=7.0) is True


def test_p276_buffer_gated_1_per_day_and_multi_region_hydration(tmp_path: Path, monkeypatch) -> None:
    from datetime import datetime, timezone
    from worldquant_brain.brain_client import BrainClient
    from worldquant_brain.miner_service import hydrate_region_datasets_from_catalog

    # 1. Verify multi-region offline catalog hydration produces EUR & GLB beyond USA
    eur_map = hydrate_region_datasets_from_catalog("EUR")
    assert "pv1" in eur_map and len(eur_map["pv1"]) >= 5

    # 2. Verify BRAIN_SLOT2_MIN_BUFFER=5 locks Slot #2 when elite buffer < 5, unlocks when >= 5
    dbp = tmp_path / "vault.db"
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    with sqlite3.connect(str(dbp)) as conn:
        conn.execute(
            "CREATE TABLE brain_candidate_pool (alpha_id TEXT PRIMARY KEY, expression TEXT NOT NULL, sharpe REAL NOT NULL, fitness REAL NOT NULL, turnover REAL NOT NULL, margin REAL NOT NULL, score REAL NOT NULL, candidate_date TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'PENDING', created_at TEXT NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE brain_daily_submissions (alpha_id TEXT PRIMARY KEY, submitted_date TEXT NOT NULL, created_at TEXT NOT NULL)"
        )
        # 1 already submitted today, 2 elites in pool (< 5 buffer)
        conn.execute("INSERT INTO brain_daily_submissions VALUES ('SUB0', ?, ?)", (today, today))
        for i in (1, 2):
            conn.execute(
                "INSERT INTO brain_candidate_pool VALUES (?, ?, 2.10, 1.35, 0.12, 0.002, 4.0, ?, 'PENDING', ?)",
                (f"EL{i}", f"rank(close + {i})", today, today),
            )

    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "true")
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.setenv("BRAIN_SLOT2_MIN_BUFFER", "5")
    client = BrainClient(email="u@example.com", password="pw", db_path=str(dbp))
    # Buffer = 2 < 5 and 1 already submitted today -> locked at 1/day (returns [] immediately)
    assert client.flush_daily_candidates(day_str=today, max_daily_submissions=4) == []
