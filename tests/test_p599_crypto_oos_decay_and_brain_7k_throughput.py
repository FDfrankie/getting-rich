from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from crypto_trading.leg3_shadow_observer import evaluate_leg3_promotion_gate
from portfolio.regime_risk_allocator import allocate_regime_sleeve_budgets
from worldquant_brain import ai_tuned_pool_loader as apl
from worldquant_brain import ai_tuned_triage_index as ti
from worldquant_brain import miner_service as ms
from worldquant_brain import underutilized_free_track as uft


def test_p599_allocate_regime_disables_dead_sleeve_b_and_c() -> None:
    res = allocate_regime_sleeve_budgets(
        {"regime": "CHOP_RANGE", "vol_target_scalar": 0.9},
        enable_sleeve_b=False,
        enable_sleeve_c=False,
    )
    b = res["budgets"]
    assert math.isclose(b["sleeve_a_trend"], 1.0, abs_tol=1e-6)
    assert b["sleeve_b_squeeze"] == 0.0
    assert b["sleeve_c_neutral"] == 0.0

    res_b_only = allocate_regime_sleeve_budgets(
        {"regime": "CHOP_RANGE", "vol_target_scalar": 0.9},
        enable_sleeve_b=False,
        enable_sleeve_c=True,
    )
    bb = res_b_only["budgets"]
    assert bb["sleeve_b_squeeze"] == 0.0
    assert bb["sleeve_a_trend"] > 0.45
    assert math.isclose(sum(bb.values()), 1.0, abs_tol=1e-4)


def test_p599_leg3_promotion_gate_decay_blocks_negative_trailing_windows() -> None:
    idx = pd.date_range("2024-01-01", periods=500, freq="D", tz="UTC")
    rng = np.random.default_rng(42)
    syms = [
        "ETHUSDT", "XRPUSDT", "LINKUSDT", "SUIUSDT",
        "BTCUSDT", "BNBUSDT", "SOLUSDT", "AVAXUSDT",
        "DOGEUSDT", "NEARUSDT", "LTCUSDT", "UNIUSDT",
    ]
    data = {}
    for i, s in enumerate(syms):
        drift = 0.002 if i % 2 == 0 else -0.001
        steps = rng.normal(drift, 0.025, len(idx))
        data[s] = 100.0 * np.exp(np.cumsum(steps))
    close_df = pd.DataFrame(data, index=idx)
    rep = evaluate_leg3_promotion_gate(close_df)
    assert "rolling_365d_sharpe" in rep
    assert "rolling_180d_sharpe" in rep
    assert "rolling_60d_sharpe" in rep
    assert "decay_gated" in rep
    assert "block_reason" in rep
    assert rep["live_order_entry_approved"] is False
    if rep["decay_gated"]:
        assert rep["passed"] is False
        assert rep["block_reason"] == "OOS_DECAY_GATED"


def test_p599_underutilized_free_track_rotates_d1_without_d0_monopoly() -> None:
    assert uft._ONE_SLOT_PRIORITY_TARGETS.count(("USA", 0)) == 1
    assert uft._ONE_SLOT_PRIORITY_TARGETS.count(("EUR", 1)) >= 3
    assert ("GLB", 1) in uft._ONE_SLOT_PRIORITY_TARGETS
    assert ("JPN", 1) in uft._ONE_SLOT_PRIORITY_TARGETS


def test_p599_dual_track_budget_controller_balances_5k_base_and_2k_extra() -> None:
    d_base = ms.resolve_p599_dual_track_budget(
        0,
        base_sims_today=1000,
        extra_sims_today=1000,
        target_base=5500,
        target_extra=2400,
    )
    assert d_base["target_track"] == "BASE"
    assert d_base["prefer_ai_pool"] is True
    assert d_base["full_free_turn"] is False

    d_base_t1 = ms.resolve_p599_dual_track_budget(
        1,
        base_sims_today=1879,
        extra_sims_today=1740,
        target_base=5500,
        target_extra=2400,
    )
    assert d_base_t1["target_track"] == "BASE"

    d_extra_floor = ms.resolve_p599_dual_track_budget(
        2,
        base_sims_today=1879,
        extra_sims_today=1740,
        target_base=5500,
        target_extra=2400,
    )
    assert d_extra_floor["target_track"] == "EXTRA"
    assert d_extra_floor["full_free_turn"] is True
    assert d_extra_floor["reason"] == "GUARANTEED_30PCT_EXTRA_CADENCE"

    d_extra = ms.resolve_p599_dual_track_budget(
        0,
        base_sims_today=4000,
        extra_sims_today=500,
        target_base=5500,
        target_extra=2400,
    )
    assert d_extra["target_track"] == "EXTRA"
    assert d_extra["full_free_turn"] is True

    d_conserve = ms.resolve_p599_dual_track_budget(
        0,
        base_sims_today=0,
        extra_sims_today=2500,
        conserve_mode=True,
        target_base=5500,
        target_extra=2400,
    )
    assert d_conserve["target_track"] == "EXTRA"
    assert d_conserve["reason"] == "CONSERVE_MODE"

    extra_hits = sum(
        1
        for t in range(10)
        if ms.resolve_p599_dual_track_budget(
            t,
            base_sims_today=6000,
            extra_sims_today=3000,
            target_base=5500,
            target_extra=2400,
        )["target_track"] == "EXTRA"
    )
    assert extra_hits == 3


def test_p599_triage_turbo_feeder_packs_homogeneous_batch(tmp_path: Path) -> None:
    idx_db = tmp_path / "ai_tuned_triage_index.sqlite"
    with sqlite3.connect(str(idx_db)) as conn:
        conn.execute(
            """
            CREATE TABLE ai_tuned_triage (
                candidate_hash TEXT PRIMARY KEY,
                tier TEXT NOT NULL,
                reason TEXT NOT NULL,
                region TEXT NOT NULL,
                delay INTEGER NOT NULL,
                dataset_id TEXT NOT NULL,
                ev_score REAL NOT NULL,
                corr_risk REAL NOT NULL,
                pass_prob REAL NOT NULL,
                batch_file TEXT NOT NULL,
                indexed_at_utc TEXT NOT NULL,
                canon_norm TEXT,
                expression TEXT,
                last_eval_at_utc TEXT
            )
            """
        )
        conn.execute("CREATE TABLE triage_meta (key TEXT PRIMARY KEY, value TEXT)")
        conn.execute("INSERT INTO triage_meta VALUES ('indexed_at_utc', '2099-01-01T00:00:00+00:00')")
        rows = []
        for i in range(12):
            expr = f"group_rank(ts_rank(close, {20 + i}), subindustry)"
            rows.append((
                f"hash_{i}",
                "A",
                "A:BLUE_OCEAN_GOLD",
                "EUR",
                1,
                "pv1",
                1.0 - i * 0.01,
                0.15,
                0.55,
                "ai_tuned_batch_master.json",
                "2099-01-01T00:00:00+00:00",
                expr.replace(" ", ""),
                expr,
                None,
            ))
        conn.executemany("INSERT INTO ai_tuned_triage VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
        conn.commit()

    seen: set[str] = set()
    picked = ti.pop_triage_turbo_candidates(idx_db, seen, limit=10, exclude_regions=("USA",))
    assert len(picked) == 10
    assert all(p["settings"]["region"] == "EUR" for p in picked)
    assert all(p["settings"]["simulationMode"] == "QUICK" for p in picked)
    assert all(p["stage"] == "AI_TUNED_QUICK" for p in picked)

    vault_db = tmp_path / "vault.db"
    pool_dir = tmp_path / "pool"
    pool_dir.mkdir()
    (pool_dir / "ai_tuned_batch_master.json").write_text(json.dumps({"candidates": []}), encoding="utf-8")
    claimed = apl.load_ai_tuned_pool_batch(
        vault_db,
        limit=10,
        pool_dir=pool_dir,
        exclude_regions=("USA",),
        triage_index_path=idx_db,
    )
    assert len(claimed) == 10
    assert all(c["source"] == "AI_TUNED_TRIAGE_TURBO_P599" for c in claimed)
    released = apl.release_unsimulated_ai_tuned(vault_db, [claimed[0]["ai_tuned_hash"]])
    assert released == 1
