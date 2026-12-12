from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from worldquant_brain.local_alpha_prescreener import (
    LocalPreScreenResult,
    enqueue_prescreened_candidates,
    pop_prescreened_batch,
)
from worldquant_brain.local_cs_screener import attach_panel_groups
from worldquant_brain.miner_service import (
    _extract_daily_sim_remaining,
    _next_est_sim_reset_utc_iso,
    prescreen_pure_pv_batch_if_ready,
    run_headless_miner,
)


def _synth_weak_panel(n_days: int = 160, n_stocks: int = 24, seed: int = 41) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=n_days, freq="B")
    cols = [f"STK{i:02d}" for i in range(n_stocks)]
    rets = rng.normal(0.0, 0.006, size=(n_days, n_stocks))
    for t in range(1, n_days):
        rets[t] = 0.05 * rets[t - 1] + rng.normal(0.0, 0.005, size=n_stocks)
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=cols)
    open_ = close.shift(1).bfill()
    high = np.maximum(close, open_) * 1.005
    low = np.minimum(close, open_) * 0.995
    volume = pd.DataFrame(1e6, index=dates, columns=cols)
    return attach_panel_groups({"open": open_, "high": high, "low": low, "close": close, "volume": volume})


def test_extract_daily_sim_remaining_and_est_reset_format() -> None:
    msg = (
        "You are 56 simulations away from breaching the daily simulation limit. "
        "If you exceed this limit, you will not be able to run additional simulations until tomorrow (EST time zone)."
    )
    assert _extract_daily_sim_remaining(msg) == 56
    assert _extract_daily_sim_remaining("CONCURRENT_SIMULATION_LIMIT_EXCEEDED") is None
    reset_iso = _next_est_sim_reset_utc_iso()
    assert "T05:05:00+00:00" in reset_iso


def test_pop_prescreened_batch_enforces_higher_quality_floor(tmp_path: Path) -> None:
    db = tmp_path / "pre.db"
    enqueue_prescreened_candidates(
        db,
        [
            LocalPreScreenResult(
                expression="rank(-returns)",
                expr_hash="low_bar",
                valid=True,
                local_sharpe=0.92,
                local_fitness=0.58,
                local_turnover=0.20,
                local_max_dd=0.05,
                half1_sharpe=0.80,
                half2_sharpe=0.95,
                max_vault_corr=0.10,
                passed=True,
                reason="PASS",
            ),
            LocalPreScreenResult(
                expression="ts_decay_linear(group_rank(-returns, industry), 6)",
                expr_hash="high_bar",
                valid=True,
                local_sharpe=1.35,
                local_fitness=0.92,
                local_turnover=0.18,
                local_max_dd=0.04,
                half1_sharpe=1.20,
                half2_sharpe=1.40,
                max_vault_corr=0.10,
                passed=True,
                reason="PASS",
            ),
        ],
        region="USA",
        delay=1,
    )
    popped = pop_prescreened_batch(db, batch_size=5, min_sharpe=1.15, min_fitness=0.75)
    assert [p["expr_hash"] for p in popped] == ["high_bar"]


def test_prescreen_pure_pv_filters_borderline_noise_under_tight_bar() -> None:
    panel = _synth_weak_panel()
    batch = [
        {"expression": "rank(close / open)", "settings": {"region": "USA"}},
        {"expression": "rank(est_eps / close)", "settings": {"region": "USA"}},
    ]
    kept = prescreen_pure_pv_batch_if_ready(batch, panel)
    assert [b["expression"] for b in kept] == ["rank(est_eps / close)"]


def test_miner_dispatches_new_sims_before_existing_alpha_rescue(tmp_path: Path, monkeypatch) -> None:
    from worldquant_brain.two_stage_funnel import TwoStageAlphaFunnel

    db = tmp_path / "vault.db"
    TwoStageAlphaFunnel(db)
    conn = sqlite3.connect(str(db))
    conn.execute(
        """CREATE TABLE IF NOT EXISTS brain_candidate_pool (
            alpha_id TEXT PRIMARY KEY, expression TEXT NOT NULL, sharpe REAL NOT NULL,
            fitness REAL NOT NULL, turnover REAL NOT NULL, status TEXT NOT NULL
        )"""
    )
    conn.execute(
        "INSERT INTO brain_candidate_pool VALUES ('OLD_FAIL', 'group_rank(close / open, industry)', 2.40, 4.10, 0.12, 'FAILED_CHECKS')"
    )
    conn.execute(
        "INSERT INTO funnel_reference_db (sim_hash, expression, settings_json, sharpe, fitness, turnover, outcome, reason, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))",
        ("hash_old", "group_rank(close / open, industry)", json.dumps({"region": "USA", "universe": "TOP3000", "delay": 1}), 2.40, 4.10, 0.12, "PASSED", "PASS"),
    )
    conn.commit()
    conn.close()

    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "0")
    monkeypatch.setenv("BRAIN_OFFLINE_ONLY", "0")
    monkeypatch.setenv("BRAIN_LOCAL_PV_SCREENER", "0")
    dispatched_stages: list[str] = []

    class _DummyClient:
        is_authenticated = True
        authenticated = True
        offline_mode = False
        BASE_URL = "https://api.worldquantbrain.com"

        def sync_remote_state(self, max_pages=1):
            return 0

        def flush_daily_candidates(self, max_daily_submissions=4):
            return []

    def _fake_sim(client, batch):
        dispatched_stages.extend(str(x.get("stage") or "") for x in batch)
        return [
            {
                "success": True,
                "alpha_id": f"A{i}",
                "expression": x.get("expression", ""),
                "settings": x.get("settings", {"region": "USA", "universe": "TOP3000", "delay": 1}),
                "stage": x.get("stage", "STAGE1"),
                "dataset_id": x.get("dataset_id", ""),
                "sharpe": 0.40,
                "fitness": 0.25,
                "turnover": 0.20,
                "margin": 0.001,
                "checks_passed": False,
                "failed_checks": ["LOW_SHARPE"],
            }
            for i, x in enumerate(batch)
        ]

    with (
        patch("worldquant_brain.ai_tuned_pool_loader.load_ai_tuned_pool_batch", return_value=[]),
        patch("worldquant_brain.miner_service.simulate_multi_alpha", side_effect=_fake_sim),
        patch("worldquant_brain.miner_service.fetch_dataset_fields", return_value=["close", "open", "high", "low", "volume"]),
    ):
        run_headless_miner(
            brain_client=_DummyClient(),
            vault_db_path=db,
            datasets=["pv1"],
            duration_minutes=0.04,
            batch_size=4,
            num_workers=1,
        )

    assert dispatched_stages
    assert dispatched_stages[0] == "STAGE1"
    if "STAGE2_FULL_NEAR_MISS" in dispatched_stages:
        assert dispatched_stages.index("STAGE1") < dispatched_stages.index("STAGE2_FULL_NEAR_MISS")
