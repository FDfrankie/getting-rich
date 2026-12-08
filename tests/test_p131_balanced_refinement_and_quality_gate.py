"""P131 tests: balanced Stage-2 conviction gate, persistent near-miss history, regional settings, and prescreen quality."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd


def test_near_miss_rescuer_persists_history_and_excludes_amr(tmp_path: Path) -> None:
    from worldquant_brain.near_miss_rescuer import load_near_miss_rescue_batch

    db = tmp_path / "vault.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE alphas (expression TEXT, sharpe REAL, fitness REAL, turnover REAL, region TEXT, status TEXT)")
        conn.execute("INSERT INTO alphas VALUES ('rank(vwap/close)', 1.48, 0.91, 0.28, 'EUR', 'NEAR_MISS')")
        conn.execute("INSERT INTO alphas VALUES ('rank(close/open)', 1.55, 0.90, 0.25, 'AMR', 'NEAR_MISS')")
        conn.commit()

    first = load_near_miss_rescue_batch(db, limit=10)
    assert len(first) >= 2
    assert all(j["region"] == "EUR" for j in first)
    assert all(j["settings"].get("neutralization") in ("COUNTRY", "SUBINDUSTRY", "INDUSTRY", "SECTOR") for j in first)

    second = load_near_miss_rescue_batch(db, limit=10)
    assert second == []


def test_funnel_balanced_stage2_conviction_and_non_us_defaults(tmp_path: Path, monkeypatch) -> None:
    from worldquant_brain.two_stage_funnel import TwoStageAlphaFunnel

    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    funnel = TwoStageAlphaFunnel(
        tmp_path / "funnel.db",
        seed_sharpe_threshold=1.15,
        max_stage2_variants_per_seed=4,
        stage1_to_stage2_ratio=2,
        base_settings={"region": "ASI", "universe": "MINVOL1M", "delay": 1, "decay": 0},
    )

    # Low-fitness weak noise (Sharpe=1.18, Fitness=0.25) must NOT trigger Stage-2 burn
    res_noise = funnel.ingest_results([
        {
            "success": True,
            "stage": "STAGE1",
            "dataset_id": "pv1",
            "probe": "rank_bf",
            "expression": "rank(close / open)",
            "settings": {"region": "ASI", "delay": 1, "decay": 4, "neutralization": "COUNTRY"},
            "sharpe": 1.18,
            "fitness": 0.25,
            "turnover": 0.35,
            "margin": 0.0006,
            "checks_passed": False,
            "failed_checks": ["LOW_FITNESS"],
        }
    ])
    assert res_noise["promoted"] == 0
    assert funnel.next_stage2_batch(batch_size=10) == []

    # High-conviction borderline alpha (Sharpe=1.45, Fitness=0.82) triggers <= 4 targeted variants
    res_good = funnel.ingest_results([
        {
            "success": True,
            "stage": "STAGE1",
            "dataset_id": "pv1",
            "probe": "rank_bf",
            "expression": "rank(vwap / close)",
            "settings": {"region": "ASI", "delay": 1, "decay": 4, "neutralization": "COUNTRY"},
            "sharpe": 1.45,
            "fitness": 0.82,
            "turnover": 0.32,
            "margin": 0.0008,
            "checks_passed": False,
            "failed_checks": ["LOW_FITNESS", "HIGH_TURNOVER"],
        }
    ])
    assert res_good["promoted"] == 1
    s2 = funnel.next_stage2_batch(batch_size=10)
    assert 1 <= len(s2) <= 4
    assert all((v.get("settings") or {}).get("maxTrade") == "ON" for v in s2)

    # Non-USA Stage1 skips est_eps probe and enforces regional decay >= 4 + COUNTRY neutralization on ASI
    b1 = funnel.next_batch({"fundamental6": ["assets", "sales"]}, batch_size=8)
    assert b1
    for item in b1:
        assert "est_eps" not in str(item.get("expression") or "").lower()
        assert (item.get("settings") or {}).get("maxTrade") == "ON"
        assert int((item.get("settings") or {}).get("decay") or 0) >= 4


def test_prescreener_half_consistency_and_pop_floor(tmp_path: Path) -> None:
    from worldquant_brain.local_alpha_prescreener import prescreen_candidates, pop_prescreened_batch
    from worldquant_brain.local_cs_screener import attach_panel_groups

    rng = np.random.default_rng(19)
    n_days, n_stocks = 180, 24
    dates = pd.date_range("2025-01-01", periods=n_days, freq="B")
    cols = [f"S{i:02d}" for i in range(n_stocks)]
    rets = rng.normal(0.0, 0.006, size=(n_days, n_stocks))
    # First half strongly reverts (-0.30), second half slightly trends (+0.15) -> unstable half-split
    for t in range(1, n_days // 2):
        rets[t] = -0.35 * rets[t - 1] + rng.normal(0.0, 0.003, size=n_stocks)
    for t in range(n_days // 2, n_days):
        rets[t] = 0.25 * rets[t - 1] + rng.normal(0.0, 0.003, size=n_stocks)
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=cols)
    open_ = close.shift(1).bfill()
    high = np.maximum(close, open_) * 1.005
    low = np.minimum(close, open_) * 0.995
    volume = pd.DataFrame(1e6, index=dates, columns=cols)
    panel = attach_panel_groups({"open": open_, "high": high, "low": low, "close": close, "volume": volume})

    out = prescreen_candidates(
        ["group_rank(-returns, subindustry)"],
        panel,
        min_sharpe=0.30,
        min_fitness=0.10,
        max_turnover=0.80,
        require_half_split_consistency=True,
    )
    assert len(out) == 1
    assert out[0].passed is False
    assert "half_split_unstable" in out[0].reason

    db = tmp_path / "pre.db"
    with sqlite3.connect(db) as conn:
        conn.execute(
            """CREATE TABLE local_prescreened_alphas (
                expr_hash TEXT PRIMARY KEY, expression TEXT, local_sharpe REAL,
                local_fitness REAL, status TEXT, dispatched_at TEXT, leased_until TEXT,
                region TEXT, delay INTEGER
            )"""
        )
        conn.executemany(
            "INSERT INTO local_prescreened_alphas VALUES (?, ?, ?, ?, 'PENDING_API_UNLOCK', NULL, NULL, ?, 1)",
            [
                ("h_low", "rank(close)", 0.45, 0.30, "USA"),
                ("h_amr", "rank(close/open)", 1.50, 1.20, "AMR"),
                ("h_chn", "rank(vwap/close)", 1.10, 0.85, "CHN"),
            ],
        )
        conn.commit()
    popped = pop_prescreened_batch(db, batch_size=5)
    assert [p["expr_hash"] for p in popped] == ["h_chn"]
