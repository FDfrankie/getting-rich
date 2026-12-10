from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from worldquant_brain.local_alpha_prescreener import (
    LOW_CALIBRATION_PV_REGIONS,
    LocalPreScreenResult,
    enqueue_prescreened_candidates,
    pop_prescreened_batch,
    prescreen_candidates,
)
from worldquant_brain.local_cs_screener import attach_panel_groups
from worldquant_brain.miner_service import prescreen_pure_pv_batch_if_ready


def _synth_panel(mom_coef: float = -0.30, n_days: int = 160, n_stocks: int = 24, seed: int = 29) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=n_days, freq="B")
    cols = [f"S{i:02d}" for i in range(n_stocks)]
    rets = rng.normal(0.0, 0.005, size=(n_days, n_stocks))
    for t in range(1, n_days):
        rets[t] = mom_coef * rets[t - 1] + rng.normal(0.0, 0.003, size=n_stocks)
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=cols)
    open_ = close.shift(1).bfill()
    high = np.maximum(close, open_) * 1.005
    low = np.minimum(close, open_) * 0.995
    volume = pd.DataFrame(1e6, index=dates, columns=cols)
    return attach_panel_groups({"open": open_, "high": high, "low": low, "close": close, "volume": volume})


def test_prescreen_disables_blind_auto_flip_in_low_calibration_regions() -> None:
    panel = _synth_panel(mom_coef=-0.30)
    exprs = ["ts_decay_linear(group_rank(returns, industry), 4)"]
    for reg in ("ASI", "CHN", "GBR"):
        assert reg in LOW_CALIBRATION_PV_REGIONS
        res = prescreen_candidates(
            exprs,
            panel,
            min_sharpe=0.75,
            min_fitness=0.45,
            max_turnover=0.65,
            cost_bps=0.5,
            region=reg,
            auto_flip_strong_negative=True,
        )
        assert len(res) == 1
        assert res[0].passed is False
        assert res[0].reason != "PASS_AUTO_SIGN_FLIP"

    eur_res = prescreen_candidates(
        exprs,
        panel,
        min_sharpe=0.75,
        min_fitness=0.45,
        max_turnover=0.65,
        cost_bps=0.5,
        region="EUR",
        auto_flip_strong_negative=True,
    )
    assert len(eur_res) == 1
    assert eur_res[0].passed is True
    assert eur_res[0].reason == "PASS_AUTO_SIGN_FLIP"


def test_prescreen_pure_pv_never_enqueues_asi_or_gbr_and_keeps_eur(tmp_path: Path, monkeypatch) -> None:
    db = tmp_path / "vault.db"
    panel = _synth_panel(mom_coef=0.35)
    monkeypatch.setattr(
        "worldquant_brain.local_cs_screener.load_panel_for_region",
        lambda reg, allow_download=False: panel,
    )
    batch = [
        {"expression": "group_rank(returns, subindustry)", "settings": {"region": "ASI"}},
        {"expression": "group_rank(returns, subindustry)", "settings": {"region": "EUR"}},
    ]
    kept = prescreen_pure_pv_batch_if_ready(batch, panel, db_path=db)
    kept_regs = {b["settings"]["region"] for b in kept}
    assert "EUR" in kept_regs

    with sqlite3.connect(str(db)) as conn:
        rows = conn.execute("SELECT region FROM local_prescreened_alphas").fetchall()
    queued_regs = {r[0] for r in rows}
    assert "EUR" in queued_regs
    assert queued_regs <= {"ASI", "EUR"}


def test_pop_prescreened_batch_excludes_uncalibrated_and_prioritizes_eur_usa(tmp_path: Path) -> None:
    db = tmp_path / "queue.db"
    for h, reg, sh, fit in [
        ("h_asi", "ASI", 1.80, 1.40),
        ("h_gbr", "GBR", 1.75, 1.35),
        ("h_chn", "CHN", 1.70, 1.30),
        ("h_eur", "EUR", 1.25, 0.85),
        ("h_usa", "USA", 1.22, 0.82),
    ]:
        enqueue_prescreened_candidates(
            db,
            [
                LocalPreScreenResult(
                    expression=f"rank(close - open + {sh})",
                    expr_hash=h,
                    valid=True,
                    local_sharpe=sh,
                    local_fitness=fit,
                    local_turnover=0.18,
                    local_max_dd=0.04,
                    half1_sharpe=1.1,
                    half2_sharpe=1.3,
                    max_vault_corr=0.1,
                    passed=True,
                    reason="PASS",
                )
            ],
            region=reg,
            delay=1,
        )

    popped = pop_prescreened_batch(
        db,
        batch_size=5,
        min_sharpe=1.15,
        min_fitness=0.75,
        exclude_regions=("ASI", "GBR", "KOR", "TWN", "HKG"),
    )
    popped_regs = [p["settings"]["region"] for p in popped]
    assert "ASI" not in popped_regs
    assert "GBR" not in popped_regs
    assert popped_regs[:2] == ["EUR", "USA"]
    assert "CHN" in popped_regs


def test_chn_stage1_enforces_sector_and_prunes_dead_datasets(tmp_path: Path, monkeypatch) -> None:
    import json
    from worldquant_brain.two_stage_funnel import TwoStageAlphaFunnel

    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    db = tmp_path / "funnel.db"
    funnel = TwoStageAlphaFunnel(
        db,
        base_settings={"region": "CHN", "universe": "TOP2000U", "delay": 1, "decay": 4, "neutralization": "SECTOR"},
    )
    bad_rows = [
        {
            "success": True,
            "stage": "STAGE1",
            "dataset_id": "fundamental5",
            "probe": f"dead_{i}",
            "expression": f"group_rank(fnd5_bad_{i}, subindustry)",
            "settings": {"region": "CHN", "universe": "TOP2000U", "delay": 1, "decay": 4, "neutralization": "SUBINDUSTRY"},
            "sharpe": -0.70,
            "fitness": -0.35,
            "turnover": 0.15,
            "margin": 0.0005,
            "checks_passed": False,
        }
        for i in range(28)
    ]
    win_rows = [
        {
            "success": True,
            "stage": "STAGE1",
            "dataset_id": "china_funda_data",
            "probe": f"win_{i}",
            "expression": f"group_rank(cf_good_{i}, sector)",
            "settings": {"region": "CHN", "universe": "TOP2000U", "delay": 1, "decay": 4, "neutralization": "SECTOR"},
            "sharpe": 1.85,
            "fitness": 1.35,
            "turnover": 0.12,
            "margin": 0.001,
            "checks_passed": True,
        }
        for i in range(4)
    ]
    funnel.ingest_results(bad_rows + win_rows)

    batch = funnel.next_batch(
        {
            "fundamental5": ["fnd5_new_a", "fnd5_new_b", "fnd5_new_c"],
            "china_funda_data": ["cf_roe", "cf_sales", "cf_ebitda"],
            "fundamental6": ["assets", "sales", "cap"],
        },
        batch_size=6,
    )
    assert batch
    assert all(str(item.get("dataset_id") or "") != "fundamental5" for item in batch)
    stage1_neuts = [
        str((item.get("settings") or {}).get("neutralization") or "")
        for item in batch
        if item.get("stage") == "STAGE1"
    ]
    assert stage1_neuts
    assert all(n != "SUBINDUSTRY" for n in stage1_neuts)
    assert "SECTOR" in stage1_neuts
