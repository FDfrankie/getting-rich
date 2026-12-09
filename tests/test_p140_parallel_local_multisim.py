from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from worldquant_brain.local_alpha_prescreener import prescreen_candidates
from worldquant_brain.local_cs_screener import attach_panel_groups
from worldquant_brain.miner_service import prescreen_pure_pv_batch_if_ready
from worldquant_brain.near_miss_rescuer import run_offline_cooldown_prescreen_cycle


def _synth_panel(mom_coef: float = 0.35, n_days: int = 160, n_stocks: int = 24, seed: int = 71) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=n_days, freq="B")
    cols = [f"STK{i:02d}" for i in range(n_stocks)]
    rets = rng.normal(0.0, 0.005, size=(n_days, n_stocks))
    for t in range(1, n_days):
        rets[t] = mom_coef * rets[t - 1] + rng.normal(0.0, 0.003, size=n_stocks)
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=cols)
    open_ = close.shift(1).bfill()
    high = np.maximum(close, open_) * 1.005
    low = np.minimum(close, open_) * 0.995
    volume = pd.DataFrame(1e6, index=dates, columns=cols)
    return attach_panel_groups({"open": open_, "high": high, "low": low, "close": close, "volume": volume})


def test_parallel_local_multisim_matches_sequential_deterministically() -> None:
    panel = _synth_panel(mom_coef=0.35)
    exprs = [
        "group_rank(returns, subindustry)",
        "ts_decay_linear(rank(close / vwap), 4)",
        "group_rank(ts_zscore(close - open, 20), industry)",
        "rank(ts_delta(close, 3))",
        "rank(est_eps / close)",
        "hump(rank(returns), 0.01)",
    ]
    seq = prescreen_candidates(exprs, panel, min_sharpe=0.75, min_fitness=0.45, max_turnover=0.70, max_workers=1)
    par = prescreen_candidates(exprs, panel, min_sharpe=0.75, min_fitness=0.45, max_turnover=0.70, max_workers=4)
    assert [(r.expression, r.passed, r.local_sharpe, r.local_fitness, r.reason) for r in par] == [
        (r.expression, r.passed, r.local_sharpe, r.local_fitness, r.reason) for r in seq
    ]


def test_parallel_offline_cooldown_prescreen_cycle_multi_region(tmp_path: Path, monkeypatch) -> None:
    panels_dir = tmp_path / "brain_panels"
    panels_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("QUANT_LOCAL_STATE_DIR", str(tmp_path))
    pnl_pos = _synth_panel(mom_coef=0.35, seed=72)
    for reg in ("EUR", "USA", "IND"):
        pd.to_pickle(pnl_pos, panels_dir / f"panel_{reg}.pkl")

    db = tmp_path / "vault.db"
    summary = run_offline_cooldown_prescreen_cycle(
        db,
        regions=("EUR", "USA", "IND"),
        candidate_expressions=[
            "ts_decay_linear(group_rank(returns, industry), 4)",
            "ts_decay_linear(group_rank(returns, subindustry), 6)",
            "ts_decay_linear(rank(returns), 5)",
        ],
        min_local_sharpe=0.80,
        max_workers=3,
    )
    assert summary["panels_ready"] == 3
    assert summary["accepted"] >= 3
    assert summary["enqueued"] >= 1
    assert set(summary["per_region"].keys()) == {"EUR", "USA", "IND"}
    assert all(meta["accepted"] >= 1 for meta in summary["per_region"].values())


def test_parallel_prescreen_pure_pv_batch_multi_region(monkeypatch) -> None:
    pnl = _synth_panel(mom_coef=0.35, seed=72)
    monkeypatch.setattr("worldquant_brain.local_cs_screener.load_panel_for_region", lambda r, allow_download=False: pnl)
    batch = [
        {"expression": "ts_decay_linear(group_rank(returns, industry), 4)", "settings": {"region": "EUR"}},
        {"expression": "ts_decay_linear(group_rank(returns, subindustry), 4)", "settings": {"region": "USA"}},
    ]
    kept = prescreen_pure_pv_batch_if_ready(batch, pnl)
    assert len(kept) == 2
