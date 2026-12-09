"""P134 tests: instant hot-cookie wakeup on T update & continuous offline multi-region local alpha mining."""

from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from worldquant_brain.miner_service import check_cookie_hot_wakeup, wait_in_auth_standby
from worldquant_brain.near_miss_rescuer import (
    _build_offline_pv_candidates,
    run_offline_cooldown_prescreen_cycle,
)


def _synth_region_panel(n_days: int = 160, n_stocks: int = 24) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(101)
    dates = pd.date_range("2025-01-01", periods=n_days, freq="B")
    cols = [f"T{i:02d}" for i in range(n_stocks)]
    rets = rng.normal(0.0, 0.012, size=(n_days, n_stocks))
    for t in range(1, n_days):
        rets[t] = -0.32 * rets[t - 1] + rng.normal(0.0, 0.008, size=n_stocks)
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=cols)
    open_ = close.shift(1).bfill()
    high = np.maximum(close, open_) * 1.005
    low = np.minimum(close, open_) * 0.995
    volume = pd.DataFrame(1e6, index=dates, columns=cols)
    return {"open": open_, "high": high, "low": low, "close": close, "volume": volume}


def test_wait_in_auth_standby_hot_wakes_immediately_and_runs_prescreen(monkeypatch, tmp_path: Path) -> None:
    ck = tmp_path / "brain_session_cookies.json"
    ck.write_text(json.dumps({"cookies": {"t": "old_token"}}), encoding="utf-8")
    monkeypatch.setenv("BRAIN_SESSION_COOKIES_PATH", str(ck))

    prescreen_calls: list[int] = []

    def _prescreen() -> int:
        prescreen_calls.append(1)
        # Simulate new T cookie landing on disk during standby prescreen
        time.sleep(0.02)
        ck.write_text(json.dumps({"cookies": {"t": "fresh_token"}}), encoding="utf-8")
        return 1

    future = (datetime.now(timezone.utc) + timedelta(hours=4)).strftime("%Y-%m-%dT%H:%M:%SZ")
    res = wait_in_auth_standby(
        future,
        heartbeat_sec=45.0,
        sleep_fn=lambda _: None,
        standby_prescreen_fn=_prescreen,
    )
    assert res is True
    assert len(prescreen_calls) == 1


def test_offline_cooldown_prescreen_cycle_mines_and_enqueues_to_sqlite(monkeypatch, tmp_path: Path) -> None:
    panels_dir = tmp_path / "brain_panels"
    panels_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("QUANT_LOCAL_STATE_DIR", str(tmp_path))
    import worldquant_brain.local_cs_screener as lcs

    lcs._REGION_PANEL_CACHE.clear()
    pnl = _synth_region_panel()
    pd.to_pickle(pnl, panels_dir / "panel_USA.pkl")
    pd.to_pickle(pnl, panels_dir / "panel_CHN.pkl")

    # Verify offline candidate generator produces CHN + USA pure PV formulas
    chn_cands = _build_offline_pv_candidates("CHN", max_candidates=20)
    assert len(chn_cands) >= 10
    assert any("0.095" in e for e in chn_cands)

    db_p = tmp_path / "vault.db"
    summary = run_offline_cooldown_prescreen_cycle(
        db_p,
        regions=("USA", "CHN", "AMR"),
        candidate_expressions=["ts_decay_linear(-group_rank(returns, industry), 4)"],
        min_local_sharpe=0.70,
    )
    assert "AMR" not in summary["per_region"]
    assert summary["panels_ready"] == 2
    assert summary["accepted"] >= 1
    assert summary["enqueued"] >= 1

    with sqlite3.connect(db_p) as conn:
        rows = conn.execute("SELECT region, status, local_sharpe FROM local_prescreened_alphas").fetchall()
    assert len(rows) >= 1
    assert all(st == "PENDING_API_UNLOCK" and sh >= 0.70 for _, st, sh in rows)
