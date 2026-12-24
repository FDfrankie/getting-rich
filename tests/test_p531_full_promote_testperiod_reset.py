from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from worldquant_brain.consultant_rules import (
    sanitize_regional_sim_settings,
    sanitize_v183_regional_settings,
)
from worldquant_brain.multi_sim_client import (
    apply_consultant_quick_mode,
    sanitize_sim_settings,
)
from worldquant_brain.reserve_retest_engine import ReserveRetestEngine


def test_p531_sanitize_regional_and_v183_reset_testperiod_on_full() -> None:
    quick_src = {
        "region": "EUR",
        "universe": "TOP2500",
        "delay": 1,
        "decay": 4,
        "neutralization": "SUBINDUSTRY",
        "simulationMode": "FULL",
        "testPeriod": "P2Y0M",
        "test_period": "P2Y0M",
    }
    out_reg = sanitize_regional_sim_settings(quick_src, consultant_mode=True, quick_mode=False)
    assert out_reg["simulationMode"] == "FULL"
    assert out_reg["testPeriod"] == "P0Y0M"
    assert "test_period" not in out_reg

    out_v183 = sanitize_v183_regional_settings(quick_src)
    assert out_v183["simulationMode"] == "FULL"
    assert out_v183["testPeriod"] == "P0Y0M"
    assert "test_period" not in out_v183

    out_quick = sanitize_regional_sim_settings(
        {"region": "USA", "testPeriod": "P2Y0M"},
        consultant_mode=True,
        quick_mode=True,
    )
    assert out_quick["simulationMode"] == "QUICK"
    assert out_quick["testPeriod"] == "P2Y0M"


def test_p531_multi_sim_client_resets_testperiod_on_full(monkeypatch) -> None:
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    san = sanitize_sim_settings(
        {
            "region": "JPN",
            "universe": "TOP1600",
            "simulationMode": "FULL",
            "testPeriod": "P2Y0M",
            "test_period": "P1Y",
        }
    )
    assert san["simulationMode"] == "FULL"
    assert san["testPeriod"] == "P0Y0M"
    assert "test_period" not in san

    full_mode = apply_consultant_quick_mode(
        {"region": "USA", "testPeriod": "P2Y0M", "test_period": "P2Y0M"},
        quick_mode=False,
    )
    assert full_mode["simulationMode"] == "FULL"
    assert full_mode["testPeriod"] == "P0Y0M"
    assert "test_period" not in full_mode


def test_p531_reserve_retest_enqueue_and_pop_heal_legacy_testperiod(tmp_path: Path) -> None:
    db_path = tmp_path / "vault.db"
    eng = ReserveRetestEngine(db_path=db_path)

    jid = eng.enqueue_job(
        expression="rank(close / ts_mean(close, 20))",
        settings={
            "region": "USA",
            "universe": "TOP3000",
            "delay": 1,
            "decay": 4,
            "neutralization": "SUBINDUSTRY",
            "simulationMode": "FULL",
            "testPeriod": "P2Y0M",
            "test_period": "P2Y0M",
        },
        job_type="STAGE2_FULL_PROMOTE",
        priority=99.0,
        source_alpha_id="Q1234567",
    )
    assert jid

    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT simulation_mode, settings_json FROM reserve_retest_queue WHERE job_id = ?",
            (jid,),
        ).fetchone()
    assert row is not None
    assert row[0] == "FULL"
    stored = json.loads(row[1])
    assert stored["simulationMode"] == "FULL"
    assert stored["testPeriod"] == "P0Y0M"
    assert "test_period" not in stored

    legacy_sett = json.dumps(
        {
            "region": "USA",
            "universe": "TOP3000",
            "delay": 1,
            "decay": 4,
            "neutralization": "SUBINDUSTRY",
            "simulationMode": "FULL",
            "testPeriod": "P2Y0M",
            "test_period": "P2Y0M",
        }
    )
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """INSERT INTO reserve_retest_queue
               (job_id, source_alpha_id, target_region, simulation_mode, expression, settings_json, job_type, priority, status, created_at, updated_at)
               VALUES ('legacy_p2y', 'OLD999', 'USA', 'FULL', 'rank(vwap / close)', ?, 'STAGE2_FULL_PROMOTE', 100.0, 'PENDING', '2026-12-21T00:00:00+00:00', '2026-12-21T00:00:00+00:00')""",
            (legacy_sett,),
        )
        conn.commit()

    batch = eng.pop_next_batch(batch_size=2, max_surrogate_corr_risk=0.0)
    assert len(batch) >= 1
    by_id = {b["job_id"]: b for b in batch}
    assert "legacy_p2y" in by_id
    healed = by_id["legacy_p2y"]["settings"]
    assert healed["simulationMode"] == "FULL"
    assert healed["testPeriod"] == "P0Y0M"
    assert "test_period" not in healed


def test_p531_sweep_v3_sets_explicit_testperiod_p0y0m() -> None:
    src = Path("scripts/sweep_all_unsubmitted_alphas_v3.py").read_text(encoding="utf-8")
    assert '"simulationMode": "FULL", "testPeriod": "P0Y0M"' in src
