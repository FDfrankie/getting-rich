from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from notifications.line_bot_handler import _build_deep_diagnostic_report
from worldquant_brain.alpha_factory_v2 import AlphaFactoryV2


def test_p541_afv2_promotes_pure_power_pool_quick_winner_to_full(tmp_path: Path) -> None:
    db_path = tmp_path / "afv2_p541.db"
    engine = AlphaFactoryV2(db_path=str(db_path))

    pp_result = {
        "alpha_id": "p541_pp_ok",
        "status": "COMPLETE",
        "expression": "rank(ts_delta(close, 5))",
        "sharpe": 1.20,
        "fitness": 0.62,
        "turnover": 0.62,
        "margin": 0.0012,
        "checks_passed": True,
        "failed_checks": [],
        "dataset_id": "pv1",
        "archetype": "PP_TEST",
        "settings": {
            "region": "ASI",
            "universe": "MINVOL1M",
            "delay": 1,
            "decay": 4,
            "neutralization": "SUBINDUSTRY",
            "simulationMode": "QUICK",
            "testPeriod": "P2Y0M",
        },
    }
    summary_ok = engine.ingest_results([pp_result])
    assert summary_ok["promoted_full"] >= 1

    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT queue_type, expr, settings_json FROM afv2_queue WHERE queue_type = 'FULL_PROMOTE'"
        ).fetchall()
    assert len(rows) == 1
    promoted_sett = json.loads(rows[0]["settings_json"])
    assert promoted_sett["simulationMode"] == "FULL"
    assert promoted_sett["testPeriod"] == "P0Y0M"
    assert promoted_sett["region"] == "ASI"

    non_pp_expr = "rank(ts_rank(ts_delta(ts_mean(ts_sum(ts_zscore(ts_decay_linear(abs(log(close)), 5), 10), 5), 5), 3), 5))"
    non_pp_result = {
        "alpha_id": "p541_non_pp",
        "status": "COMPLETE",
        "expression": non_pp_expr,
        "sharpe": 1.20,
        "fitness": 0.62,
        "turnover": 0.62,
        "margin": 0.0012,
        "checks_passed": True,
        "failed_checks": [],
        "dataset_id": "pv1",
        "archetype": "NON_PP_TEST",
        "settings": {
            "region": "ASI",
            "universe": "MINVOL1M",
            "delay": 1,
            "decay": 4,
            "neutralization": "SUBINDUSTRY",
            "simulationMode": "QUICK",
            "testPeriod": "P2Y0M",
        },
    }
    summary_reject = engine.ingest_results([non_pp_result])
    assert summary_reject["promoted_full"] == 0


def test_p541_miner_service_gates_quick_fallback_on_afv2_ingested_ok() -> None:
    src = Path("worldquant_brain/miner_service.py").read_text(encoding="utf-8")
    assert "_afv2_ingested_ok = False" in src
    assert "_afv2_ingested_ok = True" in src
    assert "if _afv2_ingested_ok:" in src


def test_p541_line_deep_diag_renders_evq_sufficient_without_zero_alarm(tmp_path: Path, monkeypatch) -> None:
    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("QUANT_LOCAL_STATE_DIR", str(state_dir))

    (dp / "continuous_feedback_state.json").write_text(
        json.dumps(
            {
                "updated_at_utc": "2026-12-21T06:40:00Z",
                "brain": {
                    "recommended_corr_threshold": 0.45,
                    "corr_auc": 0.722,
                    "cooled_down_regions": [],
                    "cooled_down_region_delays": ["USA|D1"],
                    "usa_d0_exempt_from_cooldown": True,
                    "whitespace_discovery": {
                        "ok": True,
                        "skipped": True,
                        "reason": "EVQ_SUFFICIENT",
                        "evq_pending_before": 35,
                        "enqueued": 0,
                        "by_target": {},
                    },
                },
                "crypto": {},
            }
        ),
        encoding="utf-8",
    )

    txt = _build_deep_diagnostic_report(base_dir=tmp_path)
    assert "空白EVQ充足(35筆)" in txt
    assert "空白補血 0筆" not in txt
