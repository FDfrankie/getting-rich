from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from quant_core.continuous_feedback_engine import load_symbol_feedback_multiplier
from quant_core.srm_maintenance import run_srm_maintenance
from worldquant_brain.alpha_factory_v2 import AdaptivePyramidFeedbackScheduler


def test_weighted_ring_keeps_usa_d1_cooled_when_d0_exempt(tmp_path: Path) -> None:
    db_p = tmp_path / "alpha_vault.db"
    conn = sqlite3.connect(str(db_p))
    conn.execute(
        """
        CREATE TABLE funnel_reference_db (
            expression TEXT,
            settings_json TEXT,
            dataset_id TEXT,
            outcome TEXT,
            reason TEXT,
            updated_at TEXT
        )
        """
    )
    now_s = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    rows = [
        (f"rank(close + {i})", json.dumps({"region": "USA", "delay": 1}), "pv1", "REJECTED", "PROD_CORRELATION", now_s)
        for i in range(160)
    ]
    conn.executemany("INSERT INTO funnel_reference_db VALUES (?, ?, ?, ?, ?, ?)", rows)
    conn.commit()
    conn.close()
    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    (dp / "brain_pending_status.json").write_text(
        json.dumps(
            {
                "pyramid_coverage": {
                    "missing_targets": [
                        {"region": "USA", "delay": 0, "category": "pv", "have": 0, "target": 3, "deficit": 3},
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    sched = AdaptivePyramidFeedbackScheduler(db_path=db_p, root=tmp_path)
    ring = sched.build_weighted_ring(["USA", "GLB", "IND"])
    assert ring[-1] == "USA"
    assert ring.count("USA") == 1


def test_vol_regime_scale_floor_035_not_shadowed_and_zero_defensive(tmp_path: Path) -> None:
    st_p = tmp_path / "continuous_feedback_state.json"
    st_p.write_text(
        json.dumps({"crypto": {"vol_regime_scale": 0.1, "symbol_risk_multipliers": {"ETH/USDT": 1.0, "XRP/USDT": 1.1}}}),
        encoding="utf-8",
    )
    assert abs(load_symbol_feedback_multiplier("ETH/USDT", state_path=st_p) - 0.35) < 1e-6
    assert abs(load_symbol_feedback_multiplier("XRP/USDT", state_path=st_p) - 0.385) < 1e-6
    assert abs(load_symbol_feedback_multiplier("SOL/USDT", state_path=st_p) - 0.35) < 1e-6
    st_p.write_text(
        json.dumps({"crypto": {"vol_regime_scale": 0.0, "symbol_risk_multipliers": {"ETH/USDT": 1.0}}}),
        encoding="utf-8",
    )
    assert abs(load_symbol_feedback_multiplier("ETH/USDT", state_path=st_p) - 0.35) < 1e-6
    st_p.write_text(
        json.dumps({"crypto": {"vol_regime_scale": -0.5, "symbol_risk_multipliers": {"ETH/USDT": 1.0}}}),
        encoding="utf-8",
    )
    assert abs(load_symbol_feedback_multiplier("ETH/USDT", state_path=st_p) - 0.35) < 1e-6


def test_srm_maintenance_scans_runtime_logs_subdir(tmp_path: Path) -> None:
    sdir = tmp_path / "state"
    rdir = tmp_path / "runtime"
    (rdir / "logs").mkdir(parents=True)
    sdir.mkdir(parents=True)
    (rdir / "logs" / "big_test.log").write_bytes(b"x" * (2 * 1024 * 1024))
    res = run_srm_maintenance(sdir, rdir, log_warn_mb=1.0)
    assert res["large_logs"] == [{"name": "logs/big_test.log", "size_mb": 2.0}]
    assert "LARGE_LOG:logs/big_test.log:2.0MB" in res["alerts"]
