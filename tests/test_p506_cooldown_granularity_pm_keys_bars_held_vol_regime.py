from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from quant_core.continuous_feedback_engine import load_symbol_feedback_multiplier
from worldquant_brain.alpha_factory_v2 import compute_adaptive_region_dataset_weights


def test_usa_d1_saturation_does_not_cooldown_usa_when_d0_has_deficit(tmp_path: Path) -> None:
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
                        {"region": "USA", "delay": 0, "category": "fundamental", "have": 0, "target": 3, "deficit": 3},
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    res = compute_adaptive_region_dataset_weights(db_path=db_p, root=tmp_path, regions=["USA", "GLB"])
    usa_info = res["region_scores"]["USA"]
    assert usa_info["d0_exempt_from_cooldown"] is True
    assert usa_info["d1_cooled_down"] is True
    assert usa_info["cooled_down"] is False
    assert "USA|D1" in res["cooled_down_region_delays"]
    assert "USA|D0" not in res["cooled_down_region_delays"]


def test_vol_regime_scale_applied_in_symbol_feedback_multiplier(tmp_path: Path) -> None:
    st_p = tmp_path / "continuous_feedback_state.json"
    st_p.write_text(
        json.dumps(
            {
                "crypto": {
                    "vol_regime_scale": 0.60,
                    "symbol_risk_multipliers": {
                        "ETH/USDT": 1.0,
                        "XRP/USDT": 1.1,
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    assert abs(load_symbol_feedback_multiplier("ETH/USDT", state_path=st_p) - 0.60) < 1e-6
    assert abs(load_symbol_feedback_multiplier("XRP/USDT", state_path=st_p) - 0.66) < 1e-6
    assert abs(load_symbol_feedback_multiplier("SOL/USDT", state_path=st_p) - 0.60) < 1e-6
