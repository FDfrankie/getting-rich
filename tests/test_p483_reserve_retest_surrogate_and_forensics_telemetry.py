from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest.mock import patch

from web_ui.telemetry_reader import TelemetryReader
from worldquant_brain.reserve_retest_engine import ReserveRetestEngine


def test_reserve_retest_pop_next_batch_filters_high_surrogate_corr(tmp_path: Path) -> None:
    db_path = tmp_path / "reserve_surrogate.db"
    eng = ReserveRetestEngine(db_path)
    sett = json.dumps({"region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "CROWDING", "simulationMode": "FULL"})
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        INSERT INTO reserve_retest_queue
        (job_id, job_type, source_alpha_id, target_region, simulation_mode, expression, settings_json, priority, status, created_at, updated_at)
        VALUES
        ('j_high', 'RESERVE_FULL', 'a1', 'USA', 'FULL', 'rank(ts_delta(close, 5))', ?, 20.0, 'PENDING', '2026-12-19T12:00:00Z', '2026-12-19T12:00:00Z'),
        ('j_good', 'RESERVE_FULL', 'a2', 'USA', 'FULL', 'rank(ts_delta(vwap, 10))', ?, 15.0, 'PENDING', '2026-12-19T12:00:00Z', '2026-12-19T12:00:00Z')
        """,
        (sett, sett),
    )
    conn.commit()
    conn.close()

    def _fake_score(expr: str, **kwargs: object) -> dict[str, object]:
        if "close" in expr:
            return {"ok": True, "surrogate_active": True, "pass_prob": 0.25, "corr_risk_prob": 0.94}
        return {"ok": True, "surrogate_active": True, "pass_prob": 0.41, "corr_risk_prob": 0.28}

    with patch("worldquant_brain.local_alpha_prescreener.score_alpha_with_surrogate", side_effect=_fake_score):
        claimed = eng.pop_next_batch(batch_size=2, max_surrogate_corr_risk=0.88)

    assert len(claimed) == 1
    assert claimed[0]["job_id"] == "j_good"
    assert claimed[0]["surrogate_pass_prob"] == 0.41
    assert claimed[0]["surrogate_corr_risk"] == 0.28

    conn = sqlite3.connect(str(db_path))
    st_high = conn.execute("SELECT status FROM reserve_retest_queue WHERE job_id = 'j_high'").fetchone()
    conn.close()
    assert st_high is not None and st_high[0] == "FAILED"


def test_brain_forensics_exposes_surrogate_model_status(tmp_path: Path, monkeypatch) -> None:
    state_dir = tmp_path / "state"
    models_dir = state_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("QUANT_LOCAL_STATE_DIR", str(state_dir))

    reader = TelemetryReader()
    reader.base_dir = tmp_path
    out_missing = reader.get_brain_forensics()
    assert out_missing["surrogate_model"]["active"] is False

    pkl_path = models_dir / "brain_surrogate_prescreener.pkl"
    pkl_path.write_bytes(b"fake_surrogate_bytes" * 64)
    out_present = reader.get_brain_forensics()
    assert out_present["surrogate_model"]["active"] is True
    assert out_present["surrogate_model"]["size_kb"] > 0.0
    assert out_present["surrogate_model"]["updated_at_utc"]
