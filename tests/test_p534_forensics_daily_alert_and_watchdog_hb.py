from __future__ import annotations

import json
from pathlib import Path

from web_ui.telemetry_reader import TelemetryReader


def test_p534_forensics_daily_zero_alert_uses_session_not_cumulative_and_exposes_whitespace(tmp_path: Path, monkeypatch) -> None:
    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("QUANT_LOCAL_STATE_DIR", str(state_dir))

    (dp / "brain_pending_status.json").write_text(
        json.dumps(
            {
                "updated_at_taipei": "2026-12-21 10:55:00+08:00",
                "miner_stats": {"completed": 85, "accepted": 0},
                "miner_stats_cumulative": {"totals": {"completed": 1800, "accepted": 19}},
            }
        ),
        encoding="utf-8",
    )
    (dp / "continuous_feedback_state.json").write_text(
        json.dumps(
            {
                "updated_at_utc": "2026-12-21T02:55:00Z",
                "brain": {
                    "whitespace_discovery": {
                        "ok": True,
                        "enqueued": 48,
                        "by_target": {"USA_D0": 8, "GLB_D1": 8, "AMR_D1": 8},
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    reader = TelemetryReader(base_dir=tmp_path)
    out = reader.get_brain_forensics(force_refresh=True)
    assert out["success"] is True
    assert out["daily_completed_total"] == 85
    assert out["daily_accepted_total"] == 0
    assert out["daily_accepted_zero_alert"] is True
    ws = out["continuous_feedback"]["whitespace_discovery"]
    assert ws["enqueued"] == 48
    assert ws["by_target"]["USA_D0"] == 8


def test_p534_watchdog_crypto_heartbeat_checks_freshest_across_local_state_and_repo() -> None:
    ps1 = Path("scripts/watchdog_check.ps1").read_text(encoding="utf-8")
    assert '(Join-Path $localStateDir "crypto_bot_heartbeat.json")' in ps1
    assert "$hbCandidates | Sort-Object { (Get-Item $_).LastWriteTime } -Descending" in ps1
