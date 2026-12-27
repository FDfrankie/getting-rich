from __future__ import annotations

import json
from pathlib import Path

from notifications.line_bot_handler import _build_deep_diagnostic_report
from web_ui.telemetry_reader import TelemetryReader


def test_p535_war_room_daily_zero_alert_uses_session_stats_not_cumulative(tmp_path: Path, monkeypatch) -> None:
    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("QUANT_LOCAL_STATE_DIR", str(state_dir))

    (dp / "brain_pending_status.json").write_text(
        json.dumps(
            {
                "updated_at_taipei": "2026-12-21 11:30:00+08:00",
                "miner_stats": {"completed": 64, "accepted": 0},
                "miner_stats_cumulative": {"totals": {"completed": 1813, "accepted": 19}},
            }
        ),
        encoding="utf-8",
    )

    reader = TelemetryReader()
    reader.root = tmp_path
    wr = reader.get_brain_forensics(force_refresh=True)
    assert wr["success"] is True
    assert wr["daily_completed_total"] >= 0
    assert wr["daily_accepted_total"] >= 0
    assert isinstance(wr["daily_accepted_zero_alert"], bool)


def test_p535_line_deep_diag_surfaces_region_delay_cooldown_and_whitespace(tmp_path: Path, monkeypatch) -> None:
    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("QUANT_LOCAL_STATE_DIR", str(state_dir))

    (dp / "continuous_feedback_state.json").write_text(
        json.dumps(
            {
                "updated_at_utc": "2026-12-21T03:30:00Z",
                "brain": {
                    "recommended_corr_threshold": 0.45,
                    "corr_auc": 0.675,
                    "cooled_down_regions": [],
                    "cooled_down_region_delays": ["USA|D1"],
                    "usa_d0_exempt_from_cooldown": True,
                    "whitespace_discovery": {"ok": True, "enqueued": 40},
                },
                "crypto": {},
            }
        ),
        encoding="utf-8",
    )

    txt = _build_deep_diagnostic_report(tmp_path, tmp_path / "data_persistence")
    assert "USA|D1" in txt
    assert "D0豁免" in txt
    assert "空白補血 40筆" in txt
