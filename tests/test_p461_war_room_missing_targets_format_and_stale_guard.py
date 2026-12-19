from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from web_ui.telemetry_reader import TelemetryReaderMixin


def test_p461_format_missing_pyramid_target_handles_dict_and_str() -> None:
    fmt = TelemetryReaderMixin._format_missing_pyramid_target
    assert fmt(
        {"region": "USA", "delay": 1, "category": "fundamental", "have": 0, "target": 3, "deficit": 3}
    ) == "USA D1 fundamental (0/3)"
    assert fmt("USA D0 pv") == "USA D0 pv"


def test_p461_war_room_marks_stale_miner_and_formats_targets(monkeypatch) -> None:
    reader = TelemetryReaderMixin()
    stale_utc = (datetime.now(timezone.utc) - timedelta(minutes=75)).isoformat()
    fake_pend = {
        "updated_at_utc": stale_utc,
        "updated_at_taipei": "2026-12-19 11:40:44+08:00",
        "regions_unlocked": ["USA", "EUR"],
        "pyramid_coverage": {
            "total_blueprint_pyramids": 30,
            "filled_pyramids": 2,
            "coverage_ratio": 0.0667,
            "missing_targets": [
                {"region": "USA", "delay": 1, "category": "fundamental", "have": 1, "target": 3, "deficit": 2}
            ],
        },
    }

    def _fake_read(path: Path) -> dict:
        if path.name == "brain_pending_status.json":
            return fake_pend
        return {}

    monkeypatch.setattr(reader, "_read_json_file_safe", _fake_read)
    payload = reader.get_gold_consultant_war_room()
    assert payload["miner_stale"] is True
    assert payload["telemetry_age_min"] is not None and payload["telemetry_age_min"] >= 74.0
    assert payload["pyramid"]["missing_targets"] == ["USA D1 fundamental (1/3)"]
