from __future__ import annotations

from pathlib import Path

from tests.test_p291_ai_collab_skill_account_telemetry_and_line_report import (
    test_account_telemetry_and_line_formatting,
    test_collab_skill_and_agents_exist,
)


def test_p291_passes_with_preexisting_data_persistence_dir(tmp_path: Path):
    (tmp_path / "data_persistence").mkdir(parents=True, exist_ok=True)
    test_account_telemetry_and_line_formatting(tmp_path)
    test_collab_skill_and_agents_exist()
