from __future__ import annotations

import json
from pathlib import Path

from worldquant_brain.survey_sync import cleanup_obsolete_snapshots, sync_survey_summary


def test_p355_cleanup_preserves_latest_kb_db_and_env(tmp_path: Path) -> None:
    staging = tmp_path / "_staging"
    staging.mkdir(parents=True)
    bak = staging / "obsolete_p339_anchor_mismatch.bak"
    bak.write_text("bak", encoding="utf-8")
    keep_installer = staging / "install_p355_survey_sync_and_obsolete_cleanup.py"
    keep_installer.write_text("print('ok')\n", encoding="utf-8")

    kb_dir = tmp_path / "BRAIN_官方知識庫與研究紀錄"
    kb_dir.mkdir(parents=True)
    old_kb = kb_dir / "worldquant_brain_official_kb_v755_clean_quant.json.gz"
    old_kb.write_bytes(b"old")
    latest_kb = kb_dir / "worldquant_brain_official_kb_v759_clean_quant.json.gz"
    latest_kb.write_bytes(b"latest")
    survey_gz = kb_dir / "survey_consolidated_latest.json.gz"
    survey_gz.write_bytes(b"survey")
    db_file = kb_dir / "alpha_vault.db"
    db_file.write_bytes(b"sqlite")
    env_file = kb_dir / ".env"
    env_file.write_text("SECRET=1\n", encoding="utf-8")

    res = cleanup_obsolete_snapshots(tmp_path)
    assert not bak.exists()
    assert not old_kb.exists()
    assert keep_installer.exists()
    assert latest_kb.exists()
    assert survey_gz.exists()
    assert db_file.exists()
    assert env_file.exists()
    assert any("obsolete_p339_anchor_mismatch.bak" in p for p in res["removed"])
    assert any("v755" in p for p in res["removed"])
    assert "worldquant_brain_official_kb_v759_clean_quant.json.gz" in res["preserved"]


def test_p355_sync_survey_summary_is_idempotent(tmp_path: Path) -> None:
    payload = {"patch_id": "P355", "total_entries": 5830}
    target1, changed1 = sync_survey_summary(tmp_path, payload)
    assert changed1 is True
    assert target1.exists()
    loaded = json.loads(target1.read_text(encoding="utf-8"))
    assert loaded["total_entries"] == 5830

    target2, changed2 = sync_survey_summary(tmp_path, payload)
    assert target2 == target1
    assert changed2 is False
