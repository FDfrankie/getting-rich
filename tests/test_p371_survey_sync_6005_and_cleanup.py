from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path


def test_p371_survey_sync_6005_and_cleanup() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from worldquant_brain.survey_sync import (
        SURVEY_SYNC_VERSION,
        cleanup_obsolete_snapshots,
        sync_survey_summary,
    )

    assert SURVEY_SYNC_VERSION in ("P371", "P405") or SURVEY_SYNC_VERSION.startswith("P")

    meta_path = repo_root / "data_persistence" / "survey_consolidated_meta.json"
    assert meta_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta.get("ok") is True
    assert meta.get("survey_file") == "survey_consolidated_latest.json.gz"
    assert int(meta.get("entries_total") or meta.get("total_entries") or 0) >= 6005

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        staging = root / "_staging"
        kb = root / "BRAIN_官方知識庫與研究紀錄"
        staging.mkdir(parents=True, exist_ok=True)
        kb.mkdir(parents=True, exist_ok=True)

        (staging / "obsolete_test.bak").write_text("old", encoding="utf-8")
        (staging / "keep_patch.py").write_text("x = 1\n", encoding="utf-8")
        (kb / "worldquant_brain_official_kb_v758.json.gz").write_bytes(b"old")
        (kb / "worldquant_brain_official_kb_v759.json.gz").write_bytes(b"new")
        (kb / "survey_consolidated_latest.json.gz").write_bytes(b"survey")
        (kb / "state.db").write_bytes(b"sqlite")
        (kb / ".env").write_text("KEY=VAL\n", encoding="utf-8")

        target, changed = sync_survey_summary(root, meta)
        assert target.is_file()
        assert changed is True
        _, changed_again = sync_survey_summary(root, meta)
        assert changed_again is False

        res = cleanup_obsolete_snapshots(root)
        assert "_staging/obsolete_test.bak" in res["removed"]
        assert "BRAIN_官方知識庫與研究紀錄/worldquant_brain_official_kb_v758.json.gz" in res["removed"]
        assert "worldquant_brain_official_kb_v759.json.gz" in res["preserved"]
        assert "survey_consolidated_latest.json.gz" in res["preserved"]
        assert "state.db" in res["preserved"]
        assert ".env" in res["preserved"]
        assert (staging / "keep_patch.py").is_file()
        assert not (staging / "obsolete_test.bak").exists()
        assert not (kb / "worldquant_brain_official_kb_v758.json.gz").exists()
