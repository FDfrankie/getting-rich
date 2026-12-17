from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from worldquant_brain.sqlite_resilience import (
    ensure_schema_from_ddl,
    execute_with_sqlite_retry,
)
from worldquant_brain.survey_sync import cleanup_obsolete_snapshots, sync_survey_summary


def test_p387_survey_sync_handles_str_root_and_none_payload(tmp_path: Path) -> None:
    target, changed1 = sync_survey_summary(str(tmp_path), None)
    assert changed1 is True
    assert json.loads(target.read_text(encoding="utf-8")) == {}
    _, changed2 = sync_survey_summary(tmp_path, {})
    assert changed2 is False
    kb_dir = tmp_path / "BRAIN_官方知識庫與研究紀錄"
    kb_dir.mkdir(parents=True, exist_ok=True)
    (kb_dir / "worldquant_brain_official_kb_v758_clean_quant.json.gz").write_bytes(b"old")
    (kb_dir / "worldquant_brain_official_kb_v759_clean_quant.json.gz").write_bytes(b"new")
    (kb_dir / "survey_consolidated_latest.json.gz").write_bytes(b"cur")
    res = cleanup_obsolete_snapshots(str(tmp_path))
    assert any("v758" in p for p in res["removed"])
    assert "worldquant_brain_official_kb_v759_clean_quant.json.gz" in res["preserved"]
    assert "survey_consolidated_latest.json.gz" in res["preserved"]


def test_p387_sqlite_resilience_sanitizes_retry_params_and_null_ddl(tmp_path: Path) -> None:
    db_file = tmp_path / "state.db"
    val = execute_with_sqlite_retry(
        db_file,
        lambda c: c.execute("SELECT 42").fetchone()[0],
        max_retries=True,
        base_delay=float("nan"),
        timeout=-5.0,
    )
    assert val == 42
    conn = sqlite3.connect(":memory:")
    try:
        assert ensure_schema_from_ddl(conn, None) == {}
        assert ensure_schema_from_ddl(conn, "   ") == {}
    finally:
        conn.close()
