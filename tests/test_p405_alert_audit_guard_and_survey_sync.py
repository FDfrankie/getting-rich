from __future__ import annotations

import gzip
import json
import sqlite3
from pathlib import Path
from unittest.mock import patch

import numpy as np

from notifications import alert_manager as am
from observability import audit_log as al


def test_p405_notify_alert_coerces_string_and_none_severity() -> None:
    am._DEFAULT_ALERT_MANAGER._last_sent.clear()
    am._DEFAULT_ALERT_MANAGER._inflight.clear()
    captured: list[tuple[str, str, str]] = []

    def fake_send(url: str, title: str, content: str, *, timeout: float = 10.0) -> bool:
        captured.append((url, title, content))
        return True

    with patch.object(am, "send_webhook_notification", side_effect=fake_send):
        ok_str = am.notify_alert(
            "risk_halt",
            "drawdown exceeded",
            severity="critical",
            webhook_url="https://hooks.example.com/test",
            force=True,
        )
        ok_none = am.notify_alert(
            "drift_check",
            "minor drift",
            severity=None,
            webhook_url="https://hooks.example.com/test",
            force=True,
        )

    assert ok_str is True
    assert ok_none is True
    assert captured[0][1] == "[CRITICAL] risk_halt"
    assert captured[1][1] == "[WARNING] drift_check"


def test_p405_audit_log_scrub_numpy_scalars_and_db_path_strip(tmp_path: Path) -> None:
    payload = {
        "sharpe": np.float32("nan"),
        "inf_val": np.float64("inf"),
        "ok_val": np.float64(1.25),
        "int_val": np.int64(7),
        "api_key": "super_secret_123",
    }
    cleaned = al.scrub(payload)
    assert cleaned["sharpe"] is None
    assert cleaned["inf_val"] is None
    assert cleaned["ok_val"] == 1.25
    assert cleaned["int_val"] == 7
    assert cleaned["api_key"] == "***"
    encoded = json.dumps(cleaned, allow_nan=False)
    assert "super_secret_123" not in encoded

    db_file = tmp_path / "audit_p405.db"
    logger = al.AuditLog(f"  {db_file}  ")
    assert logger.db_path == str(db_file)
    event_id = logger.write(
        component="risk",
        action="check",
        outcome="ok",
        details=payload,
    )
    assert isinstance(event_id, str) and len(event_id) == 32
    with sqlite3.connect(db_file) as conn:
        row = conn.execute(
            "SELECT details_json FROM audit_events WHERE event_id = ?",
            (event_id,),
        ).fetchone()
    assert row is not None
    stored = json.loads(row[0])
    assert stored["sharpe"] is None
    assert stored["inf_val"] is None
    assert stored["api_key"] == "***"


def test_p405_survey_sync_and_safe_cleanup(tmp_path: Path) -> None:
    import importlib.util

    installer_path = Path(__file__).resolve().parent.parent / "_staging" / "install_p405_alert_audit_guard_and_survey_sync.py"
    if not installer_path.exists():
        return
    spec = importlib.util.spec_from_file_location("install_p405_mod", installer_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    kb_dir = tmp_path / "BRAIN_官方知識庫與研究紀錄"
    kb_dir.mkdir(parents=True)
    staging_dir = tmp_path / "_staging"
    staging_dir.mkdir(parents=True)
    dp_dir = tmp_path / "data_persistence"
    dp_dir.mkdir(parents=True)

    survey_gz = kb_dir / "survey_consolidated_latest.json.gz"
    survey_payload = {
        "metadata": {"total_entries": 2},
        "entries": [{"title": "A", "theme": "T1"}, {"title": "B", "theme": "T2"}],
        "theme_counts": {"T1": 1, "T2": 1},
    }
    with gzip.open(survey_gz, "wt", encoding="utf-8") as fh:
        json.dump(survey_payload, fh, ensure_ascii=False)

    old_kb = kb_dir / "worldquant_brain_official_kb_v750_clean_quant.json.gz"
    new_kb = kb_dir / "worldquant_brain_official_kb_v759_clean_quant.json.gz"
    old_kb.write_bytes(b"old")
    new_kb.write_bytes(b"new")
    obs_bak = staging_dir / "obsolete_p100.bak"
    obs_bak.write_text("bak", encoding="utf-8")
    env_file = tmp_path / ".env"
    env_file.write_text("KEEP=1\n", encoding="utf-8")
    db_file = dp_dir / "keep.db"
    db_file.write_bytes(b"sqlite")

    changed1, cleaned1 = mod._sync_survey_and_cleanup(tmp_path)
    assert changed1 is True
    assert not old_kb.exists()
    assert not obs_bak.exists()
    assert new_kb.exists()
    assert survey_gz.exists()
    assert env_file.exists()
    assert db_file.exists()
    assert len(cleaned1) == 2

    meta = json.loads((dp_dir / "survey_consolidated_meta.json").read_text(encoding="utf-8"))
    assert meta["entries_total"] == 2
    assert meta["theme_counts"] == {"T1": 1, "T2": 1}

    changed2, cleaned2 = mod._sync_survey_and_cleanup(tmp_path)
    assert changed2 is False
    assert cleaned2 == []
