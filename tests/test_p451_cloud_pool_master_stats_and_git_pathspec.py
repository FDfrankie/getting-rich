from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_p451_cloud_ai_pool_summary_includes_master_pool(tmp_path: Path) -> None:
    from notifications.line_bot_handler import (
        TAIPEI_TZ,
        _format_cloud_ai_pool_line,
        _load_cloud_ai_pool_summary,
    )

    pool_dir = tmp_path / "ai_tuned_alphas"
    pool_dir.mkdir(parents=True, exist_ok=True)
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)

    now_tpe = datetime(2026, 12, 19, 7, 45, tzinfo=TAIPEI_TZ)
    master_dt = now_tpe - timedelta(hours=1)
    master_file = pool_dir / "ai_tuned_batch_master.json"
    master_file.write_text(
        json.dumps({"batch_id": "master", "candidates": [{"expression": "rank(close)"}] * 500}),
        encoding="utf-8",
    )
    os.utime(master_file, (master_dt.timestamp(), master_dt.timestamp()))

    daily_file = pool_dir / "ai_tuned_batch_20261219_0715.json"
    daily_file.write_text(
        json.dumps([{"expression": "rank(open)"}] * 120),
        encoding="utf-8",
    )

    db_path = state_dir / "alpha_vault.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE ai_tuned_ingest_history (
            candidate_hash TEXT PRIMARY KEY,
            parent_alpha_id TEXT,
            batch_id TEXT,
            expression TEXT NOT NULL,
            region TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'DISPATCHED',
            ingested_at TEXT NOT NULL
        )
        """
    )
    before_master_utc = (master_dt - timedelta(minutes=20)).astimezone(timezone.utc).isoformat()
    after_master_utc = (master_dt + timedelta(minutes=20)).astimezone(timezone.utc).isoformat()
    for idx in range(50):
        conn.execute(
            "INSERT INTO ai_tuned_ingest_history VALUES (?, ?, ?, ?, ?, 'DISPATCHED', ?)",
            (f"h_pre_{idx}", "", "b0", f"rank(a{idx})", "USA", before_master_utc),
        )
    for idx in range(180):
        conn.execute(
            "INSERT INTO ai_tuned_ingest_history VALUES (?, ?, ?, ?, ?, 'DISPATCHED', ?)",
            (f"h_post_{idx}", "", "b1", f"rank(b{idx})", "EUR", after_master_utc),
        )
    conn.commit()
    conn.close()

    summary = _load_cloud_ai_pool_summary(tmp_path, state_dir, now_taipei_dt=now_tpe)
    assert summary["window_batches"] == 1
    assert summary["window_generated"] == 120
    assert summary["window_dispatched"] == 230
    assert summary["master_total"] == 500
    assert summary["master_pending"] == 440
    assert summary["window_pending"] == 440
    assert summary["total_dispatched"] == 230

    line = _format_cloud_ai_pool_line(summary)
    assert "本輪產出 1 批 (120 支)" in line
    assert "已送測 230 支 / 總待測 440 支" in line
    assert "主庫 500｜累計送測 230 支" in line


def test_p451_git_safe_stage_paths_excludes_pool_and_gz(tmp_path: Path) -> None:
    from notifications import line_remote_ops

    porcelain = "\n".join(
        [
            " M notifications/line_bot_handler.py",
            "?? ai_tuned_alphas/ai_tuned_batch_master.json",
            " D ai_tuned_alphas/_archive/ai_tuned_batch_20261216_1607.json",
            " M BRAIN_官方知識庫與研究紀錄/brain_quant_kb_shard_brain_and_practitioner.jsonl.gz",
            " M scripts/kb_pipeline.py",
        ]
    )
    safe = line_remote_ops._collect_safe_stage_paths(tmp_path, porcelain)
    assert safe == [
        "notifications/line_bot_handler.py",
        "scripts/kb_pipeline.py",
    ]


def test_p451_auto_git_commit_falls_back_to_pathspec_from_file_on_winerror_206(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from notifications import line_remote_ops

    (tmp_path / ".git").mkdir()
    porcelain = " M notifications/line_bot_handler.py\n M notifications/line_remote_ops.py\n"
    fallback_inputs: list[str] = []

    def _fake_run(cmd, cwd=None, capture_output=True, text=True, timeout=None, input=None):
        if len(cmd) >= 2 and cmd[1] == "status":
            return subprocess.CompletedProcess(cmd, 0, stdout=porcelain, stderr="")
        if len(cmd) >= 2 and cmd[1] == "add":
            raise OSError(206, "The filename or extension is too long")
        if "--pathspec-from-file=-" in cmd:
            fallback_inputs.append(str(input or ""))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if len(cmd) >= 2 and cmd[1] == "diff":
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")
        if len(cmd) >= 2 and cmd[1] == "commit":
            return subprocess.CompletedProcess(cmd, 0, stdout="[main def5678] ok", stderr="")
        if len(cmd) >= 2 and cmd[1] == "push":
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
        if len(cmd) >= 2 and cmd[1] == "rev-parse":
            return subprocess.CompletedProcess(cmd, 0, stdout="def5678\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(line_remote_ops.subprocess, "run", _fake_run)
    res = line_remote_ops.auto_git_commit_and_push(tmp_path, "install_p451_test.py")
    assert res["ok"] is True
    assert res.get("commit") == "def5678"
    assert len(fallback_inputs) == 1
    assert "notifications/line_bot_handler.py" in fallback_inputs[0]
    assert "notifications/line_remote_ops.py" in fallback_inputs[0]
