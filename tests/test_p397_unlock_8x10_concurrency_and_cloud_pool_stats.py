"""Fast unit tests for P397: 8x10 Multi-Sim concurrency unlock & Cloud AI Pool stats."""
from __future__ import annotations

import json
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_p397_miner_service_concurrency_defaults() -> None:
    src = (ROOT / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8-sig")
    assert 'os.getenv("BRAIN_MAX_CONCURRENT_MULTISIMS", "8") or "8"' in src
    assert "_init_cap = _max_ms_cap" in src or "_init_cap = max(4, min(_max_ms_cap" in src
    assert (
        "_max_full_inflight = max(3, (dispatch_cap * 3) // 4) if dispatch_cap >= 4 else max(2, dispatch_cap - 1)" in src
        or "_max_full_inflight = max(2, (dispatch_cap * 3) // 4) if dispatch_cap >= 3 else 1" in src
        or "_max_full_inflight = max(2, min(3, dispatch_cap // 3)) if dispatch_cap >= 4 else max(1, dispatch_cap - 1)" in src
    )


def test_p397_cloud_ai_pool_summary_and_formatting(tmp_path: Path) -> None:
    from notifications.line_bot_handler import (
        TAIPEI_TZ,
        _format_cloud_ai_pool_line,
        _load_cloud_ai_pool_summary,
    )

    pool_dir = tmp_path / "ai_tuned_alphas"
    pool_dir.mkdir(parents=True, exist_ok=True)
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)

    (pool_dir / "ai_tuned_batch_20261217_1200.json").write_text(
        json.dumps([{"expression": "rank(close)"}] * 100),
        encoding="utf-8",
    )
    (pool_dir / "ai_tuned_batch_20261217_1315.json").write_text(
        json.dumps([{"expression": "rank(open)"}] * 316),
        encoding="utf-8",
    )
    (pool_dir / "ai_tuned_batch_20261217_1530.json").write_text(
        json.dumps({"batch_id": "w2", "candidates": [{"expression": "rank(high)"}] * 316}),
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
    now_tpe = datetime(2026, 12, 17, 16, 10, tzinfo=TAIPEI_TZ)
    old_utc = (now_tpe - timedelta(hours=6)).astimezone(timezone.utc).isoformat()
    in_win_utc = (now_tpe - timedelta(minutes=30)).astimezone(timezone.utc).isoformat()
    conn.execute(
        "INSERT INTO ai_tuned_ingest_history VALUES (?, ?, ?, ?, ?, 'DISPATCHED', ?)",
        ("h_old", "", "b0", "rank(a)", "USA", old_utc),
    )
    for idx in range(5):
        conn.execute(
            "INSERT INTO ai_tuned_ingest_history VALUES (?, ?, ?, ?, ?, 'DISPATCHED', ?)",
            (f"h_new_{idx}", "", "b1", f"rank(v{idx})", "EUR", in_win_utc),
        )
    conn.commit()
    conn.close()

    summary = _load_cloud_ai_pool_summary(tmp_path, state_dir, now_taipei_dt=now_tpe)
    assert summary["window_batches"] == 2
    assert summary["window_generated"] == 632
    assert summary["window_dispatched"] == 5
    assert summary["window_pending"] == 627
    assert summary["total_dispatched"] == 6

    line = _format_cloud_ai_pool_line(summary)
    assert "☁️ 雲端 AI 彈藥庫" in line
    assert "2 批 (632 支)" in line
    assert "已送測 5 支 / 待測 627 支" in line
    assert "累計送測 6 支" in line
