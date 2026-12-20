from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from quant_core.srm_maintenance import run_srm_maintenance


def test_sync_crypto_ps1_has_local_priority_guards() -> None:
    p = Path(r"C:\quant\sync_crypto.ps1")
    assert p.is_file()
    txt = p.read_text(encoding="utf-8")
    assert "sync_pause.lock" in txt
    assert "pytest" in txt
    assert "status --porcelain" in txt
    assert "rclone" in txt and '"copy"' in txt


def test_srm_maintenance_wal_checkpoint_and_large_log_alert(tmp_path: Path) -> None:
    st_dir = tmp_path / "state"
    rt_dir = tmp_path / "runtime"
    st_dir.mkdir(parents=True)
    rt_dir.mkdir(parents=True)
    db = st_dir / "ev_priority_queue.db"
    conn = sqlite3.connect(str(db))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)")
    conn.execute("INSERT INTO t VALUES (1, 'a')")
    conn.commit()
    conn.close()

    big_log = rt_dir / "huge.log"
    big_log.write_bytes(b"x" * (2 * 1024 * 1024))

    out_p = tmp_path / "srm_status.json"
    rep = run_srm_maintenance(st_dir, rt_dir, log_warn_mb=1.0, out_path=out_p)
    assert out_p.is_file()
    assert rep["databases"]["ev_priority_queue.db"]["checkpoint_status"] == "TRUNCATED"
    assert any("LARGE_LOG:huge.log" in a for a in rep["alerts"])
    loaded = json.loads(out_p.read_text(encoding="utf-8"))
    assert loaded["databases"]["ev_priority_queue.db"]["exists"] is True
