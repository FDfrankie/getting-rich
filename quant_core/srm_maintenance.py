from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def run_srm_maintenance(
    state_dir: str | Path = r"C:\quant_envs\state",
    runtime_dir: str | Path = r"C:\quant_envs\runtime",
    *,
    log_warn_mb: float = 50.0,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    sdir = Path(state_dir)
    rdir = Path(runtime_dir)
    db_results: dict[str, dict[str, Any]] = {}
    for db_name in ("alpha_vault.db", "system_state.db", "ev_priority_queue.db"):
        dbp = sdir / db_name
        wal_p = sdir / f"{db_name}-wal"
        if not dbp.is_file():
            db_results[db_name] = {"exists": False}
            continue
        wal_before_mb = round(wal_p.stat().st_size / (1024.0 * 1024.0), 3) if wal_p.is_file() else 0.0
        ckpt_status = "SKIPPED"
        busy = 0
        try:
            conn = sqlite3.connect(str(dbp), timeout=3.0)
            conn.execute("PRAGMA busy_timeout=3000")
            try:
                row = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
                busy = int(row[0] or 0) if row else 0
                ckpt_status = "TRUNCATED" if busy == 0 else "BUSY_PARTIAL"
            finally:
                conn.close()
        except sqlite3.Error as exc:
            ckpt_status = f"LOCKED:{type(exc).__name__}"
        wal_after_mb = round(wal_p.stat().st_size / (1024.0 * 1024.0), 3) if wal_p.is_file() else 0.0
        db_results[db_name] = {
            "exists": True,
            "db_size_mb": round(dbp.stat().st_size / (1024.0 * 1024.0), 2),
            "wal_before_mb": wal_before_mb,
            "wal_after_mb": wal_after_mb,
            "checkpoint_status": ckpt_status,
            "busy": busy,
        }

    large_logs: list[dict[str, Any]] = []
    if rdir.is_dir():
        for lp in sorted(rdir.glob("*.log")):
            try:
                mb = lp.stat().st_size / (1024.0 * 1024.0)
                if mb >= float(log_warn_mb):
                    large_logs.append({"name": lp.name, "size_mb": round(mb, 2)})
            except OSError:
                continue

    payload = {
        "schema_version": 1,
        "updated_at_utc": _utc_now_iso(),
        "state_dir": str(sdir),
        "runtime_dir": str(rdir),
        "databases": db_results,
        "large_logs": large_logs,
        "alerts": [f"LARGE_LOG:{x['name']}:{x['size_mb']}MB" for x in large_logs],
    }
    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        tmp = op.with_suffix(op.suffix + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        os.replace(tmp, op)
    return payload
