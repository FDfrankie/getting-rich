#!/usr/bin/env python3
"""
CAC 2026 (China Alpha Competition) Live Progress Tracker (P128)
===============================================================
Inspects local `alpha_vault.db` (strictly on local disk per AGENTS.md Rule 2)
to report real-time progress toward the CAC 2026 10-alpha stipend gate
(deadline: 2027-01-03 23:59 EST / 2027-01-04 12:59 Taipei).
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEADLINE_UTC = datetime(2027, 1, 4, 4, 59, 59, tzinfo=timezone.utc)
MIN_ALPHAS = 10


def _connect_ro(path: Path) -> sqlite3.Connection:
    uri = f"{path.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=15.0)
    conn.execute("PRAGMA busy_timeout = 5000")
    return conn


def _get_vault_db_path() -> Path:
    env_dir = os.environ.get("QUANT_LOCAL_STATE_DIR", "").strip()
    if env_dir:
        base = Path(env_dir)
    elif os.name == "nt" and Path(r"C:\quant_envs\state").exists():
        base = Path(r"C:\quant_envs\state")
    else:
        base = Path.home() / ".antigravity_quant_state"
    return base / "alpha_vault.db"


def get_cac2026_status(db_path: Path | None = None) -> dict[str, Any]:
    path = db_path or _get_vault_db_path()
    now = datetime.now(timezone.utc)
    days_left = round(max(0.0, (DEADLINE_UTC - now).total_seconds() / 86400.0), 2)
    report: dict[str, Any] = {
        "competition": "China Alpha Competition (CAC 2026)",
        "deadline_est": "2027-01-03 23:59:59 EST",
        "days_remaining": days_left,
        "min_required_alphas": MIN_ALPHAS,
        "vault_db": str(path),
        "vault_exists": path.exists(),
        "submitted_chn_total": 0,
        "submitted_chn_d1": 0,
        "submitted_chn_d0": 0,
        "stipend_eligible": False,
        "gap_to_eligibility": MIN_ALPHAS,
        "staged_chn_candidates": 0,
    }
    if not path.exists():
        return report

    conn = _connect_ro(path)
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "brain_daily_submissions" in tables:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(brain_daily_submissions)").fetchall()}
            delay_expr = "COALESCE(delay, 1)" if "delay" in cols else "1"
            type_clause = "AND COALESCE(UPPER(submission_type), 'REGULAR') != 'SUPERALPHA'" if "submission_type" in cols else ""
            ts_col = next((c for c in ("submitted_at", "created_at", "date_submitted") if c in cols), None)
            ts_clause = f"AND COALESCE({ts_col}, '') >= '2026-12-07'" if ts_col else ""
            rows = conn.execute(
                f"SELECT {delay_expr}, COUNT(*) FROM brain_daily_submissions "
                f"WHERE UPPER(COALESCE(region, '')) = 'CHN' {type_clause} {ts_clause} GROUP BY 1"
            ).fetchall()
            for dly, cnt in rows:
                try:
                    dly_int = int(dly) if dly is not None else 1
                    cnt_int = int(cnt or 0)
                except (TypeError, ValueError):
                    continue
                if dly_int == 0:
                    report["submitted_chn_d0"] += cnt_int
                else:
                    report["submitted_chn_d1"] += cnt_int
            total = report["submitted_chn_d1"] + report["submitted_chn_d0"]
            report["submitted_chn_total"] = total
            report["stipend_eligible"] = total >= MIN_ALPHAS
            report["gap_to_eligibility"] = max(0, MIN_ALPHAS - total)

        if "brain_candidate_pool" in tables:
            pool_cols = {r[1] for r in conn.execute("PRAGMA table_info(brain_candidate_pool)").fetchall()}
            if "region" in pool_cols:
                row = conn.execute(
                    "SELECT COUNT(*) FROM brain_candidate_pool "
                    "WHERE UPPER(COALESCE(region, '')) = 'CHN' AND UPPER(COALESCE(status, '')) = 'PENDING'"
                ).fetchone()
                report["staged_chn_candidates"] = int(row[0] if row else 0)
            elif "alphas" in tables:
                alpha_cols = {r[1] for r in conn.execute("PRAGMA table_info(alphas)").fetchall()}
                id_exprs = [
                    expr
                    for col, expr in (
                        ("brain_alpha_id", "NULLIF(a.brain_alpha_id, '')"),
                        ("alpha_id", "NULLIF(a.alpha_id, '')"),
                        ("id", "CAST(a.id AS TEXT)"),
                    )
                    if col in alpha_cols
                ]
                if "region" in alpha_cols and "alpha_id" in pool_cols and id_exprs:
                    join_rhs = id_exprs[0] if len(id_exprs) == 1 else f"COALESCE({', '.join(id_exprs)})"
                    row = conn.execute(
                        f"SELECT COUNT(DISTINCT p.alpha_id) FROM brain_candidate_pool p "
                        f"JOIN alphas a ON p.alpha_id = {join_rhs} "
                        f"WHERE UPPER(COALESCE(a.region, '')) = 'CHN' AND UPPER(COALESCE(p.status, '')) = 'PENDING'"
                    ).fetchone()
                    report["staged_chn_candidates"] = int(row[0] if row else 0)
        if report["staged_chn_candidates"] == 0 and "qualified_alpha_archive" in tables:
            q_cols = {r[1] for r in conn.execute("PRAGMA table_info(qualified_alpha_archive)").fetchall()}
            if {"settings_json", "submit_status"} <= q_cols:
                row = conn.execute(
                    "SELECT COUNT(*) FROM qualified_alpha_archive "
                    "WHERE UPPER(COALESCE(settings_json, '')) LIKE '%\"CHN\"%' "
                    "AND UPPER(COALESCE(submit_status, '')) NOT IN ('SUBMITTED', 'DONE')"
                ).fetchone()
                report["staged_chn_candidates"] = int(row[0] if row else 0)
    finally:
        conn.close()
    return report


def main() -> int:
    print(json.dumps(get_cac2026_status(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
