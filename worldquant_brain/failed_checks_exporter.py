"""Export FAILED_CHECKS / FAILED_CORR root causes and triage stale PENDING alphas."""
from __future__ import annotations

import json
import os
import re
import sqlite3
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

CHECK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("CONCENTRATED_WEIGHT", re.compile(r"CONCENTRATED_WEIGHT|WEIGHT_CONCENTRAT", re.I)),
    ("LOW_2Y_SHARPE", re.compile(r"LOW_2Y_SHARPE|2Y_SHARPE|TWO_YEAR", re.I)),
    ("LOW_SUB_UNIVERSE_SHARPE", re.compile(r"LOW_SUB_UNIVERSE_SHARPE|SUB_UNIVERSE", re.I)),
    ("LOW_SHARPE", re.compile(r"LOW_SHARPE", re.I)),
    ("LOW_FITNESS", re.compile(r"LOW_FITNESS", re.I)),
    ("HIGH_TURNOVER", re.compile(r"HIGH_TURNOVER|LOW_TURNOVER|TURNOVER", re.I)),
    ("LOW_MARGIN", re.compile(r"LOW_MARGIN|MARGIN", re.I)),
    ("SELF_CORRELATION", re.compile(r"SELF_CORR|PP_CORR|POWER_POOL_CORR", re.I)),
    ("PROD_CORRELATION", re.compile(r"PROD_CORR|FAILED_CORR|CORRELATION", re.I)),
)

REMEDIATION_HINTS: dict[str, str] = {
    "CONCENTRATED_WEIGHT": "Lower truncation to 0.03-0.05 and wrap outer rank()/group_rank()/winsorize(std=3).",
    "LOW_2Y_SHARPE": "Shorten lookback window or pivot to recent-2Y resilient signals.",
    "LOW_SUB_UNIVERSE_SHARPE": "Use higher-coverage data fields or widen ts_backfill window.",
    "HIGH_TURNOVER": "Raise decay, wrap hump(..., hump=0.002..0.005) or ts_decay_linear.",
    "LOW_MARGIN": "Reduce turnover via decay/hump and tighten truncation.",
    "LOW_FITNESS": "Lower decay slightly, apply signed_power(..., 1.25..1.35) or tighten truncation.",
    "LOW_SHARPE": "Target Power Pool (<=8 ops, <=3 fields, Sh>=1.0) or sharpen signal.",
    "SELF_CORRELATION": "Switch to Risk-Handled 2X neutralization (CROWDING/FAST) or rotate dataset.",
    "PROD_CORRELATION": "Rotate into uncovered pyramid regions/datasets (GLB/KOR/TWN/HKG/IND/GBR).",
}


def _extract_check_codes(status: str, reason: str) -> list[str]:
    blob = f"{status or ''} {reason or ''}"
    found = [code for code, pat in CHECK_PATTERNS if pat.search(blob)]
    if not found and str(status or "").upper() == "FAILED_CORR":
        found.append("PROD_CORRELATION")
    return found or ["UNSPECIFIED_CHECK"]


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {str(r[1]) for r in rows}


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    s = str(ts).strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def _pick_col(cols: set[str], candidates: tuple[str, ...]) -> str | None:
    for c in candidates:
        if c in cols:
            return c
    return None


def export_failed_checks_feedback(
    vault_db_path: str | Path,
    output_path: str | Path,
    *,
    limit: int = 80,
    stale_hours: float = 48.0,
) -> dict[str, Any]:
    """Export recent FAILED_CHECKS/FAILED_CORR root causes and stale PENDING diagnostics."""
    src = Path(vault_db_path)
    out_file = Path(output_path)
    now_utc = datetime.now(timezone.utc)
    now_tpe = now_utc.astimezone(timezone(timedelta(hours=8)))

    result: dict[str, Any] = {
        "schema_version": "1.0",
        "updated_at_utc": now_utc.isoformat(),
        "updated_at_taipei": now_tpe.strftime("%Y-%m-%d %H:%M:%S+08:00"),
        "source_db": str(src),
        "failure_code_counts": {},
        "recent_failures": [],
        "stale_pending_hours_threshold": stale_hours,
        "stale_pending_alphas": [],
    }
    if str(vault_db_path) == ":memory:" or not src.exists():
        return result

    code_counter: Counter[str] = Counter()
    recent_failures: list[dict[str, Any]] = []
    stale_pending: list[dict[str, Any]] = []

    conn = sqlite3.connect(f"file:{src}?mode=ro", uri=True, timeout=5.0)
    try:
        tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "brain_candidate_pool" in tables:
            cols = _table_columns(conn, "brain_candidate_pool")
            reason_col = _pick_col(cols, ("fail_reason", "error_message", "last_error", "failed_checks", "notes", "reason"))
            expr_col = _pick_col(cols, ("expression", "regular"))
            region_col = _pick_col(cols, ("region",))
            settings_col = _pick_col(cols, ("settings_json", "settings"))
            upd_col = _pick_col(cols, ("updated_at", "created_at"))
            crt_col = _pick_col(cols, ("created_at", "updated_at"))

            sel_cols = ["alpha_id", "status"]
            for opt in ("sharpe", "fitness", "turnover", "margin", region_col, expr_col, settings_col, reason_col, upd_col, crt_col):
                if opt and opt not in sel_cols:
                    sel_cols.append(opt)

            order_col = upd_col or crt_col or "rowid"
            q_fail = (
                f"SELECT {', '.join(sel_cols)} FROM brain_candidate_pool "
                f"WHERE UPPER(status) IN ('FAILED_CHECKS', 'FAILED_CORR', 'SUBMIT_FAILED') "
                f"ORDER BY {order_col} DESC LIMIT ?"
            )
            for row in conn.execute(q_fail, (int(limit),)).fetchall():
                rec = dict(zip(sel_cols, row))
                reason_txt = str(rec.get(reason_col) or "") if reason_col else ""
                codes = _extract_check_codes(str(rec.get("status") or ""), reason_txt)
                for c in codes:
                    code_counter[c] += 1
                settings_obj: dict[str, Any] = {}
                if settings_col and rec.get(settings_col):
                    try:
                        settings_obj = json.loads(str(rec[settings_col]))
                    except Exception:
                        settings_obj = {}
                region_val = rec.get(region_col) if region_col else settings_obj.get("region")
                recent_failures.append({
                    "alpha_id": rec.get("alpha_id"),
                    "status": rec.get("status"),
                    "region": region_val,
                    "sharpe": rec.get("sharpe"),
                    "fitness": rec.get("fitness"),
                    "turnover": rec.get("turnover"),
                    "margin": rec.get("margin"),
                    "expression": rec.get(expr_col) if expr_col else None,
                    "failed_codes": codes,
                    "remediation_hints": [REMEDIATION_HINTS[c] for c in codes if c in REMEDIATION_HINTS],
                    "raw_reason": reason_txt[:400],
                    "updated_at": rec.get(upd_col) if upd_col else None,
                })

            q_pend = (
                f"SELECT {', '.join(sel_cols)} FROM brain_candidate_pool "
                f"WHERE UPPER(status) = 'PENDING' ORDER BY {order_col} ASC"
            )
            for row in conn.execute(q_pend).fetchall():
                rec = dict(zip(sel_cols, row))
                dt = _parse_iso(rec.get(crt_col) if crt_col else None)
                age_h = round((now_utc - dt).total_seconds() / 3600.0, 1) if dt else None
                if age_h is not None and age_h >= float(stale_hours):
                    reason_txt = str(rec.get(reason_col) or "") if reason_col else ""
                    stale_pending.append({
                        "alpha_id": rec.get("alpha_id"),
                        "age_hours": age_h,
                        "sharpe": rec.get("sharpe"),
                        "fitness": rec.get("fitness"),
                        "turnover": rec.get("turnover"),
                        "margin": rec.get("margin"),
                        "created_at": rec.get(crt_col) if crt_col else None,
                        "last_reason": reason_txt[:400],
                    })
    finally:
        conn.close()

    result["failure_code_counts"] = dict(code_counter.most_common())
    result["recent_failures"] = recent_failures
    result["stale_pending_alphas"] = stale_pending

    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_file.parent / f".{out_file.name}.{os.getpid()}.tmp"
    try:
        tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        os.replace(tmp, out_file)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except Exception:
                pass
    return result


def triage_stale_pending(
    vault_db_path: str | Path,
    *,
    max_age_hours: float = 48.0,
    target_status: str = "STALE_PENDING_REVIEW",
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Move PENDING alphas older than max_age_hours out of the head of the submit queue."""
    src = Path(vault_db_path)
    if not src.exists():
        return []
    now_utc = datetime.now(timezone.utc)
    triaged: list[dict[str, Any]] = []
    with sqlite3.connect(str(src), timeout=10.0) as conn:
        cols = _table_columns(conn, "brain_candidate_pool")
        if "alpha_id" not in cols or "created_at" not in cols:
            return []
        rows = conn.execute(
            "SELECT alpha_id, sharpe, fitness, created_at FROM brain_candidate_pool WHERE UPPER(status) = 'PENDING'"
        ).fetchall()
        for aid, sh, fit, crt in rows:
            dt = _parse_iso(crt)
            if dt is None:
                continue
            age_h = (now_utc - dt).total_seconds() / 3600.0
            if age_h >= float(max_age_hours):
                triaged.append({"alpha_id": aid, "sharpe": sh, "fitness": fit, "age_hours": round(age_h, 1)})
                if not dry_run:
                    conn.execute(
                        "UPDATE brain_candidate_pool SET status = ? WHERE alpha_id = ? AND UPPER(status) = 'PENDING'",
                        (target_status, aid),
                    )
        if not dry_run and triaged:
            conn.commit()
    return triaged


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Export FAILED_CHECKS feedback & triage stale PENDING alphas")
    p.add_argument("--db", required=True, help="Path to alpha_vault.db")
    p.add_argument("--out", default="data_persistence/failed_checks_feedback.json", help="Output JSON path")
    p.add_argument("--triage-stale-hours", type=float, default=0.0, help="If >0, move PENDING older than N hours to STALE_PENDING_REVIEW")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.triage_stale_hours > 0:
        moved = triage_stale_pending(args.db, max_age_hours=args.triage_stale_hours, dry_run=args.dry_run)
        print(f"[STALE_PENDING_TRIAGE] dry_run={args.dry_run} count={len(moved)} ids={[m['alpha_id'] for m in moved]}")
    rep = export_failed_checks_feedback(args.db, args.out)
    print(f"[FAILED_CHECKS_EXPORT] failures={len(rep['recent_failures'])} stale_pending={len(rep['stale_pending_alphas'])} codes={rep['failure_code_counts']}")
