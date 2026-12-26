"""Export FAILED_CHECKS / FAILED_CORR root causes and triage stale PENDING alphas."""
from __future__ import annotations
import logging
_logger = logging.getLogger(__name__)

import json
import math
import re
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from quant_core.io_utils import atomic_write_json

CHECK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("LOW_ROBUST_UNIVERSE_SHARPE", re.compile(r"LOW_ROBUST_UNIVERSE_SHARPE", re.I)),
    ("LOW_ROBUST_UNIVERSE_RETURNS", re.compile(r"LOW_ROBUST_UNIVERSE_RETURNS", re.I)),
    ("LOW_ASI_JPN_SHARPE", re.compile(r"LOW_ASI_JPN_SHARPE", re.I)),
    ("LOW_DURATION", re.compile(r"LOW_DURATION", re.I)),
    ("IS_LADDER_SHARPE", re.compile(r"IS_LADDER_SHARPE", re.I)),
    ("CONCENTRATED_WEIGHT", re.compile(r"CONCENTRATED_WEIGHT|WEIGHT_CONCENTRAT", re.I)),
    ("LOW_2Y_SHARPE", re.compile(r"LOW_2Y_SHARPE|2Y_SHARPE|TWO_YEAR", re.I)),
    ("LOW_SUB_UNIVERSE_SHARPE", re.compile(r"LOW_SUB_UNIVERSE_SHARPE|SUB_UNIVERSE", re.I)),
    ("LOW_SHARPE", re.compile(r"LOW_SHARPE", re.I)),
    ("LOW_FITNESS", re.compile(r"LOW_FITNESS", re.I)),
    ("LOW_RETURNS", re.compile(r"LOW_RETURNS", re.I)),
    ("LOW_TURNOVER", re.compile(r"LOW_TURNOVER", re.I)),
    ("HIGH_TURNOVER", re.compile(r"(?<!LOW_)TURNOVER", re.I)),
    ("LOW_MARGIN", re.compile(r"LOW_MARGIN|INSUFFICIENT_MARGIN", re.I)),
    ("LOW_COVERAGE", re.compile(r"LOW_COVERAGE", re.I)),
    ("CLUSTER_TEST", re.compile(r"CLUSTER_TEST", re.I)),
    ("OLD_SIMULATION", re.compile(r"OLD_SIMULATION", re.I)),
    ("SELF_CORRELATION", re.compile(r"SELF_CORR|PP_CORR|POWER_POOL_CORR", re.I)),
    ("PROD_CORRELATION", re.compile(r"PROD_CORR|PRODUCTION_CORR", re.I)),
)

REMEDIATION_HINTS: dict[str, str] = {
    "CONCENTRATED_WEIGHT": "Lower truncation to 0.03-0.05 and wrap outer rank()/group_rank()/winsorize(std=3).",
    "LOW_2Y_SHARPE": "Shorten lookback window (20-63) or pivot to recent-2Y resilient signals.",
    "LOW_SUB_UNIVERSE_SHARPE": "Use higher-coverage fundamental/analyst fields, SUBINDUSTRY/INDUSTRY, or widen ts_backfill.",
    "LOW_ROBUST_UNIVERSE_SHARPE": "Replace sparse event fields with high-coverage fields and apply 2X theme neutralization.",
    "LOW_ROBUST_UNIVERSE_RETURNS": "Boost core signal amplitude via signed_power(..., 1.25) or lower decay slightly.",
    "LOW_ASI_JPN_SHARPE": "Ensure maxTrade='ON' for ASI/JPN and blend COUNTRY/CROWDING neutralization.",
    "LOW_DURATION": "Extend smoothing window via ts_decay_linear(..., 6..12) or fundamental ts_backfill.",
    "IS_LADDER_SHARPE": "Inspect time-period stability and tighten lookback windows to stabilize sub-period Sharpe.",
    "LOW_TURNOVER": "Lower decay (0-3), shorten lookback window, or remove excessive hump/smoothing.",
    "HIGH_TURNOVER": "Raise decay (4-12), wrap hump(..., hump=0.002..0.005) or ts_decay_linear (no double wrapping).",
    "LOW_MARGIN": "Reduce turnover via decay/hump and tighten truncation.",
    "LOW_FITNESS": "Lower decay slightly, apply signed_power(..., 1.25..1.35) or tighten truncation.",
    "LOW_RETURNS": "Lower decay or hump, or sharpen signal amplitude via signed_power(..., 1.25) while keeping turnover <=0.45.",
    "LOW_SHARPE": "Target Power Pool (<=8 ops, <=3 fields, Sh>=1.0) or sharpen signal.",
    "LOW_COVERAGE": "Apply ts_backfill(field, 60) or group_backfill and verify universe coverage > 0.7.",
    "CLUSTER_TEST": "Switch to 2X Risk-Handled neutralization (CROWDING/FAST/SLOW_AND_FAST) or new dataset.",
    "OLD_SIMULATION": "Re-simulate fresh 10Y FULL version before submission or archive duplicate.",
    "SELF_CORRELATION": "Switch to Risk-Handled 2X neutralization (CROWDING/FAST) or rotate dataset.",
    "PROD_CORRELATION": "Rotate into uncovered unlocked pyramid regions/datasets (GLB/IND/GBR/JPN/ASI/DEU/AMR).",
}


def _extract_check_codes(
    status: str,
    reason: str,
    *,
    prod_corr: float | None = None,
    self_corr: float | None = None,
    turnover: float | None = None,
) -> list[str]:
    blob = f"{status or ''} {reason or ''}"
    found: list[str] = []
    for code, pat in CHECK_PATTERNS:
        if pat.search(blob) and code not in found:
            found.append(code)
    if prod_corr is not None and math.isfinite(prod_corr) and prod_corr >= 0.70 and "PROD_CORRELATION" not in found:
        found.append("PROD_CORRELATION")
    if self_corr is not None and math.isfinite(self_corr) and self_corr >= 0.70 and "SELF_CORRELATION" not in found:
        found.append("SELF_CORRELATION")
    if (
        str(status or "").upper() == "FAILED_CORR"
        and not any(c in found for c in ("PROD_CORRELATION", "SELF_CORRELATION", "CLUSTER_TEST"))
    ):
        found.append("PROD_CORRELATION")
    if turnover is not None and math.isfinite(turnover) and turnover > 0.70 and "HIGH_TURNOVER" not in found:
        found.append("HIGH_TURNOVER")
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


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
        return num if math.isfinite(num) else None
    except (TypeError, ValueError):
        return None


def _parse_settings_json(raw: Any) -> dict[str, Any]:
    if not raw:
        return {}
    if isinstance(raw, dict):
        return dict(raw)
    try:
        parsed = json.loads(str(raw))
        return dict(parsed) if isinstance(parsed, dict) else {}
    except Exception:
        return {}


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

    safe_limit = 80
    if not isinstance(limit, bool):
        try:
            lf = float(limit)
            if math.isfinite(lf) and int(lf) > 0:
                safe_limit = int(lf)
        except (TypeError, ValueError, OverflowError) as _exc_l154:
            _logger.debug("Suppressed %s at failed_checks_exporter.py:154: %s", type(_exc_l154).__name__, _exc_l154)
    limit = safe_limit

    safe_stale_hours = 48.0
    if not isinstance(stale_hours, bool):
        try:
            sf = float(stale_hours)
            if math.isfinite(sf) and sf > 0.0:
                safe_stale_hours = sf
        except (TypeError, ValueError) as _exc_l164:
            _logger.debug("Suppressed %s at failed_checks_exporter.py:164: %s", type(_exc_l164).__name__, _exc_l164)
    stale_hours = safe_stale_hours

    result: dict[str, Any] = {
        "schema_version": "1.1",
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

    conn = sqlite3.connect(f"{src.resolve().as_uri()}?mode=ro", uri=True, timeout=5.0)
    conn.execute("PRAGMA busy_timeout = 5000")
    try:
        tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "brain_candidate_pool" in tables:
            b_cols = _table_columns(conn, "brain_candidate_pool")
            reason_col = _pick_col(b_cols, ("fail_reason", "error_message", "last_error", "failed_checks", "notes", "reason"))
            expr_col = _pick_col(b_cols, ("expression", "regular"))
            region_col = _pick_col(b_cols, ("region",))
            settings_col = _pick_col(b_cols, ("settings_json", "settings"))
            upd_col = _pick_col(b_cols, ("updated_at", "created_at"))
            crt_col = _pick_col(b_cols, ("created_at", "updated_at"))

            select_exprs: list[str] = ["b.alpha_id AS alpha_id", "b.status AS status"]
            col_keys: list[str] = ["alpha_id", "status"]
            for opt in ("sharpe", "fitness", "turnover", "margin", "self_correlation", "is_check_status"):
                if opt in b_cols:
                    select_exprs.append(f"b.{opt} AS {opt}")
                    col_keys.append(opt)
            for b_key, b_col in (
                ("b_region", region_col),
                ("b_expr", expr_col),
                ("b_settings", settings_col),
                ("b_reason", reason_col),
                ("b_updated_at", upd_col),
                ("b_created_at", crt_col),
            ):
                if b_col:
                    select_exprs.append(f"b.{b_col} AS {b_key}")
                    col_keys.append(b_key)

            join_clauses: list[str] = []
            if "brain_rejected_alphas" in tables:
                br_cols = _table_columns(conn, "brain_rejected_alphas")
                if "alpha_id" in br_cols:
                    join_clauses.append("LEFT JOIN brain_rejected_alphas br ON br.alpha_id = b.alpha_id")
                    if "reason" in br_cols:
                        select_exprs.append("br.reason AS br_reason")
                        col_keys.append("br_reason")
                    if "status" in br_cols:
                        select_exprs.append("br.status AS br_status")
                        col_keys.append("br_status")

            if "funnel_reference_db" in tables:
                f_cols = _table_columns(conn, "funnel_reference_db")
                if "alpha_id" in f_cols:
                    join_clauses.append("LEFT JOIN funnel_reference_db f ON f.alpha_id = b.alpha_id")
                    for fc in ("reason", "outcome", "settings_json", "dataset_id", "stage"):
                        if fc in f_cols:
                            alias = f"f_{fc}"
                            select_exprs.append(f"f.{fc} AS {alias}")
                            col_keys.append(alias)

            if "qualified_alpha_archive" in tables:
                q_cols = _table_columns(conn, "qualified_alpha_archive")
                if "alpha_id" in q_cols:
                    join_clauses.append("LEFT JOIN qualified_alpha_archive q ON q.alpha_id = b.alpha_id")
                    for qc in ("settings_json", "tier", "submit_status"):
                        if qc in q_cols:
                            alias = f"q_{qc}"
                            select_exprs.append(f"q.{qc} AS {alias}")
                            col_keys.append(alias)

            if "alphas" in tables:
                a_cols = _table_columns(conn, "alphas")
                alphas_joined = False
                if "alpha_id" in a_cols and "brain_alpha_id" in a_cols:
                    join_clauses.append("LEFT JOIN alphas a ON (a.alpha_id = b.alpha_id OR a.brain_alpha_id = b.alpha_id)")
                    alphas_joined = True
                elif "alpha_id" in a_cols:
                    join_clauses.append("LEFT JOIN alphas a ON a.alpha_id = b.alpha_id")
                    alphas_joined = True
                elif "brain_alpha_id" in a_cols:
                    join_clauses.append("LEFT JOIN alphas a ON a.brain_alpha_id = b.alpha_id")
                    alphas_joined = True
                if alphas_joined:
                    for ac in ("region", "universe", "decay", "delay", "is_check_status", "rejection_reason", "rejection_code", "production_correlation", "self_correlation"):
                        if ac in a_cols:
                            alias = f"a_{ac}"
                            select_exprs.append(f"a.{ac} AS {alias}")
                            col_keys.append(alias)

            if "brain_alpha_corr_cache" in tables:
                c_cols = _table_columns(conn, "brain_alpha_corr_cache")
                if "alpha_id" in c_cols:
                    join_clauses.append("LEFT JOIN brain_alpha_corr_cache c ON c.alpha_id = b.alpha_id")
                    for cc in ("prod_corr", "local_self_corr"):
                        if cc in c_cols:
                            alias = f"c_{cc}"
                            select_exprs.append(f"c.{cc} AS {alias}")
                            col_keys.append(alias)

            order_col = f"b.{upd_col or crt_col}" if (upd_col or crt_col) else "b.rowid"
            joins_sql = " ".join(join_clauses)
            sel_sql = ", ".join(select_exprs)

            def _enrich_row(rec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], str | None, str, list[str], float | None, float | None]:
                settings_obj = (
                    _parse_settings_json(rec.get("b_settings"))
                    or _parse_settings_json(rec.get("f_settings_json"))
                    or _parse_settings_json(rec.get("q_settings_json"))
                )
                if not settings_obj and any(rec.get(k) is not None for k in ("a_region", "a_universe", "a_decay", "a_delay")):
                    if rec.get("a_region"):
                        settings_obj["region"] = str(rec["a_region"]).upper()
                    if rec.get("a_universe"):
                        settings_obj["universe"] = str(rec["a_universe"]).upper()
                    if rec.get("a_decay") is not None:
                        settings_obj["decay"] = rec["a_decay"]
                    if rec.get("a_delay") is not None:
                        settings_obj["delay"] = rec["a_delay"]

                reg_val = rec.get("b_region") or settings_obj.get("region") or rec.get("a_region")
                reg_str = str(reg_val).strip().upper() if reg_val else None

                reason_parts: list[str] = []
                for cand_key in ("b_reason", "br_reason", "f_reason", "a_rejection_reason", "a_rejection_code"):
                    txt = str(rec.get(cand_key) or "").strip()
                    if txt and txt not in reason_parts:
                        reason_parts.append(txt)
                for chk_key in ("is_check_status", "a_is_check_status"):
                    chk_val = str(rec.get(chk_key) or "").strip()
                    if chk_val and chk_val.upper() not in ("PASS", "PASSED", "OK") and chk_val not in reason_parts:
                        reason_parts.append(f"IS_CHECK={chk_val}")

                raw_reason = " | ".join(reason_parts)
                prod_corr = _safe_float(rec.get("c_prod_corr"))
                if prod_corr is None:
                    prod_corr = _safe_float(rec.get("a_production_correlation"))
                self_corr = _safe_float(rec.get("self_correlation"))
                if self_corr is None:
                    self_corr = _safe_float(rec.get("c_local_self_corr"))
                if self_corr is None:
                    self_corr = _safe_float(rec.get("a_self_correlation"))
                to_val = _safe_float(rec.get("turnover"))

                codes = _extract_check_codes(
                    str(rec.get("status") or ""),
                    raw_reason,
                    prod_corr=prod_corr,
                    self_corr=self_corr,
                    turnover=to_val,
                )
                return rec, settings_obj, reg_str, raw_reason, codes, prod_corr, self_corr

            q_fail = (
                f"SELECT {sel_sql} FROM brain_candidate_pool b {joins_sql} "
                f"WHERE UPPER(b.status) IN ('FAILED_CHECKS', 'FAILED_CORR', 'SUBMIT_FAILED') "
                f"ORDER BY {order_col} DESC LIMIT ?"
            )
            seen_fail_ids: set[str] = set()
            for row in conn.execute(q_fail, (int(limit) * 2,)).fetchall():
                rec = dict(zip(col_keys, row))
                aid = str(rec.get("alpha_id") or "")
                if aid in seen_fail_ids:
                    continue
                seen_fail_ids.add(aid)
                _, settings_obj, reg_str, raw_reason, codes, prod_corr, self_corr = _enrich_row(rec)
                for c in codes:
                    code_counter[c] += 1
                recent_failures.append({
                    "alpha_id": rec.get("alpha_id"),
                    "status": rec.get("status"),
                    "region": reg_str,
                    "settings": settings_obj,
                    "dataset_id": rec.get("f_dataset_id"),
                    "sharpe": _safe_float(rec.get("sharpe")),
                    "fitness": _safe_float(rec.get("fitness")),
                    "turnover": _safe_float(rec.get("turnover")),
                    "margin": _safe_float(rec.get("margin")),
                    "prod_corr": prod_corr,
                    "self_corr": self_corr,
                    "expression": rec.get("b_expr"),
                    "failed_codes": codes,
                    "remediation_hints": [REMEDIATION_HINTS[c] for c in codes if c in REMEDIATION_HINTS],
                    "raw_reason": raw_reason[:400],
                    "updated_at": rec.get("b_updated_at"),
                })
                if len(recent_failures) >= int(limit):
                    break

            q_pend = (
                f"SELECT {sel_sql} FROM brain_candidate_pool b {joins_sql} "
                f"WHERE UPPER(b.status) = 'PENDING' ORDER BY {order_col} ASC"
            )
            seen_pend_ids: set[str] = set()
            for row in conn.execute(q_pend).fetchall():
                rec = dict(zip(col_keys, row))
                aid = str(rec.get("alpha_id") or "")
                if aid in seen_pend_ids:
                    continue
                seen_pend_ids.add(aid)
                dt = _parse_iso(rec.get("b_created_at")) or _parse_iso(rec.get("b_updated_at"))
                age_h = round((now_utc - dt).total_seconds() / 3600.0, 1) if dt else None
                if age_h is not None and age_h >= float(stale_hours):
                    _, settings_obj, reg_str, raw_reason, codes, prod_corr, self_corr = _enrich_row(rec)
                    stale_pending.append({
                        "alpha_id": rec.get("alpha_id"),
                        "region": reg_str,
                        "settings": settings_obj,
                        "age_hours": age_h,
                        "sharpe": _safe_float(rec.get("sharpe")),
                        "fitness": _safe_float(rec.get("fitness")),
                        "turnover": _safe_float(rec.get("turnover")),
                        "margin": _safe_float(rec.get("margin")),
                        "prod_corr": prod_corr,
                        "self_corr": self_corr,
                        "expression": rec.get("b_expr"),
                        "failed_codes": codes,
                        "created_at": rec.get("b_created_at"),
                        "last_reason": raw_reason[:400],
                    })
    finally:
        conn.close()

    result["failure_code_counts"] = dict(code_counter.most_common())
    result["recent_failures"] = recent_failures
    result["stale_pending_alphas"] = stale_pending

    atomic_write_json(out_file, result, indent=2, ensure_ascii=False, allow_nan=False, fsync=True)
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
    if str(vault_db_path) == ":memory:" or not src.exists():
        return []
    try:
        threshold_hours = float(max_age_hours)
    except (TypeError, ValueError):
        return []
    if not math.isfinite(threshold_hours) or threshold_hours < 0.0:
        return []

    now_utc = datetime.now(timezone.utc)
    triaged: list[dict[str, Any]] = []
    with closing(sqlite3.connect(str(src), timeout=10.0)) as conn:
        conn.execute("PRAGMA busy_timeout = 10000")
        cols = _table_columns(conn, "brain_candidate_pool")
        if "alpha_id" not in cols or "created_at" not in cols or "status" not in cols:
            return []
        if not dry_run:
            conn.execute("BEGIN IMMEDIATE")
        try:
            rows = conn.execute(
                "SELECT alpha_id, sharpe, fitness, created_at FROM brain_candidate_pool WHERE UPPER(status) = 'PENDING'"
            ).fetchall()
            for aid, sh, fit, crt in rows:
                dt = _parse_iso(crt)
                if dt is None:
                    continue
                age_h = (now_utc - dt).total_seconds() / 3600.0
                if age_h >= threshold_hours:
                    triaged.append({"alpha_id": aid, "sharpe": sh, "fitness": fit, "age_hours": round(age_h, 1)})
                    if not dry_run:
                        conn.execute(
                            "UPDATE brain_candidate_pool SET status = ? WHERE alpha_id = ? AND UPPER(status) = 'PENDING'",
                            (target_status, aid),
                        )
            if not dry_run:
                conn.commit()
        except Exception:
            if not dry_run:
                conn.rollback()
            raise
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
