from __future__ import annotations

import json
import logging
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


_ALPHA_VAULT_PERF_INDEX_DDL: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_ai_tuned_ingest_ingested_at ON ai_tuned_ingest_history(ingested_at)",
    "CREATE INDEX IF NOT EXISTS idx_bcp_status_score ON brain_candidate_pool(status, score DESC, sharpe DESC, fitness DESC)",
    "CREATE INDEX IF NOT EXISTS idx_bcp_status_created ON brain_candidate_pool(status, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_bcp_upper_status_created ON brain_candidate_pool(UPPER(status), created_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_qaa_sharpe_fitness ON qualified_alpha_archive(sharpe DESC, fitness DESC)",
    "CREATE INDEX IF NOT EXISTS idx_qaa_upper_status_sharpe ON qualified_alpha_archive(UPPER(COALESCE(submit_status, '')), sharpe DESC, fitness DESC)",
    "CREATE INDEX IF NOT EXISTS idx_lpa_status_fit_sh ON local_prescreened_alphas(status, local_fitness DESC, local_sharpe DESC)",
    "CREATE INDEX IF NOT EXISTS idx_lpa_status_leased ON local_prescreened_alphas(status, leased_until)",
    "CREATE INDEX IF NOT EXISTS idx_afv2_bandit_region_ds ON afv2_bandit_arms(region, dataset_id, pulls, hits, usable, reward_sum, pruned_until)",
    "CREATE INDEX IF NOT EXISTS idx_alphas_alpha_id ON alphas(alpha_id)",
    "CREATE INDEX IF NOT EXISTS idx_alphas_brain_alpha_id ON alphas(brain_alpha_id)",
    "CREATE INDEX IF NOT EXISTS idx_alphas_name ON alphas(name)",
    "CREATE INDEX IF NOT EXISTS idx_funnel_ref_upper_outcome ON funnel_reference_db(UPPER(outcome))",
    "CREATE INDEX IF NOT EXISTS idx_funnel_ref_rejected_low_sh ON funnel_reference_db(outcome, sharpe) WHERE outcome = 'REJECTED' AND sharpe IS NOT NULL AND sharpe < 0.35",
    "CREATE INDEX IF NOT EXISTS idx_funnel_ref_stage_upd_cov ON funnel_reference_db(stage, updated_at, sharpe, fitness)",
    "CREATE INDEX IF NOT EXISTS idx_bds_submitted_date ON brain_daily_submissions(submitted_date, submission_type, region, delay)",
    "CREATE INDEX IF NOT EXISTS idx_ped_normalized_hash ON public_expression_denylist(normalized_hash)",
)

_ALPHA_VAULT_DROP_DUP_INDEXES: tuple[str, ...] = (
    "DROP INDEX IF EXISTS idx_afv2_queue_pick",
    "DROP INDEX IF EXISTS idx_funnel_updated_at",
    "DROP INDEX IF EXISTS idx_evidence_lookup",
)


def ensure_alpha_vault_perf_indexes(conn: sqlite3.Connection) -> dict[str, Any]:
    created = 0
    dropped = 0
    skipped = 0
    for stmt in _ALPHA_VAULT_PERF_INDEX_DDL:
        try:
            conn.execute(stmt)
            created += 1
        except sqlite3.Error:
            skipped += 1
    for stmt in _ALPHA_VAULT_DROP_DUP_INDEXES:
        try:
            conn.execute(stmt)
            dropped += 1
        except sqlite3.Error:
            skipped += 1
    try:
        conn.commit()
    except sqlite3.Error as _cm_exc:
        _logger.debug("ensure_alpha_vault_perf_indexes commit skipped: %s", _cm_exc)
    return {"created_or_verified": created, "dropped_duplicates": dropped, "skipped": skipped}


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
        idx_info: dict[str, Any] = {}
        try:
            conn = sqlite3.connect(str(dbp), timeout=3.0)
            conn.execute("PRAGMA busy_timeout=3000")
            try:
                if db_name == "alpha_vault.db":
                    idx_info = ensure_alpha_vault_perf_indexes(conn)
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
        if idx_info:
            db_results[db_name]["indexes"] = idx_info

    large_logs: list[dict[str, Any]] = []
    if rdir.is_dir():
        for lp in sorted(rdir.glob("*.log")):
            try:
                mb = lp.stat().st_size / (1024.0 * 1024.0)
                if mb >= float(log_warn_mb):
                    large_logs.append({"name": lp.name, "size_mb": round(mb, 2)})
            except OSError:
                continue

    all_ok = all(
        (not v.get("exists")) or int(v.get("busy", 0) or 0) == 0
        for v in db_results.values()
    )
    payload = {
        "schema_version": 1,
        "ok": all_ok,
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
