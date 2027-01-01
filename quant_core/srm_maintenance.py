from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_logger = logging.getLogger(__name__)
_P670_SRM_MAINTENANCE_HARDENING = True


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _srm_safe_float(val: Any, default: float, *, min_val: float = 0.001) -> float:
    if val is None or isinstance(val, bool):
        out = float(default)
    else:
        try:
            out = float(val)
        except (TypeError, ValueError):
            out = float(default)
    if not math.isfinite(out) or out < min_val:
        out = float(default)
    return out


def _file_size_mb(path: Path, digits: int = 3) -> float:
    try:
        return round(path.stat().st_size / (1024.0 * 1024.0), digits)
    except OSError:
        return 0.0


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
        except sqlite3.Error as _idx_exc:
            _logger.debug("index DDL skipped (%s): %s", stmt[:60], _idx_exc)
            skipped += 1
    for stmt in _ALPHA_VAULT_DROP_DUP_INDEXES:
        try:
            conn.execute(stmt)
            dropped += 1
        except sqlite3.Error as _drop_exc:
            _logger.debug("drop index skipped (%s): %s", stmt[:60], _drop_exc)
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
    wal_warn_mb: float = 32.0,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    sdir_raw = str(state_dir).strip() if state_dir is not None else ""
    rdir_raw = str(runtime_dir).strip() if runtime_dir is not None else ""
    sdir = Path(sdir_raw) if sdir_raw else Path(r"C:\quant_envs\state")
    rdir = Path(rdir_raw) if rdir_raw else Path(r"C:\quant_envs\runtime")
    safe_log_warn_mb = _srm_safe_float(log_warn_mb, 50.0)
    safe_wal_warn_mb = _srm_safe_float(wal_warn_mb, 32.0)
    db_results: dict[str, dict[str, Any]] = {}
    for db_name in ("alpha_vault.db", "system_state.db", "ev_priority_queue.db"):
        dbp = sdir / db_name
        wal_p = sdir / f"{db_name}-wal"
        if not dbp.is_file():
            db_results[db_name] = {"exists": False}
            continue
        wal_before_mb = _file_size_mb(wal_p, 3)
        ckpt_status = "SKIPPED"
        busy = 0
        idx_info: dict[str, Any] = {}
        try:
            conn = sqlite3.connect(str(dbp), timeout=3.0)
            try:
                conn.execute("PRAGMA busy_timeout=3000")
                if db_name == "alpha_vault.db":
                    idx_info = ensure_alpha_vault_perf_indexes(conn)
                row = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
                busy = int(row[0] or 0) if row else 0
                if busy == 0:
                    ckpt_status = "TRUNCATED"
                else:
                    try:
                        conn.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
                    except sqlite3.Error as _pw_exc:
                        _logger.debug("PASSIVE checkpoint skipped on %s: %s", db_name, _pw_exc)
                    ckpt_status = "BUSY_PARTIAL"
            finally:
                conn.close()
        except sqlite3.Error as exc:
            ckpt_status = f"LOCKED:{type(exc).__name__}"
        wal_after_mb = _file_size_mb(wal_p, 3)
        if ckpt_status == "BUSY_PARTIAL" and wal_after_mb < safe_wal_warn_mb:
            ckpt_status = "BUSY_DEFERRED_OK"
        db_results[db_name] = {
            "exists": True,
            "db_size_mb": _file_size_mb(dbp, 2),
            "wal_before_mb": wal_before_mb,
            "wal_after_mb": wal_after_mb,
            "checkpoint_status": ckpt_status,
            "busy": busy,
        }
        if idx_info:
            db_results[db_name]["indexes"] = idx_info

    large_logs: list[dict[str, Any]] = []
    log_dirs = [rdir]
    if (rdir / "logs").is_dir():
        log_dirs.append(rdir / "logs")
    seen_logs: set[str] = set()
    for ldir in log_dirs:
        if not ldir.is_dir():
            continue
        try:
            candidates = sorted(ldir.glob("*.log"))
        except OSError as _glob_exc:
            _logger.debug("log glob skipped (%s): %s", ldir, _glob_exc)
            continue
        for lp in candidates:
            try:
                if not lp.is_file():
                    continue
                lp_key = str(lp.resolve())
                if lp_key in seen_logs:
                    continue
                seen_logs.add(lp_key)
                mb = lp.stat().st_size / (1024.0 * 1024.0)
                if mb >= safe_log_warn_mb:
                    try:
                        rel_name = str(lp.relative_to(rdir)).replace("\\", "/")
                    except ValueError:
                        rel_name = lp.name
                    large_logs.append({"name": rel_name, "size_mb": round(mb, 2)})
            except OSError as _log_exc:
                _logger.debug("log stat skipped (%s): %s", lp, _log_exc)
                continue

    alerts = [f"LARGE_LOG:{x['name']}:{x['size_mb']}MB" for x in large_logs]
    for _db_n, _db_v in db_results.items():
        if _db_v.get("exists") and float(_db_v.get("wal_after_mb", 0.0) or 0.0) >= safe_wal_warn_mb:
            alerts.append(f"WAL_HIGH:{_db_n}:{_db_v['wal_after_mb']}MB")

    all_ok = all(
        (not v.get("exists"))
        or (
            not str(v.get("checkpoint_status") or "").startswith("LOCKED:")
            and float(v.get("wal_after_mb", 0.0) or 0.0) < safe_wal_warn_mb
        )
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
        "alerts": alerts,
    }
    if out_path is not None and str(out_path).strip():
        from quant_core.io_utils import atomic_write_json

        atomic_write_json(out_path, payload, indent=2, ensure_ascii=False, fsync=False, max_retries=8)
    return payload
