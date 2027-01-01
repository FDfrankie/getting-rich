"""
Brain Job Queue for asynchronous simulation processing and deduplication.
Complies with docs/BRAIN_WEB_API_ASYNC_FIX_SPEC.md.
"""

from __future__ import annotations

import email.utils
import hashlib
import json
import logging
import math
import os
import sqlite3
import threading
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from enum import Enum
from typing import Any


def _is_finite_metric(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _safe_int_val(value: Any, default: int, *, minimum: int = 1) -> int:
    if value is None or isinstance(value, bool):
        return max(minimum, default)
    try:
        num = float(value)
    except (TypeError, ValueError):
        return max(minimum, default)
    if not math.isfinite(num):
        return max(minimum, default)
    return max(minimum, int(num))


def _safe_float_val(value: Any, default: float, *, minimum: float | None = None, maximum: float | None = None) -> float:
    if value is None or isinstance(value, bool):
        out = default
    else:
        try:
            num = float(value)
            out = num if math.isfinite(num) else default
        except (TypeError, ValueError):
            out = default
    if minimum is not None:
        out = max(minimum, out)
    if maximum is not None:
        out = min(maximum, out)
    return out


def _parse_retry_after(raw: Any, default: float, *, max_seconds: float = 240.0) -> float:
    if raw is None or isinstance(raw, bool):
        return max(0.0, min(max_seconds, default))
    try:
        num = float(raw)
        if math.isfinite(num):
            return max(0.0, min(max_seconds, num))
    except (TypeError, ValueError):
        pass
    if isinstance(raw, str):
        try:
            dt = email.utils.parsedate_to_datetime(raw.strip())
            if dt is not None:
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                delta = (dt - datetime.now(timezone.utc)).total_seconds()
                if math.isfinite(delta):
                    return max(0.0, min(max_seconds, delta))
        except (TypeError, ValueError, OverflowError):
            return max(0.0, min(max_seconds, default))
    return max(0.0, min(max_seconds, default))

logger = logging.getLogger(__name__)


class BrainJobStatus(str, Enum):
    QUEUED = "QUEUED"
    GENERATED_LOCAL = "GENERATED_LOCAL"
    SUBMITTED = "SUBMITTED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    AUTH_FAILED = "AUTH_FAILED"
    TIMEOUT = "TIMEOUT"
    OFFLINE = "OFFLINE"
    COMPLETE = "COMPLETED"


_BRONZE_DEFAULT_SIM_SETTINGS: dict[str, Any] = {
    "instrumentType": "EQUITY",
    "region": "USA",
    "universe": "TOP3000",
    "delay": 1,
    "decay": 4,
    "neutralization": "SUBINDUSTRY",
    "truncation": 0.08,
    "pasteurization": "ON",
    "unitHandling": "VERIFY",
    "nanHandling": "OFF",
    "language": "FASTEXPR",
    "visualization": False,
}

_REGION_DEFAULT_UNIVERSE: dict[str, str] = {
    "USA": "TOP3000",
    "GLB": "TOP3000",
    "EUR": "TOP2500",
    "ASI": "MINVOL1M",
    "JPN": "TOP1600",
    "CHN": "TOP2000U",
    "IND": "TOP500",
    "KOR": "TOP600",
    "TWN": "TOP500",
    "HKG": "TOP500",
    "AMR": "TOP600",
}


def resolve_default_simulation_settings() -> dict[str, Any]:
    """Return mode-aware default simulation settings (Consultant multi-region vs Bronze USA/TOP3000)."""
    base = dict(_BRONZE_DEFAULT_SIM_SETTINGS)
    consultant = os.getenv("BRAIN_CONSULTANT_MODE", "").strip().lower() in ("1", "true", "yes", "on")
    if not consultant:
        return base

    region = os.getenv("BRAIN_DEFAULT_REGION", "").strip().upper()
    if region == "JN":
        region = "JPN"
    try:
        from worldquant_brain.consultant_rules import (
            get_region_profile,
            parse_enabled_regions,
            sanitize_regional_sim_settings,
        )
        if not region:
            regions = parse_enabled_regions()
            region = regions[0] if regions else "EUR"
        prof = get_region_profile(region)
        base["region"] = prof.region
        base["universe"] = prof.default_universe
        return sanitize_regional_sim_settings(base, consultant_mode=True)
    except Exception:
        if not region:
            regions_env = [r.strip().upper() for r in os.getenv("BRAIN_REGIONS", "").split(",") if r.strip()]
            region = regions_env[0] if regions_env else "EUR"
        base["region"] = region
        base["universe"] = _REGION_DEFAULT_UNIVERSE.get(region, "TOP3000")
        return base


class BrainSimulationJob:
    def __init__(
        self,
        job_id: str,
        simulation_key: str,
        expression: str,
        settings: dict[str, Any] | None = None,
    ) -> None:
        self.job_id: str = job_id
        self.simulation_key: str = simulation_key
        self.expression: str = expression
        self.settings: dict[str, Any] = dict(settings) if settings else resolve_default_simulation_settings()
        self.status: BrainJobStatus = BrainJobStatus.QUEUED
        self.created_at: str = datetime.now(timezone.utc).isoformat()
        self.simulation_location: str | None = None
        self.alpha_id: str | None = None
        self.last_polled_at: str | None = None
        self.next_poll_at: str | None = None
        self.metrics: dict[str, float | None] = {
            "sharpe": None,
            "fitness": None,
            "turnover": None,
            "margin": None,
        }
        self.safe_error: str | None = None
        self.is_duplicate: bool = False
        self.vault_id: int | None = None
        self.auto_submit: bool = False
        self.submitted_to_brain: bool = False
        self.priority: int = 20
        self.source: str = "AUTO_MINING"
        self.requested_by: str | None = None
        self.manual_note: str | None = None
        self.simulation_only: bool = True
        self.queued_at: str = self.created_at
        self.claimed_by: str | None = None
        self.claimed_at: str | None = None
        self.submit_result: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        sharpe = self.metrics.get("sharpe")
        fitness = self.metrics.get("fitness")
        turnover = self.metrics.get("turnover")
        margin = self.metrics.get("margin")
        status_str = self.status.value if isinstance(self.status, BrainJobStatus) else str(self.status)
        is_completed = (
            status_str == "COMPLETED"
            and _is_finite_metric(sharpe)
            and _is_finite_metric(fitness)
            and bool(self.simulation_location or self.alpha_id)
        )
        is_submitted = status_str in ("SUBMITTED", "RUNNING", "COMPLETED")

        res: dict[str, Any] = {
            "job_id": self.job_id,
            "status": status_str,
            "success": is_completed,
            "submitted": is_submitted,
            "simulation_id": self.alpha_id,
            "alpha_id": self.alpha_id,
            "sharpe": sharpe,
            "fitness": fitness,
            "turnover": turnover,
            "margin": margin,
            "simulation_location": self.simulation_location,
            "last_polled_at": self.last_polled_at,
            "next_poll_at": self.next_poll_at,
            "metrics": self.metrics,
            "safe_error": self.safe_error,
            "message": "WorldQuant 線上回測完成"
            if is_completed
            else ("WorldQuant 線上模擬未完成" if status_str == "OFFLINE" else None),
            "error": None if is_completed else (self.safe_error or f"Job status is {status_str}"),
            "error_code": None
            if is_completed
            else (
                "OFFLINE_MODE"
                if status_str == "OFFLINE"
                else ("AUTH_ERROR" if status_str == "AUTH_FAILED" else "SIMULATION_FAILED")
            ),
            "retryable": status_str in ("TIMEOUT", "FAILED"),
            "vault_id": self.vault_id,
            "brain_submitted": self.submitted_to_brain,
            "brain_submit": self.submit_result,
            "priority": self.priority, "source": self.source,
            "requested_by": self.requested_by, "manual_note": self.manual_note,
            "simulation_only": self.simulation_only, "queued_at": self.queued_at,
            "claimed_by": self.claimed_by, "claimed_at": self.claimed_at,
        }
        return res


def compute_simulation_key(expression: str, settings: Mapping[str, Any] | None = None) -> str:
    expr_clean = (expression or "").strip()
    try:
        from worldquant_brain.canonical_ast import parse_fastexpr
        canon = parse_fastexpr(expr_clean).canonical_expression or expr_clean
    except Exception:
        canon = expr_clean
    data = {"expression": canon, "settings": dict(settings) if isinstance(settings, Mapping) else {}}
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def sanitize_error(exc: Exception) -> str:
    msg = str(exc)
    for sensitive in ["password", "secret", "token", "authorization", "key"]:
        if sensitive in msg.lower():
            return "Simulation request failed due to authentication/security error."
    if len(msg) > 200:
        msg = msg[:197] + "..."
    return msg or "Internal simulation error"


class BrainJobQueue:
    def __init__(
        self,
        brain_client: Any,
        default_poll_interval: float = 2.0,
        autostart: bool = True,
        on_complete_callback: Any = None,
        on_fail_callback: Any = None,
        db_path: str | None = None,
        num_workers: int | None = None,
    ) -> None:
        self.brain_client = brain_client
        self.default_poll_interval = _safe_float_val(default_poll_interval, 2.0, minimum=0.05, maximum=300.0)
        self.on_complete_callback = on_complete_callback
        self.on_fail_callback = on_fail_callback
        self.db_path = db_path
        self._jobs: dict[str, BrainSimulationJob] = {}
        self._key_to_job_id: dict[str, str] = {}
        self._lock = threading.RLock()
        self.num_workers = _safe_int_val(num_workers if num_workers is not None else os.getenv("BRAIN_QUEUE_WORKERS", "3"), 3, minimum=1)
        self._worker_thread: threading.Thread | None = None
        self._worker_threads: list[threading.Thread] = []
        self._pending_queue: list[str] = []
        self._in_flight_ids: set[str] = set()
        self._running: bool = False
        self._consecutive_429: int = 0
        self._rate_limit_until: float = 0.0
        self._effective_workers: int = self.num_workers
        self._has_updated_at_col: bool = False
        self._init_persistence()
        self._restore_jobs()
        if self._pending_queue and not getattr(self.brain_client, "offline_mode", False):
            self._start_worker()
        if autostart:
            self.start()

    def _init_persistence(self) -> None:
        if not self.db_path or self.db_path == ":memory:":
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        from worldquant_brain.sqlite_resilience import _configure_connection, execute_with_sqlite_retry

        def _op(conn: sqlite3.Connection) -> None:
            _configure_connection(conn, self.db_path, 15.0)
            existing_tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "brain_jobs" not in existing_tables:
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS brain_jobs (
                        job_id TEXT PRIMARY KEY,
                        simulation_key TEXT NOT NULL,
                        expression TEXT NOT NULL,
                        settings_json TEXT NOT NULL,
                        status TEXT NOT NULL,
                        simulation_location TEXT,
                        alpha_id TEXT,
                        metrics_json TEXT,
                        safe_error TEXT,
                        created_at TEXT NOT NULL,
                        priority INTEGER NOT NULL DEFAULT 20,
                        source TEXT NOT NULL DEFAULT 'AUTO_MINING',
                        requested_by TEXT, manual_note TEXT,
                        simulation_only INTEGER NOT NULL DEFAULT 1,
                        queued_at TEXT, claimed_by TEXT, claimed_at TEXT
                    )"""
                )
            existing = {row[1] for row in conn.execute("PRAGMA table_info(brain_jobs)")}
            self._has_updated_at_col = "updated_at" in existing
            for declaration in (
                "priority INTEGER NOT NULL DEFAULT 20",
                "source TEXT NOT NULL DEFAULT 'AUTO_MINING'", "requested_by TEXT",
                "manual_note TEXT", "simulation_only INTEGER NOT NULL DEFAULT 1",
                "queued_at TEXT", "claimed_by TEXT", "claimed_at TEXT",
            ):
                if declaration.split()[0] not in existing:
                    conn.execute(f"ALTER TABLE brain_jobs ADD COLUMN {declaration}")
            if conn.execute("SELECT 1 FROM brain_jobs WHERE queued_at IS NULL LIMIT 1").fetchone() is not None:
                conn.execute("UPDATE brain_jobs SET queued_at=COALESCE(queued_at, created_at) WHERE queued_at IS NULL")
            existing_idx = {row[1] for row in conn.execute("PRAGMA index_list(brain_jobs)")}
            if "ix_brain_jobs_priority" not in existing_idx:
                conn.execute("CREATE INDEX IF NOT EXISTS ix_brain_jobs_priority ON brain_jobs(status, priority DESC, queued_at ASC)")
            if "brain_simulation_cache" not in existing_tables:
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS brain_simulation_cache (
                        simulation_key TEXT PRIMARY KEY,
                        expression TEXT NOT NULL,
                        alpha_id TEXT,
                        simulation_location TEXT,
                        metrics_json TEXT,
                        status TEXT NOT NULL,
                        cached_at TEXT NOT NULL
                    )"""
                )

        execute_with_sqlite_retry(self.db_path, _op, max_retries=8, base_delay=0.15, timeout=30.0)

    def _persist_job(self, job: BrainSimulationJob) -> None:
        if not self.db_path or self.db_path == ":memory:":
            return
        try:
            from worldquant_brain.sqlite_resilience import execute_with_sqlite_retry
        except ImportError:
            def execute_with_sqlite_retry(db_path, fn, max_retries=5, base_delay=0.08, timeout=15.0):
                for _i in range(max_retries):
                    _c = sqlite3.connect(db_path, timeout=timeout)
                    try:
                        with _c:
                            return fn(_c)
                    except sqlite3.OperationalError:
                        if _i >= max_retries - 1:
                            raise
                        time.sleep(base_delay * (2 ** _i))
                    finally:
                        _c.close()

        def _op(conn: sqlite3.Connection) -> None:
            now_iso = datetime.now(timezone.utc).isoformat()
            if getattr(self, "_has_updated_at_col", False):
                conn.execute(
                    """INSERT OR REPLACE INTO brain_jobs
                    (job_id, simulation_key, expression, settings_json, status, simulation_location, alpha_id, metrics_json, safe_error, created_at, updated_at, priority, source, requested_by, manual_note, simulation_only, queued_at, claimed_by, claimed_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        job.job_id,
                        job.simulation_key,
                        job.expression,
                        json.dumps(job.settings, ensure_ascii=False),
                        job.status.value if isinstance(job.status, BrainJobStatus) else str(job.status),
                        job.simulation_location,
                        job.alpha_id,
                        json.dumps(job.metrics, ensure_ascii=False),
                        job.safe_error, job.created_at, now_iso, job.priority, job.source,
                        job.requested_by, job.manual_note, int(job.simulation_only),
                        job.queued_at, job.claimed_by, job.claimed_at,
                    ),
                )
            else:
                conn.execute(
                    """INSERT OR REPLACE INTO brain_jobs
                    (job_id, simulation_key, expression, settings_json, status, simulation_location, alpha_id, metrics_json, safe_error, created_at, priority, source, requested_by, manual_note, simulation_only, queued_at, claimed_by, claimed_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        job.job_id,
                        job.simulation_key,
                        job.expression,
                        json.dumps(job.settings, ensure_ascii=False),
                        job.status.value if isinstance(job.status, BrainJobStatus) else str(job.status),
                        job.simulation_location,
                        job.alpha_id,
                        json.dumps(job.metrics, ensure_ascii=False),
                        job.safe_error, job.created_at, job.priority, job.source,
                        job.requested_by, job.manual_note, int(job.simulation_only),
                        job.queued_at, job.claimed_by, job.claimed_at,
                    ),
                )

        try:
            execute_with_sqlite_retry(self.db_path, _op)
        except sqlite3.OperationalError as exc:
            logger.warning("SQLite persistence failed for job %s (continuing in-memory): %s", job.job_id, exc)
        self._evict_completed_jobs(max_keep=500)

    def _evict_completed_jobs(self, max_keep: int = 500) -> None:
        with self._lock:
            if len(self._jobs) <= max_keep:
                return
            removable = [
                (j.created_at, jid, j.simulation_key)
                for jid, j in self._jobs.items()
                if j.status in (BrainJobStatus.COMPLETED, BrainJobStatus.FAILED, BrainJobStatus.OFFLINE)
            ]
            removable.sort()
            excess = len(self._jobs) - max_keep
            for _, jid, skey in removable[:excess]:
                self._jobs.pop(jid, None)
                if self._key_to_job_id.get(skey) == jid:
                    self._key_to_job_id.pop(skey, None)

    def _restore_jobs(self) -> None:
        if not self.db_path or self.db_path == ":memory:" or not os.path.exists(self.db_path):
            return
        from worldquant_brain.sqlite_resilience import _configure_connection, execute_with_sqlite_retry

        def _op(conn: sqlite3.Connection) -> tuple[list[BrainSimulationJob], list[str]]:
            _configure_connection(conn, self.db_path, 15.0)
            conn.row_factory = sqlite3.Row
            restored_jobs: list[BrainSimulationJob] = []
            pending_ids: list[str] = []
            rows = conn.execute("SELECT * FROM brain_jobs ORDER BY created_at DESC LIMIT 200").fetchall()
            for r in rows:
                job = BrainSimulationJob(
                    job_id=r["job_id"],
                    simulation_key=r["simulation_key"],
                    expression=r["expression"],
                    settings=json.loads(r["settings_json"] or "{}"),
                )
                job.created_at = r["created_at"]
                job.simulation_location = r["simulation_location"]
                job.alpha_id = r["alpha_id"]
                job.safe_error = r["safe_error"]
                keys = set(r.keys())
                job.priority = int(r["priority"]) if "priority" in keys else 20
                job.source = r["source"] if "source" in keys else "AUTO_MINING"
                job.requested_by = r["requested_by"] if "requested_by" in keys else None
                job.manual_note = r["manual_note"] if "manual_note" in keys else None
                job.simulation_only = bool(r["simulation_only"]) if "simulation_only" in keys else True
                job.queued_at = (r["queued_at"] if "queued_at" in keys else None) or job.created_at
                job.claimed_by = r["claimed_by"] if "claimed_by" in keys else None
                job.claimed_at = r["claimed_at"] if "claimed_at" in keys else None
                if r["metrics_json"]:
                    job.metrics = json.loads(r["metrics_json"])
                try:
                    job.status = BrainJobStatus(r["status"])
                except ValueError:
                    job.status = BrainJobStatus.FAILED
                if job.status in (BrainJobStatus.QUEUED, BrainJobStatus.SUBMITTED, BrainJobStatus.RUNNING):
                    is_stale = bool(job.claimed_at)
                    if not is_stale and job.created_at:
                        try:
                            dt = datetime.fromisoformat(str(job.created_at).replace("Z", "+00:00"))
                            if (datetime.now(timezone.utc) - dt).total_seconds() > 7200:
                                is_stale = True
                        except Exception as _silent_exc:
                            logger.debug("worldquant_brain/brain_job_queue.py:L330 suppressed exception: %s", _silent_exc)
                    if is_stale:
                        job.status = BrainJobStatus.FAILED
                        job.safe_error = "EXPIRED_ZOMBIE_JOB_ON_RESTART"
                        try:
                            conn.execute("UPDATE brain_jobs SET status = ?, safe_error = ? WHERE job_id = ?", (job.status.value, job.safe_error, job.job_id))
                        except Exception as _silent_exc:
                            logger.debug("worldquant_brain/brain_job_queue.py:L338 suppressed exception: %s", _silent_exc)
                    else:
                        pending_ids.append(job.job_id)
                restored_jobs.append(job)
            return restored_jobs, pending_ids

        try:
            restored_jobs, pending_ids = execute_with_sqlite_retry(self.db_path, _op, timeout=15.0)
            for job in restored_jobs:
                self._jobs[job.job_id] = job
                if job.status not in (BrainJobStatus.FAILED, BrainJobStatus.TIMEOUT, BrainJobStatus.AUTH_FAILED):
                    self._key_to_job_id[job.simulation_key] = job.job_id
            for jid in pending_ids:
                if jid not in self._pending_queue:
                    self._pending_queue.append(jid)
        except Exception as _silent_exc:
            logger.debug("worldquant_brain/brain_job_queue.py:L345 suppressed exception: %s", _silent_exc)

    def _start_worker(self) -> None:
        with self._lock:
            self._running = True
            self._worker_threads = [t for t in self._worker_threads if t.is_alive()]
            while len(self._worker_threads) < self.num_workers:
                t = threading.Thread(target=self._worker_loop, daemon=True)
                t.start()
                self._worker_threads.append(t)
            self._worker_thread = self._worker_threads[0] if self._worker_threads else None

    def _get_active_job_by_key_locked(self, key: str) -> BrainSimulationJob | None:
        """Check _key_to_job_id under self._lock; caller must hold self._lock."""
        if key in self._key_to_job_id:
            existing_id = self._key_to_job_id[key]
            job = self._jobs.get(existing_id)
            if job is not None and job.status not in (
                BrainJobStatus.FAILED,
                BrainJobStatus.TIMEOUT,
                BrainJobStatus.AUTH_FAILED,
            ):
                return job
            self._key_to_job_id.pop(key, None)
        return None

    def create_job(
        self,
        expression: str,
        settings: Mapping[str, Any] | None = None,
        vault_id: int | None = None,
        auto_submit: bool = False,
        priority: int = 20, source: str = "AUTO_MINING",
        requested_by: str | None = None, manual_note: str | None = None,
        simulation_only: bool = True,
    ) -> tuple[BrainSimulationJob, bool]:
        key = compute_simulation_key(expression, settings)
        with self._lock:
            existing_job = self._get_active_job_by_key_locked(key)
            if existing_job is not None:
                return existing_job, False

        cached = self._lookup_simulation_cache(key)
        if cached is not None:
            with self._lock:
                existing_job = self._get_active_job_by_key_locked(key)
                if existing_job is not None:
                    return existing_job, False
                job_id = f"cached_{key[:16]}_{int(time.time())}"
                job = BrainSimulationJob(
                    job_id=job_id,
                    simulation_key=key,
                    expression=expression,
                    settings=dict(settings or {}),
                )
                job.status = BrainJobStatus.COMPLETED
                job.alpha_id = cached.get("alpha_id")
                job.simulation_location = cached.get("simulation_location")
                job.metrics = cached.get("metrics") or {}
                job.completed_at = cached.get("cached_at")
                self._jobs[job_id] = job
                self._key_to_job_id[key] = job_id
                return job, False

        try:
            from worldquant_brain.alpha_miner import validate_candidate_expression
            ok_expr, bad_reason = validate_candidate_expression(expression)
        except Exception:
            ok_expr, bad_reason = True, "OK"

        with self._lock:
            existing_job = self._get_active_job_by_key_locked(key)
            if existing_job is not None:
                return existing_job, False

            if not ok_expr:
                job_id = f"rej_{key[:16]}_{int(time.time())}"
                bad_job = BrainSimulationJob(
                    job_id=job_id,
                    simulation_key=key,
                    expression=expression,
                    settings=dict(settings or {}),
                )
                bad_job.status = BrainJobStatus.FAILED
                bad_job.safe_error = f"PRE_QUEUE_REJECTED:{bad_reason}"
                bad_job.priority = int(priority)
                bad_job.source = str(source or "AUTO_MINING")
                bad_job.requested_by = requested_by
                bad_job.manual_note = manual_note
                bad_job.simulation_only = bool(simulation_only)
                bad_job.queued_at = datetime.now(timezone.utc).isoformat()
                bad_job.vault_id = vault_id
                self._jobs[job_id] = bad_job
                self._key_to_job_id[key] = job_id
                self._persist_job(bad_job)
                if self.on_fail_callback is not None:
                    try:
                        self.on_fail_callback(bad_job)
                    except Exception as _cb_exc:
                        logger.warning("Pre-queue on_fail_callback failed: %s", _cb_exc)
                return bad_job, False

            job_id = f"job_{key[:16]}_{int(time.time())}"
            if job_id in self._jobs:
                job_id = f"{job_id}_{len(self._jobs)}"
            job = BrainSimulationJob(
                job_id=job_id,
                simulation_key=key,
                expression=expression,
                settings=dict(settings or {}),
            )
            job.vault_id = vault_id
            job.auto_submit = bool(auto_submit) and not bool(simulation_only)
            job.priority = int(priority)
            job.source = str(source or "AUTO_MINING")
            job.requested_by = requested_by
            job.manual_note = manual_note
            job.simulation_only = bool(simulation_only)
            job.queued_at = datetime.now(timezone.utc).isoformat()
            self._jobs[job_id] = job
            self._key_to_job_id[key] = job_id
            self._pending_queue.append(job_id)
            self._persist_job(job)
            return job, True

    def start(self) -> None:
        with self._lock:
            self._running = True
            if any(t.is_alive() for t in self._worker_threads):
                return
            self._start_worker()

    def stop(self) -> None:
        with self._lock:
            self._running = False

    def join(self, timeout: float = 2.0) -> None:
        for t in list(self._worker_threads):
            if t and t.is_alive():
                t.join(timeout=timeout)

    def queue_depth(self) -> int:
        with self._lock:
            return len(self._pending_queue) + len(self._in_flight_ids)

    def worker_alive(self) -> bool:
        return bool(self._running and any(t.is_alive() for t in self._worker_threads))

    def get_job(self, job_id: str) -> BrainSimulationJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def _worker_loop(self) -> None:
        while self._running:
            with self._lock:
                wait_until = self._rate_limit_until
            if wait_until > 0.0:
                rem = wait_until - time.monotonic()
                if rem > 0.0:
                    time.sleep(min(rem, 0.25))
                    continue
            job_to_run = None
            with self._lock:
                if self._pending_queue:
                    self._pending_queue.sort(key=lambda jid: (
                        -int(getattr(self._jobs.get(jid), "priority", 20)),
                        str(getattr(self._jobs.get(jid), "queued_at", "")),
                    ))
                    job_id = self._pending_queue.pop(0)
                    job_to_run = self._jobs.get(job_id)
                    if job_to_run is not None:
                        self._in_flight_ids.add(job_id)
                        job_to_run.claimed_by = threading.current_thread().name
                        job_to_run.claimed_at = datetime.now(timezone.utc).isoformat()
                        try:
                            self._persist_job(job_to_run)
                        except sqlite3.OperationalError as _persist_exc:
                            logger.debug("Job claim persist skipped (sqlite locked): %s", _persist_exc)

            if job_to_run:
                try:
                    self._execute_job(job_to_run)
                finally:
                    with self._lock:
                        self._in_flight_ids.discard(job_to_run.job_id)
            else:
                time.sleep(0.02)

    def _lookup_simulation_cache(self, simulation_key: str) -> dict[str, Any] | None:
        if not self.db_path or self.db_path == ":memory:" or not os.path.exists(self.db_path):
            return None
        try:
            from worldquant_brain.sqlite_resilience import _configure_connection, execute_with_sqlite_retry

            def _op(conn: sqlite3.Connection) -> dict[str, Any] | None:
                _configure_connection(conn, self.db_path, 10.0)
                conn.row_factory = sqlite3.Row
                row = conn.execute(
                    "SELECT alpha_id, simulation_location, metrics_json, status, cached_at FROM brain_simulation_cache WHERE simulation_key = ?",
                    (simulation_key,),
                ).fetchone()
                if row is None:
                    return None
                return {
                    "alpha_id": row["alpha_id"],
                    "simulation_location": row["simulation_location"],
                    "metrics": json.loads(row["metrics_json"] or "{}"),
                    "status": row["status"],
                    "cached_at": row["cached_at"],
                }

            return execute_with_sqlite_retry(self.db_path, _op, timeout=10.0)
        except Exception:
            return None

    def _store_simulation_cache(self, job: BrainSimulationJob) -> None:
        if not self.db_path or self.db_path == ":memory:":
            return
        try:
            from worldquant_brain.sqlite_resilience import execute_with_sqlite_retry
            now = datetime.now(timezone.utc).isoformat()
            def _op(conn: sqlite3.Connection) -> None:
                conn.execute(
                    """INSERT OR REPLACE INTO brain_simulation_cache
                    (simulation_key, expression, alpha_id, simulation_location, metrics_json, status, cached_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (
                        job.simulation_key,
                        job.expression,
                        job.alpha_id,
                        job.simulation_location,
                        json.dumps(job.metrics or {}, ensure_ascii=False),
                        job.status.value if isinstance(job.status, BrainJobStatus) else str(job.status),
                        now,
                    ),
                )
            execute_with_sqlite_retry(self.db_path, _op)
        except Exception as _silent_exc:
            logger.debug("worldquant_brain/brain_job_queue.py:L554 suppressed exception: %s", _silent_exc)

    def register_rate_limit_429(self, retry_after: float | None = None, *, sleep_now: bool = False) -> float:
        with self._lock:
            self._consecutive_429 += 1
            backoff = min(240.0, 60.0 * (2 ** (self._consecutive_429 - 1)))
            if retry_after is not None:
                parsed_ra = _parse_retry_after(retry_after, 0.0, max_seconds=600.0)
                backoff = max(backoff, parsed_ra)
            self._rate_limit_until = max(self._rate_limit_until, time.monotonic() + backoff)
            self._effective_workers = 1
        if sleep_now:
            time.sleep(backoff)
        return backoff

    def clear_rate_limit_429(self) -> None:
        with self._lock:
            self._consecutive_429 = 0
            self._rate_limit_until = 0.0
            self._effective_workers = self.num_workers

    def _execute_job(self, job: BrainSimulationJob) -> None:
        with self._lock:
            job.status = BrainJobStatus.RUNNING
            job.last_polled_at = datetime.now(timezone.utc).isoformat()

        if getattr(self.brain_client, "offline_mode", True):
            try:
                simulate_fn = getattr(self.brain_client, "simulate_alpha", None)
                if callable(simulate_fn):
                    res = simulate_fn(job.expression, settings=job.settings)
                else:
                    res = {
                        "status": "OFFLINE",
                        "sharpe": None,
                        "fitness": None,
                        "turnover": None,
                        "margin": None,
                        "location": None,
                        "simulation_id": None,
                    }
                res = res if isinstance(res, Mapping) else {}
                with self._lock:
                    job.status = BrainJobStatus.OFFLINE
                    job.simulation_location = res.get("location")
                    job.alpha_id = res.get("simulation_id")
                    job.metrics = {
                        "sharpe": res.get("sharpe"),
                        "fitness": res.get("fitness"),
                        "turnover": res.get("turnover"),
                        "margin": res.get("margin"),
                    }
                    job.safe_error = res.get("error") or "WorldQuant 線上模擬未完成（離線模式）"
            except Exception as e:
                with self._lock:
                    job.status = BrainJobStatus.FAILED
                    job.safe_error = sanitize_error(e)
                self._persist_job(job)
                if callable(getattr(self, "on_fail_callback", None)):
                    try:
                        self.on_fail_callback(job)
                    except Exception as _silent_exc:
                        logger.debug("worldquant_brain/brain_job_queue.py offline on_fail_callback suppressed: %s", _silent_exc)
            return

        try:
            if not getattr(self.brain_client, "authenticated", False):
                try:
                    self.brain_client.authenticate()
                except Exception as auth_err:
                    with self._lock:
                        job.status = BrainJobStatus.AUTH_FAILED
                        job.safe_error = f"WorldQuant 認證失敗: {sanitize_error(auth_err)}"
                    self._persist_job(job)
                    return

            payload = {
                "type": "REGULAR",
                "settings": job.settings,
                "regular": job.expression,
            }
            resp = None
            for _attempt in range(3):
                resp = self.brain_client.session.post(
                    f"{self.brain_client.BASE_URL}/simulations",
                    json=payload,
                    timeout=self.brain_client.timeout,
                )
                if resp.status_code == 429:
                    raw_ra = resp.headers.get("Retry-After")
                    ra = _parse_retry_after(raw_ra, 0.0, max_seconds=240.0) if raw_ra is not None else None
                    backoff_s = self.register_rate_limit_429(ra, sleep_now=False)
                    time.sleep(min(backoff_s, 240.0))
                    continue
                break
            if resp.status_code in (401, 403):
                with self._lock:
                    job.status = BrainJobStatus.AUTH_FAILED
                    job.safe_error = f"WorldQuant 授權失敗 (HTTP {resp.status_code})"
                self._persist_job(job)
                return

            if resp.status_code not in (200, 201, 202):
                resp.raise_for_status()

            with self._lock:
                job.status = BrainJobStatus.SUBMITTED

            location = resp.headers.get("Location") or resp.headers.get("location")
            if not location:
                body_json = {}
                try:
                    body_json = resp.json() if resp.content else {}
                except Exception as _silent_exc:
                    logger.debug("worldquant_brain/brain_job_queue.py:L661 suppressed exception: %s", _silent_exc)
                loc = body_json.get("location") or body_json.get("id")
                if loc:
                    location = loc if str(loc).startswith("http") else f"{self.brain_client.BASE_URL}/simulations/{loc}"

            if not location:
                raise RuntimeError("WorldQuant /simulations 未回傳 Location header 或 ID")
            if location.startswith("/"):
                location = f"{self.brain_client.BASE_URL}{location}"

            with self._lock:
                job.simulation_location = location
                job.alpha_id = location.rstrip("/").split("/")[-1]
                job.status = BrainJobStatus.RUNNING

            deadline = time.monotonic() + 1800.0
            poll_interval = self.default_poll_interval

            while time.monotonic() <= deadline:
                with self._lock:
                    job.last_polled_at = datetime.now(timezone.utc).isoformat()
                    job.next_poll_at = datetime.fromtimestamp(time.time() + poll_interval, tz=timezone.utc).isoformat()

                poll_resp = self.brain_client.session.get(location, timeout=self.brain_client.timeout)
                if poll_resp.status_code == 429:
                    retry_after = _parse_retry_after(poll_resp.headers.get("Retry-After"), poll_interval, max_seconds=240.0)
                    time.sleep(max(poll_interval, retry_after))
                    continue
                elif poll_resp.status_code in (502, 503, 504):
                    time.sleep(poll_interval)
                    continue

                if poll_resp.status_code in (401, 403):
                    with self._lock:
                        job.status = BrainJobStatus.AUTH_FAILED
                        job.safe_error = f"WorldQuant 輪詢認證失敗 (HTTP {poll_resp.status_code})"
                    self._persist_job(job)
                    return

                poll_resp.raise_for_status()
                poll_data = poll_resp.json() if poll_resp.content else {}
                state = str(poll_data.get("status") or poll_data.get("state") or "").upper()
                has_warning_alpha = (
                    state == "WARNING"
                    and bool(poll_data.get("alpha") or poll_data.get("alpha_id") or poll_data.get("sharpe") is not None)
                )

                if state in ("COMPLETE", "COMPLETED") or has_warning_alpha:
                    if state == "WARNING":
                        logger.warning(
                            "BRAIN simulation finished with WARNING (extracting alpha=%s): %s",
                            poll_data.get("alpha") or poll_data.get("alpha_id"),
                            poll_data.get("message") or "",
                        )
                    real_alpha_id = poll_data.get("alpha") or poll_data.get("alpha_id")
                    metrics_source = dict(poll_data)
                    checks_passed = True
                    failed_check_names: list[str] = []
                    if real_alpha_id:
                        try:
                            alpha_resp = self.brain_client.session.get(
                                f"{self.brain_client.BASE_URL}/alphas/{real_alpha_id}",
                                timeout=self.brain_client.timeout,
                            )
                            if getattr(alpha_resp, "status_code", None) == 200 and getattr(alpha_resp, "content", None):
                                alpha_json = alpha_resp.json()
                                if isinstance(alpha_json, dict):
                                    metrics_source.update(alpha_json)
                                    is_blk = alpha_json.get("is")
                                    if isinstance(is_blk, dict):
                                        metrics_source.update(is_blk)
                                        if isinstance(is_blk.get("checks"), list):
                                            for chk in is_blk["checks"]:
                                                if isinstance(chk, dict) and str(chk.get("result") or "").upper() in ("FAIL", "FAILED", "ERROR"):
                                                    checks_passed = False
                                                    failed_check_names.append(str(chk.get("name") or "CHECK"))
                        except Exception as _silent_exc:
                            logger.debug("worldquant_brain/brain_job_queue.py:L728 suppressed exception: %s", _silent_exc)

                    sharpe = self.brain_client._number(metrics_source, "sharpe")
                    fitness = self.brain_client._number(metrics_source, "fitness")
                    turnover = self.brain_client._number(metrics_source, "turnover")
                    margin = self.brain_client._number(metrics_source, "margin")

                    has_metrics = (sharpe is not None) and (fitness is not None)
                    with self._lock:
                        if real_alpha_id:
                            job.alpha_id = str(real_alpha_id)
                        job.status = BrainJobStatus.COMPLETED if has_metrics else BrainJobStatus.FAILED
                    if has_metrics:
                        self.clear_rate_limit_429()
                        with self._lock:
                            job.metrics = {
                                "sharpe": sharpe,
                                "fitness": fitness,
                                "turnover": turnover,
                                "margin": margin,
                                "checks_passed": checks_passed,
                                "failed_checks": failed_check_names,
                            }
                        self._store_simulation_cache(job)
                        self._persist_job(job)
                        try:
                            from worldquant_brain.shadow_writeback import record_simulation_shadow
                            record_simulation_shadow(
                                self.db_path,
                                expression=job.expression,
                                settings=job.settings,
                                metrics=job.metrics,
                                alpha_id=job.alpha_id,
                            )
                        except Exception as _shadow_exc:
                            logger.debug("Shadow writeback failed for job %s: %s", job.job_id, _shadow_exc)
                    else:
                        with self._lock:
                            job.safe_error = "線上模擬完成但缺少有效 Sharpe 或 Fitness 指標"
                        self._persist_job(job)
                    if has_metrics and callable(getattr(self, "on_complete_callback", None)):
                        try:
                            self.on_complete_callback(job)
                        except Exception as _silent_exc:
                            logger.debug("worldquant_brain/brain_job_queue.py:L761 suppressed exception: %s", _silent_exc)
                    return

                if state in {"ERROR", "FAILED", "CANCELLED", "CANCELED", "WARNING"}:
                    err_msg = poll_data.get("message") or poll_data.get("error") or f"Simulation {state}"
                    raise RuntimeError(f"Simulation {state}: {err_msg}")

                retry_after = poll_resp.headers.get("Retry-After")
                sleep_dur = _parse_retry_after(retry_after, poll_interval, max_seconds=240.0) if retry_after is not None else poll_interval
                time.sleep(max(0.05, sleep_dur))

            with self._lock:
                job.status = BrainJobStatus.TIMEOUT
                job.safe_error = "BRAIN simulation polling exceeded 1800 seconds"
            self._persist_job(job)

        except Exception as e:
            with self._lock:
                job.status = BrainJobStatus.FAILED
                job.safe_error = sanitize_error(e)
            self._persist_job(job)
            if callable(getattr(self, "on_fail_callback", None)):
                try:
                    self.on_fail_callback(job)
                except Exception as _silent_exc:
                    logger.debug("worldquant_brain/brain_job_queue.py:L783 suppressed exception: %s", _silent_exc)
