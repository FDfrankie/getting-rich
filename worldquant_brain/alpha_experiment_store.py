"""Durable Alpha experiment and experience-memory store."""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from worldquant_brain.sqlite_resilience import ensure_schema_from_ddl


def _finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _safe_int(value: Any, default: int) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    return int(num) if math.isfinite(num) else default


def _sanitize_json_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_sanitize_json_value(v) for v in value]
    return str(value)


def _clean_opt_text(value: Any) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    return s or None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_expression(expression: str) -> str:
    from worldquant_brain.canonical_ast import parse_fastexpr

    return parse_fastexpr(expression).canonical_expression


def expression_hash(expression: str) -> str:
    from worldquant_brain.canonical_ast import parse_fastexpr

    return parse_fastexpr(expression).exact_hash


class AlphaExperimentStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=10000")
        return conn

    def initialize(self) -> None:
        with contextlib.closing(self.connect()) as conn, conn:
            conn.executescript("""
            CREATE TABLE IF NOT EXISTS alpha_experiments (
                experiment_id TEXT PRIMARY KEY,
                expression_hash TEXT NOT NULL,
                normalized_expression TEXT NOT NULL,
                source TEXT NOT NULL,
                priority INTEGER NOT NULL DEFAULT 20,
                operator_features_json TEXT NOT NULL DEFAULT '{}',
                data_fields_json TEXT NOT NULL DEFAULT '[]',
                settings_json TEXT NOT NULL DEFAULT '{}',
                simulation_status TEXT NOT NULL,
                brain_simulation_id TEXT,
                brain_alpha_id TEXT,
                sharpe REAL,
                fitness REAL,
                turnover REAL,
                margin REAL,
                drawdown REAL,
                self_correlation REAL,
                production_correlation REAL,
                is_check_status TEXT,
                failure_code TEXT,
                safe_error TEXT,
                simulation_latency_seconds REAL,
                created_at TEXT NOT NULL,
                completed_at TEXT
            );
            CREATE INDEX IF NOT EXISTS ix_alpha_experiments_hash
                ON alpha_experiments(expression_hash);
            CREATE INDEX IF NOT EXISTS ix_alpha_experiments_completed
                ON alpha_experiments(completed_at);
            CREATE TABLE IF NOT EXISTS alpha_experience_memory (
                pattern_hash TEXT PRIMARY KEY,
                pattern_type TEXT NOT NULL,
                feature_json TEXT NOT NULL,
                success_count INTEGER NOT NULL DEFAULT 0,
                failure_count INTEGER NOT NULL DEFAULT 0,
                mean_sharpe REAL,
                mean_fitness REAL,
                mean_margin REAL,
                last_failure_code TEXT,
                first_seen_at TEXT NOT NULL,
                last_seen_at TEXT NOT NULL
            );
            """)
            ensure_schema_from_ddl(conn, "\n            CREATE TABLE IF NOT EXISTS alpha_experiments (\n                experiment_id TEXT PRIMARY KEY,\n                expression_hash TEXT NOT NULL,\n                normalized_expression TEXT NOT NULL,\n                source TEXT NOT NULL,\n                priority INTEGER NOT NULL DEFAULT 20,\n                operator_features_json TEXT NOT NULL DEFAULT '{}',\n                data_fields_json TEXT NOT NULL DEFAULT '[]',\n                settings_json TEXT NOT NULL DEFAULT '{}',\n                simulation_status TEXT NOT NULL,\n                brain_simulation_id TEXT,\n                brain_alpha_id TEXT,\n                sharpe REAL,\n                fitness REAL,\n                turnover REAL,\n                margin REAL,\n                drawdown REAL,\n                self_correlation REAL,\n                production_correlation REAL,\n                is_check_status TEXT,\n                failure_code TEXT,\n                safe_error TEXT,\n                simulation_latency_seconds REAL,\n                created_at TEXT NOT NULL,\n                completed_at TEXT\n            );\n            CREATE INDEX IF NOT EXISTS ix_alpha_experiments_hash\n                ON alpha_experiments(expression_hash);\n            CREATE INDEX IF NOT EXISTS ix_alpha_experiments_completed\n                ON alpha_experiments(completed_at);\n            CREATE TABLE IF NOT EXISTS alpha_experience_memory (\n                pattern_hash TEXT PRIMARY KEY,\n                pattern_type TEXT NOT NULL,\n                feature_json TEXT NOT NULL,\n                success_count INTEGER NOT NULL DEFAULT 0,\n                failure_count INTEGER NOT NULL DEFAULT 0,\n                mean_sharpe REAL,\n                mean_fitness REAL,\n                mean_margin REAL,\n                last_failure_code TEXT,\n                first_seen_at TEXT NOT NULL,\n                last_seen_at TEXT NOT NULL\n            );\n            ")

    def start_experiment(
        self,
        experiment_id: str,
        expression: str,
        *, source: str = "AUTO_MINING",
        priority: int = 20,
        settings: Mapping[str, Any] | None = None,
        operator_features: Mapping[str, Any] | None = None,
        data_fields: list[str] | None = None,
    ) -> dict[str, Any]:
        normalized = normalize_expression(expression)
        ehash = expression_hash(expression)
        now = utc_now()
        clean_source = str(source or "AUTO_MINING").strip() or "AUTO_MINING"
        clean_priority = _safe_int(priority, 20)
        clean_features = _sanitize_json_value(operator_features) if isinstance(operator_features, Mapping) else {}
        if isinstance(data_fields, str):
            clean_fields = [data_fields.strip()] if data_fields.strip() else []
        elif isinstance(data_fields, (list, tuple, set)):
            clean_fields = _sanitize_json_value(list(data_fields))
        else:
            clean_fields = []
        clean_settings = _sanitize_json_value(dict(settings)) if isinstance(settings, Mapping) else {}
        with contextlib.closing(self.connect()) as conn, conn:
            conn.execute("""
                INSERT OR IGNORE INTO alpha_experiments (
                    experiment_id, expression_hash, normalized_expression, source, priority,
                    operator_features_json, data_fields_json, settings_json,
                    simulation_status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'QUEUED', ?)
            """, (
                experiment_id, ehash, normalized, clean_source, clean_priority,
                json.dumps(clean_features, sort_keys=True, allow_nan=False),
                json.dumps(clean_fields, allow_nan=False),
                json.dumps(clean_settings, sort_keys=True, allow_nan=False), now,
            ))
        return {"experiment_id": experiment_id, "expression_hash": ehash, "created_at": now}

    def complete_experiment(self, experiment_id: str, result: Mapping[str, Any]) -> None:
        payload = result if isinstance(result, Mapping) else {}
        status = str(payload.get("status") or "COMPLETED").strip().upper() or "COMPLETED"
        success = status in {"COMPLETED", "BRAIN_COMPLETE", "IS_CHECK_PASSED", "SUBMITTED"}
        now = utc_now()
        sim_id = _clean_opt_text(payload.get("brain_simulation_id")) or _clean_opt_text(payload.get("simulation_id"))
        alpha_id = _clean_opt_text(payload.get("brain_alpha_id")) or _clean_opt_text(payload.get("alpha_id"))
        sharpe = _finite_float(payload.get("sharpe"))
        fitness = _finite_float(payload.get("fitness"))
        turnover = _finite_float(payload.get("turnover"))
        margin = _finite_float(payload.get("margin"))
        drawdown = _finite_float(payload.get("drawdown"))
        self_corr = _finite_float(payload.get("self_correlation"))
        prod_corr = _finite_float(payload.get("production_correlation"))
        latency = _finite_float(payload.get("simulation_latency_seconds"))
        with contextlib.closing(self.connect()) as conn, conn:
            row = conn.execute(
                "SELECT expression_hash, operator_features_json FROM alpha_experiments WHERE experiment_id=?",
                (experiment_id,),
            ).fetchone()
            if not row:
                raise KeyError(experiment_id)
            conn.execute("""
                UPDATE alpha_experiments SET
                    simulation_status=?, brain_simulation_id=?, brain_alpha_id=?,
                    sharpe=?, fitness=?, turnover=?, margin=?, drawdown=?,
                    self_correlation=?, production_correlation=?, is_check_status=?,
                    failure_code=?, safe_error=?, simulation_latency_seconds=?, completed_at=?
                WHERE experiment_id=?
            """, (
                status, sim_id, alpha_id, sharpe, fitness, turnover, margin, drawdown,
                self_corr, prod_corr, _clean_opt_text(payload.get("is_check_status")),
                _clean_opt_text(payload.get("failure_code")), _clean_opt_text(payload.get("safe_error")),
                latency, now, experiment_id,
            ))
            old = conn.execute(
                "SELECT * FROM alpha_experience_memory WHERE pattern_hash=?", (row["expression_hash"],)
            ).fetchone()
            n_success = (old["success_count"] if old else 0) + int(success)
            n_failure = (old["failure_count"] if old else 0) + int(not success)
            n_obs = n_success + n_failure

            def updated_mean(old_mean: float | None, value: Any, count: int) -> float | None:
                fv = _finite_float(value)
                old_fv = _finite_float(old_mean)
                if fv is None:
                    return old_fv
                if count <= 1 or old_fv is None:
                    return fv
                return old_fv + (fv - old_fv) / count

            conn.execute("""
                INSERT INTO alpha_experience_memory (
                    pattern_hash, pattern_type, feature_json, success_count, failure_count,
                    mean_sharpe, mean_fitness, mean_margin, last_failure_code,
                    first_seen_at, last_seen_at
                ) VALUES (?, 'EXPRESSION', ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(pattern_hash) DO UPDATE SET
                    success_count=excluded.success_count,
                    failure_count=excluded.failure_count,
                    mean_sharpe=excluded.mean_sharpe,
                    mean_fitness=excluded.mean_fitness,
                    mean_margin=excluded.mean_margin,
                    last_failure_code=COALESCE(excluded.last_failure_code, alpha_experience_memory.last_failure_code),
                    last_seen_at=excluded.last_seen_at
            """, (
                row["expression_hash"], row["operator_features_json"], n_success, n_failure,
                updated_mean(old["mean_sharpe"] if old else None, sharpe, n_obs),
                updated_mean(old["mean_fitness"] if old else None, fitness, n_obs),
                updated_mean(old["mean_margin"] if old else None, margin, n_obs),
                _clean_opt_text(payload.get("failure_code")), old["first_seen_at"] if old else now, now,
            ))

    def export_training_rows(self) -> list[dict[str, Any]]:
        """Rows for a separate BRAIN Alpha meta-model, ordered chronologically."""
        with contextlib.closing(self.connect()) as conn:
            rows = conn.execute("""
                SELECT * FROM alpha_experiments
                WHERE completed_at IS NOT NULL
                ORDER BY completed_at, expression_hash
            """).fetchall()
        return [dict(r) for r in rows]
