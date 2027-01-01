"""Unified Trial Ledger Repository (Shared by WorldQuant Alpha & Crypto Pipelines).

Enforces:
  - Idempotent trial creation on (domain, input_snapshot_hash, policy_version, evaluator_version)
  - Exactly-once event appending via (trial_id, idempotency_key)
  - Parent / Root lineage tracking
  - Test-period contamination logging (blocks promotion when modified_after_test=True)
"""
from __future__ import annotations

import contextlib
import json
import math
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


_P637_TRIAL_LEDGER_HARDENING = True


def _sanitize_json_value(val: Any) -> Any:
    if isinstance(val, bool) or val is None or isinstance(val, (int, str)):
        return val
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, Mapping):
        return {str(k): _sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple, set, frozenset)):
        return [_sanitize_json_value(v) for v in val]
    return str(val)


def _parse_bool_flag(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return False
    if isinstance(val, (int, float)):
        num = float(val)
        return math.isfinite(num) and num != 0.0
    if isinstance(val, str):
        tok = val.strip().lower()
        if tok in {"1", "true", "yes", "on", "y", "t"}:
            return True
        if tok in {"", "0", "false", "no", "off", "n", "f", "none", "null"}:
            return False
        return False
    return bool(val)


class UnifiedTrialLedger:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 10000")
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def create_or_get_trial(
        self,
        *,
        domain: str,
        stage: str,
        policy_version: str,
        code_commit_sha: str,
        config_hash: str,
        data_snapshot_hash: str,
        input_snapshot_hash: str,
        evaluator_version: str = "v1",
        parent_trial_id: str | None = None,
        root_trial_id: str | None = None,
        evidence_level: str = "UNKNOWN",
        hypothesis_id: str | None = None,
    ) -> tuple[str, bool]:
        """Idempotently create or return existing trial_id for the same input snapshot."""
        domain = str(domain or "").strip()
        stage = str(stage or "").strip()
        policy_version = str(policy_version or "").strip()
        code_commit_sha = str(code_commit_sha or "").strip()
        config_hash = str(config_hash or "").strip()
        data_snapshot_hash = str(data_snapshot_hash or "").strip()
        input_snapshot_hash = str(input_snapshot_hash or "").strip()
        evaluator_version = str(evaluator_version or "v1").strip() or "v1"
        evidence_level = str(evidence_level or "UNKNOWN").strip() or "UNKNOWN"
        parent_trial_id = (str(parent_trial_id).strip() or None) if parent_trial_id is not None else None
        root_trial_id = (str(root_trial_id).strip() or None) if root_trial_id is not None else None
        hypothesis_id = (str(hypothesis_id).strip() or None) if hypothesis_id is not None else None
        if not domain or not stage or not input_snapshot_hash:
            raise ValueError("domain, stage, and input_snapshot_hash must be non-empty")
        now = datetime.now(timezone.utc).isoformat()
        with contextlib.closing(self._connect()) as conn, conn:
            row = conn.execute(
                """
                SELECT trial_id FROM unified_trials
                WHERE domain = ? AND input_snapshot_hash = ? AND policy_version = ? AND evaluator_version = ?
                """,
                (domain, input_snapshot_hash, policy_version, evaluator_version),
            ).fetchone()
            if row:
                return str(row["trial_id"]), False

            tid = str(uuid.uuid4())
            eff_root = root_trial_id or parent_trial_id or tid
            try:
                conn.execute(
                    """
                    INSERT INTO unified_trials (
                        trial_id, domain, stage, result_status, parent_trial_id, root_trial_id,
                        hypothesis_id, policy_version, evaluator_version, schema_version,
                        code_commit_sha, config_hash, data_snapshot_hash, input_snapshot_hash,
                        evidence_level, created_at
                    ) VALUES (?, ?, ?, 'PENDING', ?, ?, ?, ?, ?, 'trial-ledger-v1', ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        tid, domain, stage, parent_trial_id, eff_root, hypothesis_id,
                        policy_version, evaluator_version, code_commit_sha, config_hash,
                        data_snapshot_hash, input_snapshot_hash, evidence_level, now,
                    ),
                )
                return tid, True
            except sqlite3.IntegrityError:
                existing = conn.execute(
                    """
                    SELECT trial_id FROM unified_trials
                    WHERE domain = ? AND input_snapshot_hash = ? AND policy_version = ? AND evaluator_version = ?
                    """,
                    (domain, input_snapshot_hash, policy_version, evaluator_version),
                ).fetchone()
                if existing:
                    return str(existing["trial_id"]), False
                raise

    def append_event(
        self,
        trial_id: str,
        *,
        event_type: str,
        idempotency_key: str,
        payload: Mapping[str, Any] | None = None,
        evidence_level: str = "LOCAL_REPLICATION",
    ) -> bool:
        """Append an exactly-once event; returns True if inserted, False if duplicate."""
        trial_id = str(trial_id or "").strip()
        event_type = str(event_type or "").strip()
        idempotency_key = str(idempotency_key or "").strip()
        if not trial_id or not event_type or not idempotency_key:
            raise ValueError("trial_id, event_type, and idempotency_key must be non-empty")
        evidence_level = str(evidence_level or "LOCAL_REPLICATION").strip() or "LOCAL_REPLICATION"
        payload_clean = _sanitize_json_value(payload) if isinstance(payload, Mapping) else {}
        payload_json = json.dumps(payload_clean, sort_keys=True, allow_nan=False)
        now = datetime.now(timezone.utc).isoformat()
        with contextlib.closing(self._connect()) as conn, conn:
            cur = conn.execute(
                """
                INSERT INTO unified_trial_events (
                    event_id, trial_id, event_type, idempotency_key, payload_json, evidence_level, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(trial_id, idempotency_key) DO NOTHING
                """,
                (str(uuid.uuid4()), trial_id, event_type, idempotency_key, payload_json, evidence_level, now),
            )
            return cur.rowcount > 0

    def record_test_access(
        self,
        trial_id: str,
        *,
        consumer_name: str,
        purpose: str,
        consumed_by_generator: bool = False,
    ) -> None:
        """Log test-period reveal and mark trial contaminated if generator consumed test results."""
        trial_id = str(trial_id or "").strip()
        consumer_name = str(consumer_name or "").strip()
        purpose = str(purpose or "").strip()
        if not trial_id or not consumer_name:
            raise ValueError("trial_id and consumer_name must be non-empty")
        consumed_flag = 1 if _parse_bool_flag(consumed_by_generator) else 0
        now = datetime.now(timezone.utc).isoformat()
        with contextlib.closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO trial_test_access_log (
                    access_id, trial_id, test_period_revealed, result_consumed_by_generator,
                    consumer_name, purpose, accessed_at
                ) VALUES (?, ?, 1, ?, ?, ?, ?)
                """,
                (str(uuid.uuid4()), trial_id, consumed_flag, consumer_name, purpose, now),
            )
            conn.execute(
                """
                UPDATE unified_trials
                SET test_revealed_at = COALESCE(test_revealed_at, ?),
                    modified_after_test = CASE WHEN ? = 1 THEN 1 ELSE modified_after_test END
                WHERE trial_id = ?
                """,
                (now, consumed_flag, trial_id),
            )

    def is_promotion_blocked_by_contamination(self, trial_id: str) -> bool:
        clean_tid = str(trial_id or "").strip()
        if not clean_tid:
            return False
        if self.db_path != ":memory:" and not Path(self.db_path).is_file():
            return False
        try:
            with contextlib.closing(self._connect()) as conn:
                row = conn.execute(
                    "SELECT modified_after_test FROM unified_trials WHERE trial_id = ?",
                    (clean_tid,),
                ).fetchone()
                return bool(row and row["modified_after_test"])
        except sqlite3.OperationalError:
            return False
