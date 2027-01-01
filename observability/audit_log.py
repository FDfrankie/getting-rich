"""Append-only structured audit log with basic secret scrubbing."""
from __future__ import annotations

import json
import math
import re
import sqlite3
from worldquant_brain.sqlite_resilience import ensure_schema_from_ddl
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

_SECRET = re.compile(
    r"(?i)(password|passwd|secret|token|authorization|api[_-]?key|cookie|set[-_]?cookie|credential|private[-_]?key)"
)
_URL_CREDS_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/\s:@]+):([^/\s@]*)@")
_URL_USER_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/\s:@]+)@")
_BEARER_RE = re.compile(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9\-._~+/]+=*")
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}(?:\.[A-Za-z0-9_-]*)?\b")
_COOKIE_HDR_RE = re.compile(r"(?i)\b((?:set-)?cookie)\s*:\s*[^\r\n]+")
_INLINE_SECRET_RE = re.compile(
    r"(?i)\b(password|passwd|secret|token|authorization|api[_-]?key|credential|private[_-]?key)\b"
    r"(\s*[:=]\s*)"
    r"('[^']*'|\"[^\"]*\"|[^\s,;]+)"
)


def _scrub_str(text: str) -> str:
    text = _URL_CREDS_RE.sub(r"\1***:***@", text)
    text = _URL_USER_RE.sub(r"\1***@", text)
    text = _BEARER_RE.sub(r"\1 ***", text)
    text = _JWT_RE.sub("***", text)
    text = _COOKIE_HDR_RE.sub(r"\1: ***", text)
    text = _INLINE_SECRET_RE.sub(r"\1\2***", text)
    return text


_P390_MARKER = "p390_audit_log_and_ml_ranker_guard"
_P405_AUDIT_SCRUB_GUARD = True
_P417_AUDIT_CYCLE_AND_ACTOR_GUARD = True
_P671_AUDIT_LOG_HARDENING = True


def scrub(value: Any, _seen: set[int] | None = None) -> Any:
    if type(value).__module__ == "numpy" and hasattr(value, "item") and getattr(value, "ndim", 0) == 0:
        value = value.item()
    if isinstance(value, Mapping):
        seen = set() if _seen is None else _seen
        obj_id = id(value)
        if obj_id in seen:
            return "[CIRCULAR]"
        seen.add(obj_id)
        try:
            return {str(k): ("***" if _SECRET.search(str(k)) else scrub(v, seen)) for k, v in value.items()}
        finally:
            seen.discard(obj_id)
    if isinstance(value, (list, tuple, set, frozenset)):
        seen = set() if _seen is None else _seen
        obj_id = id(value)
        if obj_id in seen:
            return "[CIRCULAR]"
        seen.add(obj_id)
        try:
            return [scrub(v, seen) for v in value]
        finally:
            seen.discard(obj_id)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (bytes, bytearray)):
        return _scrub_str(value.decode("utf-8", errors="replace"))
    if isinstance(value, str):
        return _scrub_str(value)
    return value


class AuditLog:
    @staticmethod
    def scrub(value: Any) -> Any:
        return scrub(value)
    def __init__(self, db_path: str | Path) -> None:
        if db_path is None or not str(db_path).strip():
            raise ValueError("db_path must be non-empty")
        self.db_path = str(db_path).strip()
        if "\x00" in self.db_path:
            raise ValueError("db_path must not contain NUL byte")
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        _audit_ddl = """
            CREATE TABLE IF NOT EXISTS audit_events (
                event_id TEXT PRIMARY KEY,
                event_type TEXT NOT NULL DEFAULT '',
                occurred_at TEXT NOT NULL DEFAULT '',
                component TEXT NOT NULL DEFAULT '',
                action TEXT NOT NULL DEFAULT '',
                actor TEXT NOT NULL DEFAULT '',
                correlation_id TEXT,
                entity_type TEXT,
                entity_id TEXT,
                outcome TEXT NOT NULL DEFAULT '',
                previous_state TEXT,
                next_state TEXT,
                reason TEXT,
                payload_json TEXT,
                details_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL DEFAULT ''
            )
        """
        from worldquant_brain.sqlite_resilience import managed_connection
        with managed_connection(self.db_path, timeout=30.0) as conn:
            conn.execute(_audit_ddl)
            ensure_schema_from_ddl(conn, _audit_ddl)

    def write(self, *, component: str, action: str, outcome: str, details: Mapping[str, Any] | None = None,
              actor: str | None = None, correlation_id: str | None = None,
              entity_type: str | None = None, entity_id: str | None = None) -> str:
        event_id = uuid.uuid4().hex
        now_iso = datetime.now(timezone.utc).isoformat()
        component = _scrub_str(str(component or "").strip()) or "unknown"
        action = _scrub_str(str(action or "").strip()) or "unknown"
        outcome = _scrub_str(str(outcome or "").strip()) or "unknown"
        safe_corr = _scrub_str(str(correlation_id)) if correlation_id is not None else None
        safe_etype = _scrub_str(str(entity_type)) if entity_type is not None else None
        safe_eid = _scrub_str(str(entity_id)) if entity_id is not None else None
        safe_details: Mapping[str, Any] = details if isinstance(details, Mapping) else ({} if details is None else {"value": details})
        details_str = json.dumps(
            scrub(safe_details),
            sort_keys=True,
            ensure_ascii=False,
            default=lambda obj: _scrub_str(str(obj)),
            allow_nan=False,
        )
        from worldquant_brain.sqlite_resilience import managed_connection
        with managed_connection(self.db_path, timeout=30.0) as conn:
            conn.execute(
                """
                INSERT INTO audit_events (
                    event_id, event_type, occurred_at, component, action, actor,
                    correlation_id, entity_type, entity_id, outcome,
                    payload_json, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    f"{component}.{action}",
                    now_iso,
                    component,
                    action,
                    _scrub_str(str(actor or "")),
                    safe_corr,
                    safe_etype,
                    safe_eid,
                    outcome,
                    details_str,
                    details_str,
                    now_iso,
                ),
            )
        return event_id
