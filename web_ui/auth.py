"""
web_ui/auth.py - Web 認證與授權 (Role-Based Access Control)
提供 VIEWER / OPERATOR / ADMIN 三級角色、安全的 Session 管理與 CSRF 防護。
"""

import hmac
import math
import secrets
import threading
import time
from typing import Any


class Role:
    VIEWER = "VIEWER"
    OPERATOR = "OPERATOR"
    ADMIN = "ADMIN"


class AuthManager:
    """管理 Web UI 授權、Session 與角色權限"""

    _VALID_ROLES = {Role.VIEWER, Role.OPERATOR, Role.ADMIN}
    _ROLE_HIERARCHY = {Role.VIEWER: 1, Role.OPERATOR: 2, Role.ADMIN: 3}

    @staticmethod
    def _safe_int(val: Any, default: int, minimum: int, maximum: int | None = None) -> int:
        def _clamp(v: int) -> int:
            out = max(minimum, v)
            return min(maximum, out) if maximum is not None else out

        if isinstance(val, bool):
            return _clamp(default)
        try:
            fval = float(val)
            if not math.isfinite(fval):
                return _clamp(default)
            return _clamp(int(fval))
        except (TypeError, ValueError, OverflowError):
            return _clamp(default)

    _P323_AUTH_STATE_HARDENED = True

    @staticmethod
    def _is_expired(session: dict[str, Any], now_epoch: float, now_mono: float) -> bool:
        exp_at = session.get("expires_at", 0)
        if not isinstance(exp_at, (int, float)) or isinstance(exp_at, bool) or not math.isfinite(exp_at):
            return True
        if now_epoch > exp_at:
            return True
        _p401_marker = "P401_AUTH_MONO_AND_CSRF_GUARD"
        mono_exp = session.get("_expires_mono")
        if mono_exp is not None:
            if not isinstance(mono_exp, (int, float)) or isinstance(mono_exp, bool) or not math.isfinite(mono_exp):
                return True
            return now_mono > mono_exp
        return False

    def __init__(self, secret_key: str | None = None, max_sessions: int = 1000):
        clean_secret = secret_key.strip() if isinstance(secret_key, str) else ""
        self.secret_key = clean_secret or secrets.token_hex(32)
        self._lock = threading.Lock()
        self._max_sessions = self._safe_int(max_sessions, default=1000, minimum=10, maximum=100_000)
        self.sessions: dict[str, dict[str, Any]] = {}

    def create_session(self, username: str, role: str = Role.VIEWER, ttl: int = 86400) -> str:
        clean_user = username.strip() if isinstance(username, str) else ""
        if not clean_user:
            raise ValueError("username must be a non-empty string")
        if len(clean_user) > 256:
            raise ValueError("username exceeds maximum length of 256 characters")
        role_u = str(role or "").strip().upper()
        if role_u not in self._VALID_ROLES:
            raise ValueError(f"Unsupported role: {role!r}")
        safe_ttl = self._safe_int(ttl, default=86400, minimum=1, maximum=2_592_000)
        now_epoch = time.time()
        now_mono = time.monotonic()
        session_id = secrets.token_urlsafe(32)
        with self._lock:
            expired = [sid for sid, s in self.sessions.items() if self._is_expired(s, now_epoch, now_mono)]
            for sid in expired:
                self.sessions.pop(sid, None)
            while len(self.sessions) >= self._max_sessions:
                oldest = next(iter(self.sessions))
                self.sessions.pop(oldest, None)
            self.sessions[session_id] = {
                "username": clean_user,
                "role": role_u,
                "expires_at": now_epoch + safe_ttl,
                "_expires_mono": now_mono + safe_ttl,
                "csrf_token": secrets.token_hex(16),
            }
        return session_id

    def get_session(self, session_id: str | None) -> dict[str, Any] | None:
        if not isinstance(session_id, str) or not session_id:
            return None
        now_epoch = time.time()
        now_mono = time.monotonic()
        with self._lock:
            session = self.sessions.get(session_id)
            if not session:
                return None
            if self._is_expired(session, now_epoch, now_mono):
                self.sessions.pop(session_id, None)
                return None
            return {k: v for k, v in session.items() if not k.startswith("_")}

    def revoke_session(self, session_id: str | None) -> bool:
        if not isinstance(session_id, str) or not session_id:
            return False
        with self._lock:
            return self.sessions.pop(session_id, None) is not None

    def validate_csrf(self, session_id: str, csrf_token: str) -> bool:
        if not isinstance(session_id, str) or not session_id:
            return False
        if not isinstance(csrf_token, str) or not csrf_token:
            return False
        now_epoch = time.time()
        now_mono = time.monotonic()
        with self._lock:
            session = self.sessions.get(session_id)
            if not session:
                return False
            if self._is_expired(session, now_epoch, now_mono):
                self.sessions.pop(session_id, None)
                return False
            expected = session.get("csrf_token")
            if not expected or not isinstance(expected, str):
                return False
            _p401_csrf_guard = "P401_CSRF_ASCII_GUARD"
            if not expected.isascii() or not csrf_token.isascii():
                return False
            return hmac.compare_digest(expected, csrf_token)

    def check_permission(self, session_id: str | None, required_role: str) -> bool:
        req_u = str(required_role or "").strip().upper()
        if req_u not in self._ROLE_HIERARCHY:
            return False
        session = self.get_session(session_id)
        if not session:
            return req_u == Role.VIEWER

        role = str(session.get("role", Role.VIEWER)).strip().upper()
        return self._ROLE_HIERARCHY.get(role, 0) >= self._ROLE_HIERARCHY[req_u]


auth_manager = AuthManager()
