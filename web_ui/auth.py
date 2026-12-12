"""
web_ui/auth.py - Web 認證與授權 (Role-Based Access Control)
提供 VIEWER / OPERATOR / ADMIN 三級角色、安全的 Session 管理與 CSRF 防護。
"""

import hmac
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

    def __init__(self, secret_key: str | None = None, max_sessions: int = 1000):
        self.secret_key = secret_key or secrets.token_hex(32)
        self._lock = threading.Lock()
        self._max_sessions = max(10, int(max_sessions))
        self.sessions: dict[str, dict[str, Any]] = {}

    def create_session(self, username: str, role: str = Role.VIEWER, ttl: int = 86400) -> str:
        role_u = str(role or "").strip().upper()
        if role_u not in self._VALID_ROLES:
            raise ValueError(f"Unsupported role: {role!r}")
        safe_ttl = max(1, int(ttl))
        now = time.time()
        session_id = secrets.token_urlsafe(32)
        with self._lock:
            expired = [sid for sid, s in self.sessions.items() if now > s.get("expires_at", 0)]
            for sid in expired:
                self.sessions.pop(sid, None)
            while len(self.sessions) >= self._max_sessions:
                oldest = next(iter(self.sessions))
                self.sessions.pop(oldest, None)
            self.sessions[session_id] = {
                "username": username,
                "role": role_u,
                "expires_at": now + safe_ttl,
                "csrf_token": secrets.token_hex(16),
            }
        return session_id

    def get_session(self, session_id: str | None) -> dict[str, Any] | None:
        if not isinstance(session_id, str) or not session_id:
            return None
        with self._lock:
            session = self.sessions.get(session_id)
            if not session:
                return None
            if time.time() > session["expires_at"]:
                self.sessions.pop(session_id, None)
                return None
            return dict(session)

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
        session = self.get_session(session_id)
        if not session:
            return False
        expected = session.get("csrf_token")
        if not expected or not isinstance(expected, str):
            return False
        return hmac.compare_digest(expected, csrf_token)

    def check_permission(self, session_id: str | None, required_role: str) -> bool:
        req_u = str(required_role or "").strip().upper()
        if req_u not in self._ROLE_HIERARCHY:
            return False
        session = self.get_session(session_id)
        if not session:
            # 預設訪客僅擁有 VIEWER 唯讀權限
            return req_u == Role.VIEWER

        role = str(session.get("role", Role.VIEWER)).strip().upper()
        return self._ROLE_HIERARCHY.get(role, 0) >= self._ROLE_HIERARCHY[req_u]


auth_manager = AuthManager()
