"""WorldQuant BRAIN API client composing AuthSession, SimAPI, and SubmitAPI mixins."""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any

import requests
from quant_core.settings import get_env
from worldquant_brain.auth_session import (
    AuthDailyLimitError,
    BrainAuthSessionMixin,
    BrainBiometricRequired,
    BrainWAFBlocked,
    _atomic_write_json_file,
    _classify_auth_challenge,
    _cross_process_file_lock,
    _parse_retry_after,
    _parse_utc_iso,
    mask_sensitive_data,
    next_utc_midnight_plus_5m,
)
from worldquant_brain.sim_api import BrainSimAPIMixin
from worldquant_brain.submit_api import BrainSubmitAPIMixin
from worldquant_brain.sqlite_resilience import ensure_schema_from_ddl

logger = logging.getLogger("BrainClient")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)


class BrainClient(BrainAuthSessionMixin, BrainSimAPIMixin, BrainSubmitAPIMixin):
    """WorldQuant BRAIN client with modular session, simulation, and submission mixins."""

    BASE_URL = "https://api.worldquantbrain.com"

    def __init__(
        self,
        email: str | None = None,
        password: str | None = None,
        timeout: float = 30.0,
        poll_interval: float = 5.0,
        session: requests.Session | None = None,
        cookie_file: str | Path | None = None,
        auth_state_file: str | Path | None = None,
        db_path: str | Path | None = None,
    ) -> None:
        self.email = (os.getenv("BRAIN_EMAIL") or os.getenv("BRAIN_USERNAME")) if email is None else email
        self.password = os.getenv("BRAIN_PASSWORD") if password is None else password
        self.timeout = float(timeout)
        self.poll_interval = float(poll_interval)
        self._fixed_session: requests.Session | None = session
        self._cookie_file_arg: str | Path | None = cookie_file
        self._auth_state_file_arg: str | Path | None = auth_state_file
        self._db_path: str = str(db_path) if db_path else self._default_quota_db_path()
        self._thread_local = threading.local()
        self._auth_lock = threading.RLock()
        self._shared_cookies: dict[str, str] = {}
        self._shared_headers: dict[str, str] = {}
        self._auth_generation: int = 0
        self.authenticated = False
        from collections import OrderedDict
        self._submitted_max_size: int = 2000
        self._submitted_lock = threading.Lock()
        self._submitted: OrderedDict[str, dict[str, Any]] = OrderedDict()

    @property
    def db_path(self) -> str:
        return self._db_path or self._default_quota_db_path()

    @db_path.setter
    def db_path(self, value: str | Path | None) -> None:
        self._db_path = str(value) if value else ""

    @property
    def quota_db_path(self) -> str:
        return self.db_path

    @quota_db_path.setter
    def quota_db_path(self, value: str | Path | None) -> None:
        self._db_path = str(value) if value else ""

    def _quota_db(self) -> str:
        override = getattr(self, "_quota_db_override", None)
        if override:
            return str(override)
        if self._db_path:
            return str(self._db_path)
        return self._default_quota_db_path()

WorldQuantBrainClient = BrainClient

__all__ = [
    "AuthDailyLimitError",
    "BrainBiometricRequired",
    "BrainClient",
    "BrainWAFBlocked",
    "WorldQuantBrainClient",
    "_atomic_write_json_file",
    "_classify_auth_challenge",
    "_cross_process_file_lock",
    "_parse_retry_after",
    "_parse_utc_iso",
    "ensure_schema_from_ddl",
    "mask_sensitive_data",
    "next_utc_midnight_plus_5m",
]
