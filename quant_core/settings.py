"""Unified fail-closed settings center for Antigravity Quant Engine.

Loads ``C:\\quant_envs\\secrets\\.env`` (or ``QUANT_SECRETS_ENV_PATH``) first,
falling back to workspace ``.env`` when secrets file is absent.
All high-risk automation switches default strictly to False (Fail-Closed).
"""
from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path

from data_persistence.env_loader import (
    DEFAULT_SECRETS_ENV_PATH,
    load_quant_dotenv,
    resolve_quant_env_path,
)

try:
    load_quant_dotenv()
except Exception as _dotenv_exc:
    logging.getLogger(__name__).debug("load_quant_dotenv skipped: %s", _dotenv_exc)

_TRUE_TOKENS = frozenset({"1", "true", "yes", "on"})
_FALSE_TOKENS = frozenset({"0", "false", "no", "off"})


_P395_SETTINGS_GUARD = True
_P668_SETTINGS_HARDENING = True


def _strip_outer_quotes(value: str) -> str:
    s = value.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        return s[1:-1].strip()
    return s


def _safe_int_default(default: object) -> int:
    if isinstance(default, bool) or default is None:
        return 0
    try:
        return int(default)
    except (TypeError, ValueError):
        return 0


def _safe_float_default(default: object) -> float:
    if isinstance(default, bool) or default is None:
        return 0.0
    try:
        val = float(default)
        return val if math.isfinite(val) else 0.0
    except (TypeError, ValueError):
        return 0.0


def _normalize_env_name(name: object) -> str:
    if not isinstance(name, str):
        return ""
    cleaned = name.strip()
    if not cleaned or "\x00" in cleaned:
        return ""
    return cleaned


def get_env(name: str, default: str = "") -> str:
    key = _normalize_env_name(name)
    if not key:
        return default
    val = os.getenv(key)
    if val is None:
        return default
    stripped = str(val).strip()
    return stripped if stripped else default


def get_bool_env(name: str, default: bool = False) -> bool:
    """Fail-Closed boolean parser; missing/empty/unrecognized values return ``default`` (False)."""
    key = _normalize_env_name(name)
    if not key:
        return bool(default)
    raw = os.getenv(key)
    if raw is None:
        return bool(default)
    token = _strip_outer_quotes(str(raw)).lower()
    if not token:
        return bool(default)
    if token in _TRUE_TOKENS:
        return True
    if token in _FALSE_TOKENS:
        return False
    return bool(default)


def get_int_env(name: str, default: int = 0) -> int:
    fallback = _safe_int_default(default)
    key = _normalize_env_name(name)
    if not key:
        return fallback
    raw = os.getenv(key)
    if raw is None:
        return fallback
    token = _strip_outer_quotes(str(raw))
    if not token:
        return fallback
    try:
        return int(token)
    except (TypeError, ValueError):
        return fallback


def get_float_env(name: str, default: float = 0.0) -> float:
    fallback = _safe_float_default(default)
    key = _normalize_env_name(name)
    if not key:
        return fallback
    raw = os.getenv(key)
    if raw is None:
        return fallback
    token = _strip_outer_quotes(str(raw))
    if not token:
        return fallback
    try:
        val = float(token)
        return val if math.isfinite(val) else fallback
    except (TypeError, ValueError):
        return fallback


def is_auto_submit_enabled() -> bool:
    """Fail-Closed switch controlling WorldQuant BRAIN alpha submissions (default False)."""
    return get_bool_env("BRAIN_AUTO_SUBMIT_ENABLED", default=False)


def is_consultant_mode_enabled() -> bool:
    """Whether WorldQuant BRAIN Consultant multi-region mode is enabled (default False)."""
    return get_bool_env("BRAIN_CONSULTANT_MODE", default=False)


def is_reserve_protect_enabled() -> bool:
    """Whether Consultant Reserve protection override is explicitly requested (default False)."""
    return get_bool_env("BRAIN_RESERVE_PROTECT_ENABLED", default=False)


def is_multi_region_enabled() -> bool:
    return get_bool_env("BRAIN_ENABLE_MULTI_REGION", default=False)


@dataclass(frozen=True, slots=True)
class QuantSettings:
    brain_auto_submit_enabled: bool
    brain_consultant_mode: bool
    brain_reserve_protect_enabled: bool
    brain_enable_multi_region: bool
    brain_reserve_min_sharpe: float
    brain_reserve_min_fitness: float
    brain_submit_order: str
    trading_mode: str
    webui_host: str
    webui_port: int
    data_dir: str
    reports_dir: str
    local_state_dir: str


def get_settings() -> QuantSettings:
    repo_root = Path(__file__).resolve().parents[1]
    default_data_dir = str(repo_root / "data_persistence")
    default_reports_dir = str(repo_root / "taiwan_stock" / "reports")
    default_local_state = (
        r"C:\quant_envs\state"
        if os.name == "nt"
        else str(Path.home() / ".quant_envs" / "state")
    )
    raw_port = get_int_env("PORT", 8000)
    safe_port = raw_port if 1 <= raw_port <= 65535 else 8000
    return QuantSettings(
        brain_auto_submit_enabled=is_auto_submit_enabled(),
        brain_consultant_mode=is_consultant_mode_enabled(),
        brain_reserve_protect_enabled=is_reserve_protect_enabled(),
        brain_enable_multi_region=is_multi_region_enabled(),
        brain_reserve_min_sharpe=max(0.0, get_float_env("BRAIN_RESERVE_MIN_SHARPE", 1.50)),
        brain_reserve_min_fitness=max(0.0, get_float_env("BRAIN_RESERVE_MIN_FITNESS", 1.20)),
        brain_submit_order=get_env("BRAIN_SUBMIT_ORDER", "cluster_ladder").lower(),
        trading_mode=get_env("TRADING_MODE", "LOCAL_PAPER").upper(),
        webui_host=get_env("HOST", "127.0.0.1"),
        webui_port=safe_port,
        data_dir=get_env("DATA_DIR", default_data_dir),
        reports_dir=get_env("REPORTS_DIR", default_reports_dir),
        local_state_dir=get_env("QUANT_LOCAL_STATE_DIR", default_local_state),
    )


__all__ = [
    "DEFAULT_SECRETS_ENV_PATH",
    "QuantSettings",
    "get_bool_env",
    "get_env",
    "get_float_env",
    "get_int_env",
    "get_settings",
    "is_auto_submit_enabled",
    "is_consultant_mode_enabled",
    "is_multi_region_enabled",
    "is_reserve_protect_enabled",
    "load_quant_dotenv",
    "resolve_quant_env_path",
]
