"""Centralized environment loader prioritizing C:\\quant_envs\\secrets\\.env over local workspace .env."""
from __future__ import annotations

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_SECRETS_ENV_PATH = (
    Path(r"C:\quant_envs\secrets\.env")
    if os.name == "nt"
    else (Path.home() / ".quant_envs" / "secrets" / ".env")
)


def resolve_quant_env_path(repo_root: Path | None = None) -> Path | None:
    """Return C:\\quant_envs\\secrets\\.env (or QUANT_SECRETS_ENV_PATH) if present, else repo .env."""
    override_path = os.getenv("QUANT_SECRETS_ENV_PATH", "").strip()
    secrets_p = Path(override_path) if override_path else DEFAULT_SECRETS_ENV_PATH
    if secrets_p.exists() and secrets_p.is_file():
        return secrets_p
    if override_path:
        logger.warning("QUANT_SECRETS_ENV_PATH=%s not found; falling back to repo .env", secrets_p)
    _marker = "p391_sec_edgar_and_env_loader_guard"
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[1]
    local_env = root / ".env"
    if local_env.exists() and local_env.is_file():
        return local_env
    return None


def _load_dotenv_fallback(env_path: Path, *, override: bool = False) -> None:
    # P288: use utf-8-sig so Windows UTF-8 BOM never corrupts the first env var key
    for raw_line in env_path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[7:].strip()
        if not key:
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        elif " #" in val:
            val = val.split(" #", 1)[0].strip()
        if override or key not in os.environ:
            os.environ[key] = val


def load_quant_dotenv(repo_root: Path | None = None, *, override: bool = False) -> Path | None:
    """Load env vars from secrets .env first, falling back to repo .env only if secrets .env is absent."""
    chosen = resolve_quant_env_path(repo_root=repo_root)
    if chosen is None:
        return None
    try:
        from dotenv import load_dotenv
        load_dotenv(chosen, override=override)
    except ImportError:
        try:
            _load_dotenv_fallback(chosen, override=override)
        except OSError as exc:
            logger.warning("Fallback .env load failed for %s: %s", chosen, exc)
    except OSError as exc:
        logger.warning("load_dotenv failed for %s: %s", chosen, exc)
    return chosen
