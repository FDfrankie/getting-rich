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


_P669_ENV_LOADER_HARDENING = True


def _strip_matching_quotes(value: str) -> str:
    s = value.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        return s[1:-1].strip()
    return s


def _is_existing_file(path: Path) -> bool:
    try:
        return path.exists() and path.is_file()
    except (OSError, ValueError):
        return False


def resolve_quant_env_path(repo_root: Path | None = None) -> Path | None:
    """Return C:\\quant_envs\\secrets\\.env (or QUANT_SECRETS_ENV_PATH) if present, else repo .env."""
    raw_override = _strip_matching_quotes(os.getenv("QUANT_SECRETS_ENV_PATH", ""))
    override_path = "" if "\x00" in raw_override else raw_override
    secrets_p = Path(override_path) if override_path else DEFAULT_SECRETS_ENV_PATH
    if _is_existing_file(secrets_p):
        return secrets_p
    if override_path:
        logger.warning("QUANT_SECRETS_ENV_PATH=%s not found; falling back to repo .env", secrets_p)
    _marker = "p391_sec_edgar_and_env_loader_guard"
    if repo_root is not None and str(repo_root).strip() and "\x00" not in str(repo_root):
        root = Path(repo_root)
    else:
        root = Path(__file__).resolve().parents[1]
    local_env = root / ".env"
    if _is_existing_file(local_env):
        return local_env
    return None


def _parse_dotenv_value(raw_val: str) -> str:
    val = raw_val.strip()
    if not val:
        return ""
    if val[0] in ("'", '"'):
        quote = val[0]
        end_idx = val.find(quote, 1)
        if end_idx != -1:
            trailing = val[end_idx + 1 :].strip()
            if not trailing or trailing.startswith(chr(35)):
                return val[1:end_idx]
    comment_marker = " " + chr(35)
    if comment_marker in val:
        val = val.split(comment_marker, 1)[0].strip()
    return val


def _load_dotenv_fallback(env_path: Path, *, override: bool = False) -> None:
    hash_ch = chr(35)
    for raw_line in env_path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith(hash_ch) or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        if len(key) > 6 and key[:6] == "export" and key[6].isspace():
            key = key[6:].strip()
        if not key or "\x00" in key:
            continue
        parsed_val = _parse_dotenv_value(val)
        if "\x00" in parsed_val:
            continue
        if override or key not in os.environ:
            os.environ[key] = parsed_val


def load_quant_dotenv(repo_root: Path | None = None, *, override: bool = False) -> Path | None:
    """Load env vars from secrets .env first, falling back to repo .env only if secrets .env is absent."""
    chosen = resolve_quant_env_path(repo_root=repo_root)
    if chosen is None:
        return None
    try:
        from dotenv import load_dotenv
        load_dotenv(chosen, override=override)
    except (ImportError, UnicodeError):
        try:
            _load_dotenv_fallback(chosen, override=override)
        except (OSError, ValueError) as exc:
            logger.warning("Fallback .env load failed for %s: %s", chosen, exc)
    except OSError as exc:
        logger.warning("load_dotenv failed for %s: %s", chosen, exc)
    return chosen
