#!/usr/bin/env python3
"""WorldQuant BRAIN Session Cookie Injector & Interactive Persona Biometrics Helper (P94).

Modes:
  Mode A: --cookie <token> | --from-clipboard [--no-verify]
      Injects a verified browser `t` session cookie, clears stale auth lock files,
      and verifies with a single GET /users/self call (0 POST /authentication calls).
  Mode B: --interactive-persona
      Sends one POST /authentication on a single requests.Session(), opens the Persona
      Biometrics Location URL in the browser if HTTP 401, waits for Enter, completes
      with POST <Location> on the same session, saves cookies, and verifies GET /users/self.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import webbrowser
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import requests

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from quant_core.settings import get_env, load_quant_dotenv
from worldquant_brain.auth_session import _atomic_write_json_file

BRAIN_API_BASE = "https://api.worldquantbrain.com"
_T_COOKIE_PAIR_RE = re.compile(r"(?:^|[;\s])t=([^;\s\"']+)", re.IGNORECASE)


def normalize_cookie_token(raw: str) -> str:
    """Extract clean `t` cookie value, stripping whitespace, quotes, and optional `t=` prefix."""
    text = str(raw or "").strip()
    if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
        text = text[1:-1].strip()
    if not text:
        raise ValueError("Empty session cookie token provided.")

    if ";" in text:
        match = _T_COOKIE_PAIR_RE.search(text)
        if match:
            token = match.group(1).strip()
            if token:
                return token

    if text.lower().startswith("t="):
        text = text[2:].strip()
    if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
        text = text[1:-1].strip()
    if ";" in text:
        text = text.split(";", 1)[0].strip()

    if not text:
        raise ValueError("Empty session cookie token after normalization.")
    return text


def read_clipboard_text() -> str:
    """Read clipboard text via Windows PowerShell Get-Clipboard."""
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-Command", "Get-Clipboard"],
        capture_output=True,
        text=True,
        check=True,
    )
    return (proc.stdout or "").strip()


def resolve_cookie_and_auth_paths(
    cookie_path: str | Path | None = None,
    auth_state_path: str | Path | None = None,
) -> tuple[Path, Path]:
    state_dir = Path(get_env("QUANT_LOCAL_STATE_DIR", r"C:\quant_envs\state"))
    if cookie_path is not None:
        c_path = Path(cookie_path)
    else:
        env_c = get_env("BRAIN_SESSION_COOKIES_PATH", "")
        c_path = Path(env_c) if env_c else (state_dir / "brain_session_cookies.json")

    if auth_state_path is not None:
        a_path = Path(auth_state_path)
    else:
        env_a = get_env("BRAIN_AUTH_STATE_PATH", "")
        a_path = Path(env_a) if env_a else (state_dir / "brain_auth_state.json")
    return c_path, a_path


def save_cookies_and_clear_auth_state(
    cookies: Mapping[str, str],
    *,
    cookie_path: str | Path | None = None,
    auth_state_path: str | Path | None = None,
) -> Path:
    """Atomically persist BRAIN session cookies and remove stale 429/biometrics locks."""
    clean_cookies = {str(k): str(v) for k, v in cookies.items() if str(k).strip() and str(v).strip()}
    if not clean_cookies:
        raise ValueError("No valid cookies to persist.")

    c_path, a_path = resolve_cookie_and_auth_paths(cookie_path, auth_state_path)
    payload = {
        "saved_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cookies": clean_cookies,
    }
    _atomic_write_json_file(c_path, payload)

    for stale in (a_path, Path(f"{a_path}.lock")):
        if stale.exists():
            try:
                stale.unlink()
            except OSError as exc:
                print(f"[BRAIN_COOKIE_WARN] Could not remove {stale}: {exc}", file=sys.stderr)
    return c_path


def _extract_masked_user_id(resp: Any) -> str:
    try:
        data = resp.json()
        if isinstance(data, Mapping):
            uid = data.get("id") or data.get("username") or data.get("email")
            if uid:
                return str(uid)
    except Exception:
        return "UNKNOWN"
    return "UNKNOWN"


def verify_session_cookie(
    session: requests.Session | None = None,
    *,
    token: str | None = None,
    base_url: str = BRAIN_API_BASE,
    timeout: float = 15.0,
) -> tuple[int, str | None]:
    """Verify BRAIN authentication via GET /users/self ONLY (0 POST /authentication calls)."""
    sess = session or requests.Session()
    url = f"{base_url.rstrip('/')}/users/self"
    headers = {"Cookie": f"t={token}"} if token else None
    resp = sess.get(url, headers=headers, timeout=timeout)
    status = int(getattr(resp, "status_code", 0) or 0)
    user_id = _extract_masked_user_id(resp) if status == 200 else None
    print(f"[BRAIN_VERIFY] GET /users/self -> HTTP {status}, user_id={user_id or 'N/A'}")
    return status, user_id


def run_cookie_mode(
    raw_token: str,
    *,
    verify: bool = True,
    cookie_path: str | Path | None = None,
    auth_state_path: str | Path | None = None,
    session: requests.Session | None = None,
    base_url: str = BRAIN_API_BASE,
) -> int:
    token = normalize_cookie_token(raw_token)
    saved_path = save_cookies_and_clear_auth_state(
        {"t": token},
        cookie_path=cookie_path,
        auth_state_path=auth_state_path,
    )
    print(f"[BRAIN_COOKIE] Saved session cookie cleanly to {saved_path} (cleared stale auth_state lock)")
    if not verify:
        return 0
    status, _ = verify_session_cookie(session, token=token, base_url=base_url)
    return 0 if status == 200 else 1


def _extract_session_cookie_dict(session: requests.Session, resp: Any = None) -> dict[str, str]:
    merged: dict[str, str] = {}
    for jar_holder in (getattr(session, "cookies", None), getattr(resp, "cookies", None)):
        if jar_holder is None:
            continue
        if isinstance(jar_holder, Mapping):
            for k, v in jar_holder.items():
                if v:
                    merged[str(k)] = str(v)
        elif hasattr(jar_holder, "get_dict"):
            for k, v in jar_holder.get_dict().items():
                if v:
                    merged[str(k)] = str(v)
    return merged


def run_interactive_persona_mode(
    *,
    email: str | None = None,
    password: str | None = None,
    cookie_path: str | Path | None = None,
    auth_state_path: str | Path | None = None,
    session: requests.Session | None = None,
    base_url: str = BRAIN_API_BASE,
    open_browser_fn: Callable[[str], Any] = webbrowser.open,
    input_fn: Callable[[str], str] = input,
    timeout: float = 20.0,
) -> int:
    load_quant_dotenv(BASE_DIR, override=False)
    eff_email = (email if email is not None else (get_env("BRAIN_EMAIL", "") or get_env("BRAIN_USERNAME", ""))).strip()
    eff_pass = (password if password is not None else get_env("BRAIN_PASSWORD", "")).strip()
    if not eff_email or not eff_pass:
        print("[BRAIN_PERSONA_ERR] Missing BRAIN_EMAIL / BRAIN_PASSWORD in environment.", file=sys.stderr)
        return 1

    sess = session or requests.Session()
    auth_url = f"{base_url.rstrip('/')}/authentication"
    resp = sess.post(auth_url, auth=(eff_email, eff_pass), timeout=timeout)
    status = int(getattr(resp, "status_code", 0) or 0)

    if status == 401:
        headers = getattr(resp, "headers", None) or {}
        loc = str(headers.get("Location") or headers.get("location") or "").strip()
        if loc and ("persona" in loc.lower() or "inquiry" in loc.lower()):
            persona_url = urljoin(f"{base_url.rstrip('/')}/", loc)
            print(f"[BRAIN_PERSONA] Complete Biometrics verification here:\n{persona_url}")
            try:
                open_browser_fn(persona_url)
            except Exception as exc:
                print(f"[BRAIN_PERSONA_WARN] Could not auto-open browser: {exc}", file=sys.stderr)
            input_fn("Press Enter after completing Biometrics verification in the browser...")
            resp = sess.post(persona_url, timeout=timeout)
            status = int(getattr(resp, "status_code", 0) or 0)
        else:
            print(f"[BRAIN_PERSONA_ERR] HTTP 401 without Persona Location header (location={loc!r}).", file=sys.stderr)
            return 1

    if status not in (200, 201):
        print(f"[BRAIN_PERSONA_ERR] Authentication failed with HTTP {status}.", file=sys.stderr)
        return 1

    cookies = _extract_session_cookie_dict(sess, resp)
    if not cookies:
        print("[BRAIN_PERSONA_ERR] Auth succeeded but session returned no cookies.", file=sys.stderr)
        return 1

    saved_path = save_cookies_and_clear_auth_state(
        cookies,
        cookie_path=cookie_path,
        auth_state_path=auth_state_path,
    )
    print(f"[BRAIN_PERSONA] Saved session cookies to {saved_path} (cleared stale auth_state lock)")

    v_status, _ = verify_session_cookie(sess, token=cookies.get("t"), base_url=base_url, timeout=timeout)
    return 0 if v_status == 200 else 1


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="WorldQuant BRAIN Cookie & Interactive Persona Login Helper")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cookie", type=str, help="Raw `t` session cookie value (with or without `t=` prefix)")
    mode.add_argument("--from-clipboard", action="store_true", help="Read `t` cookie value from Windows clipboard")
    mode.add_argument("--interactive-persona", action="store_true", help="Interactive single-session Persona flow")
    parser.add_argument("--no-verify", action="store_true", help="Skip GET /users/self check in cookie mode")
    return parser


def main(argv: list[str] | None = None) -> int:
    load_quant_dotenv(BASE_DIR, override=False)
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.interactive_persona:
        return run_interactive_persona_mode()

    raw_token = read_clipboard_text() if args.from_clipboard else str(args.cookie or "")
    return run_cookie_mode(raw_token, verify=(not args.no_verify))


if __name__ == "__main__":
    raise SystemExit(main())
