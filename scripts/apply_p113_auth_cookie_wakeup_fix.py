#!/usr/bin/env python3
"""P113: Fix Auth 429 standby bypassing valid persisted cookies & wiping hot-injected cookies."""
from __future__ import annotations

from pathlib import Path
import py_compile
import sys

ROOT = Path(__file__).resolve().parent.parent


def patch_miner_service(repo_root: Path) -> bool:
    p = repo_root / "worldquant_brain" / "miner_service.py"
    src = p.read_text(encoding="utf-8")
    orig = src

    # 1) Allow valid persisted cookies to bypass stale auth_429_blocked_until_utc pre-check
    old_precheck = (
        "        if hasattr(client, \"get_auth_blocked_until_utc\"):\n"
        "            cur_dt = now_fn() if callable(now_fn) else None\n"
        "            blocked_until = client.get_auth_blocked_until_utc(now_utc=cur_dt)\n"
        "            if blocked_until:\n"
    )
    new_precheck = (
        "        if hasattr(client, \"get_auth_blocked_until_utc\"):\n"
        "            cur_dt = now_fn() if callable(now_fn) else None\n"
        "            blocked_until = client.get_auth_blocked_until_utc(now_utc=cur_dt)\n"
        "            _has_persisted_ck = False\n"
        "            if blocked_until and hasattr(client, \"_effective_cookie_file\"):\n"
        "                try:\n"
        "                    _ckf = client._effective_cookie_file()\n"
        "                    if _ckf is not None and Path(_ckf).exists() and Path(_ckf).stat().st_size > 10:\n"
        "                        _has_persisted_ck = True\n"
        "                except Exception:\n"
        "                    _has_persisted_ck = False\n"
        "            if blocked_until and not _has_persisted_ck:\n"
    )
    if old_precheck in src:
        src = src.replace(old_precheck, new_precheck, 1)
    elif "_has_persisted_ck" not in src:
        raise RuntimeError("Could not locate get_auth_blocked_until_utc block in miner_service.py")

    # 2) Never wipe freshly hot-injected session cookies right after standby wakeup
    old_clear_1 = (
        "                if hasattr(client, \"_clear_auth_429_block\"):\n"
        "                    client._clear_auth_429_block()\n"
        "                if hasattr(client, \"_clear_session_cookies\"):\n"
        "                    client._clear_session_cookies()\n"
    )
    new_clear_1 = (
        "                if hasattr(client, \"_clear_auth_429_block\"):\n"
        "                    client._clear_auth_429_block()\n"
        "                # P113: preserve freshly injected cookies; authenticate() clears stale ones on HTTP 401\n"
    )
    if old_clear_1 in src:
        src = src.replace(old_clear_1, new_clear_1, 1)

    old_clear_2 = (
        "            if hasattr(client, \"_clear_auth_429_block\"):\n"
        "                client._clear_auth_429_block()\n"
        "            if hasattr(client, \"_clear_session_cookies\"):\n"
        "                client._clear_session_cookies()\n"
    )
    new_clear_2 = (
        "            if hasattr(client, \"_clear_auth_429_block\"):\n"
        "                client._clear_auth_429_block()\n"
        "            # P113: preserve freshly injected cookies; authenticate() clears stale ones on HTTP 401\n"
    )
    if old_clear_2 in src:
        src = src.replace(old_clear_2, new_clear_2, 1)

    if src != orig:
        p.write_text(src, encoding="utf-8")
        py_compile.compile(str(p), doraise=True)
        return True
    py_compile.compile(str(p), doraise=True)
    return False


def write_p113_test(repo_root: Path) -> bool:
    tp = repo_root / "tests" / "test_p113_auth_cookie_wakeup.py"
    code = '''"""P113 behavioral tests: valid persisted cookies bypass stale 429 standby and survive hot wakeup."""
from __future__ import annotations

import json
from pathlib import Path

from worldquant_brain.miner_service import authenticate_with_backoff


def test_p113_valid_persisted_cookie_bypasses_stale_429_block(tmp_path: Path) -> None:
    ck = tmp_path / "brain_session_cookies.json"
    ck.write_text(json.dumps({"cookies": {"t": "valid.jwt.token"}}), encoding="utf-8")

    class _FakeClient:
        is_authenticated = False
        auth_calls = 0

        def _effective_cookie_file(self) -> Path:
            return ck

        def get_auth_blocked_until_utc(self, now_utc=None) -> str:
            return "2099-01-01T00:05:00Z"

        def authenticate(self) -> bool:
            self.auth_calls += 1
            self.is_authenticated = True
            return True

    c = _FakeClient()
    ok = authenticate_with_backoff(c, standby_on_daily_limit=True, max_standby_cycles=1)
    assert ok is True
    assert c.auth_calls == 1


def test_p113_standby_wakeup_does_not_wipe_hot_injected_cookies(tmp_path: Path) -> None:
    ck = tmp_path / "brain_session_cookies.json"

    class _FakeClient:
        is_authenticated = False
        cleared_cookies = False
        cleared_block = False
        blocked = True

        def _effective_cookie_file(self) -> Path:
            return ck

        def get_auth_blocked_until_utc(self, now_utc=None) -> str | None:
            return "2020-01-01T00:00:00Z" if self.blocked else None

        def _clear_auth_429_block(self) -> None:
            self.blocked = False
            self.cleared_block = True

        def _clear_session_cookies(self) -> None:
            self.cleared_cookies = True

        def authenticate(self) -> bool:
            self.is_authenticated = True
            return True

    c = _FakeClient()
    ok = authenticate_with_backoff(c, standby_on_daily_limit=True, sleep_fn=lambda _: None)
    assert ok is True
    assert c.cleared_block is True
    assert c.cleared_cookies is False
'''
    if not tp.exists() or tp.read_text(encoding="utf-8") != code:
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_text(code, encoding="utf-8")
        py_compile.compile(str(tp), doraise=True)
        return True
    return False


def main(repo_root: Path = ROOT) -> int:
    changed_ms = patch_miner_service(repo_root)
    changed_t = write_p113_test(repo_root)
    print(f"P113_APPLIED miner_service={changed_ms} test={changed_t}")
    return 0


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    raise SystemExit(main(target))
