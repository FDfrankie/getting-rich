"""P113 behavioral tests: valid persisted cookies bypass stale 429 standby and survive hot wakeup."""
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
