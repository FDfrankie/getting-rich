"""Offline unit tests for scripts/brain_cookie_login.py (Mode A cookie & Mode B interactive persona)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.brain_cookie_login import (
    main,
    normalize_cookie_token,
    run_cookie_mode,
    run_interactive_persona_mode,
)


def test_normalize_cookie_token_variants() -> None:
    assert normalize_cookie_token("abc123token") == "abc123token"
    assert normalize_cookie_token("  t=abc123token  ") == "abc123token"
    assert normalize_cookie_token('"T=quoted_tok"') == "quoted_tok"
    assert normalize_cookie_token("foo=bar; t=mid_tok; Path=/") == "mid_tok"
    with pytest.raises(ValueError):
        normalize_cookie_token("   ")


def test_mode_a_cookie_saves_clears_lock_and_verifies_get_only(tmp_path: Path, monkeypatch) -> None:
    cookie_path = tmp_path / "brain_session_cookies.json"
    auth_path = tmp_path / "brain_auth_state.json"
    auth_lock = tmp_path / "brain_auth_state.json.lock"
    auth_path.write_text('{"biometrics_required": true}', encoding="utf-8")
    auth_lock.write_text("1", encoding="utf-8")

    monkeypatch.setenv("BRAIN_SESSION_COOKIES_PATH", str(cookie_path))
    monkeypatch.setenv("BRAIN_AUTH_STATE_PATH", str(auth_path))

    get_calls: list[tuple[str, dict | None]] = []
    post_calls: list[str] = []

    class _FakeSession:
        def get(self, url, headers=None, timeout=15.0):
            get_calls.append((url, headers))
            return SimpleNamespace(status_code=200, json=lambda: {"id": "FJ10089"})

        def post(self, url, **kwargs):
            post_calls.append(url)
            raise AssertionError("Mode A must NEVER call POST /authentication")

    rc = run_cookie_mode("t=my_verified_jwt_123", verify=True, session=_FakeSession())
    assert rc == 0
    assert len(post_calls) == 0
    assert len(get_calls) == 1
    assert get_calls[0][0].endswith("/users/self")
    assert get_calls[0][1] == {"Cookie": "t=my_verified_jwt_123"}

    saved = json.loads(cookie_path.read_text(encoding="utf-8"))
    assert saved["cookies"]["t"] == "my_verified_jwt_123"
    assert "saved_at_utc" in saved
    assert not auth_path.exists()
    assert not auth_lock.exists()

    # Failure HTTP 401 returns non-zero
    class _FailSession:
        def get(self, url, headers=None, timeout=15.0):
            return SimpleNamespace(status_code=401, json=lambda: {})

    assert run_cookie_mode("expired_tok", verify=True, session=_FailSession()) == 1


def test_mode_a_from_clipboard_and_no_verify(tmp_path: Path, monkeypatch) -> None:
    cookie_path = tmp_path / "brain_session_cookies.json"
    auth_path = tmp_path / "brain_auth_state.json"
    monkeypatch.setenv("BRAIN_SESSION_COOKIES_PATH", str(cookie_path))
    monkeypatch.setenv("BRAIN_AUTH_STATE_PATH", str(auth_path))

    monkeypatch.setattr(
        "scripts.brain_cookie_login.read_clipboard_text",
        lambda: "  t=clipboard_tok_xyz  ",
    )
    rc = main(["--from-clipboard", "--no-verify"])
    assert rc == 0
    saved = json.loads(cookie_path.read_text(encoding="utf-8"))
    assert saved["cookies"] == {"t": "clipboard_tok_xyz"}


def test_mode_b_interactive_persona_single_session_flow(tmp_path: Path) -> None:
    cookie_path = tmp_path / "brain_session_cookies.json"
    auth_path = tmp_path / "brain_auth_state.json"
    auth_path.write_text('{"biometrics_required": true}', encoding="utf-8")

    opened_urls: list[str] = []
    prompts: list[str] = []

    class _Jar:
        def __init__(self) -> None:
            self._data: dict[str, str] = {}

        def get_dict(self) -> dict[str, str]:
            return dict(self._data)

    class _PersonaSession:
        def __init__(self) -> None:
            self.cookies = _Jar()
            self.posts: list[str] = []
            self.gets: list[str] = []

        def post(self, url: str, **kwargs):
            self.posts.append(url)
            if url.endswith("/authentication"):
                return SimpleNamespace(
                    status_code=401,
                    headers={"Location": "https://api.worldquantbrain.com/authentication/persona?inquiry=inq_test"},
                    cookies={},
                )
            if "persona" in url:
                self.cookies._data["t"] = "persona_completed_jwt"
                return SimpleNamespace(status_code=201, headers={}, cookies={"t": "persona_completed_jwt"})
            raise AssertionError(f"Unexpected POST url: {url}")

        def get(self, url: str, **kwargs):
            self.gets.append(url)
            return SimpleNamespace(status_code=200, json=lambda: {"id": "FJ10089"})

    sess = _PersonaSession()
    rc = run_interactive_persona_mode(
        email="user@example.com",
        password="secret",
        cookie_path=cookie_path,
        auth_state_path=auth_path,
        session=sess,
        open_browser_fn=opened_urls.append,
        input_fn=lambda msg: prompts.append(msg) or "",
    )
    assert rc == 0
    assert opened_urls == ["https://api.worldquantbrain.com/authentication/persona?inquiry=inq_test"]
    assert len(prompts) == 1
    assert sess.posts == [
        "https://api.worldquantbrain.com/authentication",
        "https://api.worldquantbrain.com/authentication/persona?inquiry=inq_test",
    ]
    assert len(sess.gets) == 1 and sess.gets[0].endswith("/users/self")
    assert not auth_path.exists()
    saved = json.loads(cookie_path.read_text(encoding="utf-8"))
    assert saved["cookies"]["t"] == "persona_completed_jwt"
