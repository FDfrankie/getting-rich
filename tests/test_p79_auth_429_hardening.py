"""P79 Auth 429 Hardening tests (100% mocked HTTP, ZERO live /authentication calls)."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest


class _MockResponse:
    def __init__(self, status_code: int, payload: object = None, text: str = "", headers: dict[str, str] | None = None):
        self.status_code = status_code
        self._payload = payload
        self.text = text if text else (json.dumps(payload) if payload is not None else "")
        self.headers = headers or {"Content-Type": "application/json"}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}: {self.text}")


class _MockCookieJar(dict):
    def get_dict(self):
        return dict(self)


class _MockSession:
    def __init__(self, *, users_self_status: int = 401, post_status: int = 201, post_text: str = "", login_cookie: dict[str, str] | None = None):
        self.cookies = _MockCookieJar()
        self.headers: dict[str, str] = {}
        self.get_calls: list[str] = []
        self.post_calls: list[str] = []
        self.users_self_status = users_self_status
        self.post_status = post_status
        self.post_text = post_text
        self.login_cookie = login_cookie or {"t": "fresh-jwt-token-xyz"}

    def get(self, url: str, **kwargs):
        self.get_calls.append(url)
        if url.endswith("/users/self"):
            return _MockResponse(self.users_self_status, {"id": "FJ10089", "isConsultant": True})
        if url.endswith("/operators"):
            return _MockResponse(200, [{"name": "ts_rank"}, {"name": "group_rank"}])
        if url.endswith("/data-sets"):
            return _MockResponse(200, {"count": 1, "results": [{"id": "model16", "name": "Model16", "category": {"id": "model"}, "valueScore": 5.0, "fieldCount": 12}]})
        return _MockResponse(200, {})

    def post(self, url: str, **kwargs):
        self.post_calls.append(url)
        if self.post_status in (200, 201):
            self.cookies.update(self.login_cookie)
            return _MockResponse(self.post_status, {"user": {"id": "FJ10089"}})
        return _MockResponse(self.post_status, text=self.post_text or json.dumps({"detail": "BIOMETRICS_THROTTLED"}))


def test_persisted_cookie_reuse_skips_post_authentication(tmp_path: Path):
    from worldquant_brain.brain_client import BrainClient

    cookie_file = tmp_path / "brain_session_cookies.json"
    auth_file = tmp_path / "brain_auth_state.json"
    cookie_file.write_text(json.dumps({"saved_at_utc": "2026-12-04T08:00:00Z", "cookies": {"t": "persisted-jwt"}}), encoding="utf-8")

    sess = _MockSession(users_self_status=200)
    client = BrainClient(
        email="user@example.com",
        password="secret",
        session=sess,
        cookie_file=cookie_file,
        auth_state_file=auth_file,
    )
    assert client.authenticate() is True
    assert client.is_authenticated is True
    assert len(sess.get_calls) == 1
    assert sess.get_calls[0].endswith("/users/self")
    assert len(sess.post_calls) == 0


def test_expired_cookie_401_falls_back_to_login_and_persists_new_cookies(tmp_path: Path):
    from worldquant_brain.brain_client import BrainClient

    cookie_file = tmp_path / "brain_session_cookies.json"
    auth_file = tmp_path / "brain_auth_state.json"
    cookie_file.write_text(json.dumps({"saved_at_utc": "2026-12-04T01:00:00Z", "cookies": {"t": "stale-jwt"}}), encoding="utf-8")

    sess = _MockSession(users_self_status=401, post_status=201, login_cookie={"t": "new-jwt-999"})
    client = BrainClient(
        email="user@example.com",
        password="secret",
        session=sess,
        cookie_file=cookie_file,
        auth_state_file=auth_file,
    )
    assert client.authenticate() is True
    assert len(sess.post_calls) == 1
    saved = json.loads(cookie_file.read_text(encoding="utf-8"))
    assert saved["cookies"]["t"] == "new-jwt-999"


def test_http_429_persists_utc_midnight_block_and_blocks_subsequent_calls(tmp_path: Path, monkeypatch):
    from worldquant_brain.brain_client import AuthDailyLimitError, BrainClient

    monkeypatch.setenv("BRAIN_MAX_DAILY_AUTH_ATTEMPTS", "8")
    monkeypatch.setenv("BRAIN_MIN_AUTH_COOLDOWN_SEC", "0")
    cookie_file = tmp_path / "brain_session_cookies.json"
    auth_file = tmp_path / "brain_auth_state.json"

    sess = _MockSession(
        post_status=429,
        post_text='{"detail":"You may have exceeded the number of sign-ins allowed today."}',
    )
    client = BrainClient(
        email="user@example.com",
        password="secret",
        session=sess,
        cookie_file=cookie_file,
        auth_state_file=auth_file,
    )
    with pytest.raises(AuthDailyLimitError) as exc_info:
        client.authenticate()

    assert exc_info.value.blocked_until_utc is not None
    assert exc_info.value.blocked_until_utc.endswith("T00:05:00Z")
    assert len(sess.post_calls) == 1

    st = json.loads(auth_file.read_text(encoding="utf-8"))
    assert st["auth_429_blocked_until_utc"] == exc_info.value.blocked_until_utc

    # Second process/client using same auth_state_file makes 0 POST calls
    sess2 = _MockSession(post_status=201)
    client2 = BrainClient(
        email="user@example.com",
        password="secret",
        session=sess2,
        cookie_file=cookie_file,
        auth_state_file=auth_file,
    )
    with pytest.raises(AuthDailyLimitError):
        client2.authenticate()
    assert len(sess2.post_calls) == 0


def test_daily_auth_cap_and_cooldown_block_retry_storms(tmp_path: Path, monkeypatch):
    from worldquant_brain.brain_client import AuthDailyLimitError, BrainClient

    cookie_file = tmp_path / "brain_session_cookies.json"
    auth_file = tmp_path / "brain_auth_state.json"

    # Cooldown block after 1st failed attempt (e.g. 500 or 401 -> next call within 120s blocked locally)
    monkeypatch.setenv("BRAIN_MAX_DAILY_AUTH_ATTEMPTS", "8")
    monkeypatch.setenv("BRAIN_MIN_AUTH_COOLDOWN_SEC", "120")
    sess = _MockSession(post_status=500, post_text="Temporary error")
    client = BrainClient(
        email="user@example.com",
        password="secret",
        session=sess,
        cookie_file=cookie_file,
        auth_state_file=auth_file,
    )
    with pytest.raises(RuntimeError):
        client.authenticate()
    assert len(sess.post_calls) == 1

    with pytest.raises(AuthDailyLimitError) as cd_exc:
        client.authenticate()
    assert cd_exc.value.reason == "AUTH_COOLDOWN"
    assert len(sess.post_calls) == 1  # No 2nd POST sent

    # Daily cap block: pre-populate today's attempts == cap (2)
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    monkeypatch.setenv("BRAIN_MAX_DAILY_AUTH_ATTEMPTS", "2")
    monkeypatch.setenv("BRAIN_MIN_AUTH_COOLDOWN_SEC", "0")
    auth_file.write_text(
        json.dumps({
            "utc_date": today_str,
            "auth_attempts_today": 2,
            "last_auth_attempt_utc": "2020-01-01T00:00:00Z",
            "auth_429_blocked_until_utc": None,
        }),
        encoding="utf-8",
    )
    with pytest.raises(AuthDailyLimitError) as cap_exc:
        client.authenticate()
    assert cap_exc.value.reason == "LOCAL_DAILY_CAP"
    assert len(sess.post_calls) == 1


def test_headless_miner_standby_and_zero_extra_auth_capability_sync(tmp_path: Path):
    from scripts.headless_brain_miner import authenticate_with_backoff
    from scripts.sync_consultant_platform_metadata import harvest_platform_capabilities
    from worldquant_brain.brain_client import AuthDailyLimitError, BrainClient

    # Simulate pre-blocked until T+3600s, advancing fake clock cleanly through standby cycles
    t_now = [datetime(2026, 12, 4, 23, 0, 0, tzinfo=timezone.utc)]
    sleeps: list[float] = []

    def fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        t_now[0] = t_now[0] + timedelta(seconds=sec)

    class _StandbyClient:
        is_authenticated = False

        def __init__(self):
            self.auth_calls = 0

        def get_auth_blocked_until_utc(self, now_utc=None):
            cur = now_utc or t_now[0]
            target = datetime(2026, 12, 5, 0, 5, 0, tzinfo=timezone.utc)
            return "2026-12-05T00:05:00Z" if cur < target else None

        def authenticate(self):
            self.auth_calls += 1
            if t_now[0] < datetime(2026, 12, 5, 0, 5, 0, tzinfo=timezone.utc):
                raise AuthDailyLimitError("429", blocked_until_utc="2026-12-05T00:05:00Z")
            self.is_authenticated = True
            return True

    sc = _StandbyClient()
    ok = authenticate_with_backoff(
        sc,
        standby_on_daily_limit=True,
        standby_heartbeat_sec=1800.0,
        sleep_fn=fake_sleep,
        now_fn=lambda: t_now[0],
    )
    assert ok is True
    assert sleeps == [1800.0, 1800.0, 300.0]  # 3900s cleanly in 30m heartbeats
    assert sc.auth_calls == 1  # Authenticated once after UTC midnight reset!

    # Now verify harvest_platform_capabilities reuses already-authenticated client with 0 POST /authentication
    cookie_file = tmp_path / "c.json"
    auth_file = tmp_path / "a.json"
    sess = _MockSession(users_self_status=200)
    authed = BrainClient("u", "p", session=sess, cookie_file=cookie_file, auth_state_file=auth_file)
    authed.authenticated = True
    snap = harvest_platform_capabilities(authed)
    assert len(sess.post_calls) == 0
    assert snap["unlocked_operators_count"] == 2
