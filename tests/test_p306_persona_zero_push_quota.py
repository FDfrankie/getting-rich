#!/usr/bin/env python3
from __future__ import annotations

import os

from pathlib import Path
from types import SimpleNamespace

from notifications import line_bot_handler as lbh


class _FakeSession:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        self.cookies = {"t": "fresh_cookie"}

    def post(self, url: str, timeout: float = 20.0):
        return SimpleNamespace(status_code=self.status_code)


def test_persona_command_uses_free_reply_only_zero_push(tmp_path: Path, monkeypatch) -> None:
    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    replied: list[list[str]] = []
    pushed: list[str] = []

    monkeypatch.setattr(
        lbh,
        "request_brain_persona_challenge",
        lambda state_dir=None: {
            "status": "PERSONA_REQUIRED",
            "persona_url": "https://api.worldquantbrain.com/authentication/persona?inquiry=abc",
            "session": _FakeSession(201),
        },
    )
    res = lbh.handle_line_text_command(
        "Persona 驗證",
        user_id=os.getenv("LINE_USER_ID", ""), reply_token="rt_free_1",
        root=tmp_path,
        state_dir=dp,
        replier=lambda _rt, msgs: replied.append(msgs),
        pusher=lambda msg: pushed.append(msg),
        async_persona=False,
    )
    assert res["ok"] is True
    assert res["action"] == "PERSONA_DISPATCHED"
    assert len(replied) == 1
    assert "inquiry=abc" in replied[0][0]
    assert pushed == []

    replied.clear()
    monkeypatch.setattr(
        lbh,
        "request_brain_persona_challenge",
        lambda state_dir=None: {"status": "ALREADY_AUTHENTICATED", "session": _FakeSession(200)},
    )
    res2 = lbh.handle_line_text_command(
        "Persona 驗證",
        user_id=os.getenv("LINE_USER_ID", ""), reply_token="rt_free_2",
        root=tmp_path,
        state_dir=dp,
        replier=lambda _rt, msgs: replied.append(msgs),
        pusher=lambda msg: pushed.append(msg),
        async_persona=False,
    )
    assert res2["ok"] is True
    assert res2["action"] == "ALREADY_AUTHENTICATED"
    assert len(replied) == 1
    assert pushed == []

    replied.clear()
    monkeypatch.setattr(
        lbh,
        "request_brain_persona_challenge",
        lambda state_dir=None: {"status": "FAILED", "http_status": 500, "error": "boom"},
    )
    res3 = lbh.handle_line_text_command(
        "Persona 驗證",
        user_id=os.getenv("LINE_USER_ID", ""), reply_token="rt_free_3",
        root=tmp_path,
        state_dir=dp,
        replier=lambda _rt, msgs: replied.append(msgs),
        pusher=lambda msg: pushed.append(msg),
        async_persona=False,
    )
    assert res3["ok"] is False
    assert res3["action"] == "PERSONA_FAILED"
    assert len(replied) == 1
    assert pushed == []


def test_poll_and_complete_persona_silent_when_notify_push_false(tmp_path: Path) -> None:
    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    pushed: list[str] = []
    restarted: list[bool] = []

    ok_res = lbh.poll_and_complete_persona(
        persona_url="https://api.worldquantbrain.com/authentication/persona?inquiry=ok",
        session=_FakeSession(201),
        state_dir=dp,
        max_wait_seconds=10,
        poll_interval_seconds=5,
        initial_delay_seconds=0,
        pusher=lambda msg: pushed.append(msg),
        restarter=lambda: restarted.append(True) or True,
        sleep_fn=lambda _s: None,
        notify_push=False,
    )
    assert ok_res["ok"] is True
    assert restarted == [True]
    assert pushed == []

    timeout_res = lbh.poll_and_complete_persona(
        persona_url="https://api.worldquantbrain.com/authentication/persona?inquiry=to",
        session=_FakeSession(401),
        state_dir=dp,
        max_wait_seconds=5,
        poll_interval_seconds=5,
        initial_delay_seconds=0,
        pusher=lambda msg: pushed.append(msg),
        restarter=lambda: True,
        sleep_fn=lambda _s: None,
        notify_push=False,
    )
    assert timeout_res["ok"] is False
    assert timeout_res["reason"] == "TIMEOUT"
    assert pushed == []
