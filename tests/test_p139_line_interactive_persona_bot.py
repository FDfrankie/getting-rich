from __future__ import annotations

import base64
import hashlib
import hmac
import json
from pathlib import Path
from unittest.mock import patch

from notifications.line_bot_handler import (
    handle_line_text_command,
    poll_and_complete_persona,
    process_line_webhook_payload,
    verify_line_signature,
)


def _sign(body: bytes, secret: str) -> str:
    return base64.b64encode(hmac.new(secret.encode("utf-8"), body, hashlib.sha256).digest()).decode("ascii")


def test_webhook_rejects_bad_signature_and_accepts_valid(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LINE_CHANNEL_SECRET", "sec_123")
    monkeypatch.setenv("LINE_USER_ID", "U_OWNER")
    payload = json.dumps({
        "events": [{
            "type": "message",
            "replyToken": "rt_1",
            "source": {"userId": "U_OWNER"},
            "message": {"type": "text", "text": "即時狀態"},
        }]
    }).encode("utf-8")

    code_bad, _ = process_line_webhook_payload(payload, "bad_sig", root=tmp_path, state_dir=tmp_path)
    assert code_bad == 401

    replies: list[list[str]] = []
    code_ok, res = process_line_webhook_payload(
        payload,
        _sign(payload, "sec_123"),
        root=tmp_path,
        state_dir=tmp_path,
        replier=lambda rt, msgs: replies.append(msgs) or {"ok": True},
    )
    assert code_ok == 200 and res["processed"] == 1
    assert "即時系統狀態" in replies[0][0]


def test_unauthorized_line_user_ignored(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("LINE_USER_ID", "U_OWNER")
    out = handle_line_text_command("Persona 驗證", user_id="U_STRANGER", root=tmp_path, state_dir=tmp_path)
    assert out["ignored"] is True and out["reason"] == "UNAUTHORIZED_LINE_USER"


def test_persona_command_and_background_polling_flow(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LINE_USER_ID", "U_OWNER")
    monkeypatch.setenv("BRAIN_EMAIL", "u@example.com")
    monkeypatch.setenv("BRAIN_PASSWORD", "pw")

    class _Resp401:
        status_code = 401
        headers = {"Location": "https://api.worldquantbrain.com/authentication/persona?inquiry=inq_test123"}
        text = ""

    class _Resp201:
        status_code = 201
        headers = {}
        text = "{}"

    class _FakeSession:
        def __init__(self):
            self.cookies = {"t": "fresh_jwt_cookie"}
            self.calls = []

        def post(self, url, **kwargs):
            self.calls.append(url)
            if url.endswith("/authentication"):
                return _Resp401()
            return _Resp201()

    fake_sess = _FakeSession()
    replies: list[list[str]] = []
    pushes: list[str] = []

    with patch("notifications.line_bot_handler.requests.Session", return_value=fake_sess):
        res = handle_line_text_command(
            "Persona 驗證",
            reply_token="rt_p",
            user_id="U_OWNER",
            root=tmp_path,
            state_dir=tmp_path,
            replier=lambda rt, msgs: replies.append(msgs) or {"ok": True},
            pusher=lambda msg: pushes.append(msg) or {"ok": True},
            async_persona=False,
        )
    assert res["action"] == "PERSONA_DISPATCHED"
    assert "inq_test123" in res["persona_url"]
    assert "請稍等" in replies[0][0]
    assert "請於 3 分鐘內完成 Persona 驗證" in pushes[0]

    # Now run poll_and_complete_persona synchronously
    poll_res = poll_and_complete_persona(
        persona_url=res["persona_url"],
        session=fake_sess,
        state_dir=tmp_path,
        max_wait_seconds=10,
        poll_interval_seconds=5,
        initial_delay_seconds=0,
        pusher=lambda msg: pushes.append(msg) or {"ok": True},
        restarter=lambda: True,
        sleep_fn=lambda _: None,
    )
    assert poll_res["ok"] is True
    assert "Persona 驗證成功" in pushes[-1]
    saved_cookies = json.loads((tmp_path / "brain_session_cookies.json").read_text(encoding="utf-8"))
    assert saved_cookies["cookies"]["t"] == "fresh_jwt_cookie"
    auth_st = json.loads((tmp_path / "brain_auth_state.json").read_text(encoding="utf-8"))
    assert auth_st["biometrics_required"] is False
