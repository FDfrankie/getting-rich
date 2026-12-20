from __future__ import annotations

import os

from pathlib import Path


def test_p364_push_health_429_and_unread_notice_inbox(tmp_path: Path) -> None:
    from notifications.line_notifier import (
        _record_line_push_health,
        get_line_push_health_banner,
        pop_pending_line_notices,
        record_pending_line_notice,
    )

    _record_line_push_health(ok=False, status_code=429, error="HTTP 429: monthly limit", state_dir=tmp_path)
    banner = get_line_push_health_banner(tmp_path)
    assert "HTTP 429" in banner

    record_pending_line_notice(tmp_path, "✅ Persona 驗證成功！", category="push_http_429")
    items = pop_pending_line_notices(tmp_path)
    assert len(items) == 1
    assert "Persona 驗證成功" in items[0]["text"]
    assert pop_pending_line_notices(tmp_path) == []


def test_p364_check_results_command_and_45s_hold(tmp_path: Path) -> None:
    from notifications.line_bot_handler import handle_line_text_command
    from notifications.line_notifier import _record_line_push_health, record_pending_line_notice

    _record_line_push_health(ok=False, status_code=429, error="HTTP 429", state_dir=tmp_path)
    record_pending_line_notice(tmp_path, "✅ 補包套用成功：P364", category="push_http_429")
    replied: list[list[str]] = []
    res = handle_line_text_command(
        "查結果",
        user_id=os.getenv("LINE_USER_ID", ""), reply_token="tok_free",
        state_dir=tmp_path,
        replier=lambda tok, msgs: replied.append(list(msgs)),
    )
    assert res["ok"] is True
    assert res["notice_count"] == 1
    assert replied and "補包套用成功" in replied[0][0]
    assert "HTTP 429" in replied[0][0]

    root = Path(__file__).resolve().parents[1]
    ro_src = (root / "notifications" / "line_remote_ops.py").read_text(encoding="utf-8")
    assert "P364_REPLY_HOLD_45S" in ro_src
    bh_src = (root / "notifications" / "line_bot_handler.py").read_text(encoding="utf-8")
    assert "P364_UNREAD_NOTICE_AND_PID_RESTART" in bh_src


def test_no_token_reply_only_mode_and_universal_notice_piggyback(tmp_path: Path, monkeypatch) -> None:
    from notifications.line_bot_handler import handle_line_text_command, poll_and_complete_persona
    from notifications.line_notifier import (
        is_no_token_reply_only,
        pop_pending_line_notices,
        send_line_push_message,
    )

    monkeypatch.setenv("QUANT_LOCAL_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("LINE_NO_TOKEN_REPLY_ONLY", "true")
    monkeypatch.setenv("LINE_CHANNEL_ACCESS_TOKEN", "tok_dummy")
    monkeypatch.setenv("LINE_USER_ID", "U_DUMMY")
    assert is_no_token_reply_only() is True

    push_res = send_line_push_message("✅ Alpha 測試已提交")
    assert push_res["ok"] is False and push_res["skipped"] is True
    assert push_res["reason"] == "NO_TOKEN_REPLY_ONLY"

    replied: list[list[str]] = []
    res_cmd = handle_line_text_command(
        "補包清單",
        user_id=os.getenv("LINE_USER_ID", ""), reply_token="rt_any",
        root=tmp_path,
        state_dir=tmp_path,
        replier=lambda tok, msgs: replied.append(list(msgs)) or {"ok": True},
    )
    assert res_cmd["ok"] is True
    assert len(replied) == 1
    assert len(replied[0]) == 2
    assert "Alpha 測試已提交" in replied[0][1]
    assert pop_pending_line_notices(tmp_path) == []

    class _Resp403:
        status_code = 403

    class _FakeSessFail:
        cookies = {}

        def post(self, url, **kwargs):
            return _Resp403()

    poll_res = poll_and_complete_persona(
        persona_url="https://example.com/persona",
        session=_FakeSessFail(),
        state_dir=tmp_path,
        max_wait_seconds=10,
        poll_interval_seconds=2,
        initial_delay_seconds=0,
        pusher=lambda m: {"ok": False, "status_code": 429},
        restarter=lambda: False,
        sleep_fn=lambda _: None,
    )
    assert poll_res == {"ok": False, "reason": "HTTP_403"}
    replied_ok: list[list[str]] = []
    res_ok = handle_line_text_command(
        "ok",
        user_id=os.getenv("LINE_USER_ID", ""), reply_token="rt_ok",
        root=tmp_path,
        state_dir=tmp_path,
        replier=lambda tok, msgs: replied_ok.append(list(msgs)) or {"ok": True},
    )
    assert res_ok["action"] == "CHECK_RESULTS"
    assert res_ok["notice_count"] == 1
    assert "Persona 驗證失敗" in replied_ok[0][0]


def test_persona_transient_403_recovers_to_201_and_ok_command_claims_pending_url(tmp_path: Path, monkeypatch) -> None:
    from unittest.mock import patch
    from notifications.line_bot_handler import (
        handle_line_text_command,
        poll_and_complete_persona,
        try_claim_pending_persona_from_state,
    )

    class _SeqSess:
        def __init__(self, codes):
            self._codes = list(codes)
            self.cookies = {"t": "fresh_tok_201"}

        def post(self, url, **kwargs):
            code = self._codes.pop(0) if self._codes else 201
            return type("_R", (), {"status_code": code, "headers": {}, "text": "{}"})()

    pushes: list[str] = []
    res_rec = poll_and_complete_persona(
        persona_url="https://api.worldquantbrain.com/authentication/persona?inquiry=inq_pending_ok",
        session=_SeqSess([403, 403, 201]),
        state_dir=tmp_path,
        max_wait_seconds=20,
        poll_interval_seconds=4,
        initial_delay_seconds=0,
        pusher=lambda msg: pushes.append(msg) or {"ok": True},
        restarter=lambda: True,
        sleep_fn=lambda _: None,
    )
    assert res_rec["ok"] is True
    assert "Persona 驗證成功" in pushes[-1]

    (tmp_path / "brain_auth_state.json").write_text(
        '{"biometrics_required": true, "persona_url": "https://api.worldquantbrain.com/authentication/persona?inquiry=inq_claim"}',
        encoding="utf-8",
    )
    claim_ok = try_claim_pending_persona_from_state(
        tmp_path,
        session=_SeqSess([201]),
        restarter=lambda: True,
    )
    assert claim_ok is not None and claim_ok["ok"] is True
    assert "Persona 驗證成功" in claim_ok["message"]

    replied: list[list[str]] = []
    with patch("notifications.line_bot_handler.try_claim_pending_persona_from_state", return_value={"ok": True, "message": "✅ Persona 驗證成功！新 Session 已生效"}):
        res_cmd = handle_line_text_command(
            "ok",
            user_id=os.getenv("LINE_USER_ID", ""), reply_token="rt_claim",
            root=tmp_path,
            state_dir=tmp_path,
            replier=lambda _rt, msgs: replied.append(list(msgs)) or {"ok": True},
        )
    assert res_cmd["ok"] is True
    assert "Persona 驗證成功" in replied[0][0]
