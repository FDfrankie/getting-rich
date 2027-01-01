from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import notifications.line_bot_handler as lbh
import notifications.line_notifier as ln
import notifications.line_remote_ops as lro
from notifications.line_v2.biometrics_fsm import run_biometrics_fsm_check
from notifications.line_v2.state_store import LineStateStore
from notifications.line_v2.transport import LineTransportClient, pop_pending_notices


class _FakeHTTPResp:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_p619_non_biometrics_push_blocked_by_default_and_queued_for_free_reply(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("LINE_PUSH_ONLY_BIOMETRICS_REMINDER", raising=False)
    monkeypatch.delenv("LINE_NO_TOKEN_REPLY_ONLY", raising=False)
    monkeypatch.setenv("QUANT_LOCAL_STATE_DIR", str(tmp_path))
    http_calls: list[str] = []

    def _boom_urlopen(req, timeout=None):
        http_calls.append(getattr(req, "full_url", ""))
        return _FakeHTTPResp()

    monkeypatch.setattr(ln.urllib.request, "urlopen", _boom_urlopen)
    res = ln.send_line_push_message(
        "平滑重啟完成測試訊息",
        channel_access_token="tok_test",
        user_id="U123456",
    )
    assert res["ok"] is False
    assert res["skipped"] is True
    assert res["reason"] == "PUSH_BLOCKED_NON_BIOMETRICS_QUOTA_GUARD"
    assert http_calls == []

    notices = pop_pending_notices(tmp_path)
    assert len(notices) == 1
    assert "平滑重啟完成測試訊息" in notices[0]["text"]


def test_p619_line_v2_transport_blocks_non_biometrics_and_allows_4h_reminder(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("LINE_PUSH_ONLY_BIOMETRICS_REMINDER", raising=False)
    monkeypatch.delenv("LINE_NO_TOKEN_REPLY_ONLY", raising=False)
    http_calls: list[str] = []

    def _fake_urlopen(req, timeout=None):
        http_calls.append(getattr(req, "full_url", ""))
        return _FakeHTTPResp()

    client = LineTransportClient(state_store=LineStateStore(state_dir=tmp_path), urlopen_fn=_fake_urlopen)
    blocked = client.send_push(
        "一般狀態推播",
        channel_access_token="tok_test",
        user_id="U123456",
        purpose="remote_ops",
    )
    assert blocked["ok"] is False
    assert blocked["skipped"] is True
    assert blocked["reason"] == "PUSH_BLOCKED_NON_BIOMETRICS_QUOTA_GUARD"
    assert http_calls == []

    allowed = client.send_push(
        "[BRAIN 4h 續期提醒] 驗證即將到期",
        channel_access_token="tok_test",
        user_id="U123456",
        purpose="biometrics_4h_reminder",
    )
    assert allowed["ok"] is True
    assert len(http_calls) == 1
    assert "/v2/bot/message/push" in http_calls[0]


def test_p619_check_and_remind_brain_biometrics_still_uses_push_quota(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("LINE_PUSH_ONLY_BIOMETRICS_REMINDER", raising=False)
    monkeypatch.delenv("LINE_NO_TOKEN_REPLY_ONLY", raising=False)
    monkeypatch.setenv("LINE_QUIET_HOURS", "OFF")
    monkeypatch.setenv("LINE_CHANNEL_ACCESS_TOKEN", "tok_test")
    monkeypatch.setenv("LINE_USER_ID", "U123456")
    monkeypatch.setenv("QUANT_LOCAL_STATE_DIR", str(tmp_path))

    auth_path = tmp_path / "brain_auth_state.json"
    rem_path = tmp_path / "line_biometrics_reminder_state.json"
    t0 = datetime(2027, 1, 1, 6, 0, 0, tzinfo=timezone.utc)
    auth_path.write_text(
        json.dumps({"biometrics_required": False, "last_signin_utc": (t0 - timedelta(hours=5)).isoformat()}),
        encoding="utf-8",
    )

    http_calls: list[str] = []

    def _fake_urlopen(req, timeout=None):
        http_calls.append(getattr(req, "full_url", ""))
        return _FakeHTTPResp()

    monkeypatch.setattr(ln.urllib.request, "urlopen", _fake_urlopen)
    res = ln.check_and_remind_brain_biometrics(
        auth_state_path=auth_path,
        reminder_state_path=rem_path,
        now_utc=t0,
    )
    assert res["sent"] is True
    assert res["trigger_reason"] == "PROACTIVE_4H_TTL_PRE_EXPIRY"
    assert len(http_calls) == 1


def test_p619_v2_biometrics_fsm_with_real_transport_allows_4h_push(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("LINE_PUSH_ONLY_BIOMETRICS_REMINDER", raising=False)
    monkeypatch.delenv("LINE_NO_TOKEN_REPLY_ONLY", raising=False)
    monkeypatch.setenv("LINE_CHANNEL_ACCESS_TOKEN", "tok_test")
    monkeypatch.setenv("LINE_USER_ID", "U123456")
    monkeypatch.setenv("QUANT_LOCAL_STATE_DIR", str(tmp_path))

    auth_path = tmp_path / "brain_auth_state.json"
    rem_path = tmp_path / "line_biometrics_reminder_state.json"
    t0 = datetime(2027, 1, 1, 6, 0, 0, tzinfo=timezone.utc)
    auth_path.write_text(
        json.dumps({"biometrics_required": True, "last_signin_utc": t0.isoformat()}),
        encoding="utf-8",
    )

    http_calls: list[str] = []
    client = LineTransportClient(
        state_store=LineStateStore(state_dir=tmp_path),
        urlopen_fn=lambda req, timeout=None: http_calls.append(getattr(req, "full_url", "")) or _FakeHTTPResp(),
    )
    res = run_biometrics_fsm_check(
        auth_state_path=auth_path,
        reminder_state_path=rem_path,
        now_utc=t0,
        sender=client.send_push,
    )
    assert res["sent"] is True
    assert len(http_calls) == 1


def test_p619_restart_persona_and_remote_ops_never_consume_monthly_quota(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("LINE_PUSH_ONLY_BIOMETRICS_REMINDER", raising=False)
    monkeypatch.delenv("LINE_NO_TOKEN_REPLY_ONLY", raising=False)
    monkeypatch.setenv("LINE_CHANNEL_ACCESS_TOKEN", "tok_test")
    monkeypatch.setenv("LINE_USER_ID", "U123456")
    monkeypatch.setenv("QUANT_LOCAL_STATE_DIR", str(tmp_path))

    http_calls: list[str] = []

    def _guard_urlopen(req, timeout=None):
        url = getattr(req, "full_url", "")
        if "api.line.me/v2/bot/message/push" in url:
            http_calls.append(url)
        return _FakeHTTPResp()

    monkeypatch.setattr(ln.urllib.request, "urlopen", _guard_urlopen)
    monkeypatch.setattr(lbh.urllib.request, "urlopen", _guard_urlopen)

    out_restart = lbh.push_restart_complete_notice(tmp_path, max_checks=1, sleep_fn=lambda _s: None)
    assert out_restart["ok"] is True
    assert out_restart["push"]["skipped"] is True
    assert out_restart["push"]["reason"] == "PUSH_BLOCKED_NON_BIOMETRICS_QUOTA_GUARD"

    mode = lro._deliver_reply_first(
        "遠端任務完成通知",
        reply_token="",
        replier=lambda _rt, _msgs: {"ok": True},
        pusher=ln.send_line_push_message,
    )
    assert mode == "pending_notice"
    assert http_calls == []

    notices = pop_pending_notices(tmp_path)
    joined = "\n".join(str(x.get("text") or "") for x in notices)
    assert "平滑重啟完成" in joined
    assert "遠端任務完成通知" in joined
