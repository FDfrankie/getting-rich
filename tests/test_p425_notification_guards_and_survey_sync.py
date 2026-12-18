from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import requests

from notifications.alert_manager import (
    AlertManager,
    AlertSeverity,
    PinnedDNSHTTPAdapter,
    SSRFBlockedError,
    _is_safe_webhook_url,
)
from notifications.line_notifier import (
    check_and_remind_brain_biometrics,
    pop_pending_line_notices,
    record_pending_line_notice,
)


def test_alert_manager_coerces_non_mapping_details() -> None:
    captured = []
    mgr = AlertManager(cooldown_seconds=0.0, sink=captured.append)

    emitted = mgr.emit("risk_halt", "string details", severity=AlertSeverity.CRITICAL, details="raw-error")
    assert emitted is True
    assert captured[-1].details == {"raw": "raw-error"}

    ev = mgr.record_emission("reconcile", "list details", details=["a", "b"])
    assert ev.details == {"raw": ["a", "b"]}

    ev_none = mgr.record_emission("reconcile", "none details", details=None)
    assert ev_none.details == {}

    ev_dict = mgr.record_emission("reconcile", "dict details", details={"k": 1})
    assert ev_dict.details == {"k": 1}


def test_webhook_invalid_port_rejected_without_value_error() -> None:
    assert _is_safe_webhook_url("https://example.com:99999/webhook") is False
    assert _is_safe_webhook_url("https://example.com:abc/webhook") is False

    adapter = PinnedDNSHTTPAdapter()
    req = requests.PreparedRequest()
    req.url = "https://example.com:99999/webhook"
    raised = False
    try:
        adapter.send(req)
    except SSRFBlockedError:
        raised = True
    assert raised is True


def test_line_pending_notice_deduplicates_long_messages(tmp_path: Path) -> None:
    long_msg = "X" * 1500
    record_pending_line_notice(tmp_path, long_msg, category="push_error")
    record_pending_line_notice(tmp_path, long_msg, category="push_error")
    notices = pop_pending_line_notices(tmp_path)
    assert len(notices) == 1
    assert len(notices[0]["text"]) == 1200


def test_line_biometrics_string_false_does_not_suppress_reminder(tmp_path: Path) -> None:
    auth_path = tmp_path / "brain_auth_state.json"
    rem_path = tmp_path / "line_biometrics_reminder_state.json"
    auth_path.write_text('{"biometrics_required": true}\n', encoding="utf-8")
    rem_path.write_text('{"reminded_for_current_expiry": "false"}\n', encoding="utf-8")

    sent_messages = []

    def fake_sender(msg: str) -> dict[str, object]:
        sent_messages.append(msg)
        return {"ok": True}

    res = check_and_remind_brain_biometrics(
        auth_state_path=auth_path,
        reminder_state_path=rem_path,
        now_utc=datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc),
        sender=fake_sender,
    )
    assert res["sent"] is True
    assert res["trigger_reason"] == "BIOMETRICS_REQUIRED"
    assert len(sent_messages) == 1
