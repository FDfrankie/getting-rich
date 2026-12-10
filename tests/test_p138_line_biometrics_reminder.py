from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from notifications.line_notifier import (
    check_and_remind_brain_biometrics,
    is_quiet_hours,
    send_line_push_message,
)


def test_send_line_unconfigured_is_safe_noop(monkeypatch) -> None:
    monkeypatch.delenv("LINE_CHANNEL_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("LINE_USER_ID", raising=False)
    res = send_line_push_message("hello")
    assert res["ok"] is False and res["skipped"] is True and res["reason"] == "LINE_NOT_CONFIGURED"


def test_quiet_hours_taipei_midnight_wrap() -> None:
    # 02:30 UTC+8 -> inside 01:00-08:00
    t_quiet = datetime(2026, 12, 10, 18, 30, tzinfo=timezone.utc)
    # 10:30 UTC+8 -> outside 01:00-08:00
    t_awake = datetime(2026, 12, 10, 2, 30, tzinfo=timezone.utc)
    assert is_quiet_hours(t_quiet, "01:00-08:00") is True
    assert is_quiet_hours(t_awake, "01:00-08:00") is False
    assert is_quiet_hours(t_quiet, "OFF") is False


def test_biometrics_required_sends_persona_url_and_respects_cooldown(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LINE_QUIET_HOURS", "OFF")
    monkeypatch.setenv("LINE_BIOMETRICS_COOLDOWN_MINUTES", "120")
    auth_p = tmp_path / "brain_auth_state.json"
    rem_p = tmp_path / "line_rem_state.json"
    auth_p.write_text(
        json.dumps({"biometrics_required": True, "persona_url": "https://withpersona.com/verify?id=abc"}),
        encoding="utf-8",
    )
    sent_msgs: list[str] = []

    def _fake_sender(msg: str):
        sent_msgs.append(msg)
        return {"ok": True, "status_code": 200}

    t0 = datetime(2026, 12, 10, 6, 0, tzinfo=timezone.utc)
    r1 = check_and_remind_brain_biometrics(auth_state_path=auth_p, reminder_state_path=rem_p, now_utc=t0, sender=_fake_sender)
    assert r1["sent"] is True and r1["trigger_reason"] == "BIOMETRICS_REQUIRED"
    assert "https://withpersona.com/verify?id=abc" in sent_msgs[0]

    # 30 min later -> suppressed by 120m cooldown
    r2 = check_and_remind_brain_biometrics(auth_state_path=auth_p, reminder_state_path=rem_p, now_utc=t0 + timedelta(minutes=30), sender=_fake_sender)
    assert r2["sent"] is False and r2["reason"] == "NOT_DUE_YET"

    # 125 min later -> re-reminds
    r3 = check_and_remind_brain_biometrics(auth_state_path=auth_p, reminder_state_path=rem_p, now_utc=t0 + timedelta(minutes=125), sender=_fake_sender)
    assert r3["sent"] is True and r3["used_this_month"] == 2


def test_proactive_4h_reminder_and_monthly_quota_cap(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LINE_QUIET_HOURS", "OFF")
    monkeypatch.setenv("LINE_PROACTIVE_4H_REMINDER", "true")
    monkeypatch.setenv("LINE_REMINDER_INTERVAL_MINUTES", "230")
    monkeypatch.setenv("LINE_MONTHLY_QUOTA_CAP", "2")
    auth_p = tmp_path / "brain_auth_state.json"
    rem_p = tmp_path / "line_rem_state.json"
    t0 = datetime(2026, 12, 10, 2, 0, tzinfo=timezone.utc)
    auth_p.write_text(json.dumps({"biometrics_required": False, "last_signin_utc": t0.isoformat()}), encoding="utf-8")

    calls: list[str] = []

    def _fake_sender(msg: str):
        calls.append(msg)
        return {"ok": True, "status_code": 200}

    # 2h later -> not due
    r_early = check_and_remind_brain_biometrics(auth_state_path=auth_p, reminder_state_path=rem_p, now_utc=t0 + timedelta(minutes=120), sender=_fake_sender)
    assert r_early["sent"] is False

    # 3h55m later -> due!
    r_due = check_and_remind_brain_biometrics(auth_state_path=auth_p, reminder_state_path=rem_p, now_utc=t0 + timedelta(minutes=235), sender=_fake_sender)
    assert r_due["sent"] is True and r_due["trigger_reason"] == "PROACTIVE_4H_TTL_PRE_EXPIRY"

    # Simulate hitting monthly cap of 2
    rem_p.write_text(json.dumps({"monthly_push_counts": {"2026-12": 2}}), encoding="utf-8")
    r_cap = check_and_remind_brain_biometrics(auth_state_path=auth_p, reminder_state_path=rem_p, now_utc=t0 + timedelta(minutes=500), sender=_fake_sender)
    assert r_cap["sent"] is False and r_cap["reason"] == "MONTHLY_QUOTA_CAP_REACHED"
