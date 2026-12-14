"""Unit tests for P276: 4-hour (240m) LINE BRAIN biometrics reminder defaults."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from notifications.line_notifier import check_and_remind_brain_biometrics


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def test_p276_biometrics_required_waits_full_4h_not_2h(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("LINE_BIOMETRICS_COOLDOWN_MINUTES", raising=False)
    monkeypatch.delenv("LINE_REMINDER_INTERVAL_MINUTES", raising=False)
    monkeypatch.setenv("LINE_QUIET_HOURS", "OFF")
    monkeypatch.setenv("LINE_REMIND_ONCE_PER_EXPIRY", "false")

    auth_path = tmp_path / "brain_auth_state.json"
    rem_path = tmp_path / "line_biometrics_reminder_state.json"
    _write_json(auth_path, {"biometrics_required": True})

    sent_msgs: list[str] = []

    def fake_sender(msg: str) -> dict:
        sent_msgs.append(msg)
        return {"ok": True, "status_code": 200, "skipped": False}

    t0 = datetime(2026, 12, 14, 2, 0, 0, tzinfo=timezone.utc)
    r0 = check_and_remind_brain_biometrics(
        auth_state_path=auth_path,
        reminder_state_path=rem_path,
        now_utc=t0,
        sender=fake_sender,
    )
    assert r0["sent"] is True
    assert r0["trigger_reason"] == "BIOMETRICS_REQUIRED"

    r_2h = check_and_remind_brain_biometrics(
        auth_state_path=auth_path,
        reminder_state_path=rem_path,
        now_utc=t0 + timedelta(minutes=120),
        sender=fake_sender,
    )
    assert r_2h["sent"] is False
    assert r_2h["reason"] == "NOT_DUE_YET"

    r_239m = check_and_remind_brain_biometrics(
        auth_state_path=auth_path,
        reminder_state_path=rem_path,
        now_utc=t0 + timedelta(minutes=239),
        sender=fake_sender,
    )
    assert r_239m["sent"] is False
    assert r_239m["reason"] == "NOT_DUE_YET"

    r_4h = check_and_remind_brain_biometrics(
        auth_state_path=auth_path,
        reminder_state_path=rem_path,
        now_utc=t0 + timedelta(minutes=240),
        sender=fake_sender,
    )
    assert r_4h["sent"] is True
    assert r_4h["trigger_reason"] == "BIOMETRICS_REQUIRED"
    assert len(sent_msgs) == 2


def test_p276_proactive_reminder_defaults_to_4h(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("LINE_BIOMETRICS_COOLDOWN_MINUTES", raising=False)
    monkeypatch.delenv("LINE_REMINDER_INTERVAL_MINUTES", raising=False)
    monkeypatch.setenv("LINE_PROACTIVE_4H_REMINDER", "true")
    monkeypatch.setenv("LINE_QUIET_HOURS", "OFF")

    t_signin = datetime(2026, 12, 14, 1, 0, 0, tzinfo=timezone.utc)
    auth_path = tmp_path / "brain_auth_state.json"
    rem_path = tmp_path / "line_biometrics_reminder_state.json"
    _write_json(auth_path, {"biometrics_required": False, "last_signin_utc": t_signin.isoformat()})

    sent_msgs: list[str] = []

    def fake_sender(msg: str) -> dict:
        sent_msgs.append(msg)
        return {"ok": True, "status_code": 200, "skipped": False}

    r_230 = check_and_remind_brain_biometrics(
        auth_state_path=auth_path,
        reminder_state_path=rem_path,
        now_utc=t_signin + timedelta(minutes=230),
        sender=fake_sender,
    )
    assert r_230["sent"] is False
    assert r_230["reason"] == "NOT_DUE_YET"

    r_240 = check_and_remind_brain_biometrics(
        auth_state_path=auth_path,
        reminder_state_path=rem_path,
        now_utc=t_signin + timedelta(minutes=240),
        sender=fake_sender,
    )
    assert r_240["sent"] is True
    assert r_240["trigger_reason"] == "PROACTIVE_4H_TTL_PRE_EXPIRY"
    assert len(sent_msgs) == 1


def test_p276_respects_explicit_env_override_and_quiet_hours(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LINE_BIOMETRICS_COOLDOWN_MINUTES", "60")
    monkeypatch.setenv("LINE_QUIET_HOURS", "01:00-08:00")
    monkeypatch.setenv("LINE_REMIND_ONCE_PER_EXPIRY", "false")

    auth_path = tmp_path / "brain_auth_state.json"
    rem_path = tmp_path / "line_biometrics_reminder_state.json"
    _write_json(auth_path, {"biometrics_required": True})

    sent_msgs: list[str] = []

    def fake_sender(msg: str) -> dict:
        sent_msgs.append(msg)
        return {"ok": True, "status_code": 200, "skipped": False}

    t_quiet = datetime(2026, 12, 13, 18, 30, 0, tzinfo=timezone.utc)
    r_quiet = check_and_remind_brain_biometrics(
        auth_state_path=auth_path,
        reminder_state_path=rem_path,
        now_utc=t_quiet,
        sender=fake_sender,
    )
    assert r_quiet["sent"] is False
    assert r_quiet["reason"] == "QUIET_HOURS_ACTIVE"

    t_day = datetime(2026, 12, 14, 2, 0, 0, tzinfo=timezone.utc)
    assert check_and_remind_brain_biometrics(
        auth_state_path=auth_path,
        reminder_state_path=rem_path,
        now_utc=t_day,
        sender=fake_sender,
    )["sent"] is True
    assert check_and_remind_brain_biometrics(
        auth_state_path=auth_path,
        reminder_state_path=rem_path,
        now_utc=t_day + timedelta(minutes=60),
        sender=fake_sender,
    )["sent"] is True
    assert len(sent_msgs) == 2
