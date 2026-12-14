"""Unit tests for P277: Remind ONCE per BRAIN expiry (no repeated nagging until re-login)."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from notifications.line_notifier import check_and_remind_brain_biometrics


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def test_p277_biometrics_required_reminds_only_once_forever_until_relogin(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("LINE_REMIND_ONCE_PER_EXPIRY", raising=False)
    monkeypatch.setenv("LINE_QUIET_HOURS", "OFF")

    auth_path = tmp_path / "brain_auth_state.json"
    rem_path = tmp_path / "line_biometrics_reminder_state.json"
    _write_json(auth_path, {"biometrics_required": True})

    sent: list[str] = []

    def fake_sender(msg: str) -> dict:
        sent.append(msg)
        return {"ok": True, "status_code": 200, "skipped": False}

    t0 = datetime(2026, 12, 14, 2, 0, 0, tzinfo=timezone.utc)
    r0 = check_and_remind_brain_biometrics(
        auth_state_path=auth_path, reminder_state_path=rem_path, now_utc=t0, sender=fake_sender
    )
    assert r0["sent"] is True
    assert r0["trigger_reason"] == "BIOMETRICS_REQUIRED"

    for hrs in (2, 4, 8, 24):
        r = check_and_remind_brain_biometrics(
            auth_state_path=auth_path,
            reminder_state_path=rem_path,
            now_utc=t0 + timedelta(hours=hrs),
            sender=fake_sender,
        )
        assert r["sent"] is False
        assert r["reason"] == "ALREADY_REMINDED_ONCE"
    assert len(sent) == 1

    t_login = t0 + timedelta(hours=25)
    _write_json(auth_path, {"biometrics_required": False, "last_signin_utc": t_login.isoformat()})
    r_fresh = check_and_remind_brain_biometrics(
        auth_state_path=auth_path,
        reminder_state_path=rem_path,
        now_utc=t_login + timedelta(minutes=30),
        sender=fake_sender,
    )
    assert r_fresh["sent"] is False
    assert r_fresh["reason"] == "NOT_DUE_YET"

    _write_json(auth_path, {"biometrics_required": True, "last_signin_utc": t_login.isoformat()})
    r_next = check_and_remind_brain_biometrics(
        auth_state_path=auth_path,
        reminder_state_path=rem_path,
        now_utc=t_login + timedelta(hours=4),
        sender=fake_sender,
    )
    assert r_next["sent"] is True
    assert r_next["trigger_reason"] == "BIOMETRICS_REQUIRED"
    assert len(sent) == 2

    r_next_dup = check_and_remind_brain_biometrics(
        auth_state_path=auth_path,
        reminder_state_path=rem_path,
        now_utc=t_login + timedelta(hours=10),
        sender=fake_sender,
    )
    assert r_next_dup["sent"] is False
    assert r_next_dup["reason"] == "ALREADY_REMINDED_ONCE"
    assert len(sent) == 2


def test_p277_proactive_4h_then_biometrics_does_not_double_remind(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("LINE_REMIND_ONCE_PER_EXPIRY", raising=False)
    monkeypatch.setenv("LINE_PROACTIVE_4H_REMINDER", "true")
    monkeypatch.setenv("LINE_QUIET_HOURS", "OFF")

    t_signin = datetime(2026, 12, 14, 1, 0, 0, tzinfo=timezone.utc)
    auth_path = tmp_path / "brain_auth_state.json"
    rem_path = tmp_path / "line_biometrics_reminder_state.json"
    _write_json(auth_path, {"biometrics_required": False, "last_signin_utc": t_signin.isoformat()})

    sent: list[str] = []

    def fake_sender(msg: str) -> dict:
        sent.append(msg)
        return {"ok": True, "status_code": 200, "skipped": False}

    r1 = check_and_remind_brain_biometrics(
        auth_state_path=auth_path,
        reminder_state_path=rem_path,
        now_utc=t_signin + timedelta(hours=4),
        sender=fake_sender,
    )
    assert r1["sent"] is True
    assert r1["trigger_reason"] == "PROACTIVE_4H_TTL_PRE_EXPIRY"

    _write_json(
        auth_path,
        {
            "biometrics_required": True,
            "last_signin_utc": t_signin.isoformat(),
            "updated_at_utc": (t_signin + timedelta(hours=4, minutes=15)).isoformat(),
        },
    )
    r2 = check_and_remind_brain_biometrics(
        auth_state_path=auth_path,
        reminder_state_path=rem_path,
        now_utc=t_signin + timedelta(hours=4, minutes=20),
        sender=fake_sender,
    )
    assert r2["sent"] is False
    assert r2["reason"] == "ALREADY_REMINDED_ONCE"
    assert len(sent) == 1


def test_p277_legacy_state_file_without_flag_does_not_fire_duplicate(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("LINE_REMIND_ONCE_PER_EXPIRY", raising=False)
    monkeypatch.setenv("LINE_QUIET_HOURS", "OFF")

    t_prev = datetime(2026, 12, 14, 2, 0, 0, tzinfo=timezone.utc)
    auth_path = tmp_path / "brain_auth_state.json"
    rem_path = tmp_path / "line_biometrics_reminder_state.json"
    _write_json(auth_path, {"biometrics_required": True})
    _write_json(
        rem_path,
        {
            "last_sent_utc": t_prev.isoformat(),
            "last_trigger_reason": "BIOMETRICS_REQUIRED",
            "monthly_push_counts": {"2026-12": 5},
        },
    )

    sent: list[str] = []

    def fake_sender(msg: str) -> dict:
        sent.append(msg)
        return {"ok": True, "status_code": 200, "skipped": False}

    r = check_and_remind_brain_biometrics(
        auth_state_path=auth_path,
        reminder_state_path=rem_path,
        now_utc=t_prev + timedelta(hours=6),
        sender=fake_sender,
    )
    assert r["sent"] is False
    assert r["reason"] == "ALREADY_REMINDED_ONCE"
    assert len(sent) == 0


def test_p277_force_still_bypasses_and_opt_out_env_works(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LINE_QUIET_HOURS", "OFF")
    auth_path = tmp_path / "brain_auth_state.json"
    rem_path = tmp_path / "line_biometrics_reminder_state.json"
    _write_json(auth_path, {"biometrics_required": True})

    sent: list[str] = []

    def fake_sender(msg: str) -> dict:
        sent.append(msg)
        return {"ok": True, "status_code": 200, "skipped": False}

    t0 = datetime(2026, 12, 14, 2, 0, 0, tzinfo=timezone.utc)
    assert check_and_remind_brain_biometrics(
        auth_state_path=auth_path, reminder_state_path=rem_path, now_utc=t0, sender=fake_sender
    )["sent"] is True

    assert check_and_remind_brain_biometrics(
        auth_state_path=auth_path,
        reminder_state_path=rem_path,
        now_utc=t0 + timedelta(minutes=10),
        force=True,
        sender=fake_sender,
    )["sent"] is True

    monkeypatch.setenv("LINE_REMIND_ONCE_PER_EXPIRY", "false")
    assert check_and_remind_brain_biometrics(
        auth_state_path=auth_path,
        reminder_state_path=rem_path,
        now_utc=t0 + timedelta(minutes=255),
        sender=fake_sender,
    )["sent"] is True
    assert len(sent) == 3
