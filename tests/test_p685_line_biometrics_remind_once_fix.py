"""Unit tests for P685: prevent hourly BIOMETRICS_REQUIRED repeat when failed re-auth bumps last_signin."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from notifications.line_notifier import check_and_remind_brain_biometrics


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def test_p685_failed_hourly_reauth_advancing_last_signin_does_not_retrigger(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("LINE_REMIND_ONCE_PER_EXPIRY", raising=False)
    monkeypatch.setenv("LINE_QUIET_HOURS", "OFF")

    auth_path = tmp_path / "brain_auth_state.json"
    rem_path = tmp_path / "line_biometrics_reminder_state.json"
    t0 = datetime(2027, 1, 1, 2, 14, 0, tzinfo=timezone.utc)
    _write_json(
        auth_path,
        {
            "biometrics_required": True,
            "last_signin_utc": t0.isoformat(),
            "last_signin_epoch": t0.timestamp(),
        },
    )

    sent: list[str] = []

    def fake_sender(msg: str) -> dict:
        sent.append(msg)
        return {"ok": True, "status_code": 200, "skipped": False}

    r0 = check_and_remind_brain_biometrics(
        auth_state_path=auth_path, reminder_state_path=rem_path, now_utc=t0, sender=fake_sender
    )
    assert r0["sent"] is True
    assert r0["trigger_reason"] == "BIOMETRICS_REQUIRED"

    for hrs in (1, 2, 3, 4, 8):
        t_retry = t0 + timedelta(hours=hrs)
        _write_json(
            auth_path,
            {
                "biometrics_required": True,
                "last_signin_utc": t_retry.isoformat(),
                "last_signin_epoch": t_retry.timestamp(),
                "biometrics_set_at_utc": t_retry.isoformat(),
            },
        )
        r = check_and_remind_brain_biometrics(
            auth_state_path=auth_path,
            reminder_state_path=rem_path,
            now_utc=t_retry + timedelta(minutes=1),
            sender=fake_sender,
        )
        assert r["sent"] is False
        assert r["reason"] == "ALREADY_REMINDED_ONCE"

    assert len(sent) == 1


def test_p685_real_relogin_clears_lock_and_future_expiry_reminds_once(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("LINE_REMIND_ONCE_PER_EXPIRY", raising=False)
    monkeypatch.setenv("LINE_QUIET_HOURS", "OFF")

    auth_path = tmp_path / "brain_auth_state.json"
    rem_path = tmp_path / "line_biometrics_reminder_state.json"
    t0 = datetime(2027, 1, 1, 2, 0, 0, tzinfo=timezone.utc)
    _write_json(auth_path, {"biometrics_required": True, "last_signin_utc": t0.isoformat()})

    sent: list[str] = []

    def fake_sender(msg: str) -> dict:
        sent.append(msg)
        return {"ok": True, "status_code": 200, "skipped": False}

    r0 = check_and_remind_brain_biometrics(
        auth_state_path=auth_path, reminder_state_path=rem_path, now_utc=t0, sender=fake_sender
    )
    assert r0["sent"] is True
    assert len(sent) == 1

    t_login = t0 + timedelta(hours=3)
    _write_json(auth_path, {"biometrics_required": False, "last_signin_utc": t_login.isoformat()})
    r_ok = check_and_remind_brain_biometrics(
        auth_state_path=auth_path,
        reminder_state_path=rem_path,
        now_utc=t_login + timedelta(minutes=5),
        sender=fake_sender,
    )
    assert r_ok["sent"] is False
    assert r_ok["reason"] == "NOT_DUE_YET"

    t_exp2 = t_login + timedelta(hours=4)
    _write_json(auth_path, {"biometrics_required": True, "last_signin_utc": t_exp2.isoformat()})
    r2 = check_and_remind_brain_biometrics(
        auth_state_path=auth_path, reminder_state_path=rem_path, now_utc=t_exp2, sender=fake_sender
    )
    assert r2["sent"] is True
    assert r2["trigger_reason"] == "BIOMETRICS_REQUIRED"
    assert len(sent) == 2

    t_retry2 = t_exp2 + timedelta(hours=1)
    _write_json(auth_path, {"biometrics_required": True, "last_signin_utc": t_retry2.isoformat()})
    r2_dup = check_and_remind_brain_biometrics(
        auth_state_path=auth_path,
        reminder_state_path=rem_path,
        now_utc=t_retry2 + timedelta(minutes=1),
        sender=fake_sender,
    )
    assert r2_dup["sent"] is False
    assert r2_dup["reason"] == "ALREADY_REMINDED_ONCE"
    assert len(sent) == 2


def test_p685_429_fallback_stays_suppressed_until_healthy(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("LINE_REMIND_ONCE_PER_EXPIRY", raising=False)
    monkeypatch.setenv("LINE_QUIET_HOURS", "OFF")

    auth_path = tmp_path / "brain_auth_state.json"
    rem_path = tmp_path / "line_biometrics_reminder_state.json"
    t0 = datetime(2027, 1, 1, 2, 0, 0, tzinfo=timezone.utc)
    _write_json(
        rem_path,
        {
            "last_sent_utc": t0.isoformat(),
            "last_trigger_reason": "BIOMETRICS_REQUIRED_429_FALLBACK",
            "reminded_for_current_expiry": True,
            "monthly_push_counts": {"2027-01": 1},
        },
    )
    _write_json(
        auth_path,
        {"biometrics_required": True, "last_signin_utc": (t0 + timedelta(hours=1)).isoformat()},
    )

    sent: list[str] = []

    def fake_sender(msg: str) -> dict:
        sent.append(msg)
        return {"ok": True, "status_code": 200, "skipped": False}

    r_blocked = check_and_remind_brain_biometrics(
        auth_state_path=auth_path,
        reminder_state_path=rem_path,
        now_utc=t0 + timedelta(hours=1, minutes=5),
        sender=fake_sender,
    )
    assert r_blocked["sent"] is False
    assert r_blocked["reason"] == "ALREADY_REMINDED_ONCE"
    assert len(sent) == 0

    _write_json(auth_path, {"biometrics_required": False})
    r_healthy = check_and_remind_brain_biometrics(
        auth_state_path=auth_path,
        reminder_state_path=rem_path,
        now_utc=t0 + timedelta(hours=2),
        sender=fake_sender,
    )
    assert r_healthy["sent"] is False
    assert r_healthy["reason"] == "NOT_DUE_YET"
    saved = json.loads(rem_path.read_text(encoding="utf-8"))
    assert saved["reminded_for_current_expiry"] is False
