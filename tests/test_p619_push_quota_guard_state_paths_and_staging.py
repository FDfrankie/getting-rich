from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from data_persistence.state_paths import resolve_sqlite_path
from notifications.line_notifier import (
    check_and_remind_brain_biometrics,
    pop_pending_line_notices,
    send_line_push_message,
)
from notifications.line_remote_ops import _deliver_reply_first
from notifications.line_v2.biometrics_fsm import run_biometrics_fsm_check
from notifications.line_v2.state_store import LineStateStore
from notifications.line_v2.transport import LineTransportClient, is_push_only_biometrics_reminder


def test_p619_push_only_biometrics_guard_blocks_general_and_queues(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("QUANT_LOCAL_STATE_DIR", str(tmp_path))
    monkeypatch.delenv("LINE_PUSH_ONLY_BIOMETRICS_REMINDER", raising=False)
    monkeypatch.delenv("LINE_NO_TOKEN_REPLY_ONLY", raising=False)
    monkeypatch.setenv("LINE_CHANNEL_ACCESS_TOKEN", "tok_p619")
    monkeypatch.setenv("LINE_USER_ID", "U_P619")

    assert is_push_only_biometrics_reminder() is True
    res = send_line_push_message("General status alert")
    assert res["ok"] is False
    assert res["skipped"] is True
    assert res["reason"] == "PUSH_BLOCKED_NON_BIOMETRICS_QUOTA_GUARD"
    assert res["purpose"] == "general"

    notices = pop_pending_line_notices(tmp_path)
    assert any("General status alert" in x["text"] for x in notices)

    store = LineStateStore(state_dir=tmp_path, repo_root=tmp_path)
    store.record_push_health(ok=False, status_code=429, error="limit")
    client = LineTransportClient(state_store=store)
    res_bio = client.send_push(
        "4h bio reminder",
        channel_access_token="tok_p619",
        user_id="U_P619",
        no_token_reply_only=False,
        purpose="biometrics_4h_reminder",
    )
    assert res_bio["status_code"] == 429
    assert res_bio["reason"] == "LINE_MONTHLY_QUOTA_EXHAUSTED_CACHED"


def test_p619_push_guard_opt_out_and_reply_first_pending_notice(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("QUANT_LOCAL_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("LINE_PUSH_ONLY_BIOMETRICS_REMINDER", "false")
    assert is_push_only_biometrics_reminder() is False

    monkeypatch.setenv("LINE_PUSH_ONLY_BIOMETRICS_REMINDER", "true")
    mode = _deliver_reply_first(
        "Remote op done",
        reply_token="",
        replier=lambda rt, msgs: {"ok": False},
        pusher=lambda msg: {"ok": False, "skipped": True, "reason": "PUSH_BLOCKED_NON_BIOMETRICS_QUOTA_GUARD"},
    )
    assert mode == "pending_notice"
    notices = pop_pending_line_notices(tmp_path)
    assert any("Remote op done" in x["text"] for x in notices)


def test_p619_biometrics_reminder_passes_purpose_kwarg(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("QUANT_LOCAL_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("LINE_QUIET_HOURS", "OFF")
    monkeypatch.setenv("LINE_PUSH_ONLY_BIOMETRICS_REMINDER", "true")
    now = datetime(2027, 1, 1, 12, 0, tzinfo=timezone.utc)
    auth_p = tmp_path / "brain_auth_state.json"
    rem_p = tmp_path / "line_biometrics_reminder_state.json"
    auth_p.write_text(
        '{"biometrics_required": true, "last_signin_utc": "' + (now - timedelta(hours=5)).isoformat() + '"}',
        encoding="utf-8",
    )
    seen: list[tuple[str, str]] = []

    def send_line_push_message(msg: str, **kwargs):
        seen.append((msg, str(kwargs.get("purpose") or "")))
        return {"ok": True, "status_code": 200}

    out = run_biometrics_fsm_check(
        auth_state_path=auth_p,
        reminder_state_path=rem_p,
        now_utc=now,
        sender=send_line_push_message,
    )
    assert out["sent"] is True
    assert seen and seen[0][1] == "biometrics_4h_reminder"

    res_legacy = check_and_remind_brain_biometrics(
        auth_state_path=auth_p,
        reminder_state_path=tmp_path / "rem2.json",
        now_utc=now,
        sender=lambda msg: {"ok": True, "status_code": 200},
    )
    assert res_legacy["sent"] is True


def test_p619_state_paths_ssd_fallback_and_pytest_isolation(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("QUANT_LOCAL_STATE_DIR", raising=False)
    monkeypatch.delenv("STATE_DB_PATH", raising=False)
    fake_legacy = tmp_path / "data_persistence" / "system_state.db"
    fake_legacy.parent.mkdir(parents=True, exist_ok=True)
    fake_legacy.write_bytes(b"")

    in_pytest = resolve_sqlite_path("STATE_DB_PATH", "system_state.db", fake_legacy)
    assert Path(in_pytest) == fake_legacy

    if os.name == "nt" and Path(r"C:\quant_envs\state\system_state.db").is_file():
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
        prod_resolved = resolve_sqlite_path("STATE_DB_PATH", "system_state.db", fake_legacy)
        assert Path(prod_resolved) == Path(r"C:\quant_envs\state\system_state.db")


def test_p619_absorbed_p690_to_p695_modules_importable() -> None:
    import crypto_trading.bitunix_client as bc
    import crypto_trading.chart_patterns as cp
    import crypto_trading.execution_cost_filter as ecf
    import crypto_trading.mtf_structure as mtf
    import crypto_trading.paper_broker as pb
    import crypto_trading.position_lifecycle as pl
    import crypto_trading.settings as cs
    import worldquant_brain.batch_packer as bp
    import worldquant_brain.candidate_utility as cu
    import worldquant_brain.labs_recipe_transpiler as lrt
    import worldquant_brain.submission_ledger as sl
    import worldquant_brain.throughput_and_prescreen as tap

    for mod in (bc, cp, ecf, mtf, pb, pl, cs, bp, cu, lrt, sl, tap):
        assert mod is not None
