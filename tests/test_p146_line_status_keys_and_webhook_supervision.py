"""P146 tests: LINE report keys match real status JSON schemas, ack clears real watchdog state, epoch anchor, webhook supervision."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from notifications import line_bot_handler as lbh
from notifications.line_notifier import check_and_remind_brain_biometrics

ROOT = Path(__file__).resolve().parents[1]


def _seed(root: Path) -> None:
    dp = root / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    (dp / "brain_pending_status.json").write_text(
        json.dumps(
            {
                "pending_count": 2369,
                "consultant_reserve_count": 402,
                "candidate_pool_counts": {"SUBMITTED": 17},
                "miner_stats": {"completed": 36, "accepted": 4},
            }
        ),
        encoding="utf-8",
    )
    (dp / "crypto_pnl_status.json").write_text(
        json.dumps(
            {
                "trading_mode": "BINANCE_TESTNET",
                "exchange": {"total_equity_usdt": 4877.47, "unrealized_pnl_usdt": 1.5, "session_pnl_usdt": -0.17},
                "sqlite": {"realized_pnl_usdt": -982.5},
            }
        ),
        encoding="utf-8",
    )


def test_status_and_profit_reports_read_real_schema_keys(tmp_path: Path, monkeypatch) -> None:
    _seed(tmp_path)
    monkeypatch.setattr(lbh, "_is_brain_miner_running", lambda: True)
    sdir = tmp_path / "state"
    sdir.mkdir()
    (sdir / "brain_auth_state.json").write_text(
        json.dumps({"biometrics_required": True, "auth_429_blocked_until_utc": "2026-12-11T00:05:00Z"}),
        encoding="utf-8",
    )
    monkeypatch.setenv("QUANT_AUTH_STATE_PATH", str(sdir / "brain_auth_state.json"))
    status = lbh._build_status_report(tmp_path, sdir)
    assert "4877.47" in status and "2369 / 17" in status and "BINANCE_TESTNET" in status and "需要驗證" in status
    assert "?" not in status.split("Crypto 權益：")[1]
    profit = lbh._build_profit_report(tmp_path)
    assert "402" in profit and "4877.47" in profit and "-982.5" in profit


def test_ack_clears_real_watchdog_state_file(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("LINE_USER_ID", raising=False)
    wd = tmp_path / "watchdog_restart_state.json"
    wd.write_text(
        json.dumps({"crash_loop_count": 3, "backoff_until_utc": "2099-01-01T00:00:00Z", "restart_timestamps_utc": ["x"]}),
        encoding="utf-8",
    )
    out = lbh.handle_line_text_command("告警已讀", state_dir=tmp_path, root=tmp_path, replier=lambda *_a, **_k: {}, pusher=lambda *_a, **_k: {})
    assert out["action"] == "ACK"
    st = json.loads(wd.read_text(encoding="utf-8"))
    assert st["crash_loop_count"] == 0 and st["backoff_until_utc"] is None and st["restart_timestamps_utc"] == []


def test_restart_skips_spawning_duplicate_when_miner_already_running(monkeypatch) -> None:
    monkeypatch.setattr(lbh, "_is_brain_miner_running", lambda: True)
    calls: list[list[str]] = []
    monkeypatch.setattr(lbh.subprocess, "run", lambda *a, **k: calls.append(list(a[0])))
    monkeypatch.setattr(lbh.os, "name", "nt")
    assert lbh.restart_brain_miner_runner() is True
    assert calls == []


def test_proactive_reminder_uses_real_last_signin_epoch_anchor(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LINE_QUIET_HOURS", "OFF")
    monkeypatch.setenv("LINE_PROACTIVE_4H_REMINDER", "true")
    monkeypatch.setenv("LINE_REMINDER_INTERVAL_MINUTES", "230")
    t0 = datetime(2026, 12, 10, 2, 0, tzinfo=timezone.utc)
    auth_p = tmp_path / "brain_auth_state.json"
    auth_p.write_text(json.dumps({"biometrics_required": False, "last_signin_epoch": t0.timestamp()}), encoding="utf-8")
    rem_p = tmp_path / "rem.json"
    sent: list[str] = []
    r_early = check_and_remind_brain_biometrics(
        auth_state_path=auth_p, reminder_state_path=rem_p, now_utc=t0 + timedelta(minutes=100),
        sender=lambda m: sent.append(m) or {"ok": True},
    )
    assert r_early["sent"] is False
    r_due = check_and_remind_brain_biometrics(
        auth_state_path=auth_p, reminder_state_path=rem_p, now_utc=t0 + timedelta(minutes=235),
        sender=lambda m: sent.append(m) or {"ok": True},
    )
    assert r_due["sent"] is True and r_due["trigger_reason"] == "PROACTIVE_4H_TTL_PRE_EXPIRY"


def test_watchdog_supervises_line_webhook_server_single_instance() -> None:
    wd = (ROOT / "scripts" / "watchdog_check.ps1").read_text(encoding="utf-8")
    assert "line_webhook_server.py" in wd
    assert "STARTED line_webhook_server.py" in wd
    assert "DEDUP line_webhook_server.py" in wd


def test_webhook_server_binds_exclusively_to_prevent_duplicate_listeners() -> None:
    from scripts.line_webhook_server import ExclusiveThreadingHTTPServer

    assert ExclusiveThreadingHTTPServer.allow_reuse_address is False

