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
    assert "4877.47" in status and "2369" in status and "已交 17" in status and "BINANCE_TESTNET" in status and "需要驗證" in status
    assert "?" not in status.split("Crypto 權益：")[1]
    profit = lbh._build_profit_report(tmp_path)
    assert "BRAIN Pending" in profit and "4877.47" in profit and "-982.5" in profit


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


def test_tunnel_runner_extracts_url_and_syncs_line_endpoint() -> None:
    from scripts.line_ops_cli import extract_trycloudflare_url, sync_line_webhook_endpoint

    sample = "2026-12-10T15:40:00Z INF |  https://quant-ops-demo.trycloudflare.com  |"
    origin = extract_trycloudflare_url(sample)
    assert origin == "https://quant-ops-demo.trycloudflare.com"

    calls: list[tuple[str, str, dict | None]] = []

    def _fake_api(url: str, token: str, *, method: str = "GET", payload: dict | None = None) -> dict:
        calls.append((method, url, payload))
        if method == "PUT":
            return {}
        if method == "POST":
            return {"success": True, "statusCode": 200}
        return {"endpoint": f"{origin}/line/webhook", "active": True}

    res = sync_line_webhook_endpoint(f"{origin}/line/webhook", "tok", retries=1, retry_delay=0.0, api_fn=_fake_api)
    assert res["ok"] is True
    assert res["verified"] is True
    assert res["webhook_active"] is True
    assert [c[0] for c in calls] == ["PUT", "POST", "GET"]


def test_watchdog_supervises_line_tunnel_runner_single_instance() -> None:
    wd = (ROOT / "scripts" / "watchdog_check.ps1").read_text(encoding="utf-8")
    assert "line_ops_cli.py" in wd
    assert "STARTED line_ops_cli.py tunnel" in wd
    assert "DEDUP line_ops_cli.py tunnel" in wd


def test_status_formats_epoch_and_profit_reads_real_exchange_fields(tmp_path: Path, monkeypatch) -> None:
    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    (dp / "brain_pending_status.json").write_text(
        json.dumps(
            {
                "pending_count": 100,
                "consultant_reserve_count": 50,
                "candidate_pool_counts": {"SUBMITTED": 5},
                "miner_stats": {
                    "batches": 3,
                    "mined": 30,
                    "completed": 28,
                    "seeds_promoted": 4,
                    "accepted": 2,
                    "failed": 2,
                },
                "pyramid_coverage": {
                    "filled_pyramids": 12,
                    "total_blueprint_pyramids": 45,
                },
            }
        ),
        encoding="utf-8",
    )
    (dp / "crypto_bot_heartbeat.json").write_text(
        json.dumps({"cycle": 42, "pnl_usdt": 12.5}),
        encoding="utf-8",
    )
    (dp / "crypto_pnl_status.json").write_text(
        json.dumps(
            {
                "trading_mode": "BINANCE_TESTNET",
                "crypto_bot_running": True,
                "exchange": {
                    "total_equity_usdt": 4874.91,
                    "free_balance_usdt": 4756.63,
                    "unrealized_pnl_usdt": -2.4,
                    "open_positions": [
                        {"symbol": "BNB/USDT", "size": 1.0, "mark_price": 500.0},
                        {"symbol": "ARB/USDT", "size": 100.0, "mark_price": 1.0},
                    ],
                },
                "sqlite": {"realized_pnl_usdt": -1102.19, "win_rate_pct": 29.89, "total_closes": 87},
            }
        ),
        encoding="utf-8",
    )
    sdir = tmp_path / "state"
    sdir.mkdir()
    (sdir / "brain_auth_state.json").write_text(
        json.dumps({"biometrics_required": True, "last_signin_epoch": 1796913683.0}),
        encoding="utf-8",
    )
    (sdir / "line_tunnel_state.json").write_text(json.dumps({"verified": True}), encoding="utf-8")
    monkeypatch.setattr(lbh, "_is_brain_miner_running", lambda: True)
    monkeypatch.setenv("QUANT_AUTH_STATE_PATH", str(sdir / "brain_auth_state.json"))

    st = lbh._build_status_report(tmp_path, sdir)
    assert "上次登入：未知" not in st
    assert "已同步" in st
    assert "運行中" in st
    prof = lbh._build_profit_report(tmp_path)
    assert "4756.63" in prof and "持倉 2 筆" in prof and "29.89%" in prof
    assert "?" not in prof


def test_persona_respects_429_cooldown_and_unknown_text_replies(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LINE_USER_ID", "U_OWNER")
    future_iso = (datetime.now(timezone.utc) + timedelta(hours=2)).isoformat()
    (tmp_path / "brain_auth_state.json").write_text(
        json.dumps({"auth_429_blocked_until_utc": future_iso}),
        encoding="utf-8",
    )
    replies: list[list[str]] = []
    out_cd = lbh.handle_line_text_command(
        "Persona 驗證",
        reply_token="rt_cd",
        user_id="U_OWNER",
        root=tmp_path,
        state_dir=tmp_path,
        replier=lambda rt, msgs: replies.append(msgs) or {"ok": True},
    )
    assert out_cd["action"] == "PERSONA_COOLDOWN"
    assert "429 冷卻中" in replies[0][0]

    replies2: list[list[str]] = []
    out_noop = lbh.handle_line_text_command(
        "hello",
        reply_token="rt_x",
        user_id="U_OWNER",
        root=tmp_path,
        state_dir=tmp_path,
        replier=lambda rt, msgs: replies2.append(msgs) or {"ok": True},
    )
    assert out_noop["action"] == "NOOP"
    assert "無法識別的指令" in replies2[0][0]


def test_persona_biometrics_not_blocked_by_local_429_circuit_breaker(tmp_path: Path) -> None:
    future_iso = (datetime.now(timezone.utc) + timedelta(hours=4)).isoformat()
    (tmp_path / "brain_auth_state.json").write_text(
        json.dumps(
            {
                "biometrics_required": True,
                "auth_429_blocked_until_utc": future_iso,
                "last_error": '{"inquiry":"inq_test123"}',
            }
        ),
        encoding="utf-8",
    )
    assert lbh._is_auth_cooldown_active(tmp_path) is None


def test_testnet_client_limit_order_and_statarb_error_handling(tmp_path: Path) -> None:
    import logging
    from unittest.mock import MagicMock
    from crypto_trading.testnet_client import BinanceTestnetClient
    from crypto_trading.strategies.cross_sectional_crypto_alpha import CrossSectionalStatArbRunner
    import numpy as np
    import pandas as pd

    client = BinanceTestnetClient(api_key="", api_secret="")
    assert client.cancel_order("123", "APT/USDT")["success"] is True
    assert client.fetch_order("123", "APT/USDT")["status"] == "open"
    assert client.fetch_open_orders("APT/USDT") == []

    mock_ex = MagicMock()
    mock_ex.fapiPrivateGetOrder.return_value = {"orderId": 509208193, "status": "FILLED", "executedQty": "10", "origQty": "10", "avgPrice": "0.36"}
    client.mock_mode = False
    client.is_connected = True
    client.exchange = mock_ex
    fetched = client.fetch_order("509208193", "APT/USDT")
    assert fetched["status"] == "closed" and fetched["filled"] == 10.0

    idx = pd.date_range("2026-01-01", periods=140, freq="4h", tz="UTC")
    rng = np.random.default_rng(7)
    panel = {
        sym: pd.DataFrame(
            {
                "OpenTime": (idx.astype("int64") // 10**6),
                "Open": 100.0,
                "High": 105.0,
                "Low": 95.0,
                "Close": 100.0 + np.cumsum(rng.normal(0.0, 1.0, 140)),
                "Volume": 1000.0,
            },
            index=idx,
        )
        for sym in ("BNB/USDT", "ADA/USDT", "UNI/USDT", "ARB/USDT")
    }
    runner = CrossSectionalStatArbRunner(
        universe=("BNB/USDT", "ADA/USDT", "UNI/USDT", "ARB/USDT"),
        state_path=tmp_path / "sa.json",
        alpha_mode="fib_trend_invvol",
    )
    fake_adapter = MagicMock()
    fake_adapter.mock_mode = False
    fake_adapter.is_connected = True
    fake_adapter.fetch_positions.return_value = []
    fake_adapter.place_order.return_value = {"success": False, "error": "precision error"}
    fake_recon = MagicMock()
    fake_recon.is_ready_for_trading.return_value = True
    fake_logger = MagicMock(spec=logging.Logger)
    w = runner.maybe_rebalance(
        adapter=fake_adapter,
        recon_svc=fake_recon,
        account_equity=5000.0,
        mode_str="BINANCE_TESTNET",
        bot_logger=fake_logger,
        ohlcv_map=panel,
    )
    assert isinstance(w, dict)
    assert fake_adapter.place_order.called
    assert fake_logger.warning.called

    saved = json.loads((tmp_path / "sa.json").read_text(encoding="utf-8"))
    assert saved["failed_orders"] > 0
    assert runner._is_rebalance_due(now_ts=saved["last_rebalance_ts"] + 30.0) is False
    assert runner._is_rebalance_due(now_ts=saved["last_rebalance_ts"] + 310.0) is True


def test_instrument_registry_exact_binance_specs_and_submit_429_decimal_guard(tmp_path: Path, monkeypatch) -> None:
    from decimal import Decimal
    from crypto_trading.instrument_registry import get_instrument_spec
    from worldquant_brain.brain_client import BrainClient

    assert get_instrument_spec("ADA/USDT").quantity_step == Decimal("1")
    assert get_instrument_spec("UNI/USDT").quantity_step == Decimal("1")
    assert get_instrument_spec("NEAR/USDT").quantity_step == Decimal("1")
    assert get_instrument_spec("SUI/USDT").price_tick == Decimal("0.0001")
    assert get_instrument_spec("ARB/USDT").price_tick == Decimal("0.0001")
    assert get_instrument_spec("APT/USDT").price_tick == Decimal("0.0001")
    assert get_instrument_spec("AVAX/USDT").quantity_step == Decimal("1")

    monkeypatch.setenv("ALPHA_VAULT_DB_PATH", str(tmp_path / "vault.db"))
    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "true")
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    cli = BrainClient(email="t@example.com", password="pw")
    cli.authenticated = True
    cli.stage_candidate_for_daily_selection(
        "wp3e_mock",
        "rank(-returns)",
        sharpe=2.5,
        fitness=2.0,
        turnover=0.2,
        margin=0.002,
        settings={"region": "CHN", "delay": 1, "universe": "TOP2000U", "simulationMode": "FULL"},
    )
    cli.submit_alpha = lambda *a, **k: {
        "success": False,
        "status": "SUBMISSION_CHECK_FAILED",
        "retryable": False,
        "error": "未通過 WorldQuant BRAIN 提交前檢核: CONCENTRATED_WEIGHT=FAIL (value=0.196429); LOW_DURATION=FAIL (value=14)",
    }
    res = cli.flush_daily_candidates(max_daily_submissions=2)
    assert len(res) == 1
    assert res[0].get("retryable") is False
    assert res[0].get("server_quota_exhausted") is not True

