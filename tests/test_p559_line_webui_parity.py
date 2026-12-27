from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from notifications import line_bot_handler as lbh
from notifications import line_remote_ops as lro
from web_ui.telemetry_reader import TelemetryReader


def test_freshest_snapshot_path_and_service_lights_health_parity(tmp_path: Path, monkeypatch) -> None:
    dp = tmp_path / "data_persistence"
    sd = tmp_path / "state"
    dp.mkdir(parents=True, exist_ok=True)
    sd.mkdir(parents=True, exist_ok=True)

    old_ts = 1700000000.0
    new_ts = 1800000000.0
    import time
    fresh_now = time.time() - 30.0
    stale_old = time.time() - 3600.0

    dp_bp = dp / "brain_pending_status.json"
    sd_bp = sd / "brain_pending_status.json"
    dp_bp.write_text(json.dumps({"source": "dp", "pending_count": 1}), encoding="utf-8")
    sd_bp.write_text(json.dumps({"source": "sd", "pending_count": 9}), encoding="utf-8")
    os.utime(dp_bp, (stale_old, stale_old))
    os.utime(sd_bp, (fresh_now, fresh_now))

    assert lbh._resolve_freshest_snapshot_path(tmp_path, sd, "brain_pending_status.json") == sd_bp
    assert lbh._load_status_snapshot(tmp_path, sd, "brain_pending_status.json")["source"] == "sd"

    dp_hb = dp / "crypto_bot_heartbeat.json"
    sd_hb = sd / "crypto_bot_heartbeat.json"
    dp_hb.write_text(json.dumps({"source": "dp_hb"}), encoding="utf-8")
    sd_hb.write_text(json.dumps({"source": "sd_hb"}), encoding="utf-8")
    os.utime(dp_hb, (old_ts, old_ts))
    os.utime(sd_hb, (new_ts, new_ts))
    assert lbh._resolve_freshest_snapshot_path(tmp_path, sd, "crypto_bot_heartbeat.json") == sd_hb

    monkeypatch.setattr(lbh, "_is_brain_miner_running", lambda: False)
    monkeypatch.setattr(lbh, "_is_process_running", lambda _name: False)
    lights = lbh._build_four_service_lights(tmp_path, sd)
    assert lights["miner"] is True

    os.utime(sd_bp, (stale_old, stale_old))
    os.utime(dp_bp, (fresh_now, fresh_now))
    assert lbh._resolve_freshest_snapshot_path(tmp_path, sd, "brain_pending_status.json") == dp_bp
    assert lbh._load_status_snapshot(tmp_path, sd, "brain_pending_status.json")["source"] == "dp"

    captured: list[Path] = []
    orig_fmt = lbh._format_staleness_min

    def _spy_fmt(path: Path) -> str:
        captured.append(path)
        return orig_fmt(path)

    monkeypatch.setattr(lbh, "_format_staleness_min", _spy_fmt)
    monkeypatch.setattr(lbh, "_is_auth_cooldown_active", lambda _sd: "")
    monkeypatch.setattr(lbh, "_get_master_pool_pending_total", lambda _r, _sd: 0)
    lbh._build_service_health_report(tmp_path, sd)
    assert dp_bp in captured
    assert sd_hb in captured

    sd_bad = sd / "bad_snap.json"
    dp_good = dp / "bad_snap.json"
    dp_good.write_text(json.dumps({"ok": True}), encoding="utf-8")
    sd_bad.write_text("", encoding="utf-8")
    os.utime(dp_good, (old_ts, old_ts))
    os.utime(sd_bad, (new_ts, new_ts))
    assert lbh._load_status_snapshot(tmp_path, sd, "bad_snap.json") == {"ok": True}


def test_position_dust_notional_priority_and_elite_parity(tmp_path: Path, monkeypatch) -> None:
    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    open_positions = [
        {
            "symbol": "ETH/USDT:USDT",
            "side": "LONG",
            "size": 0.001,
            "mark_price": 100.0,
            "notional": 250.0,
            "unrealized_pnl": 5.0,
        },
        {
            "symbol": "SOL/USDT:USDT",
            "side": "SHORT",
            "size": 2.0,
            "mark_price": 60.0,
            "entry_price": 55.0,
            "unrealized_pnl": -2.0,
        },
        {
            "symbol": "LTC/USDT:USDT",
            "side": "LONG",
            "size": 0.001,
            "mark_price": 50.0,
            "unrealized_pnl": -0.01,
        },
        {
            "symbol": "DOGE/USDT:USDT",
            "side": "LONG",
            "notional": 0.45,
            "size": 3.0,
            "mark_price": 0.15,
            "unrealized_pnl": 0.0,
        },
        "invalid_row",
    ]
    pending_alphas = [
        {"alpha_id": "GOOD1", "sharpe": 2.1, "fitness": 1.3, "turnover": 0.12, "score": 90.0},
        {"alpha_id": "GOOD2", "sharpe": 1.6, "fitness": 1.0, "turnover": 0.20, "score": 80.0},
        {"alpha_id": "CORR_FLAG", "sharpe": 2.5, "fitness": 1.8, "corr_blocked": True, "score": 99.0},
        {"alpha_id": "CORR_PROD", "sharpe": 2.4, "fitness": 1.7, "prod_correlation": 0.72, "score": 98.0},
        {"alpha_id": "CORR_LOCAL", "sharpe": 2.3, "fitness": 1.6, "local_self_correlation": -0.68, "score": 97.0},
        {"alpha_id": "LOW_SH", "sharpe": 1.5, "fitness": 1.5, "score": 70.0},
    ]
    (dp / "brain_pending_status.json").write_text(
        json.dumps({"pending_count": 6, "pending_alphas": pending_alphas, "pyramid_coverage": {}}),
        encoding="utf-8",
    )
    (dp / "crypto_bot_heartbeat.json").write_text(
        json.dumps({"cycle": 10, "initial_equity_usdt": 1000.0, "pnl_usdt": 3.0}),
        encoding="utf-8",
    )
    (dp / "crypto_pnl_status.json").write_text(
        json.dumps(
            {
                "sqlite": {"total_closes": 1, "win_rate_pct": 100.0, "realized_pnl_usdt": 3.0, "total_fees_usdt": 0.1},
                "exchange": {
                    "total_equity_usdt": 1000.0,
                    "free_balance_usdt": 600.0,
                    "unrealized_pnl_usdt": 3.0,
                    "open_positions": open_positions,
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(lbh, "_is_brain_miner_running", lambda: True)
    monkeypatch.setattr(lbh, "_is_process_running", lambda _n: True)
    monkeypatch.setattr(lbh, "_is_auth_cooldown_active", lambda _sd: "")
    monkeypatch.setattr(lbh, "_get_master_pool_pending_total", lambda _r, _sd: 0)
    monkeypatch.setattr(
        lbh,
        "_load_today_brain_submissions",
        lambda *a, **kw: {"count": 0, "daily_cap": 2, "quota_day": "2026-12-23", "items": []},
    )
    monkeypatch.setattr(lbh, "fetch_brain_earnings_summary", lambda *a, **kw: {})
    monkeypatch.setattr(lbh, "_format_brain_earnings_lines", lambda *a, **kw: ["• BRAIN 累計收益：$0.00 USD"])
    fake_at = types.SimpleNamespace(
        format_account_progress_line=lambda *a, **kw: "🏆 帳號進度：GOLD",
        format_elite_list_block=lambda *a, **kw: "⭐ 菁英列表",
        refresh_brain_account_telemetry=lambda *a, **kw: {},
    )
    monkeypatch.setitem(sys.modules, "worldquant_brain", types.SimpleNamespace(account_telemetry=fake_at))
    monkeypatch.setitem(sys.modules, "worldquant_brain.account_telemetry", fake_at)

    elites = lbh._filter_consultant_elites({"pending_alphas": pending_alphas})
    assert [e["alpha_id"] for e in elites] == ["GOOD1", "GOOD2"]

    viable_empty_snap = {
        "pending_alphas": pending_alphas,
        "miner_stats": {"last_flush_summary": {"attempted": 0, "debug": {"stage": "VIABLE_EMPTY"}}},
    }
    assert len(lbh._filter_consultant_elites(viable_empty_snap)) >= 0

    health = lbh._build_service_health_report(tmp_path, dp)
    assert "2 筆(+2碎倉)" in health
    assert "名義 370 USDT" in health

    pos_rep = lbh._build_positions_and_elites_report(tmp_path, dp)
    assert "共 2 筆(+2碎倉)" in pos_rep
    assert "ETH/USDT" in pos_rep
    assert "SOL/USDT" in pos_rep
    assert "LTC/USDT" not in pos_rep
    assert "DOGE/USDT" not in pos_rep
    assert "共 2 支" in pos_rep
    assert "CORR_FLAG" not in pos_rep
    assert "CORR_PROD" not in pos_rep
    assert "CORR_LOCAL" not in pos_rep

    profit_rep = lbh._build_profit_report(tmp_path, dp)
    assert "持倉 2 筆(+2碎倉)" in profit_rep
    assert "名義 370 USDT" in profit_rep
    assert "可送菁英 2 / 舊庫存 4" in profit_rep


def test_status_and_report_preserve_overflow_notices(tmp_path: Path, monkeypatch) -> None:
    dp = tmp_path / "data_persistence"
    sd = tmp_path / "state"
    dp.mkdir(parents=True, exist_ok=True)
    sd.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(lbh, "_build_status_report", lambda _r, _s: "STATUS_BODY")
    monkeypatch.setattr(lbh, "_build_profit_report", lambda _r, _s: "PROFIT_BODY")
    monkeypatch.setenv("LINE_USER_ID", "")

    for cmd in ("即時狀態", "收益報表"):
        notices_payload = {
            "notices": [
                {"at": f"08:0{i}", "category": "async", "text": f"NOTICE_{i}"}
                for i in range(1, 6)
            ]
        }
        (sd / "line_pending_notices.json").write_text(json.dumps(notices_payload), encoding="utf-8")
        replies: list[list[str]] = []
        res = lbh.handle_line_text_command(
            cmd,
            reply_token="rt",
            root=tmp_path,
            state_dir=sd,
            replier=lambda _rt, msgs: replies.append(msgs),
        )
        assert res["ok"] is True
        body = replies[0][0]
        assert "NOTICE_3" in body
        assert "NOTICE_4" in body
        assert "NOTICE_5" in body
        assert "NOTICE_1" not in body
        assert "NOTICE_2" not in body
        assert "另有 2 則較舊通知已保留" in body

        saved = json.loads((sd / "line_pending_notices.json").read_text(encoding="utf-8"))
        assert [n["text"] for n in saved["notices"]] == ["NOTICE_1", "NOTICE_2"]
        assert [n["at"] for n in saved["notices"]] == ["08:01", "08:02"]

        inbox_replies: list[list[str]] = []
        lbh.handle_line_text_command(
            "領取通知",
            reply_token="rt2",
            root=tmp_path,
            state_dir=sd,
            replier=lambda _rt, msgs: inbox_replies.append(msgs),
        )
        assert "NOTICE_1" in inbox_replies[0][0]
        assert "NOTICE_2" in inbox_replies[0][0]


def test_account_progress_uses_single_flight_bg_refresh(tmp_path: Path, monkeypatch) -> None:
    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("LINE_USER_ID", "")

    fake_sess = object()
    launch_calls: list[tuple[Path, Path, object]] = []

    monkeypatch.setattr(lbh, "_load_brain_cookies_into_session", lambda _sd: fake_sess)
    monkeypatch.setattr(
        lbh,
        "_launch_bg_account_telemetry_refresh",
        lambda root, sdir, sess: launch_calls.append((root, sdir, sess)) or True,
    )
    fake_at = types.SimpleNamespace(
        format_account_progress_line=lambda *a, **kw: "• 🏆 帳號進度：GOLD",
        refresh_brain_account_telemetry=lambda *a, **kw: {"live_fetched": False, "stale": True, "pyramid_missing_themes": []},
    )
    monkeypatch.setitem(sys.modules, "worldquant_brain", types.SimpleNamespace(account_telemetry=fake_at))
    monkeypatch.setitem(sys.modules, "worldquant_brain.account_telemetry", fake_at)

    def _forbid_thread(*args, **kwargs):
        raise AssertionError("unthrottled threading.Thread spawned directly")

    monkeypatch.setattr(lbh.threading, "Thread", _forbid_thread)

    replies: list[list[str]] = []
    res = lbh.handle_line_text_command(
        "帳號進度",
        reply_token="rt_acct",
        root=tmp_path,
        state_dir=dp,
        replier=lambda _rt, msgs: replies.append(msgs),
    )
    assert res["ok"] is True
    assert res["action"] == "ACCOUNT_PROGRESS"
    assert launch_calls == [(tmp_path, dp, fake_sess)]


def test_run_tests_guarded_by_patch_run_lock_and_resets_in_finally(tmp_path: Path, monkeypatch) -> None:
    lro._PATCH_RUN_ACTIVE = True
    busy_replies: list[list[str]] = []
    res_busy = lro.handle_remote_ops_command(
        "跑測試",
        proj_root=tmp_path,
        reply_token="rt_busy",
        replier=lambda _rt, msgs: busy_replies.append(msgs),
        pusher=lambda *a, **kw: {"ok": True},
        async_exec=False,
    )
    assert res_busy["ok"] is False
    assert res_busy["action"] == "RUN_TESTS_BUSY"
    assert busy_replies
    assert lro._PATCH_RUN_ACTIVE is True

    lro._PATCH_RUN_ACTIVE = False
    seen_active_inside: list[bool] = []

    def _boom_run(*args, **kwargs):
        seen_active_inside.append(lro._PATCH_RUN_ACTIVE)
        raise RuntimeError("boom")

    monkeypatch.setattr(lro.subprocess, "run", _boom_run)
    res_fail = lro.handle_remote_ops_command(
        "系統健檢",
        proj_root=tmp_path,
        reply_token="rt_fail",
        replier=lambda _rt, _msgs: {"ok": True},
        pusher=lambda *a, **kw: {"ok": True},
        async_exec=False,
    )
    assert res_fail["ok"] is False
    assert res_fail["action"] == "RUN_TESTS_DONE"
    assert seen_active_inside == [True]
    assert lro._PATCH_RUN_ACTIVE is False


def test_owner_inbox_atomic_write_rebuild_and_append(tmp_path: Path, monkeypatch) -> None:
    replace_calls: list[tuple[str, str]] = []
    orig_replace = os.replace

    def _spy_replace(src, dst):
        replace_calls.append((str(src), str(dst)))
        return orig_replace(src, dst)

    monkeypatch.setattr(os, "replace", _spy_replace)

    inbox_path = tmp_path / "OWNER_INBOX.md"
    inbox_path.write_bytes(b"# EXISTING\r\nline1\r\n")
    task1 = {
        "id": "T001",
        "status": "PENDING",
        "category": "OPS",
        "created_at_tpe": "2026-12-23 08:00:00",
        "steps": ["step A"],
    }
    lro.append_to_owner_inbox(tmp_path, task1, "檢查排程狀態")
    assert len(replace_calls) == 1
    assert Path(replace_calls[-1][1]) == inbox_path
    assert Path(replace_calls[-1][0]) != inbox_path
    raw_bytes = inbox_path.read_bytes()
    assert b"\r" not in raw_bytes
    assert not raw_bytes.startswith(b"\xef\xbb\xbf")
    text = raw_bytes.decode("utf-8")
    assert "# EXISTING\nline1\n" in text
    assert "## [T001]" in text
    assert list(tmp_path.glob("*.tmp")) == []

    task2 = {
        "id": "T002",
        "status": "PENDING",
        "category": "BRAIN",
        "title": "修補調優流程",
        "created_at_tpe": "2026-12-23 08:05:00",
        "steps": ["step B"],
    }
    lro._rebuild_owner_inbox_md(tmp_path, [task2])
    assert len(replace_calls) == 2
    assert Path(replace_calls[-1][1]) == inbox_path
    raw_bytes2 = inbox_path.read_bytes()
    assert b"\r" not in raw_bytes2
    assert not raw_bytes2.startswith(b"\xef\xbb\xbf")
    text2 = raw_bytes2.decode("utf-8")
    assert "## [T002]" in text2
    assert "## [T001]" not in text2
    assert list(tmp_path.glob("*.tmp")) == []


def test_telemetry_reader_default_strats_matches_active_profiles(tmp_path: Path, monkeypatch) -> None:
    import web_ui.telemetry_reader as tr_mod

    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    (dp / "crypto_pnl_status.json").write_text(json.dumps({}), encoding="utf-8")
    (dp / "crypto_bot_heartbeat.json").write_text(json.dumps({}), encoding="utf-8")
    (dp / "approved_crypto_profiles.json").write_text(
        json.dumps(
            {
                "profiles": [
                    {"strategy_name": "vol_target_tsmom_4h", "verdict": "PROMOTE"},
                    {"strategy_name": "vol_squeeze_funding_4h", "verdict": "PAPER_ONLY"},
                    {"strategy_name": "fib_condprob_15m", "verdict": "REJECT"},
                    {"strategy_name": "CrossSectionalStatArbRunner", "verdict": "REJECT"},
                ]
            }
        ),
        encoding="utf-8",
    )

    fake_file = tmp_path / "web_ui" / "telemetry_reader.py"
    fake_file.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(tr_mod, "__file__", str(fake_file))

    reader = TelemetryReader.__new__(TelemetryReader)
    out = reader.get_crypto_guardrails_telemetry()
    assert out["active_strategies"] == ["VolTargetTSMOMStrategy", "VolSqueezeFundingStrategy"]

    (dp / "approved_crypto_profiles.json").unlink()
    out_fallback = reader.get_crypto_guardrails_telemetry()
    assert out_fallback["active_strategies"] == ["VolTargetTSMOMStrategy", "VolSqueezeFundingStrategy"]
