from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from notifications import line_bot_handler as lbh
from worldquant_brain.account_telemetry import format_elite_list_block
from worldquant_brain.throughput_and_prescreen import DailySimBudgetPacer


def test_elite_display_filters_corr_blocked_and_viable_empty(tmp_path: Path) -> None:
    pending_payload = {
        "pending_count": 3,
        "candidate_pool_counts": {"SUBMITTED": 23},
        "miner_stats": {
            "completed": 100,
            "accepted": 2,
            "last_flush_summary": {
                "attempted": 0,
                "submitted": 0,
                "debug": {"stage": "VIABLE_EMPTY", "sql_rows": 3, "eligible_rows_pre": 0},
            },
        },
        "pending_alphas": [
            {"alpha_id": "A1", "region": "USA", "sharpe": 2.19, "fitness": 1.87, "turnover": 0.11, "score": 75.6, "corr_blocked": True},
            {"alpha_id": "A2", "region": "IND", "sharpe": 2.95, "fitness": 2.12, "turnover": 0.40, "score": 72.3, "prod_correlation": 0.72},
            {"alpha_id": "A3", "region": "JPN", "sharpe": 1.20, "fitness": 0.80, "turnover": 0.10, "score": 20.0},
        ],
    }
    block = format_elite_list_block(pending_payload, limit=5)
    assert ("0 支可送" in block) or ("目前無達標可送菁英" in block)
    assert "A1" not in block
    assert "A2" not in block

    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    (dp / "brain_pending_status.json").write_text(json.dumps(pending_payload), encoding="utf-8")
    (dp / "crypto_pnl_status.json").write_text(json.dumps({"exchange": {"total_equity_usdt": 5000.0}}), encoding="utf-8")
    report = lbh._build_profit_report(tmp_path, dp)
    assert "可送菁英 0" in report
    assert "可送菁英 2" not in report


def test_pacer_default_throughput_upgraded() -> None:
    pacer = DailySimBudgetPacer()
    assert pacer.target_rate_24h >= 14400
    assert pacer.active_daily_cap >= 9000
    assert pacer.burst_allowance >= 500
    dec = pacer.evaluate(est_date="2026-12-15", daily_sims_done=400)
    assert dec["allow_stage1"] is True
    assert dec["sleep_sec"] == 0.0


def test_persona_request_suppresses_bio_push_and_restores_completion_push(tmp_path: Path) -> None:
    from datetime import datetime, timezone
    from notifications import line_notifier as ln

    class _Resp:
        status_code = 401
        headers = {"Location": "https://api.worldquantbrain.com/authentication/persona?inquiry=inq_test123"}
        text = ""

    class _Sess:
        def post(self, *a, **kw):
            return _Resp()

    res = lbh.request_brain_persona_challenge(
        email="u@example.com",
        password="pw",
        state_dir=tmp_path,
        session=_Sess(),
    )
    assert res["status"] == "PERSONA_REQUIRED"
    pushed = []
    rem = ln.check_and_remind_brain_biometrics(
        auth_state_path=tmp_path / "brain_auth_state.json",
        reminder_state_path=tmp_path / "line_biometrics_reminder_state.json",
        sender=lambda m: (pushed.append(m) or {"ok": True}),
        now_utc=datetime.now(timezone.utc).replace(hour=10, minute=30),
    )
    assert rem["sent"] is False
    assert pushed == []

    class _OkResp:
        status_code = 200
        headers = {}
        text = ""

    class _OkSess:
        cookies = {"t": "tok"}
        def post(self, *a, **kw):
            return _OkResp()

    done_pushes = []
    pol = lbh.poll_and_complete_persona(
        persona_url="https://api.worldquantbrain.com/authentication/persona?inquiry=inq_test123",
        session=_OkSess(),
        state_dir=tmp_path,
        initial_delay_seconds=0,
        max_wait_seconds=5,
        poll_interval_seconds=1,
        pusher=lambda m: (done_pushes.append(m) or {"ok": True}),
        restarter=lambda: True,
        sleep_fn=lambda _: None,
        notify_push=True,
    )
    assert pol["ok"] is True
    assert len(done_pushes) == 1
    assert "Persona 驗證成功" in done_pushes[0]
