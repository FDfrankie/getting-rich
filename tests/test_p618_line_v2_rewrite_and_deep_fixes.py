from __future__ import annotations

import base64
import hashlib
import hmac
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from crypto_trading.execution_core.heartbeat_reporter import sync_sqlite_bot_state
from crypto_trading.execution_core.portfolio_netting import (
    apply_chop_regime_dampening,
    compute_regime_adaptive_deadband,
)
from notifications.line_v2 import (
    BiometricsState,
    LineStateStore,
    LineTransportClient,
    apply_patch_transactional,
    classify_command,
    clear_auth_biometrics_and_cooldown,
    delete_patch_everywhere,
    dispatch_v2_command,
    evaluate_biometrics_transition,
    load_unified_telemetry,
    pop_pending_notices,
    record_pending_notice,
    rollover_monthly_counts,
    scan_dual_staging,
    verify_line_signature,
    write_json_atomic,
)
from worldquant_brain.account_telemetry import enrich_telemetry_with_osmosis_plan
from worldquant_brain.auth_standby_fsm import compute_rate_limit_backoff, evaluate_auth_standby
from worldquant_brain.batch_packer import pack_full_batches
from worldquant_brain.crowded_factor_bank import CrowdedFactorBank
from worldquant_brain.post_mortem_repair import build_failure_repair_mutations
from worldquant_brain.submission_ledger import classify_pending_candidate


def test_p618_line_v2_state_store_lock_and_monthly_rollover(tmp_path: Path) -> None:
    store = LineStateStore(state_dir=tmp_path, repo_root=tmp_path)
    st = {"monthly_push_counts": {"2026-12": 189}, "reminded_for_current_expiry": True}
    mc = rollover_monthly_counts(st, "2027-01")
    assert mc == {"2027-01": 0}
    assert st["active_quota_month"] == "2027-01"
    write_json_atomic(store.biometrics_reminder_path, st)
    assert store.increment_monthly_push(datetime(2027, 1, 1, 12, 0, tzinfo=timezone.utc)) == 1
    assert store.get_monthly_push_used(datetime(2027, 1, 1, 12, 0, tzinfo=timezone.utc)) == 1
    store.record_push_health(ok=False, status_code=429, error="limit")
    assert store.is_push_quota_exhausted_cached(datetime(2027, 1, 1, 12, 0, tzinfo=timezone.utc)) is True
    assert store.is_push_quota_exhausted_cached(datetime(2027, 2, 1, 12, 0, tzinfo=timezone.utc)) is False


def test_p618_line_v2_transport_hmac_crlf_429_and_persona_ok(tmp_path: Path) -> None:
    body = b'{"events":[]}'
    secret = "s3cr3t"
    sig = base64.b64encode(hmac.new(secret.encode("utf-8"), body, hashlib.sha256).digest()).decode("ascii")
    assert verify_line_signature(body, sig, secret) is True
    assert verify_line_signature(body, sig + "\r\n", secret) is False
    assert verify_line_signature(body, "bad-sig", secret) is False

    store = LineStateStore(state_dir=tmp_path, repo_root=tmp_path)
    store.record_push_health(ok=False, status_code=429, error="monthly limit")
    client = LineTransportClient(state_store=store)
    res_crlf = client.send_push("hello", channel_access_token="tok\nInjected", user_id="U1")
    assert res_crlf["reason"] == "INVALID_LINE_CREDENTIALS"
    res_429 = client.send_push(
        "Test notice",
        channel_access_token="tok",
        user_id="U1",
        no_token_reply_only=False,
        purpose="biometrics_4h_reminder",
    )
    assert res_429["status_code"] == 429
    assert res_429["reason"] == "LINE_MONTHLY_QUOTA_EXHAUSTED_CACHED"

    record_pending_notice(tmp_path, "Persona 驗證成功！", category="persona_ok")
    record_pending_notice(tmp_path, "[BRAIN 生物辨識到期] old", category="biometrics_required")
    popped = pop_pending_notices(tmp_path)
    assert any("Persona 驗證成功" in x["text"] for x in popped)
    assert not any("生物辨識到期" in x["text"] for x in popped)


def test_p618_line_v2_biometrics_fsm_no_repeat_on_failed_reauth(tmp_path: Path) -> None:
    now = datetime(2027, 1, 1, 12, 0, tzinfo=timezone.utc)
    auth_still_bio = {
        "biometrics_required": True,
        "last_signin_utc": (now - timedelta(minutes=10)).isoformat(),
    }
    rem_sent = {
        "reminded_for_current_expiry": True,
        "last_sent_utc": (now - timedelta(minutes=60)).isoformat(),
        "last_trigger_reason": "BIOMETRICS_REQUIRED",
    }
    t_block = evaluate_biometrics_transition(auth=auth_still_bio, rem_state=rem_sent, now_utc=now)
    assert t_block.prev_state == BiometricsState.EXPIRED_NOTIFIED
    assert t_block.should_notify is False
    assert t_block.reason_code == "ALREADY_REMINDED_ONCE"

    ap = tmp_path / "brain_auth_state.json"
    cleared = clear_auth_biometrics_and_cooldown(ap, now_utc=now)
    assert cleared["biometrics_required"] is False
    assert cleared["auth_429_blocked_until_utc"] is None


def test_p618_line_v2_staging_engine_dual_scan_rollback_and_delete(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    c_st = repo / "_staging"
    g_st = tmp_path / "gdrive_staging"
    c_st.mkdir(parents=True)
    g_st.mkdir(parents=True)
    (repo / "pkg").mkdir(parents=True)
    target = repo / "pkg" / "mod.py"
    target.write_text("VALUE = 1\n", encoding="utf-8", newline="\n")

    fail_inst = g_st / "install_p901_fail.py"
    fail_inst.write_text(
        'from pathlib import Path\n'
        'import sys\n'
        'root = Path(sys.argv[sys.argv.index("--root") + 1])\n'
        '(root / "pkg/mod.py").write_text("VALUE = 999\\n", encoding="utf-8")\n'
        'raise SystemExit(1)\n',
        encoding="utf-8",
        newline="\n",
    )
    ok_inst = c_st / "install_p900_ok.py"
    ok_inst.write_text(
        'from pathlib import Path\n'
        'import sys\n'
        'root = Path(sys.argv[sys.argv.index("--root") + 1])\n'
        '(root / "pkg/mod.py").write_text("VALUE = 2\\n", encoding="utf-8")\n',
        encoding="utf-8",
        newline="\n",
    )
    dup_g = g_st / "install_p900_ok.py"
    dup_g.write_text(ok_inst.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")

    scanned = scan_dual_staging(repo, staging_dirs=[c_st, g_st])
    assert [x["name"] for x in scanned] == ["install_p900_ok.py", "install_p901_fail.py"]

    res_fail = apply_patch_transactional(repo, fail_inst, staging_dirs=[c_st, g_st], run_tests=False)
    assert res_fail["ok"] is False
    assert target.read_text(encoding="utf-8") == "VALUE = 1\n"
    assert fail_inst.exists()

    res_ok = apply_patch_transactional(repo, ok_inst, staging_dirs=[c_st, g_st], run_tests=False, delete_after_apply=True)
    assert res_ok["ok"] is True
    assert target.read_text(encoding="utf-8") == "VALUE = 2\n"
    assert not ok_inst.exists()
    assert not dup_g.exists()
    assert delete_patch_everywhere("../escape.py", [c_st, g_st]) == []


def test_p618_line_v2_router_handlers_and_reports(tmp_path: Path) -> None:
    assert classify_command("套用全部補包並重啟") == "apply_all_patches"
    assert classify_command("Persona 驗證") == "persona_verify"
    assert classify_command("服務體檢") == "health_check"
    assert classify_command("status") == "status_report"
    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    (dp / "osmosis_allocation_plan.json").write_text(
        json.dumps({"eligible_scope_count": 2, "scopes": {"EUR_D1": {"gap_ic_clean": 2}}}),
        encoding="utf-8",
    )
    (dp / "brain_account_telemetry.json").write_text(
        json.dumps({"level": "GOLD", "rank": 4156, "pyramid_filled": 27, "pyramid_total": 211, "osmosis_eligible_scopes": 0}),
        encoding="utf-8",
    )
    tel = load_unified_telemetry(repo_root=tmp_path, state_dir=tmp_path)
    assert tel["ssot_parity"]["osmosis_plan_eligible_scopes"] == 2
    assert tel["ssot_parity"]["osmosis_eur_d1_gap_ic_clean"] == 2
    rep = dispatch_v2_command("即時狀態", repo_root=tmp_path, state_dir=tmp_path)
    assert rep["handled"] is True
    assert "EUR_D1 缺 IC 2" in rep["reply"]


def test_p618_brain_ssot_pmr_packer_and_standby(tmp_path: Path) -> None:
    assert classify_pending_candidate({"sharpe": 1.16, "fitness": 0.86, "region": "USA", "delay": 1})["status"] == "BELOW_CUTOFF"
    assert classify_pending_candidate({"sharpe": 1.80, "fitness": 1.10, "region": "USA", "delay": 1})["eligible"] is True
    assert classify_pending_candidate({"sharpe": 1.35, "fitness": 0.60, "region": "USA", "delay": 0, "power_pool_eligible": True, "operator_count": 4, "field_count": 2})["track"] == "POWER_POOL_PURE"

    bank = CrowdedFactorBank(vault_path=None)
    muts = build_failure_repair_mutations(
        "ts_delta(close, 5) / close",
        {"region": "EUR", "delay": 1, "neutralization": "SUBINDUSTRY"},
        ["LOW_SUB_UNIVERSE_SHARPE", "PROD_CORRELATION"],
        bank,
    )
    tags = {m[0] for m in muts}
    assert "FIX_SUBUNIV_MARKET_RANK_SMOOTH" in tags
    assert "FIX_ROBUST_UNIV_DECAY_TRUNC" in tags
    assert "FIX_CORR_CROSS_FIELD_VWAP" in tags

    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    (dp / "osmosis_allocation_plan.json").write_text(
        json.dumps({"eligible_scope_count": 2, "scopes": {"EUR_D1": {"gap_ic_clean": 2}}}),
        encoding="utf-8",
    )
    enr = enrich_telemetry_with_osmosis_plan({"osmosis_eligible_scopes": 0}, tmp_path)
    assert enr["osmosis_plan_eligible_scopes"] == 2
    assert enr["osmosis_eur_d1_gap_ic_clean"] == 2

    batches = pack_full_batches(
        [{"expression": f"rank(close_{i})", "region": "EUR", "delay": 1} for i in range(6)],
        [{"expression": f"rank(open_{i})", "region": "EUR", "delay": 1} for i in range(4)],
        target_batch_size=10,
        max_batches=4,
    )
    assert len(batches) == 1
    assert len(batches[0]) == 10

    assert evaluate_auth_standby({"biometrics_required": True}).reason == "BIOMETRICS_REQUIRED"
    assert evaluate_auth_standby({"biometrics_required": False}).should_sleep is False
    assert compute_rate_limit_backoff(2, concurrent_limit=True) == 30.0


def test_p618_crypto_chop_dampening_deadband_and_bot_state_sync(tmp_path: Path) -> None:
    assert compute_regime_adaptive_deadband("TRENDING_UP") == 0.04
    assert compute_regime_adaptive_deadband("TRANSITION") == 0.06
    assert compute_regime_adaptive_deadband("CHOP_RANGE") == 0.08
    w_in = {"BTC/USDT": -0.20, "ETH/USDT": -0.20, "BNB/USDT": -0.20, "LINK/USDT": -0.20, "SUI/USDT": -0.20}
    w_out, meta = apply_chop_regime_dampening(w_in, "CHOP_RANGE", chop_scale=0.50, max_same_side_gross_in_chop=0.50)
    assert meta["chop_dampening_applied"] is True
    assert abs(sum(abs(v) for v in w_out.values()) - 0.50) < 1e-6

    db_p = tmp_path / "sys.db"
    with sqlite3.connect(str(db_p)) as conn:
        conn.execute("CREATE TABLE bot_state (key TEXT PRIMARY KEY, value TEXT, updated_at TEXT)")
        conn.execute("INSERT INTO bot_state VALUES ('bot_strategy_name', 'momentum', '2026-12-23 00:00:00')")
        conn.commit()
    assert sync_sqlite_bot_state(
        str(db_p),
        strategy_name="CORE5_BLEND_CHOP05_DB_04_06_08",
        execution_mode="BINANCE_TESTNET",
        equity_usdt=4500.5,
        net_exposure=-0.25,
        open_positions_count=5,
    ) is True
    with sqlite3.connect(str(db_p)) as conn:
        kv = dict(conn.execute("SELECT key, value FROM bot_state").fetchall())
    assert kv["bot_strategy_name"] == "CORE5_BLEND_CHOP05_DB_04_06_08"
    assert kv["balance_usdt"] == "4500.5000"
    assert kv["open_positions_count"] == "5"


def test_p618_p686_to_p689_modules_importable_and_guarded() -> None:
    import crypto_trading.exchange_normalizer as en
    import crypto_trading.regime_filter as rf
    import crypto_trading.runtime_context as rc
    import crypto_trading.trading_snapshot as ts
    import worldquant_brain.grammar_synthesizer as gs
    import worldquant_brain.marginal_usd_allocator as mua
    import worldquant_brain.portfolio_marginal_advisor as pma
    import worldquant_brain.sqlite_resilience as sr

    for mod in (en, rf, rc, ts, gs, mua, pma, sr):
        assert mod is not None
