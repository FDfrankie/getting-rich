from __future__ import annotations

import hashlib
import json
import os
import pickle
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _make_auth_client(tmp_path: Path):
    from worldquant_brain.auth_session import BrainAuthSessionMixin

    auth_p = tmp_path / "brain_auth_state.json"
    ck_p = tmp_path / "brain_session_cookies.json"

    class _DummyAuthClient(BrainAuthSessionMixin):
        BASE_URL = "https://api.worldquantbrain.com"
        timeout = 5.0
        email = "tester@example.com"
        password = "secret"

        def __init__(self) -> None:
            self._auth_lock = threading.RLock()
            self._thread_local = threading.local()
            self._fixed_session = None
            self._shared_cookies = {}
            self._shared_headers = {}
            self._auth_generation = 0
            self.authenticated = False
            self.last_auth_error = None

        def _effective_auth_state_file(self) -> Path:
            return auth_p

        def _effective_cookie_file(self) -> Path:
            return ck_p

    return _DummyAuthClient(), auth_p, ck_p


def test_p587_brain_est_reset_wakeup_and_auth_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from worldquant_brain.auth_session import (
        AuthDailyLimitError,
        next_est_midnight_plus_5m,
        next_utc_midnight_plus_5m,
    )
    from worldquant_brain.miner_service import wait_in_auth_standby

    assert next_utc_midnight_plus_5m(datetime(2026, 12, 27, 3, 58, tzinfo=timezone.utc)) == "2026-12-28T00:05:00Z"
    assert next_est_midnight_plus_5m(datetime(2026, 12, 27, 3, 58, tzinfo=timezone.utc)) == "2026-12-27T05:05:00Z"
    assert next_est_midnight_plus_5m(datetime(2026, 12, 27, 5, 10, tzinfo=timezone.utc)) == "2026-12-28T05:05:00Z"

    client, auth_p, ck_p = _make_auth_client(tmp_path)
    t_block = datetime(2026, 12, 27, 3, 58, tzinfo=timezone.utc)
    blocked_iso = client._record_auth_429_block("Persona inquiry", biometrics_required=True, now_utc=t_block)
    assert blocked_iso == "2026-12-27T05:05:00Z"

    t_before_est = datetime(2026, 12, 27, 4, 30, tzinfo=timezone.utc)
    assert client.get_auth_blocked_until_utc(now_utc=t_before_est) == "2026-12-27T05:05:00Z"
    with pytest.raises(AuthDailyLimitError) as exc_info:
        client._check_and_record_auth_attempt(now_utc=t_before_est)
    assert exc_info.value.biometrics_required is True

    t_after_est = datetime(2026, 12, 27, 5, 6, tzinfo=timezone.utc)
    assert client.get_auth_blocked_until_utc(now_utc=t_after_est) is None
    client._check_and_record_auth_attempt(now_utc=t_after_est)
    st_after = json.loads(auth_p.read_text(encoding="utf-8"))
    assert st_after.get("biometrics_required") is False

    monkeypatch.setenv("BRAIN_MAX_DAILY_SIGNINS", "1")
    monkeypatch.setenv("BRAIN_MIN_SIGNIN_GAP_SEC", "0")
    auth_p.write_text(
        json.dumps(
            {
                "signin_utc_date": "2026-12-27",
                "signin_est_reset_date": "2026-12-26",
                "signin_attempts_today": 1,
                "last_signin_epoch": 0.0,
                "updated_at_utc": t_block.isoformat(),
            }
        ),
        encoding="utf-8",
    )
    with patch("worldquant_brain.auth_session.datetime") as dt_mock:
        dt_mock.now.return_value = t_before_est
        dt_mock.fromtimestamp.side_effect = datetime.fromtimestamp
        dt_mock.fromisoformat.side_effect = datetime.fromisoformat
        with pytest.raises(AuthDailyLimitError):
            client._consume_local_signin_budget(dry_run=True)

    with patch("worldquant_brain.auth_session.datetime") as dt_mock:
        dt_mock.now.return_value = t_after_est
        dt_mock.fromtimestamp.side_effect = datetime.fromtimestamp
        dt_mock.fromisoformat.side_effect = datetime.fromisoformat
        client._consume_local_signin_budget(dry_run=False)

    ck_p.write_text(json.dumps({"cookies": {"t": "old_tok"}}), encoding="utf-8")
    monkeypatch.setenv("BRAIN_SESSION_COOKIES_PATH", str(ck_p))
    times = [
        datetime(2026, 12, 27, 5, 4, 50, tzinfo=timezone.utc),
        datetime(2026, 12, 27, 5, 5, 5, tzinfo=timezone.utc),
    ]
    idx = {"i": 0}

    def _now_seq() -> datetime:
        v = times[min(idx["i"], len(times) - 1)]
        idx["i"] += 1
        return v

    sync_calls = {"n": 0}

    def _sync_status() -> None:
        sync_calls["n"] += 1

    res_est = wait_in_auth_standby(
        "2026-12-27T05:05:00Z",
        heartbeat_sec=5.0,
        sleep_fn=lambda _: None,
        now_fn=_now_seq,
        standby_status_sync_fn=_sync_status,
        status_sync_interval_sec=0.0,
        client=client,
    )
    assert res_est is True
    assert sync_calls["n"] >= 1

    offline_client = SimpleNamespace(
        offline_mode=True,
        _fixed_session=requests.Session(),
        _effective_cookie_file=lambda: ck_p,
    )
    res_hot = wait_in_auth_standby(
        "2026-12-28T05:05:00Z",
        heartbeat_sec=5.0,
        sleep_fn=lambda _: ck_p.write_text(json.dumps({"cookies": {"t": "fresh_tok"}}), encoding="utf-8"),
        now_fn=lambda: datetime(2026, 12, 27, 4, 0, 0, tzinfo=timezone.utc),
        max_sleep_cycles=2,
        client=offline_client,
    )
    assert res_hot is True


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell required")
def test_p587_watchdog_est_reset_unlocks_cooldown(tmp_path: Path) -> None:
    wd_path = ROOT / "scripts" / "watchdog_check.ps1"
    auth_file = tmp_path / "brain_auth_state.json"
    auth_file.write_text(
        json.dumps(
            {
                "biometrics_required": True,
                "utc_date": "2026-12-27",
                "updated_at_utc": "2026-12-27T03:58:00Z",
                "auth_429_blocked_until_utc": "2026-12-27T05:05:00Z",
            }
        ),
        encoding="utf-8",
    )
    ps_script = (
        f"$errs = $null; "
        f"$ast = [System.Management.Automation.Language.Parser]::ParseFile('{wd_path}', [ref]$null, [ref]$errs); "
        f"if ($errs.Count -ne 0) {{ throw 'PARSE_ERROR' }}; "
        f"$fns = $ast.FindAll({{ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] }}, $true); "
        f"foreach ($fn in $fns) {{ if ($fn.Name -notin @('Write-Audit', 'Send-WebhookAlert')) {{ . ([scriptblock]::Create($fn.Extent.Text)) }} }}; "
        f"$before = Test-BrainAuthCooldownActive -AuthStatePath '{auth_file}' -LocalStateDir '{tmp_path}' -NowUtc ([DateTimeOffset]::Parse('2026-12-27T04:30:00Z')); "
        f"$after = Test-BrainAuthCooldownActive -AuthStatePath '{auth_file}' -LocalStateDir '{tmp_path}' -NowUtc ([DateTimeOffset]::Parse('2026-12-27T05:06:00Z')); "
        f"Write-Output \"$before|$after\""
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().splitlines()[-1] == "True|False"
    wd_src = wd_path.read_text(encoding="utf-8")
    assert "P462_BRAIN_MINER_STALE_HEARTBEAT_MONITOR" in wd_src


def test_p587_crypto_cold_start_and_three_sleeve_switching(monkeypatch: pytest.MonkeyPatch) -> None:
    from crypto_trading.multi_symbol_runner import MultiSymbolBotManager, PassiveNeutralSleeveStrategy

    monkeypatch.setenv("CRYPTO_MULTI_SLEEVE_NETTING_ENABLED", "true")
    monkeypatch.setenv("CRYPTO_VENUE", "BINANCE_TESTNET")

    class _ActiveStrat:
        pass

    class _PassiveStrat(PassiveNeutralSleeveStrategy):
        def __init__(self) -> None:
            pass

    def _make_bot(sym: str, mode: str, strat, pos: float = 0.0, side: str = "FLAT"):
        calls: list[str] = []
        bot = SimpleNamespace(
            symbol=sym,
            strategy=strat,
            strategy_execution_mode=mode,
            position=pos,
            position_side=side,
            balance_usdt=4600.0,
            last_price=100.0,
            exec_timeframe="4h",
            _last_raw_strategy_weight=None,
            _signal_warmed=False,
            _netted_target_weight_override=None,
            _last_exec_df=None,
            _last_signal_dir=0,
            _last_rebalance_state={},
            risk_manager=SimpleNamespace(initial_capital=4600.0),
            pyramid_level=0,
            _pyramid_state=None,
            _step_calls=calls,
        )

        def _step(**_kw):
            calls.append(f"step:{bot._netted_target_weight_override}")
            if mode == "CONTINUOUS_REBALANCE_MAKER":
                bot._last_raw_strategy_weight = 0.30
                bot._signal_warmed = True
            return {"ok": True}

        bot.step = _step
        return bot

    mgr = MultiSymbolBotManager.__new__(MultiSymbolBotManager)
    mgr.exchange_adapter = None
    mgr.portfolio_allocator = SimpleNamespace(max_open_positions=6)
    mgr.sleeve_c_symbols = {"NEAR/USDT", "SOL/USDT"}
    mgr._step_cycle_count = 0
    mgr._last_corr_matrix = {}
    mgr._last_regime_allocation = None
    mgr._btc_df_ttl_cache = {}
    mgr.bots = {
        "ETH/USDT": _make_bot("ETH/USDT", "CONTINUOUS_REBALANCE_MAKER", _ActiveStrat(), pos=0.5, side="LONG"),
        "XRP/USDT": _make_bot("XRP/USDT", "MAKER_ENTRY_TAKER_SL", _ActiveStrat(), pos=0.0, side="FLAT"),
        "NEAR/USDT": _make_bot("NEAR/USDT", "CONTINUOUS_REBALANCE_MAKER", _PassiveStrat(), pos=5.0, side="SHORT"),
        "SOL/USDT": _make_bot("SOL/USDT", "CONTINUOUS_REBALANCE_MAKER", _PassiveStrat(), pos=2.0, side="LONG"),
    }
    mgr.sync_external_positions = lambda: None
    mgr._load_cached_daily_close_panel = lambda: pd.DataFrame()
    mgr.active_positions_notional = lambda _mp=None: {}
    mgr._compute_portfolio_equity = lambda _mp=None: 4600.0
    mgr._bot_mark_equity = lambda _b, _mp=None: 4600.0
    mgr.evaluate_portfolio_gate = lambda *_a, **_kw: SimpleNamespace(allowed=True, approved_notional_usdt=1000.0, reason="OK")

    r1 = mgr.step_all(mark_prices={"ETH/USDT": 100.0, "XRP/USDT": 1.0, "NEAR/USDT": 2.0, "SOL/USDT": 50.0})
    assert r1["NEAR/USDT"].get("skipped_by_cold_start_warmup") is True
    assert r1["SOL/USDT"].get("skipped_by_cold_start_warmup") is True
    assert mgr.bots["NEAR/USDT"]._step_calls == []
    assert mgr._last_regime_allocation is None

    dates = pd.date_range("2026-06-01", periods=100, freq="D")
    idx_steps = np.arange(100, dtype=float)
    chop_panel = pd.DataFrame(
        {
            "ETH/USDT": 100.0 + 3.0 * np.sin(idx_steps * 1.4),
            "XRP/USDT": 1.0 + 0.03 * np.cos(idx_steps * 1.4),
            "NEAR/USDT": 5.0 + 0.15 * np.sin(idx_steps * 1.7),
            "SOL/USDT": 50.0 + 1.5 * np.cos(idx_steps * 1.7),
        },
        index=dates,
    )
    trend_panel = pd.DataFrame(
        {
            "ETH/USDT": 100.0 * np.exp(0.015 * idx_steps),
            "XRP/USDT": 1.0 * np.exp(0.012 * idx_steps),
            "NEAR/USDT": 5.0 * np.exp(0.010 * idx_steps),
            "SOL/USDT": 50.0 * np.exp(0.014 * idx_steps),
        },
        index=dates,
    )
    rng = np.random.default_rng(7)
    base_rets = rng.normal(0.0, 0.004, size=(100, 4))
    base_rets[-15:, :] = rng.normal(0.0, 0.08, size=(15, 4))
    hv_panel = pd.DataFrame(100.0 * np.exp(np.cumsum(base_rets, axis=0)), index=dates, columns=["ETH/USDT", "XRP/USDT", "NEAR/USDT", "SOL/USDT"])

    sa_w = {"ETH/USDT": 0.40}
    sb_w = {"XRP/USDT": 0.25}
    sc_w = {"NEAR/USDT": 0.30, "SOL/USDT": -0.30}

    res_chop = mgr.compute_multi_sleeve_netted_targets(close_panel_df=chop_panel, sleeve_a_weights=sa_w, sleeve_b_weights=sb_w, sleeve_c_weights=sc_w)
    res_trend = mgr.compute_multi_sleeve_netted_targets(close_panel_df=trend_panel, sleeve_a_weights=sa_w, sleeve_b_weights=sb_w, sleeve_c_weights=sc_w)
    res_hv = mgr.compute_multi_sleeve_netted_targets(close_panel_df=hv_panel, sleeve_a_weights=sa_w, sleeve_b_weights=sb_w, sleeve_c_weights=sc_w)

    assert res_chop["regime"]["regime"] == "CHOP_RANGE"
    assert res_trend["regime"]["regime"] == "STRONG_TREND"
    assert res_hv["regime"]["regime"] == "HIGH_VOL_STRESS"
    assert res_chop["budget_allocation"]["budgets"]["sleeve_c_neutral"] > res_trend["budget_allocation"]["budgets"]["sleeve_c_neutral"]
    assert res_trend["budget_allocation"]["budgets"]["sleeve_a_trend"] > res_chop["budget_allocation"]["budgets"]["sleeve_a_trend"]
    assert res_chop["live_order_entry_approved"] is False
    assert res_trend["live_order_entry_approved"] is False
    assert res_hv["live_order_entry_approved"] is False

    mgr.bots["ETH/USDT"]._signal_warmed = True
    mgr.bots["XRP/USDT"]._signal_warmed = True
    mgr.bots["NEAR/USDT"]._netted_target_weight_override = 0.25
    monkeypatch.setenv("CRYPTO_VENUE", "BITUNIX_LIVE")
    mgr._last_regime_allocation = None
    mgr.compute_multi_sleeve_netted_targets = lambda **_kw: (_ for _ in ()).throw(AssertionError("BITUNIX_LIVE must block Sleeve C netting"))
    r_bitunix = mgr.step_all(mark_prices={"ETH/USDT": 100.0, "XRP/USDT": 1.0, "NEAR/USDT": 2.0, "SOL/USDT": 50.0})
    assert r_bitunix["NEAR/USDT"]["ok"] is True
    assert mgr.bots["NEAR/USDT"]._netted_target_weight_override == 0.0
    assert mgr._last_regime_allocation is None


def _build_synthetic_surrogate_db(db_path: Path, n_rows: int = 240, *, noisy_corr: bool = False) -> None:
    rng = np.random.default_rng(123 if not noisy_corr else 999)
    with closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute(
            """
            CREATE TABLE funnel_reference_db (
                sim_hash TEXT,
                expression TEXT,
                skeleton TEXT,
                settings_json TEXT,
                dataset_id TEXT,
                probe TEXT,
                stage TEXT,
                alpha_id TEXT,
                outcome TEXT,
                reason TEXT,
                sharpe REAL,
                fitness REAL,
                turnover REAL,
                margin REAL,
                updated_at TEXT
            )
            """
        )
        t0 = datetime(2026, 10, 1, tzinfo=timezone.utc)
        rows = []
        fields = ["cashflow_op", "ebitda", "sales", "assets", "close", "vwap", "returns", "adv20"]
        regions = ["USA", "EUR", "IND", "GLB"]
        for i in range(n_rows):
            reg = regions[i % len(regions)]
            dly = 0 if (reg == "USA" and i % 3 == 0) else 1
            feat_flag = (i % 5 == 0)
            is_corr_fail = bool(feat_flag if not noisy_corr else rng.integers(0, 2))
            if feat_flag:
                expr = f"rank(ts_decay_linear({fields[i % 2]}, {5 + (i % 10)}))"
                ds = "fundamental6"
            else:
                f_a = fields[2 + (i % 4)]
                f_b = fields[4 + (i % 4)]
                expr = f"vector_neut(group_rank(ts_zscore({f_a}, {20 + (i % 40)}), subindustry), rank({f_b}))"
                ds = "model10" if i % 2 == 0 else "pv1"
            if is_corr_fail:
                outc = "FAILED_CORR"
                rsn = "PROD_CORRELATION=0.82"
                sh = 1.85
                fit = 1.15
            else:
                outc = "PASSED" if (i % 3 != 0) else "REJECTED"
                rsn = "PASS" if outc == "PASSED" else "LOW_SHARPE"
                sh = 2.15 if outc == "PASSED" else 0.85
                fit = 1.45 if outc == "PASSED" else 0.40
            ts = (t0 + timedelta(hours=i * 2)).isoformat()
            rows.append(
                (
                    f"sh_{i}",
                    expr,
                    expr,
                    json.dumps({"region": reg, "delay": dly, "neutralization": "SUBINDUSTRY", "decay": 4, "truncation": 0.04}),
                    ds,
                    "PROBE",
                    "STAGE2" if outc in ("FAILED_CORR", "PASSED") else "STAGE1",
                    f"A_{i:04d}",
                    outc,
                    rsn,
                    sh,
                    fit,
                    0.12,
                    0.001,
                    ts,
                )
            )
        conn.executemany(
            "INSERT INTO funnel_reference_db VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )
        conn.commit()


def test_p587_corrmodel_oof_prior_shift_rollback_and_loop_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from quant_core.continuous_feedback_engine import run_brain_feedback_cycle
    from worldquant_brain.local_alpha_prescreener import (
        _SURROGATE_CACHE,
        _SURROGATE_CACHE_LOCK,
        apply_causal_prior_shift,
        refresh_corr_prior_shift_buffer,
        score_alpha_with_surrogate,
        train_brain_surrogate_models,
    )

    db_path = tmp_path / "alpha_vault.db"
    model_dir = tmp_path / "models"
    _build_synthetic_surrogate_db(db_path, n_rows=260, noisy_corr=False)

    res = train_brain_surrogate_models(db_path, model_dir=model_dir)
    assert res["ok"] is True
    assert res["saved"] is True
    assert 0.0 <= float(res["corr_auc"]) <= 1.0
    assert 0.0 <= float(res["corr_ece"]) <= 1.0

    pkl_path = model_dir / "brain_surrogate_prescreener.pkl"
    meta_path = model_dir / "brain_surrogate_prescreener.json"
    art = pickle.loads(pkl_path.read_bytes())
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert "corr_auc" in meta

    if isinstance(art.get("corr_prior_shift"), dict) and art["corr_prior_shift"].get("enabled"):
        test_expr = "vector_neut(group_rank(ts_zscore(sales, 25), subindustry), rank(close))"
        scored = score_alpha_with_surrogate(test_expr, region="USA", dataset_id="model10", delay=0, model_dir=model_dir)
        assert scored["surrogate_active"] is True
        cps = art["corr_prior_shift"]
        hist = (cps.get("recent_labels_by_region") or {}).get("USA")
        use_hist = hist if (isinstance(hist, list) and len(hist) >= int(cps.get("min_obs") or 12)) else list(cps.get("recent_labels_global") or [])
        assert isinstance(use_hist, list)
        p_chk = apply_causal_prior_shift(
            0.5,
            float(cps.get("train_prior") or 0.25),
            use_hist,
            damp=float(cps.get("damp") or 0.75),
            min_obs=int(cps.get("min_obs") or 12),
            window=int(cps.get("window") or 30),
            pseudo_count=float(cps.get("pseudo_count") or 4.0),
        )
        assert 0.0 <= p_chk <= 1.0

    art_incumbent = dict(art)
    art_incumbent["corr_auc"] = 0.92
    art_incumbent["corr_ece"] = 0.02
    art_incumbent["corr_brier"] = 0.05
    art_incumbent["corr_prior_shift"] = {
        "enabled": True,
        "estimator_kind": "xgb_prior_shift",
        "train_prior": 0.33,
        "damp": 0.75,
        "min_obs": 12,
        "window": 30,
        "pseudo_count": 4.0,
        "recent_labels_global": [0, 1],
        "recent_labels_by_region": {"USA": [0]},
    }
    art_incumbent["estimator_kind"] = "xgb_prior_shift"
    incumbent_corr_bytes = pickle.dumps(art_incumbent["corr_model"])
    incumbent_pass_bytes = pickle.dumps(art_incumbent["pass_model"])
    pkl_path.write_bytes(pickle.dumps(art_incumbent, protocol=pickle.HIGHEST_PROTOCOL))
    meta_incumbent = dict(meta)
    meta_incumbent.update({"corr_auc": 0.92, "corr_ece": 0.02, "corr_brier": 0.05, "estimator_kind": "xgb_prior_shift"})
    meta_path.write_text(json.dumps(meta_incumbent, indent=2), encoding="utf-8")

    noisy_db = tmp_path / "noisy_vault.db"
    _build_synthetic_surrogate_db(noisy_db, n_rows=260, noisy_corr=True)
    res_reg = train_brain_surrogate_models(noisy_db, model_dir=model_dir)
    assert res_reg["ok"] is True
    assert res_reg["corr_saved"] is False
    art_after_reg = pickle.loads(pkl_path.read_bytes())
    assert pickle.dumps(art_after_reg["corr_model"]) == incumbent_corr_bytes
    pass_after_reg_bytes = pickle.dumps(art_after_reg["pass_model"])

    ref_res = refresh_corr_prior_shift_buffer(db_path, model_dir=model_dir)
    assert ref_res["ok"] is True
    art_ref = pickle.loads(pkl_path.read_bytes())
    assert pickle.dumps(art_ref["corr_model"]) == incumbent_corr_bytes
    assert pickle.dumps(art_ref["pass_model"]) == pass_after_reg_bytes
    assert art_ref["corr_prior_shift"]["train_prior"] == 0.33
    assert len(art_ref["corr_prior_shift"]["recent_labels_global"]) > 2
    with _SURROGATE_CACHE_LOCK:
        assert _SURROGATE_CACHE.get("path") != str(pkl_path)

    state_dir = tmp_path / "fb_state"
    (state_dir / "models").mkdir(parents=True)
    fb_db = state_dir / "alpha_vault.db"
    _build_synthetic_surrogate_db(fb_db, n_rows=180, noisy_corr=False)
    (state_dir / "models" / "brain_surrogate_prescreener.pkl").write_bytes(pkl_path.read_bytes())
    (state_dir / "models" / "brain_surrogate_prescreener.json").write_text(
        json.dumps({"train_rows": 60, "val_rows": 20, "corr_auc": 0.60, "corr_ece": 0.22, "oof_corr_auc": 0.58, "oof_corr_ece": 0.25}),
        encoding="utf-8",
    )
    train_calls = {"n": 0}
    monkeypatch.setattr(
        "worldquant_brain.local_alpha_prescreener.train_brain_surrogate_models",
        lambda *_a, **_kw: train_calls.__setitem__("n", train_calls["n"] + 1) or {"ok": True, "saved": False, "pass_saved": False, "corr_saved": False},
    )
    monkeypatch.setattr(
        "worldquant_brain.local_alpha_prescreener.refresh_corr_prior_shift_buffer",
        lambda *_a, **_kw: {"ok": True, "refreshed": True},
    )
    c1 = run_brain_feedback_cycle(base_dir=tmp_path, state_dir=state_dir)
    assert train_calls["n"] == 1
    assert c1["retrained"] is False
    c2 = run_brain_feedback_cycle(base_dir=tmp_path, state_dir=state_dir)
    assert train_calls["n"] == 1
    assert c2["should_retrain"] is False


def test_p587_triage_incremental_funnel_sync_and_tier_c_repromotion(tmp_path: Path) -> None:
    from worldquant_brain import ai_tuned_triage_index as triage

    pool_dir = tmp_path / "ai_tuned_alphas"
    pool_dir.mkdir(parents=True)
    vault_db = tmp_path / "alpha_vault.db"
    idx_db = tmp_path / "ai_tuned_triage_index.sqlite"
    model_dir = tmp_path / "models"
    model_dir.mkdir()

    batch_file = pool_dir / "ai_tuned_batch_20261227_test.json"
    cands = [
        {
            "expression": "winsorize(zscore(ts_rank(cashflow_op, 20)), std=3.0)",
            "dataset_id": "fundamental6",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 0, "decay": 2, "neutralization": "FAST", "truncation": 0.04},
        },
        {
            "expression": "winsorize(zscore(ts_rank(sales, 25)), std=3.0)",
            "dataset_id": "fundamental6",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 0, "decay": 2, "neutralization": "CROWDING", "truncation": 0.04},
        },
        {
            "expression": "winsorize(zscore(ts_rank(ebitda, 30)), std=3.0)",
            "dataset_id": "fundamental6",
            "settings": {"region": "EUR", "universe": "TOP2500", "delay": 1, "decay": 4, "neutralization": "SUBINDUSTRY", "truncation": 0.05},
        },
    ]
    raw_bytes = json.dumps({"batch_id": "p587_triage", "candidates": cands}, indent=2).encode("utf-8")
    batch_file.write_bytes(raw_bytes)
    before_sha = hashlib.sha256(batch_file.read_bytes()).hexdigest()

    with closing(sqlite3.connect(str(vault_db))) as vc:
        vc.execute("CREATE TABLE ai_tuned_ingest_history (candidate_hash TEXT PRIMARY KEY)")
        vc.execute(
            "CREATE TABLE funnel_reference_db (sim_hash TEXT, expression TEXT, skeleton TEXT, settings_json TEXT, dataset_id TEXT, probe TEXT, stage TEXT, alpha_id TEXT, outcome TEXT, reason TEXT, sharpe REAL, fitness REAL, turnover REAL, margin REAL, updated_at TEXT)"
        )
        vc.commit()

    rep_build = triage.build_ai_tuned_triage_index(
        pool_dir=pool_dir,
        vault_db_path=vault_db,
        index_path=idx_db,
        report_path=tmp_path / "triage_report.json",
        feedback_path=tmp_path / "missing_fb.json",
        surrogate_model_dir=model_dir,
    )
    assert "tier_counts" in rep_build
    assert rep_build["unique_candidates"] == 3

    with closing(sqlite3.connect(str(idx_db))) as ic:
        cols = {r[1] for r in ic.execute("PRAGMA table_info(ai_tuned_triage)").fetchall()}
        assert "canon_norm" in cols
        all_rows = ic.execute("SELECT candidate_hash, canon_norm, region, delay, batch_file FROM ai_tuned_triage").fetchall()
        assert len(all_rows) == 3
        h_ingest = all_rows[0][0]
        h_funnel = all_rows[1][0]
        h_tier_c = all_rows[2][0]
        old_ts = (datetime.now(timezone.utc) - timedelta(hours=48)).isoformat()
        ic.execute("UPDATE ai_tuned_triage SET tier = 'C', reason = 'C:CORR_MODEL_HIGH', corr_risk = 0.25, indexed_at_utc = ? WHERE candidate_hash = ?", (old_ts, h_tier_c))
        ic.commit()

    with closing(sqlite3.connect(str(vault_db))) as vc:
        vc.execute("INSERT INTO ai_tuned_ingest_history VALUES (?)", (h_ingest,))
        vc.execute(
            "INSERT INTO funnel_reference_db VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "sim_f1",
                cands[1]["expression"],
                "",
                json.dumps({"region": "USA", "delay": 0}),
                "fundamental6",
                "",
                "STAGE1",
                "AF1",
                "REJECTED",
                "LOW_SHARPE",
                1.1,
                0.7,
                0.15,
                0.001,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        vc.commit()

    rep_inc = triage.update_ai_tuned_triage_incremental(
        pool_dir=pool_dir,
        vault_db_path=vault_db,
        index_path=idx_db,
        surrogate_model_dir=model_dir,
    )
    assert rep_inc["ok"] is True
    assert rep_inc["marked_simulated_x"] >= 2
    assert rep_inc["tier_c_cooled_repromoted"] >= 1

    with closing(sqlite3.connect(str(idx_db))) as ic:
        tiers = dict(ic.execute("SELECT candidate_hash, tier FROM ai_tuned_triage").fetchall())
    assert tiers[h_ingest] == "X"
    assert tiers[h_funnel] == "X"
    assert tiers[h_tier_c] in ("A", "B")
    assert hashlib.sha256(batch_file.read_bytes()).hexdigest() == before_sha


def test_p587_windows_cross_process_locks_and_atomic_write(tmp_path: Path) -> None:
    from quant_core.io_utils import atomic_write_json
    from scripts.headless_crypto_bot import acquire_single_instance_lock, release_single_instance_lock
    from worldquant_brain.auth_session import _cross_process_file_lock

    lock_path = tmp_path / "test_state.lock"
    if os.name == "nt":
        import msvcrt

        lock_path.write_bytes(b"\0")
        fh = open(lock_path, "r+b")
        try:
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            with pytest.raises(TimeoutError):
                with _cross_process_file_lock(lock_path, timeout_sec=0.25):
                    pass
        finally:
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            fh.close()

    with _cross_process_file_lock(lock_path, timeout_sec=0.5):
        assert lock_path.exists()

    json_dst = tmp_path / "atomic_target.json"
    real_replace = os.replace
    attempts = {"n": 0}

    def _flaky_replace(src, dst):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise PermissionError(13, "Access is denied", None, 5)
        if attempts["n"] == 2:
            err = OSError(13, "Sharing violation")
            err.winerror = 32
            raise err
        return real_replace(src, dst)

    with patch("quant_core.io_utils.os.replace", side_effect=_flaky_replace), patch("quant_core.io_utils.time.sleep"):
        atomic_write_json(json_dst, {"p587": True, "ok": 1}, max_retries=5)

    assert attempts["n"] == 3
    raw_bytes = json_dst.read_bytes()
    assert not raw_bytes.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" not in raw_bytes
    assert json.loads(raw_bytes.decode("utf-8")) == {"p587": True, "ok": 1}

    inst_lock = tmp_path / "crypto_bot.lock"
    h1 = acquire_single_instance_lock(inst_lock)
    try:
        with pytest.raises(RuntimeError):
            acquire_single_instance_lock(inst_lock)
    finally:
        release_single_instance_lock(h1)
    h2 = acquire_single_instance_lock(inst_lock)
    release_single_instance_lock(h2)


def test_p587_post_mortem_multi_tier_scan_and_intact_gates(tmp_path: Path) -> None:
    from worldquant_brain.d0_and_ast_engine import SQLiteEVPriorityQueue
    from worldquant_brain.post_mortem_repair import run_post_mortem_auto_repair

    db_path = tmp_path / "alpha_vault.db"
    q_path = tmp_path / "ev_priority_queue.db"
    fb_path = tmp_path / "failed_checks_feedback.json"
    rep_path = tmp_path / "post_mortem_report.json"

    fb_path.write_text(json.dumps({"recent_failures": []}), encoding="utf-8")
    t_old = (datetime.now(timezone.utc) - timedelta(days=5)).isoformat()
    with closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute(
            "CREATE TABLE funnel_reference_db (alpha_id TEXT, expression TEXT, settings_json TEXT, reason TEXT, outcome TEXT, sharpe REAL, turnover REAL, dataset_id TEXT, updated_at TEXT)"
        )
        conn.execute(
            "CREATE TABLE brain_candidate_pool (alpha_id TEXT PRIMARY KEY, expression TEXT, sharpe REAL, fitness REAL, turnover REAL, margin REAL, score REAL, candidate_date TEXT, status TEXT, created_at TEXT)"
        )
        conn.execute(
            "INSERT INTO funnel_reference_db VALUES (?,?,?,?,?,?,?,?,?)",
            (
                "PM_T2_1",
                "group_rank(winsorize(ts_zscore(sales, 20), std=3.0), industry)",
                json.dumps({"region": "USA", "delay": 1, "neutralization": "INDUSTRY", "decay": 4, "truncation": 0.05}),
                "PROD_CORRELATION=0.81",
                "SUBMIT_FAILED",
                1.75,
                0.14,
                "fundamental6",
                t_old,
            ),
        )
        conn.commit()

    q = SQLiteEVPriorityQueue(q_path)
    q.record_negative("pm_dummy_neg", "POST_MORTEM", "LINT_FAIL", expression="rank(close)", region="USA")
    q.close()

    rep = run_post_mortem_auto_repair(
        db_path=db_path,
        feedback_path=fb_path,
        queue_db_path=q_path,
        vault_path=tmp_path / "missing_vault.json",
        out_report_path=rep_path,
        max_repairs=20,
    )
    assert rep["sources_scanned"] >= 1
    assert rep["survivors_count"] >= 1
    assert rep_path.is_file()


def test_p587_superalpha_optimizer_wiring_and_usa_d0_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from worldquant_brain import ast_genetic_synthesizer as genetic
    from worldquant_brain import marginal_usd_allocator as mua
    from worldquant_brain import superalpha_optimizer as sa_opt
    from worldquant_brain.d0_and_ast_engine import validate_usa_d0_expression
    from worldquant_brain.fastexpr_linter import lint_fastexpr

    db_path = tmp_path / "alpha_vault.db"
    with closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute("CREATE TABLE brain_candidate_pool (alpha_id TEXT, expression TEXT, sharpe REAL, fitness REAL, turnover REAL, status TEXT)")
        conn.execute("CREATE TABLE qualified_alpha_archive (alpha_id TEXT, expression TEXT, sharpe REAL, fitness REAL, turnover REAL, settings_json TEXT, source TEXT)")
        conn.execute("CREATE TABLE brain_daily_submissions (alpha_id TEXT, submitted_date TEXT, created_at TEXT, submission_type TEXT, region TEXT, delay INTEGER, pyramid_category TEXT)")
        conn.execute("CREATE TABLE active_alpha_pnl_cache (alpha_id TEXT PRIMARY KEY, pnl_diffs_json TEXT)")
        conn.execute("CREATE TABLE funnel_reference_db (alpha_id TEXT, expression TEXT, sharpe REAL, fitness REAL, turnover REAL, outcome TEXT, settings_json TEXT, dataset_id TEXT, reason TEXT)")
        rng_pnl = np.random.default_rng(587)
        conn.execute("INSERT INTO active_alpha_pnl_cache VALUES (?, ?)", ("SA1", json.dumps(np.round(rng_pnl.normal(0.001, 0.01, 45), 6).tolist())))
        conn.execute("INSERT INTO active_alpha_pnl_cache VALUES (?, ?)", ("SA2", json.dumps(np.round(rng_pnl.normal(0.001, 0.01, 45), 6).tolist())))
        samples = [
            ("SA1", "group_rank(ts_zscore(cashflow_op, 20), subindustry)", 2.2, 1.4, 0.12, "SUBMITTED", '{"region":"USA","delay":1}', "fnd6"),
            ("SA2", "group_rank(ts_delta(ebitda, 10), industry)", 2.0, 1.3, 0.15, "SUBMITTED", '{"region":"IND","delay":1}', "fnd1"),
            ("SA3", "vector_neut(rank(vwap - close), rank(returns))", 1.9, 1.2, 0.18, "SUBMITTED", '{"region":"EUR","delay":1}', "pv1"),
            ("LLz6XbW9", "group_rank(winsorize(divide(ts_backfill(sales, 60), add(abs(ts_backfill(assets, 60)), 1.0)), std=3.0), industry)", 1.52, 1.02, 0.0752, "FAILED_CORR", '{"region":"USA","delay":0,"neutralization":"FAST","decay":4,"truncation":0.04}', "fundamental"),
        ]
        for aid, expr, sh, fit, tv, st, sj, ds in samples:
            conn.execute("INSERT INTO brain_candidate_pool VALUES (?,?,?,?,?,?)", (aid, expr, sh, fit, tv, st))
            conn.execute("INSERT INTO qualified_alpha_archive VALUES (?,?,?,?,?,?,?)", (aid, expr, sh, fit, tv, sj, ds))
        conn.commit()

    sim_out = tmp_path / "superalpha_portfolio_sim_p587.json"
    rep_sa = sa_opt.run_superalpha_optimization(
        vault_db_path=db_path,
        telemetry_path=tmp_path / "missing_tel.json",
        survey_audit_path=tmp_path / "missing_survey.json",
        kb_summary_path=tmp_path / "missing_kb.json",
        output_path=sim_out,
    )
    assert rep_sa["ok"] is True
    assert sim_out.is_file()
    assert "account_correlation_matrix" in rep_sa
    assert "pyramid_osmosis_gap_map" in rep_sa
    assert "superalpha_simulation" in rep_sa
    fam_w = sa_opt.get_superalpha_family_weights(sim_path=sim_out)
    assert isinstance(fam_w, dict) and "USA|D0|fundamental" in fam_w

    monkeypatch.setattr(
        mua,
        "evaluate_marginal_usd_bandit",
        lambda **_kw: {
            "ok": True,
            "counterfactual_replay": {"static_mean_emv_per_sim": 0.01, "bandit_top_quartile_mean_emv_per_sim": 0.02},
            "top_15_arms_ucb": [{"region": "USA", "delay": 0, "category": "fundamental", "expected_marginal_usd_score": 0.2}],
            "all_arms_ucb": [{"region": "USA", "delay": 0, "category": "fundamental", "expected_marginal_usd_score": 0.2}],
        },
    )
    blended = mua.compute_blended_marginal_prior_multipliers(
        output_path=tmp_path / "blended.json",
        superalpha_sim_path=sim_out,
    )
    assert blended["superalpha_weights_applied"] is True
    assert blended["blended_multipliers"]["USA|D0|fundamental"] >= 1.15

    gen_rep = genetic.run_ast_genetic_synthesis(
        vault_db_path=db_path,
        surrogate_model_dir=tmp_path,
        batch_output_path=tmp_path / "gen_batch.json",
        report_output_path=tmp_path / "gen_rep.json",
        targeted_parent_ids=["LLz6XbW9"],
        superalpha_sim_path=sim_out,
    )
    assert "selected_elites_total" in gen_rep
    assert gen_rep["advisor_arm_weights_applied"] is True
    assert "LLz6XbW9" in gen_rep["targeted_parents_loaded"]

    llz_expr = "group_rank(winsorize(divide(ts_backfill(sales, 60), add(abs(ts_backfill(assets, 60)), 1.0)), std=3.0), industry)"
    llz_sett = {"region": "USA", "delay": 0, "universe": "TOP3000", "neutralization": "FAST", "decay": 4, "truncation": 0.04}
    assert lint_fastexpr(llz_expr, llz_sett, consultant_mode=True)["ok"] is True
    assert validate_usa_d0_expression(llz_expr, llz_sett)["ok"] is True

    targeted_batch = ROOT / "ai_tuned_alphas" / "ai_tuned_batch_20261227_usa_d0_targeted_p587.json"
    assert targeted_batch.is_file()
    batch_obj = json.loads(targeted_batch.read_text(encoding="utf-8"))
    batch_cands = batch_obj.get("candidates") or []
    assert len(batch_cands) >= 1
    for item in batch_cands:
        assert lint_fastexpr(item["expression"], item["settings"], consultant_mode=True)["ok"] is True
        if str(item["settings"].get("region")).upper() == "USA" and int(item["settings"].get("delay", 1)) == 0:
            assert validate_usa_d0_expression(item["expression"], item["settings"])["ok"] is True


def test_p587_crypto_digital_twin_and_research_frontier_gates(tmp_path: Path) -> None:
    from crypto_trading import digital_twin as dt_mod
    from crypto_trading import research_frontier_p587 as rf_mod

    db_p = tmp_path / "system_state.db"
    since_dt = datetime(2026, 12, 23, 0, 0, tzinfo=timezone.utc)
    t_inc_ms = int(datetime(2026, 12, 24, 8, 0, tzinfo=timezone.utc).timestamp() * 1000)
    with closing(sqlite3.connect(str(db_p))) as conn:
        conn.execute(
            "CREATE TABLE orders (id INTEGER PRIMARY KEY, exchange_order_id TEXT, symbol TEXT, side TEXT, order_type TEXT, status TEXT, price REAL, amount REAL, cost REAL, fee REAL, reason TEXT, timestamp TEXT)"
        )
        conn.execute(
            "CREATE TABLE idempotent_orders (client_order_id TEXT PRIMARY KEY, exchange_order_id TEXT, symbol TEXT, side TEXT, order_type TEXT, amount REAL, price REAL, state TEXT, error_message TEXT, created_at TEXT, updated_at TEXT)"
        )
        conn.execute(
            "CREATE TABLE trade_logs (id INTEGER PRIMARY KEY, symbol TEXT, action TEXT, side TEXT, price REAL, amount REAL, pnl REAL, pnl_pct REAL, reason TEXT, timestamp TEXT, exchange_order_id TEXT)"
        )
        conn.execute(
            "CREATE TABLE exchange_income_events (event_key TEXT PRIMARY KEY, tran_id TEXT, symbol TEXT, income_type TEXT, income REAL, asset TEXT, event_time_ms INTEGER)"
        )
        conn.execute("INSERT INTO orders VALUES (1,'o1','ETH/USDT','BUY','LIMIT','FILLED',2000.0,1.0,2000.0,0.40,'rebal','2026-12-24 00:00:00')")
        conn.execute("INSERT INTO idempotent_orders VALUES ('c1','o2','ETH/USDT','SELL','LIMIT',0.5,2010.0,'CANCELED','','2026-12-24 04:00:00','2026-12-24 04:00:00')")
        conn.execute("INSERT INTO exchange_income_events VALUES ('k1','t1','ETHUSDT','FUNDING_FEE',-0.15,'USDT',?)", (t_inc_ms,))
        conn.commit()

    hb_p = tmp_path / "crypto_bot_heartbeat.json"
    hb_p.write_text(
        json.dumps(
            {
                "cycle": 410,
                "initial_equity_usdt": 4600.0,
                "total_equity_usdt": 4632.0,
                "execution_quality": {"maker_fills": 14, "taker_fills": 0, "cancels": 3, "replaces": 2, "adverse_pauses": 1, "mean_is_bps": 1.2},
            }
        ),
        encoding="utf-8",
    )

    live = dt_mod.load_live_telemetry(db_path=db_p, heartbeat_path=hb_p, since_utc="2026-12-23T00:00:00Z")
    assert live["heartbeat"]["cycle"] == 410
    assert len(live["orders"]) == 1
    assert len(live["idempotent_orders"]) == 1

    bar_idx = pd.date_range(since_dt, periods=12, freq="4h")
    close_panel = pd.DataFrame({"ETHUSDT": np.linspace(1990.0, 2040.0, len(bar_idx))}, index=bar_idx)
    fake_replay = {
        "ok": True,
        "window_end_utc": bar_idx[-1].isoformat().replace("+00:00", "Z"),
        "close_panel": close_panel,
        "ideal_frictionless_model": {"net_pnl_usdt": 50.0, "gross_pnl_usdt": 50.0, "turnover_notional_usdt": 4000.0, "fee_usdt": 0.0, "slippage_usdt": 0.0, "funding_pnl_usdt": 0.0},
        "deadband_and_min_notional_model": {"net_pnl_usdt": 44.0, "gross_pnl_usdt": 46.0, "turnover_notional_usdt": 3200.0, "fee_usdt": -1.5, "slippage_usdt": -0.5, "funding_pnl_usdt": -0.1, "deadband_hold_count": 3, "min_notional_hold_count": 1},
        "real_funding_model": {"net_pnl_usdt": 43.0, "gross_pnl_usdt": 46.0, "funding_pnl_usdt": -0.1, "bar_curve": []},
        "extra_1bar_latency_model": {"net_pnl_usdt": 41.0, "gross_pnl_usdt": 44.0},
    }
    drift_res = dt_mod.decompose_live_vs_replay_drift(live, fake_replay)
    drift = drift_res["five_drift_components"]
    for key in (
        "signal_latency_drift",
        "deadband_and_min_notional_drift",
        "maker_queue_miss_opportunity_cost",
        "fee_and_slippage_drift",
        "funding_settlement_drift",
    ):
        assert key in drift
        assert "usdt" in drift[key]

    with patch("crypto_trading.digital_twin.run_causal_offline_replay", return_value=fake_replay):
        dt_rep = dt_mod.build_digital_twin_report(
            db_path=db_p,
            heartbeat_path=hb_p,
            out_path=tmp_path / "dt_report.json",
        )
    assert dt_rep["live_order_entry_approved"] is False
    assert (tmp_path / "dt_report.json").is_file()

    rng = np.random.default_rng(587)
    n_bars = 240
    ret_mat = rng.normal(0.0002, 0.012, size=(n_bars, 8))
    half_n = n_bars // 2
    ret_mat[:half_n, 0] = 0.004 + rng.normal(0.0, 0.004, size=half_n)
    ret_mat[half_n:, 0] = -0.004 + rng.normal(0.0, 0.004, size=n_bars - half_n)
    pbo_overfit = rf_mod.compute_cscv_pbo(ret_mat, n_blocks=8)
    assert 0.0 <= pbo_overfit <= 1.0
    assert pbo_overfit >= 0.20

    ret_consistent = rng.normal(0.0, 0.012, size=(n_bars, 8))
    ret_consistent[:, 0] = 0.004 + rng.normal(0.0, 0.003, size=n_bars)
    pbo_clean = rf_mod.compute_cscv_pbo(ret_consistent, n_blocks=8)
    assert pbo_clean < 0.20

    mc_dir = tmp_path / "market_cache"
    mc_dir.mkdir(parents=True)
    n_mc = 560
    t0_ms = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    open_ms = t0_ms + np.arange(n_mc, dtype="int64") * 14_400_000
    for s_idx, sym in enumerate(("BTCUSDT", "ETHUSDT", "XRPUSDT", "SUIUSDT")):
        px = 100.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.01, size=n_mc) + 0.0003 * np.sin(np.arange(n_mc) / (8 + s_idx))))
        df_4h = pd.DataFrame(
            {
                "OpenTime": open_ms,
                "Open": px * 0.999,
                "High": px * 1.005,
                "Low": px * 0.995,
                "Close": px,
                "Volume": np.full(n_mc, 1000.0),
                "QuoteVol": px * 1000.0,
                "TakerBuyBaseVol": np.full(n_mc, 520.0),
            }
        )
        df_4h.to_csv(mc_dir / f"{sym}_4h_test.csv", index=False)

    ablation_out = tmp_path / "ablation.json"
    ab_rep = rf_mod.run_p587_ablation(
        market_cache_dir=mc_dir,
        windows=(560,),
        fee_rt_bps=14.0,
        out_path=ablation_out,
    )
    assert ablation_out.is_file()
    assert ab_rep["live_order_entry_approved"] is False
    assert ab_rep["strict_causality_verified"] is True
    assert ab_rep["overall_verdict"] in ("PROMOTE_RESEARCH_CANDIDATE_FOR_REVIEW", "REJECT_ALL_KEEP_BASELINE_3SLEEVE")
    for row in ab_rep["keep_vs_revert_table"]:
        if row["verdict"] == "KEEP":
            assert float(row["cscv_pbo"]) < 0.20


def test_p587_superalpha_output_path_none_does_not_overwrite_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from worldquant_brain import superalpha_optimizer as sa_opt

    db_path = tmp_path / "alpha_vault.db"
    with closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute("CREATE TABLE brain_candidate_pool (alpha_id TEXT, expression TEXT, sharpe REAL, fitness REAL, turnover REAL, status TEXT)")
        conn.execute("CREATE TABLE qualified_alpha_archive (alpha_id TEXT, expression TEXT, sharpe REAL, fitness REAL, turnover REAL, settings_json TEXT, source TEXT)")
        conn.execute("CREATE TABLE brain_daily_submissions (alpha_id TEXT, submitted_date TEXT, created_at TEXT, submission_type TEXT, region TEXT, delay INTEGER, pyramid_category TEXT)")
        conn.execute("CREATE TABLE active_alpha_pnl_cache (alpha_id TEXT PRIMARY KEY, pnl_diffs_json TEXT)")
        conn.execute("INSERT INTO brain_candidate_pool VALUES ('SA1', 'rank(close)', 2.1, 1.3, 0.12, 'SUBMITTED')")
        conn.execute("INSERT INTO qualified_alpha_archive VALUES ('SA1', 'rank(close)', 2.1, 1.3, 0.12, '{\"region\":\"USA\",\"delay\":1}', 'pv1')")
        conn.commit()

    sentinel_p = tmp_path / "superalpha_portfolio_sim_p587.json"
    sentinel_p.write_text(json.dumps({"sentinel": True}), encoding="utf-8")
    monkeypatch.setattr(sa_opt, "_DEFAULT_SIM_OUT", sentinel_p)

    rep = sa_opt.run_superalpha_optimization(
        vault_db_path=db_path,
        telemetry_path=tmp_path / "missing_tel.json",
        survey_audit_path=tmp_path / "missing_survey.json",
        kb_summary_path=tmp_path / "missing_kb.json",
        output_path=None,
    )
    assert rep["ok"] is True
    assert json.loads(sentinel_p.read_text(encoding="utf-8")) == {"sentinel": True}


def test_p587_legacy_auth_state_expired_at_est_reset(tmp_path: Path) -> None:
    client, auth_p, _ck_p = _make_auth_client(tmp_path)
    auth_p.write_text(
        json.dumps(
            {
                "utc_date": "2026-12-27",
                "biometrics_required": True,
                "auth_429_blocked_until_utc": "2026-12-27T05:05:00Z",
            }
        ),
        encoding="utf-8",
    )
    after_est = datetime(2026, 12, 27, 5, 6, tzinfo=timezone.utc)
    assert client.get_auth_blocked_until_utc(now_utc=after_est) is None
    client._check_and_record_auth_attempt(now_utc=after_est)
    updated = json.loads(auth_p.read_text(encoding="utf-8"))
    assert updated.get("biometrics_required") is False

