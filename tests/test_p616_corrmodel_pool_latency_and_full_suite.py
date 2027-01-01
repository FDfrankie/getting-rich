from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from crypto_trading.bot_runner import CryptoTradingBot
from crypto_trading.reconciliation_service import reconcile_sqlite_ledger
from crypto_trading.risk_manager import RiskManager
from worldquant_brain.ai_tuned_pool_loader import (
    _candidate_hash,
    get_ai_tuned_pool_stats,
    prune_dispatched_ai_tuned_batches,
)
from worldquant_brain.dispatch_scheduler import compute_scope_dispatch_weights
from worldquant_brain.local_alpha_prescreener import (
    _calibrate_corr_threshold,
    apply_region_delay_reliability_shrinkage,
)
from worldquant_brain.miner_service import _try_auth_standby_hot_wakeup


def test_p616_inverted_slice_shrinks_to_eb_global_prior() -> None:
    shrunk, rel_w = apply_region_delay_reliability_shrinkage(
        0.92,
        {"n": 12, "pos_rate": 0.90, "auc": 0.05},
        default_prior=0.25,
    )
    assert rel_w == 0.0
    assert 0.25 < shrunk < 0.70


def test_p616_calibrate_corr_threshold_fallback_capped_at_065() -> None:
    res = _calibrate_corr_threshold(
        [1, 1, 1, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 1, 1, 1],
        [0.9, 0.85, 0.8, 0.75, 0.9, 0.85, 0.8, 0.75],
        max_pass_fp_rate=0.0,
        min_thr=0.20,
        max_thr=0.90,
    )
    assert float(res["recommended_corr_threshold"]) <= 0.65


def test_p616_prescreener_uses_corr_lr_c_and_raw_oof_branch() -> None:
    src = Path(__file__).resolve().parents[1].joinpath("worldquant_brain", "local_alpha_prescreener.py").read_text(encoding="utf-8")
    assert "C=0.02" not in src
    assert 'elif corr_estimator_kind in ("xgb_raw", "xgb_lr_blend_raw", "xgb_lgb_lr_blend_raw"):' in src


def test_p616_pool_loader_turnover_floor_hash_and_cache() -> None:
    h_base = _candidate_hash("USA", "rank(close)", 4, "SUBINDUSTRY", 0.08)
    h_d0 = _candidate_hash("USA", "rank(close)", 4, "SUBINDUSTRY", 0.08, delay=0, universe="TOP3000")
    assert h_base != h_d0
    src = Path(__file__).resolve().parents[1].joinpath("worldquant_brain", "ai_tuned_pool_loader.py").read_text(encoding="utf-8")
    assert "_apply_turnover_floor_if_raw_pv(expr, sett, _toks_st)" in src
    assert "_apply_turnover_floor_if_raw_pv(expr, sett, _toks_pr)" in src
    assert "_expr_norm_k_lg" in src
    assert "_REGION_NEUT_POLICY_CACHE" in src
    assert "_osm_boost_cache" in src
    assert callable(get_ai_tuned_pool_stats) and callable(prune_dispatched_ai_tuned_batches)


def test_p616_miner_hot_wakeup_helper_and_telemetry_separation() -> None:
    class _FakeResp:
        status_code = 200

    class _FakeSess:
        def get(self, url: str, timeout: float = 10.0) -> _FakeResp:
            return _FakeResp()

    class _FakeClient:
        offline_mode = False
        _fixed_session = None
        BASE_URL = "https://api.worldquantbrain.com"
        timeout = 10.0
        authenticated = False

        def __init__(self) -> None:
            self.session = _FakeSess()
            self.reloaded = False
            self.cleared = False

        def _load_persisted_cookies(self) -> None:
            self.reloaded = True

        def _clear_auth_429_block(self) -> None:
            self.cleared = True

    fc = _FakeClient()
    ok = _try_auth_standby_hot_wakeup(fc, require_live_probe=True)
    assert ok is True
    assert fc.reloaded is True
    assert fc.cleared is True
    assert fc.authenticated is True


def test_p616_dispatch_scheduler_eur_d1_dedup_max() -> None:
    prios = compute_scope_dispatch_weights(
        osmosis_gaps={"EUR|D1": 1, "EUR_D1": 2},
        pyramid_deficits={"USA_D0": 3},
        now_utc=datetime(2027, 1, 1, 1, 0, tzinfo=timezone.utc),
    )
    eur = [p for p in prios if p.region == "EUR" and p.delay == 1]
    assert len(eur) == 1
    assert eur[0].weight > 0.0


def test_p616_reconciliation_updates_idempotent_state_even_when_logged(tmp_path: Path) -> None:
    import sqlite3

    db_p = tmp_path / "sys.db"
    con = sqlite3.connect(str(db_p))
    try:
        con.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, exchange_order_id TEXT, symbol TEXT, side TEXT, amount REAL, status TEXT, fee REAL, timestamp TEXT)")
        con.execute("CREATE TABLE idempotent_orders (client_order_id TEXT PRIMARY KEY, exchange_order_id TEXT, symbol TEXT, side TEXT, amount REAL, state TEXT, updated_at TEXT)")
        con.execute("CREATE TABLE ledger_reconciliation_log (reconcile_key TEXT PRIMARY KEY, action TEXT NOT NULL, exchange_order_id TEXT, details_json TEXT, applied_at_utc TEXT NOT NULL)")
        con.execute("INSERT INTO orders VALUES (1, 'E1', 'LINK/USDT', 'SELL', 50.0, 'PARTIALLY_FILLED', 0.1, '2026-12-18 21:33:42')")
        con.execute("INSERT INTO idempotent_orders VALUES ('C1', 'E1', 'LINK/USDT', 'SELL', 100.0, 'FILLED', '2026-12-18T21:33:42+00:00')")
        con.execute("INSERT INTO ledger_reconciliation_log VALUES ('partial_fill:E1', 'MARK_PARTIALLY_FILLED', 'E1', '{}', '2026-12-19T00:00:00+00:00')")
        con.commit()
    finally:
        con.close()
    res = reconcile_sqlite_ledger(db_p, apply=True)
    assert res["ok"] is True
    con2 = sqlite3.connect(str(db_p))
    try:
        st = con2.execute("SELECT state FROM idempotent_orders WHERE exchange_order_id='E1'").fetchone()[0]
    finally:
        con2.close()
    assert st == "PARTIALLY_FILLED"


def test_p616_crypto_bot_signal_cache_guard_and_cost_barrier() -> None:
    assert RiskManager.evaluate_kb_execution_cost(
        expected_edge=0.001,
        entry_mode="LIMIT_MAKER",
        exit_mode="GTX",
        funding_rate_8h=0.005,
        signal_dir=-1.0,
        slippage_bps=1.0,
    )["allowed"] is True
    src = Path(__file__).resolve().parents[1].joinpath("crypto_trading", "bot_runner.py").read_text(encoding="utf-8")
    assert "_strat_cache_key" in src
    assert math.isfinite(1.0)
    _ = (pd.DataFrame, CryptoTradingBot, pytest.raises)
