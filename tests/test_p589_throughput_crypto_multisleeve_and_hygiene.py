from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from unittest.mock import patch

from crypto_trading.order_manager import OrderManager


def test_p589_idempotent_orders_arrival_mid_migration_and_read(tmp_path):
    db_p = tmp_path / "legacy_sys.db"
    conn = sqlite3.connect(str(db_p))
    conn.execute(
        """
        CREATE TABLE idempotent_orders (
            client_order_id TEXT PRIMARY KEY,
            idempotency_key TEXT UNIQUE NOT NULL,
            exchange_order_id TEXT,
            symbol TEXT NOT NULL,
            side TEXT NOT NULL,
            order_type TEXT NOT NULL,
            amount REAL NOT NULL,
            price REAL,
            state TEXT NOT NULL,
            error_message TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()

    mgr = OrderManager(db_path=str(db_p))
    claim = mgr.claim_order(
        "ETH/USDT",
        "BUY",
        "LIMIT",
        0.5,
        price=1500.0,
        arrival_mid=1502.5,
        client_tag="p589_test",
    )
    assert claim["claimed"] is True
    row = mgr.get_order(claim["client_order_id"])
    assert row is not None
    assert abs(float(row["arrival_mid"]) - 1502.5) < 1e-9


def test_p589_bootstrap_approved_profile_env_sets_multisleeve(tmp_path, monkeypatch):
    from scripts.headless_crypto_bot import bootstrap_approved_profile_env

    for k in (
        "CRYPTO_STRATEGY_PROFILE",
        "CRYPTO_BOT_SYMBOLS",
        "CRYPTO_SYMBOL_TIMEFRAMES",
        "CRYPTO_SYMBOL_PROFILES",
        "CRYPTO_MULTI_SLEEVE_NETTING_ENABLED",
        "CRYPTO_SLEEVE_C_FULL_UNIVERSE",
    ):
        monkeypatch.delenv(k, raising=False)

    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    (dp / "approved_crypto_profiles.json").write_text(
        json.dumps({
            "live_order_entry_approved": False,
            "profiles": [
                {"symbol": "ETHUSDT", "timeframe": "4h", "strategy_name": "vol_target_tsmom_4h", "verdict": "PROMOTE", "full_net_return_pct": 12.0, "crypto_fitness": 1.5},
                {"symbol": "XRPUSDT", "timeframe": "4h", "strategy_name": "vol_squeeze_funding_4h", "verdict": "PROMOTE", "full_net_return_pct": 25.0, "crypto_fitness": 2.0},
                {"symbol": "LINKUSDT", "timeframe": "4h", "strategy_name": "vol_target_tsmom_4h", "verdict": "PAPER_ONLY", "full_net_return_pct": 8.0, "crypto_fitness": 1.1},
                {"symbol": "SUIUSDT", "timeframe": "4h", "strategy_name": "vol_target_tsmom_4h", "verdict": "PAPER_ONLY", "full_net_return_pct": 5.0, "crypto_fitness": 1.0},
            ],
        }),
        encoding="utf-8",
    )
    applied = bootstrap_approved_profile_env(tmp_path, force=True)
    assert applied["CRYPTO_STRATEGY_PROFILE"] == "vol_squeeze_funding_4h"
    assert applied["CRYPTO_BOT_SYMBOLS"] == "XRP/USDT,ETH/USDT,LINK/USDT,SUI/USDT"
    assert applied["CRYPTO_MULTI_SLEEVE_NETTING_ENABLED"] == "true"
    assert applied["CRYPTO_SLEEVE_C_FULL_UNIVERSE"] == "true"


def test_p589_execution_drift_uses_arrival_mid_over_limit_price(tmp_path):
    from crypto_trading.execution_drift_monitor import compute_implementation_shortfall

    db_p = tmp_path / "sys.db"
    conn = sqlite3.connect(str(db_p))
    conn.execute(
        "CREATE TABLE idempotent_orders (client_order_id TEXT PRIMARY KEY, exchange_order_id TEXT, symbol TEXT, side TEXT, order_type TEXT, amount REAL, price REAL, arrival_mid REAL)"
    )
    conn.execute(
        "CREATE TABLE orders (id INTEGER PRIMARY KEY, exchange_order_id TEXT, symbol TEXT, side TEXT, order_type TEXT, status TEXT, price REAL, amount REAL, cost REAL, fee REAL, timestamp TEXT)"
    )
    conn.execute(
        "INSERT INTO idempotent_orders VALUES ('c1', 'e1', 'ETH/USDT', 'BUY', 'LIMIT', 1.0, 1000.0, 1002.0)"
    )
    conn.execute(
        "INSERT INTO orders VALUES (1, 'e1', 'ETH/USDT', 'BUY', 'LIMIT', 'FILLED', 1000.0, 1.0, 1000.0, 0.2, '2026-12-27T00:00:00Z')"
    )
    conn.commit()
    conn.close()

    rep = compute_implementation_shortfall(db_p)
    assert rep["ok"] is True
    assert rep["matched_orders"] == 1
    assert float(rep["implementation_shortfall"]["mean_bps"]) < -15.0


def test_p589_auth_bio_ts_ignores_updated_at_contamination(tmp_path):
    src = Path("worldquant_brain/auth_session.py").read_text(encoding="utf-8")
    assert 'bio_ts = _parse_utc_iso(st.get("biometrics_set_at_utc"))' in src
    assert 'or _parse_utc_iso(st.get("updated_at_utc"))' not in src


def test_p589_source_contracts_throughput_submit_and_guards():
    ms_src = Path("worldquant_brain/miner_service.py").read_text(encoding="utf-8")
    assert '(_p434_fast_drain and (_dispatched_turn % 3 == 0))' in ms_src
    assert '_timeout_backoff["remaining"] = 2' in ms_src

    sa_src = Path("worldquant_brain/submit_api.py").read_text(encoding="utf-8")
    assert 'get_delay_submission_thresholds' in sa_src
    assert ("P589_RESERVE_BACKFILL" in sa_src) or ("P591_RESERVE_BACKFILL" in sa_src)

    mr_src = Path("crypto_trading/multi_symbol_runner.py").read_text(encoding="utf-8")
    assert "_cooled_syms" in mr_src
    assert 'self._daily_eq_peak = max(_cur_eq, _p_peak)' in mr_src

    tr_src = Path("worldquant_brain/ai_tuned_triage_index.py").read_text(encoding="utf-8")
    assert "last_eval_at_utc" in tr_src
    assert "_apply_turnover_floor_if_raw_pv" in tr_src
    assert 'if surrogate_art is None and str(_rsn or "").upper() == "C:CORR_MODEL_HIGH":' in tr_src
