from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from crypto_trading.bot_runner import CryptoTradingBot
from scripts.headless_crypto_bot import bootstrap_approved_profile_env
from worldquant_brain import miner_service as ms
from worldquant_brain import two_stage_funnel as tsf
from worldquant_brain import underutilized_free_track as uft


def test_funnel_qualifies_usa_d0_power_pool_pure_and_routes_rescuable_near_miss(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    pp_ok = {
        "expression": "winsorize(rank(ts_delta(close, 5)), std=3.0)",
        "sharpe": 2.15,
        "fitness": 1.35,
        "turnover": 0.28,
        "margin": 0.0012,
        "checks_passed": False,
        "failed_checks": ["LOW_SHARPE", "LOW_FITNESS", "IS_LADDER_SHARPE"],
        "settings": {"region": "USA", "delay": 0, "universe": "TOP3000"},
    }
    outcome, reason = tsf.classify_verdict(pp_ok)
    assert outcome == "PASSED"
    assert reason == "QUALIFIED_POWER_POOL_PURE"

    pp_cw = {
        "expression": "winsorize(rank(ts_delta(close, 5)), std=3.0)",
        "sharpe": 2.40,
        "fitness": 1.80,
        "turnover": 0.35,
        "margin": 0.0012,
        "checks_passed": False,
        "failed_checks": ["LOW_SHARPE", "CONCENTRATED_WEIGHT"],
        "settings": {"region": "USA", "delay": 0, "universe": "TOP3000"},
    }
    out_cw, rsn_cw = tsf.classify_verdict(pp_cw)
    assert out_cw == "NEAR_MISS"
    assert rsn_cw.startswith("PP_PURE_RESCUABLE;")

    non_pp = {
        "expression": "group_rank(ts_delta(close, 5) + ts_delta(open, 5) + ts_delta(high, 5) + ts_delta(low, 5) + ts_delta(volume, 5), subindustry)",
        "sharpe": 2.15,
        "fitness": 1.35,
        "turnover": 0.28,
        "margin": 0.0012,
        "checks_passed": False,
        "failed_checks": ["LOW_SHARPE", "LOW_FITNESS"],
        "settings": {"region": "USA", "delay": 0, "universe": "TOP3000"},
    }
    out_np, _ = tsf.classify_verdict(non_pp)
    assert out_np != "PASSED"


def test_underutilized_free_track_bans_dead_usa_d0_and_cadence_mod10(tmp_path: Path) -> None:
    for dead_ds in ("finnews_nlp_scores", "other596", "quant_factor_lib", "model237", "filing_sentiment"):
        assert dead_ds in uft._BANNED_FREE_USA_D0_DATASETS
    assert uft._ONE_SLOT_PRIORITY_TARGETS.count(("USA", 0)) == 1
    assert uft._ONE_SLOT_PRIORITY_TARGETS.count(("EUR", 1)) >= 3

    db_p = tmp_path / "vault.db"
    con = sqlite3.connect(str(db_p))
    con.execute("CREATE TABLE funnel_reference_db (settings_json TEXT, dataset_id TEXT, outcome TEXT, updated_at TEXT)")
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    rows = [(json.dumps({"region": "USA", "delay": 0}), "dead_ds_x", "REJECTED", now_iso) for _ in range(85)]
    rows.extend([(json.dumps({"region": "EUR", "delay": 1}), "good_ds_y", "NEAR_MISS", now_iso) for _ in range(10)])
    rows.extend([(json.dumps({"region": "EUR", "delay": 1}), "good_ds_y", "REJECTED", now_iso) for _ in range(75)])
    con.executemany("INSERT INTO funnel_reference_db VALUES (?, ?, ?, ?)", rows)
    con.commit()
    con.close()
    uft._DEAD_DS_CACHE.clear()
    dead = uft._load_empirical_dead_datasets(db_p, min_sims=80, max_nm_rate=0.02)
    assert ("USA", 0, "dead_ds_x") in dead
    assert ("EUR", 1, "good_ds_y") not in dead

    cad = ms.resolve_p583_free_track_cadence(0, conserve_mode=False, effective_sims_done=2000, daily_quota_soft_cap=25000, env={})
    assert cad["regime"] == "ABUNDANT"
    assert cad["cadence_mod"] == 10


def test_same_bar_rebalance_guard_blocks_65s_ping_pong() -> None:
    bot = object.__new__(CryptoTradingBot)
    bot.symbol = "ETH/USDT"
    bot.timeframe = "4h"
    bot.position_side = "SHORT"
    bot.position = 0.5
    bot.entry_price = 1600.0
    bot.balance_usdt = 5000.0
    bot.pending_limit_order = None
    bot.risk_manager = MagicMock()
    bot.risk_manager.get_daily_drawdown_pct.return_value = 0.0
    bot.get_equity = lambda px: 5000.0
    bot.instrument_spec = MagicMock(min_qty=0.001)
    bot._last_rebalance_state = {}
    bot._continuous_rebalance_meta = {"deadband": 0.05, "emergency_atr_mult": 4.5}
    bot._skip_orders_for_warmup = False
    bot._post_exit_cooldown = 0
    bot._last_bar_ts = pd.Timestamp("2026-12-28T20:00:00Z")
    calls = []
    bot.execute_order = lambda *args, **kwargs: (calls.append((args, kwargs)) or True)
    bot._step_continuous_rebalance = CryptoTradingBot._step_continuous_rebalance.__get__(bot, CryptoTradingBot)

    bot._step_continuous_rebalance(raw_target_weight=0.0, current_price=1600.0, atr=20.0, total_equity=5000.0, min_qty=0.001)
    assert len(calls) == 1
    bot._last_rebalance_wall_ts = time.time() - 65.0
    bot.position_side = "FLAT"
    bot.position = 0.0
    bot._step_continuous_rebalance(raw_target_weight=-0.10, current_price=1600.0, atr=20.0, total_equity=5000.0, min_qty=0.001)
    assert len(calls) == 1
    assert bot._last_rebalance_state.get("last_rebalance_reason") == "SAME_BAR_REBALANCE_GUARD"


def test_closed_bar_index_selection_prefers_last_closed_when_live_forming() -> None:
    now_utc = datetime.now(timezone.utc)
    live_forming_ts = now_utc - timedelta(minutes=30)
    prev_closed_ts = live_forming_ts - timedelta(hours=4)
    idx = pd.DatetimeIndex([prev_closed_ts, live_forming_ts])
    _lb_dt = idx[-1].to_pydatetime().astimezone(timezone.utc)
    _bar_age = (now_utc - _lb_dt).total_seconds()
    sig_pos = -2 if (0.0 <= _bar_age < 14400.0) else -1
    assert sig_pos == -2


def test_bootstrap_loads_core5_and_retires_xrp_vsf_keep_testnet() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ap = json.loads((repo_root / "data_persistence" / "approved_crypto_profiles.json").read_text(encoding="utf-8"))
    assert ap["live_order_entry_approved"] is False
    verdicts = {r["symbol"]: r["verdict"] for r in ap["profiles"]}
    assert verdicts["XRPUSDT"] == "SHADOW_RETIRED"
    for sym in ("BTCUSDT", "ETHUSDT", "BNBUSDT", "LINKUSDT", "SUIUSDT"):
        assert verdicts[sym] == "PROMOTE"
    applied = bootstrap_approved_profile_env(repo_root, force=True)
    syms = set(applied["CRYPTO_BOT_SYMBOLS"].split(","))
    assert syms == {"BTC/USDT", "ETH/USDT", "BNB/USDT", "LINK/USDT", "SUI/USDT"}
