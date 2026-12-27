from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from crypto_trading.bot_runner import CryptoTradingBot, _resolve_profile_execution_mode
from crypto_trading.strategies.vol_target_tsmom_strategy import VolTargetTSMOMStrategy
from worldquant_brain.alpha_factory_v2 import AlphaFactoryV2
from worldquant_brain.d0_and_ast_engine import SQLiteEVPriorityQueue
from worldquant_brain.miner_service import _pop_kb_ev_priority_batch


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_statarb_default_disabled_in_headless_crypto_bot():
    src = (REPO_ROOT / "scripts" / "headless_crypto_bot.py").read_text(encoding="utf-8")
    assert 'os.getenv("CROSS_SECTIONAL_STATARB_ENABLED", "false")' in src
    assert '"strategy_execution_mode":' in src


def test_eth_resolves_continuous_rebalance_maker_and_executes_maker_path():
    strat = VolTargetTSMOMStrategy(timeframe="4h", lookback_bars=20, vol_window_bars=10)
    mode, meta = _resolve_profile_execution_mode("ETH/USDT", strat)
    assert mode == "CONTINUOUS_REBALANCE_MAKER"
    assert float(meta.get("deadband", 0.0)) == 0.05

    bot = CryptoTradingBot(symbol="ETH/USDT", strategy=strat, exec_timeframe="4h")
    assert bot.strategy_execution_mode == "CONTINUOUS_REBALANCE_MAKER"
    bot.balance_usdt = 5000.0
    bot.position = 0.0
    bot.position_side = "FLAT"

    recorded = []

    def _fake_exec(side, qty, price, reason="", reduce_only=False, prefer_maker=False, skip_no_trade_band=False, **kwargs):
        recorded.append({
            "side": side,
            "qty": qty,
            "price": price,
            "reason": reason,
            "reduce_only": reduce_only,
            "prefer_maker": prefer_maker,
        })
        bot.position = qty
        bot.position_side = "LONG" if side == "BUY" else "SHORT"
        bot.entry_price = price
        return True

    bot.execute_order = _fake_exec
    dec = bot._step_continuous_rebalance(
        raw_target_weight=0.50,
        current_price=2000.0,
        atr=40.0,
        total_equity=5000.0,
        min_qty=0.001,
    )
    assert dec["action"] == "REBALANCE"
    assert len(recorded) == 1
    assert recorded[0]["prefer_maker"] is True
    assert recorded[0]["side"] == "BUY"
    assert bot.active_stop_loss > 0.0 and bot.active_stop_loss < 2000.0

    dec_hold = bot._step_continuous_rebalance(
        raw_target_weight=0.52,
        current_price=2000.0,
        atr=40.0,
        total_equity=5000.0,
        min_qty=0.001,
    )
    assert dec_hold["action"] == "HOLD"
    assert len(recorded) == 1


def test_ev_priority_queue_homogeneous_pop_and_miner_priority_wiring(tmp_path):
    qdb = tmp_path / "ev_priority_queue.db"
    q = SQLiteEVPriorityQueue(qdb)
    try:
        q.enqueue_batch([
            {
                "expression": "winsorize(zscore(ts_delta(close, 5)), std=3.0)",
                "region": "USA",
                "delay": 1,
                "universe": "TOP3000",
                "ev_per_sec": 0.09,
                "source": "TEST",
            },
            {
                "expression": "winsorize(zscore(ts_delta(close, 10)), std=3.0)",
                "region": "IND",
                "delay": 1,
                "universe": "TOP500",
                "ev_per_sec": 0.08,
                "source": "TEST",
            },
            {
                "expression": "winsorize(zscore(ts_delta(close, 20)), std=3.0)",
                "region": "USA",
                "delay": 1,
                "universe": "TOP3000",
                "ev_per_sec": 0.07,
                "source": "TEST",
            },
        ])
    finally:
        q.close()

    batch = _pop_kb_ev_priority_batch(limit=8, state_dir=tmp_path, homogeneous_region=True)
    assert len(batch) == 2
    assert all(b["settings"]["region"] == "USA" for b in batch)
    miner_src = (REPO_ROOT / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
    assert "_dispatched_turn % 3 == 0" in miner_src
    assert "Priority turn dispatched" in miner_src


def test_alpha_factory_v2_wires_crowded_factor_bank_auto_ortho(tmp_path):
    db_path = tmp_path / "vault.db"
    af = AlphaFactoryV2(str(db_path))
    af.max_surrogate_corr_risk = 0.0
    conn = sqlite3.connect(str(db_path))
    try:
        ok = af._enqueue_item(
            conn,
            queue_type="STAGE2_EXPLOIT",
            expr="winsorize(zscore(-ts_delta(close, 5)), std=3.0)",
            settings={"region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "SUBINDUSTRY", "decay": 4},
            priority=5.0,
            dataset_id="pv1",
            skip_surrogate=True,
        )
        assert ok is True
        row = conn.execute("SELECT expression FROM afv2_queue ORDER BY id DESC LIMIT 1").fetchone()
        assert row is not None
        assert "vector_neut" in row[0] or int(af.metrics.get("crowded_auto_orthogonalized", 0)) >= 1
    finally:
        conn.close()


def test_continuous_feedback_engine_wires_post_mortem_and_srm_maintenance():
    src = (REPO_ROOT / "quant_core" / "continuous_feedback_engine.py").read_text(encoding="utf-8")
    assert "run_post_mortem_auto_repair" in src
    assert "run_srm_maintenance" in src


def test_continuous_rebalance_daily_dd_halt_fires_via_risk_manager():
    strat = VolTargetTSMOMStrategy(timeframe="4h", lookback_bars=20, vol_window_bars=10)
    bot = CryptoTradingBot(symbol="ETH/USDT", strategy=strat, exec_timeframe="4h")
    bot.balance_usdt = 5000.0
    bot.position = 0.0
    bot.position_side = "FLAT"
    bot.risk_manager.reanchor_capital(5000.0)
    bot.risk_manager.record_daily_pnl(-200.0)
    assert bot.risk_manager.get_daily_drawdown_pct(current_equity=5000.0) >= 0.039

    recorded = []
    bot.execute_order = lambda *a, **kw: recorded.append((a, kw))
    dec = bot._step_continuous_rebalance(
        raw_target_weight=0.50,
        current_price=2500.0,
        atr=50.0,
        total_equity=5000.0,
        min_qty=0.001,
    )
    assert dec["action"] == "DD_HALT"
    assert len(recorded) == 0


def test_continuous_rebalance_cross_zero_resting_maker_does_not_double_submit():
    strat = VolTargetTSMOMStrategy(timeframe="4h", lookback_bars=20, vol_window_bars=10)
    bot = CryptoTradingBot(symbol="ETH/USDT", strategy=strat, exec_timeframe="4h")
    bot.balance_usdt = 5000.0
    bot.position = 1.0
    bot.position_side = "LONG"
    bot.entry_price = 2500.0
    bot.pending_limit_order = None

    recorded = []

    def _resting_close(side, qty, price, reason="", reduce_only=False, prefer_maker=False, skip_no_trade_band=False, **kwargs):
        recorded.append({"side": side, "qty": qty, "reduce_only": reduce_only, "reason": reason})
        bot.pending_limit_order = {"exchange_order_id": "close-1", "side": side, "reduce_only": reduce_only}

    bot.execute_order = _resting_close
    dec = bot._step_continuous_rebalance(
        raw_target_weight=-0.50,
        current_price=2500.0,
        atr=50.0,
        total_equity=5000.0,
        min_qty=0.001,
    )
    assert dec["action"] == "REBALANCE"
    assert len(recorded) == 1
    assert recorded[0]["reduce_only"] is True
    assert recorded[0]["side"] == "SELL"
    assert bot.pending_limit_order["exchange_order_id"] == "close-1"


def test_export_crypto_pnl_excludes_statarb_when_env_unset(tmp_path: Path, monkeypatch):
    from scripts.export_crypto_pnl_to_drive import export_crypto_pnl_to_drive

    monkeypatch.delenv("CROSS_SECTIONAL_STATARB_ENABLED", raising=False)
    hb_path = tmp_path / "crypto_bot_heartbeat.json"
    hb_path.write_text(
        json.dumps({
            "updated_at_utc": "2026-12-20T00:00:00Z",
            "total_equity_usdt": 4939.98,
            "pnl_usdt": 0.0,
            "symbols": [
                {"symbol": "ETH/USDT", "strategy": "VolTargetTSMOMStrategy", "position_side": "FLAT", "position": 0.0},
                {"symbol": "XRP/USDT", "strategy": "VolSqueezeFundingStrategy", "position_side": "FLAT", "position": 0.0},
            ],
        }),
        encoding="utf-8",
    )
    payload = export_crypto_pnl_to_drive(
        json_path=tmp_path / "crypto_pnl_status.json",
        md_path=tmp_path / "CRYPTO_PNL_DASHBOARD.md",
        db_path=tmp_path / "system_state.db",
        heartbeat_path=hb_path,
        exchange_override={
            "trading_mode": "BINANCE_TESTNET",
            "connected": True,
            "total_equity_usdt": 4939.98,
            "free_balance_usdt": 4939.98,
            "unrealized_pnl_usdt": 0.0,
            "open_positions": [],
            "exchange_error": None,
        },
    )
    assert "CrossSectionalStatArbRunner" not in payload["active_strategies"]
    assert payload["active_strategies"] == ["VolSqueezeFundingStrategy", "VolTargetTSMOMStrategy"]
