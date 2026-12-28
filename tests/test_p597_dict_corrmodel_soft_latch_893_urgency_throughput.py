from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from crypto_trading.bot_runner import CryptoTradingBot
from crypto_trading.continuous_rebalance_engine import (
    ContinuousRebalanceConfig,
    backtest_continuous_target_weight,
    compute_rebalance_order,
)
from quant_core.continuous_feedback_engine import _read_crypto_live_stats_with_hygiene
from worldquant_brain import ai_tuned_triage_index as ti
from worldquant_brain import multi_sim_client as msc


def test_triage_scoring_handles_dict_corrmodel_without_predict_proba_error() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(60, 4))
    y = (x[:, 0] + 0.5 * x[:, 1] > 0.0).astype(int)
    lr1 = LogisticRegression().fit(x, y)
    lr2 = LogisticRegression().fit(x, y)
    blend_corr = {"xgb": lr1, "lr": lr2, "w_xgb": 0.65}
    pass_clf = LogisticRegression().fit(x, y)
    cols = ["f0", "f1", "f2", "f3"]
    art = {
        "pass_model": pass_clf,
        "corr_model": blend_corr,
        "feature_columns": cols,
        "pass_feature_columns": cols,
        "corr_feature_columns": cols,
        "corr_calibration": {"calibrator_kind": "none"},
    }
    cands = [
        {"expression": "winsorize(rank(close), std=3.0)", "region": "USA", "delay": 1, "universe": "TOP3000", "dataset_id": "pv1", "decay": 4, "neutralization": "SUBINDUSTRY", "truncation": 0.08},
        {"expression": "winsorize(rank(open), std=3.0)", "region": "EUR", "delay": 1, "universe": "TOP2500", "dataset_id": "pv1", "decay": 2, "neutralization": "CROWDING", "truncation": 0.05},
    ]
    p_out, c_out, t_out = ti._score_batch_with_surrogate(cands, art, base_max_corr_risk=0.50)
    assert p_out.shape == (2,)
    assert c_out.shape == (2,)
    assert len(t_out) == 2
    assert np.all(np.isfinite(p_out)) and np.all((p_out >= 0.0) & (p_out <= 1.0))
    assert np.all(np.isfinite(c_out)) and np.all((c_out >= 0.0) & (c_out <= 1.0))


def test_soft_unwind_latch_and_emergency_exit_bypass() -> None:
    cfg = ContinuousRebalanceConfig(soft_unwind_atr_mult=2.8, emergency_atr_mult=4.5, soft_unwind_cut_fraction=0.50)
    dec_first = compute_rebalance_order(
        current_weight=0.40,
        target_weight=0.40,
        equity_usdt=5000.0,
        mark_price=40.0,
        atr_pct=0.015,
        unrealized_loss_pct=0.045,
        soft_unwind_latched=False,
        config=cfg,
    )
    assert dec_first["action"] == "SOFT_UNWIND"

    dec_latched = compute_rebalance_order(
        current_weight=0.20,
        target_weight=0.20,
        equity_usdt=5000.0,
        mark_price=40.0,
        atr_pct=0.015,
        unrealized_loss_pct=0.045,
        soft_unwind_latched=True,
        config=cfg,
    )
    assert dec_latched["action"] != "SOFT_UNWIND"

    dec_emg = compute_rebalance_order(
        current_weight=0.20,
        target_weight=0.20,
        equity_usdt=5000.0,
        mark_price=40.0,
        atr_pct=0.015,
        unrealized_loss_pct=0.080,
        soft_unwind_latched=True,
        config=cfg,
    )
    assert dec_emg["action"] == "EMERGENCY_EXIT"

    bot = object.__new__(CryptoTradingBot)
    bot.symbol = "LTC/USDT"
    bot.timeframe = "4h"
    bot.position_side = "LONG"
    bot.position = 5.0
    bot.entry_price = 42.0
    bot.balance_usdt = 5000.0
    bot.pending_limit_order = None
    bot.risk_manager = MagicMock()
    bot.risk_manager.get_daily_drawdown_pct.return_value = 0.0
    bot.get_equity = lambda px: 5000.0
    bot.instrument_spec = MagicMock(min_qty=0.01)
    bot._last_rebalance_state = {}
    bot._continuous_rebalance_meta = {"soft_unwind_atr_mult": 2.8, "emergency_atr_mult": 4.5}
    bot._skip_orders_for_warmup = False
    bot._post_exit_cooldown = 0
    calls = []
    bot.execute_order = lambda *args, **kwargs: (calls.append((args, kwargs)) or True)
    bot._step_continuous_rebalance = CryptoTradingBot._step_continuous_rebalance.__get__(bot, CryptoTradingBot)

    d1 = bot._step_continuous_rebalance(raw_target_weight=0.04, current_price=40.1, atr=0.6, total_equity=5000.0, min_qty=0.01)
    d2 = bot._step_continuous_rebalance(raw_target_weight=0.04, current_price=40.05, atr=0.6, total_equity=5000.0, min_qty=0.01)
    assert d1["action"] == "SOFT_UNWIND"
    assert d2["action"] != "SOFT_UNWIND"
    assert len(calls) == 1
    assert getattr(bot, "_soft_unwind_latched", False) is True

    bot._step_continuous_rebalance(raw_target_weight=0.04, current_price=41.9, atr=0.6, total_equity=5000.0, min_qty=0.01)
    assert getattr(bot, "_soft_unwind_latched", True) is False


def test_backtest_soft_unwind_latch_limits_repeated_cuts() -> None:
    import pandas as pd

    class _ConstStrat:
        def generate_signals(self, df, btc_df=None):
            return pd.DataFrame({"signal": np.full(len(df), 0.50)}, index=df.index)

    n = 120
    idx = pd.date_range("2026-01-01", periods=n, freq="4h", tz="UTC")
    close = np.full(n, 100.0)
    close[10:70] = 95.5
    close[70:] = 99.5
    df = pd.DataFrame({"Open": close, "High": close + 0.5, "Low": close - 0.5, "Close": close, "Volume": np.full(n, 1000.0)}, index=idx)
    cfg = ContinuousRebalanceConfig(soft_unwind_atr_mult=2.0, emergency_atr_mult=6.0, soft_unwind_cut_fraction=0.50)
    out = backtest_continuous_target_weight(df, _ConstStrat(), config=cfg)
    assert out["ok"] is True
    assert out["soft_unwinds"] <= 2


def test_feedback_hygiene_isolates_corrupt_zero_entry_close_893(tmp_path: Path) -> None:
    db_p = tmp_path / "system_state.db"
    con = sqlite3.connect(str(db_p))
    con.execute(
        "CREATE TABLE trade_logs (id INTEGER PRIMARY KEY, symbol TEXT, action TEXT, side TEXT, price REAL, amount REAL, pnl REAL, pnl_pct REAL, reason TEXT, timestamp TEXT, exchange_order_id TEXT)"
    )
    con.execute(
        "INSERT INTO trade_logs VALUES (893, 'ETH/USDT', 'CLOSE', 'SELL', 1558.35, 0.63, -981.9568521, -100.0, 'CONTINUOUS_REBALANCE_CLOSE', '2026-12-26 10:04:03', '16909403305')"
    )
    con.execute(
        "INSERT INTO trade_logs VALUES (900, 'ETH/USDT', 'CLOSE', 'SELL', 1600.0, 0.5, 12.5, 1.56, 'CONTINUOUS_REBALANCE_CLOSE', '2026-12-27 10:04:03', '16909409999')"
    )
    con.commit()
    con.close()
    _src, stats, filtered, _dedup = _read_crypto_live_stats_with_hygiene(tmp_path)
    assert filtered >= 1
    assert stats["ETH/USDT"]["trades_count"] == 1
    assert stats["ETH/USDT"]["net_pnl_usdt"] == pytest.approx(12.5)


def test_execute_order_records_ex_ante_urgency_bps_on_maker_pending() -> None:
    bot = object.__new__(CryptoTradingBot)
    bot.symbol = "ETH/USDT"
    bot.balance_usdt = 5000.0
    bot.position = 0.0
    bot.position_side = "FLAT"
    bot.entry_price = 0.0
    bot.active_stop_loss = 0.0
    bot.active_take_profit = 0.0
    bot.trading_mode = "BINANCE_TESTNET"
    bot.manual_controller = MagicMock()
    bot.manual_controller.is_symbol_locked.return_value = False
    bot.risk_manager = MagicMock()
    bot.risk_manager.check_order.return_value = (True, "")
    bot.risk_manager.validate_order.return_value = (True, "")
    bot.risk_manager.can_open_position.return_value = (True, "")
    bot.strategy = MagicMock(enable_crash_short_pyramider=False, enable_pyramiding=False)
    bot._last_raw_strategy_weight = 0.25
    bot._netted_target_weight_override = 0.25
    bot._exec_quality_stats = {"last_urgency_bps": 0.0, "max_urgency_bps": 0.0, "maker_fills": 0, "taker_fills": 0}
    bot.pending_limit_order = None
    bot.last_order_info = None
    bot.instrument_spec = MagicMock(price_tick=0.1, min_qty=0.001, qty_step=0.001, quantity_step=0.001, min_notional=5.0)
    bot.get_equity = lambda px: 5000.0
    bot.log = lambda msg: None
    bot._compute_passive_bbo_price = lambda order_side, fallback_price, tick_size: fallback_price
    bot.exchange_adapter = MagicMock()
    bot.exchange_adapter.fetch_ticker.return_value = {"bid": 1600.0, "ask": 1600.4, "bidVolume": 12.0, "askVolume": 4.0}
    bot.order_manager = MagicMock()
    bot.order_manager.execute_with_idempotency.return_value = {
        "success": True,
        "state": "ACKNOWLEDGED",
        "exchange_order_id": "ORD_1",
        "client_order_id": "CID_1",
        "filled_qty": 0.0,
    }
    ok = bot.execute_order(
        "BUY",
        0.5,
        1600.0,
        reason="CONTINUOUS_MAKER_REBALANCE",
        prefer_maker=True,
        skip_no_trade_band=True,
        delta_weight=0.16,
    )
    assert ok is False
    assert isinstance(bot.pending_limit_order, dict)
    assert bot.pending_limit_order["urgency_bps"] > 0.0
    assert bot._exec_quality_stats["last_urgency_bps"] > 0.0
    assert bot._exec_quality_stats["max_urgency_bps"] == bot._exec_quality_stats["last_urgency_bps"]


def test_multi_sim_token_bucket_faster_recovery_and_parallel_child_order(monkeypatch: pytest.MonkeyPatch) -> None:
    tb = msc._SimTokenBucketLimiter(base_spacing_sec=1.0, max_spacing_sec=20.0)
    tb.record_429(retry_after_sec=8.0)
    raised = tb.snapshot()["current_spacing_sec"]
    assert raised > 1.0
    tb.record_success()
    after_1 = tb.snapshot()["current_spacing_sec"]
    tb.record_success()
    after_2 = tb.snapshot()["current_spacing_sec"]
    assert after_1 == raised
    assert after_2 < raised

    fake_resp_post = MagicMock(status_code=201, headers={"Location": "https://api.worldquantbrain.com/simulations/parent1"}, content=b"", text="")
    fake_parent = MagicMock(status_code=200, headers={}, content=b'{"status":"COMPLETE","children":["c0","c1","c2","c3"]}', text="")
    fake_parent.json.return_value = {"status": "COMPLETE", "children": ["c0", "c1", "c2", "c3"]}

    def _fake_req(client, method, url, **kwargs):
        if method == "POST":
            return fake_resp_post
        if url.endswith("/parent1"):
            return fake_parent
        for i in range(4):
            if url.endswith(f"/c{i}"):
                r = MagicMock(status_code=200, content=b"{}", text="")
                r.json.return_value = {"status": "COMPLETE", "alpha": f"A{i}"}
                return r
            if url.endswith(f"/A{i}"):
                r = MagicMock(status_code=200, content=b"{}", text="")
                r.json.return_value = {"is": {"sharpe": 1.0 + i * 0.1, "fitness": 0.8 + i * 0.1, "turnover": 0.1, "margin": 0.001, "checks": []}}
                return r
        return MagicMock(status_code=404, content=b"{}")

    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.setattr(msc, "_request_with_retry", _fake_req)
    monkeypatch.setattr(msc, "_pace_global_sim_post", lambda *a, **kw: None)
    monkeypatch.setattr(msc, "_ensure_authenticated", lambda c, force_refresh=False: True)
    fake_client = MagicMock(BASE_URL="https://api.worldquantbrain.com", authenticated=True, offline_mode=False, _multi_sim_forbidden=False)
    items = [{"expression": f"rank(close+{i})", "settings": {"region": "USA", "delay": 1, "universe": "TOP3000"}} for i in range(4)]
    res = msc.simulate_multi_alpha(fake_client, items, max_wait_seconds=30.0, poll_interval=0.2)
    assert [r.get("alpha_id") for r in res] == ["A0", "A1", "A2", "A3"]
    assert all(r["success"] for r in res)
