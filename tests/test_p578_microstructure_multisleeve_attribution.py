from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from crypto_trading.continuous_rebalance_engine import (
    ContinuousRebalanceConfig,
    compute_rebalance_order,
)
from crypto_trading.execution_drift_monitor import compute_implementation_shortfall
from crypto_trading.leg3_shadow_observer import (
    compute_blend_bc_weights,
    compute_deflated_sharpe_ratio,
    simulate_shadow_nav,
)
from crypto_trading.maker_execution_engine import (
    MakerExecutionConfig,
    MakerFirstExecutionStateMachine,
    MakerOrderState,
    compute_microprice_passive_price,
)
from crypto_trading.multi_symbol_runner import MultiSymbolBotManager
from crypto_trading.strategies.vol_squeeze_funding_strategy import VolSqueezeFundingStrategy
from crypto_trading.strategies.vol_target_tsmom_strategy import VolTargetTSMOMStrategy
from model_governance.governance import validate_multi_sleeve_promotion_gate
from observability.pnl_attribution import compute_five_factor_pnl_attribution
from portfolio.regime_risk_allocator import (
    allocate_regime_sleeve_budgets,
    compute_market_regime_metrics,
    net_cross_sleeve_target_weights,
)


def test_p578_maker_first_state_machine_cancel_replace_adverse_selection_and_restart() -> None:
    mp_buy = compute_microprice_passive_price("BUY", 100.0, 100.2, 5.0, 50.0, tick_size=0.01)
    assert mp_buy["price"] < 100.2
    assert mp_buy["adverse_lean_ticks"] == 1.0
    mp_sell = compute_microprice_passive_price("SELL", 100.0, 100.2, 50.0, 5.0, tick_size=0.01)
    assert mp_sell["price"] > 100.0
    assert mp_sell["adverse_lean_ticks"] == 1.0

    sm = MakerFirstExecutionStateMachine(MakerExecutionConfig(max_replaces=2, adverse_selection_bps=12.0, order_ttl_sec=90.0))
    st = sm.start_order("ETH/USDT", "BUY", 1.0, 1600.0, 1600.2, 10.0, 10.0, tick_size=0.01)
    assert st.status == "WORKING"
    assert st.limit_price <= 1600.19

    rep = sm.evaluate_reprice(st, 1600.1, 1600.3, 10.0, 10.0, tick_size=0.01, elapsed_sec=35.0)
    assert rep["action"] == "CANCEL_REPLACE"
    assert st.replaces_count == 1
    assert st.cancels_count == 1

    f1 = sm.apply_fill(st, 0.4, st.limit_price, is_maker=True)
    assert f1["ok"] is True
    assert st.status == "PARTIAL"
    assert st.remaining_qty == pytest.approx(0.6)

    restored = MakerOrderState.from_dict(st.to_dict())
    assert restored.remaining_qty == pytest.approx(0.6)
    assert restored.arrival_mid == pytest.approx(st.arrival_mid)
    f2 = sm.apply_fill(restored, 0.6, restored.limit_price, is_maker=True)
    assert f2["status"] == "FILLED"

    st_adv = sm.start_order("SUI/USDT", "BUY", 100.0, 0.6000, 0.6002, 500.0, 500.0, tick_size=0.0001)
    adv_dec = sm.evaluate_reprice(st_adv, 0.6015, 0.6017, 500.0, 500.0, tick_size=0.0001, elapsed_sec=10.0)
    assert adv_dec["action"] == "PAUSE_ADVERSE_SELECTION"
    assert st_adv.status == "PAUSED_ADVERSE_SELECTION"

    sim = MakerFirstExecutionStateMachine.simulate_execution_scenarios()
    assert sim["ok"] is True
    assert sim["orphan_orders"] == 0
    assert sim["duplicate_orders"] == 0
    assert sim["maker_ratio_pct"] >= 85.0


def test_p578_soft_maker_unwind_band_vs_hard_emergency_stop() -> None:
    cfg = ContinuousRebalanceConfig(
        deadband=0.05,
        soft_unwind_atr_mult=2.8,
        soft_unwind_cut_fraction=0.50,
        emergency_atr_mult=4.5,
    )
    soft_dec = compute_rebalance_order(
        current_weight=0.50,
        target_weight=0.50,
        equity_usdt=5000.0,
        mark_price=100.0,
        atr_pct=0.02,
        unrealized_loss_pct=0.062,
        config=cfg,
    )
    assert soft_dec["action"] == "SOFT_UNWIND"
    assert soft_dec["order_type"] == "LIMIT_MAKER"
    assert soft_dec["target_weight"] == pytest.approx(0.25)

    hard_dec = compute_rebalance_order(
        current_weight=0.50,
        target_weight=0.50,
        equity_usdt=5000.0,
        mark_price=100.0,
        atr_pct=0.02,
        unrealized_loss_pct=0.095,
        config=cfg,
    )
    assert hard_dec["action"] == "EMERGENCY_EXIT"
    assert hard_dec["order_type"] == "MARKET_EMERGENCY"
    assert hard_dec["target_weight"] == 0.0


def test_p578_regime_switching_and_cross_sleeve_netting() -> None:
    idx = pd.date_range("2026-01-01", periods=220, freq="1D", tz="UTC")
    rng = np.random.default_rng(11)

    trend_px = pd.DataFrame({
        "ETHUSDT": 100.0 * np.exp(np.cumsum(0.015 + 0.004 * rng.standard_normal(220))),
        "SOLUSDT": 50.0 * np.exp(np.cumsum(0.018 + 0.005 * rng.standard_normal(220))),
        "BTCUSDT": 30000.0 * np.exp(np.cumsum(0.012 + 0.003 * rng.standard_normal(220))),
    }, index=idx)
    m_trend = compute_market_regime_metrics(trend_px, window=20)
    assert m_trend["regime"] == "STRONG_TREND"
    b_trend = allocate_regime_sleeve_budgets(m_trend, enable_sleeve_c=True)["budgets"]

    chop_px = pd.DataFrame({
        "ETHUSDT": 100.0 + 3.0 * np.sin(np.arange(220) * 1.1) + 0.5 * rng.standard_normal(220),
        "SOLUSDT": 50.0 + 1.5 * np.cos(np.arange(220) * 1.3) + 0.3 * rng.standard_normal(220),
        "BTCUSDT": 30000.0 + 600.0 * np.sin(np.arange(220) * 0.9) + 100.0 * rng.standard_normal(220),
    }, index=idx)
    m_chop = compute_market_regime_metrics(chop_px, window=20)
    assert m_chop["regime"] == "CHOP_RANGE"
    b_chop = allocate_regime_sleeve_budgets(m_chop, enable_sleeve_c=True)["budgets"]

    assert b_trend["sleeve_a_trend"] > b_chop["sleeve_a_trend"]
    assert b_chop["sleeve_c_neutral"] > b_trend["sleeve_c_neutral"]

    netted = net_cross_sleeve_target_weights(
        {
            "sleeve_a_trend": {"ETH/USDT": -0.40, "LINK/USDT": -0.30, "SUI/USDT": -0.20},
            "sleeve_b_squeeze": {"XRP/USDT": 0.30},
            "sleeve_c_neutral": {"ETH/USDT": 0.35, "LINK/USDT": 0.25, "SUI/USDT": -0.30, "XRP/USDT": -0.30},
        },
        {"sleeve_a_trend": 0.40, "sleeve_b_squeeze": 0.20, "sleeve_c_neutral": 0.40},
        max_gross_leverage=1.50,
    )
    assert netted["netting_savings_pct"] > 20.0
    assert netted["gross_after_netting"] < netted["gross_before_netting"]

    mgr = MultiSymbolBotManager(symbols=["ETH/USDT", "XRP/USDT", "LINK/USDT"])
    res_mgr = mgr.compute_multi_sleeve_netted_targets(
        close_panel_df=chop_px,
        sleeve_a_weights={"ETH/USDT": -0.30, "LINK/USDT": -0.20},
        sleeve_b_weights={"XRP/USDT": 0.25},
        sleeve_c_weights={"ETH/USDT": 0.25, "LINK/USDT": -0.10, "XRP/USDT": -0.15},
    )
    assert res_mgr["live_order_entry_approved"] is False
    assert res_mgr["netting_savings_pct"] > 10.0


def test_p578_multi_horizon_tsmom_and_revived_squeeze_4h() -> None:
    rng = np.random.default_rng(19)
    n = 420
    idx = pd.date_range("2025-01-01", periods=n, freq="4h", tz="UTC")
    prices = np.full(n, 100.0, dtype=float)
    vol = np.full(n, 1000.0, dtype=float)
    for i in range(1, n):
        if 80 <= i < 120:
            prices[i] = 100.0 + 0.05 * math.sin(i * 0.7)
            vol[i] = 900.0
        elif 120 <= i < 155:
            prices[i] = prices[i - 1] * 1.008
            vol[i] = 1800.0
        elif 200 <= i < 240:
            prices[i] = prices[i - 1] + 0.03 * math.cos(i * 0.8)
            vol[i] = 900.0
        elif 240 <= i < 275:
            prices[i] = prices[i - 1] * 0.992
            vol[i] = 1900.0
        else:
            prices[i] = prices[i - 1] * (1.0 + 0.006 * math.sin(i * 0.15))
            vol[i] = 1000.0 + 200.0 * abs(math.cos(i * 0.3))
    df = pd.DataFrame({
        "Open": np.r_[prices[0], prices[:-1]],
        "High": np.maximum(np.r_[prices[0], prices[:-1]], prices) * 1.004,
        "Low": np.minimum(np.r_[prices[0], prices[:-1]], prices) * 0.996,
        "Close": prices,
        "Volume": vol,
    }, index=idx)

    mh = VolTargetTSMOMStrategy(timeframe="4h", lookback_bars=120, vol_window_bars=40, multi_horizon=True)
    out_mh = mh.generate_signals(df)
    assert "multi_horizon_score" in out_mh.columns
    assert float(out_mh["multi_horizon_score"].abs().max()) <= 1.0 + 1e-9
    assert float(out_mh["raw_signal"].abs().max()) <= 1.0 + 1e-9

    sq_old = VolSqueezeFundingStrategy(
        timeframe="4h",
        squeeze_pct=0.35,
        release_lookback=2,
        breakout_atr_mult=0.25,
        vol_mult=1.10,
        min_body_ratio=0.32,
        decouple_vol_sizing=False,
        stateful_hold=False,
    ).generate_signals(df)
    sq_new = VolSqueezeFundingStrategy(timeframe="4h", decouple_vol_sizing=True, stateful_hold=True).generate_signals(df)
    assert int((sq_new["signal"].abs() > 0).sum()) > int((sq_old["signal"].abs() > 0).sum())


def test_p578_leg3_data_freshness_dsr_pbo_and_governance_gate() -> None:
    rng = np.random.default_rng(29)
    idx = pd.date_range("2025-01-01", periods=320, freq="1D", tz="UTC")
    syms = ("ETHUSDT", "XRPUSDT", "LINKUSDT", "SUIUSDT", "BTCUSDT", "BNBUSDT", "SOLUSDT", "AVAXUSDT", "DOGEUSDT", "NEARUSDT", "LTCUSDT", "UNIUSDT")
    close_df = pd.DataFrame({
        s: 100.0 * np.cumprod(1.0 + 0.0005 + 0.025 * rng.standard_normal(320))
        for s in syms
    }, index=idx)
    funding_df = pd.DataFrame({s: np.full(320, 0.0003) for s in syms}, index=idx)
    w_bc = compute_blend_bc_weights(close_df)
    assert float(w_bc.sum(axis=1).abs().max()) < 1e-6

    sim = simulate_shadow_nav(w_bc, close_df, fee_bps_per_side=2.0, slippage_bps_per_side=0.5, funding_df=funding_df)
    assert "sortino" in sim and "dsr" in sim and "funding_carry_sum_pct" in sim
    assert 0.0 <= compute_deflated_sharpe_ratio(sim["daily_returns"], n_trials=12) <= 1.0

    ok_gate = validate_multi_sleeve_promotion_gate({
        "sharpe_2x": 0.85,
        "cscv_pbo": 0.12,
        "corr_vs_trend": 0.11,
        "dsr_2x": 0.72,
        "live_order_entry_approved": False,
    })
    assert ok_gate["approved"] is True
    assert ok_gate["mode"] == "BINANCE_TESTNET_PAPER_ONLY"

    bad_gate = validate_multi_sleeve_promotion_gate({
        "sharpe_2x": 0.45,
        "cscv_pbo": 0.30,
        "corr_vs_trend": 0.40,
        "dsr_2x": 0.30,
        "live_order_entry_approved": True,
    })
    assert bad_gate["approved"] is False
    assert bad_gate["mode"] == "SHADOW_ONLY"
    assert len(bad_gate["reasons"]) == 5


def test_p578_five_factor_additive_pnl_attribution(tmp_path: Path) -> None:
    db_p = tmp_path / "sys_attr.db"
    conn = sqlite3.connect(str(db_p))
    conn.execute("CREATE TABLE exchange_income_events (event_key TEXT PRIMARY KEY, tran_id TEXT, symbol TEXT, income_type TEXT, income REAL, asset TEXT, event_time_ms INTEGER, raw_json TEXT)")
    conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY AUTOINCREMENT, exchange_order_id TEXT, symbol TEXT, side TEXT, order_type TEXT, price REAL, amount REAL, cost REAL, fee REAL, status TEXT, reason TEXT, timestamp TEXT)")
    conn.execute("CREATE TABLE idempotent_orders (exchange_order_id TEXT, symbol TEXT, side TEXT, order_type TEXT, price REAL)")
    conn.execute("CREATE TABLE trade_logs (id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT, action TEXT, side TEXT, price REAL, amount REAL, pnl REAL, reason TEXT, exchange_order_id TEXT, timestamp TEXT)")
    now_dt = datetime(2026, 12, 26, 8, 0, tzinfo=timezone.utc)
    ms = int(now_dt.timestamp() * 1000)
    conn.executemany(
        "INSERT INTO exchange_income_events VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("e1", "1", "ETHUSDT", "REALIZED_PNL", -20.0, "USDT", ms - 3600_000, "{}"),
            ("e2", "2", "ETHUSDT", "COMMISSION", -0.8, "USDT", ms - 3500_000, "{}"),
            ("e3", "3", "ETHUSDT", "FUNDING_FEE", 1.5, "USDT", ms - 3400_000, "{}"),
            ("e4", "4", "LINKUSDT", "REALIZED_PNL", 35.0, "USDT", ms - 1800_000, "{}"),
            ("e5", "5", "LINKUSDT", "COMMISSION", -0.4, "USDT", ms - 1700_000, "{}"),
        ],
    )
    conn.executemany(
        "INSERT INTO orders (exchange_order_id, symbol, side, order_type, price, amount, cost, fee, status, reason, timestamp) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("o1", "ETH/USDT", "SELL", "LIMIT", 1600.0, 1.0, 1600.0, 0.32, "FILLED", "rebal", "2026-12-26 07:00:00"),
            ("o2", "ETH/USDT", "BUY", "MARKET", 1600.8, 1.0, 1600.8, 0.80, "FILLED", "sl", "2026-12-26 07:30:00"),
        ],
    )
    conn.executemany(
        "INSERT INTO idempotent_orders VALUES (?, ?, ?, ?, ?)",
        [
            ("o1", "ETH/USDT", "SELL", "LIMIT", 1600.0),
            ("o2", "ETH/USDT", "BUY", "MARKET", 1600.0),
        ],
    )
    conn.commit()
    conn.close()

    attr = compute_five_factor_pnl_attribution(db_p, cutoff_utc="2026-12-20T00:00:00Z", now_utc=now_dt)
    assert attr["ok"] is True
    cum = attr["cumulative"]
    f = cum["factors"]
    total = sum(f.values())
    assert total == pytest.approx(cum["total_net_pnl_usdt"], abs=1e-4)
    assert abs(cum["additivity_error_usdt"]) < 1e-4
    assert f["funding_carry_pnl_usdt"] == pytest.approx(1.5)
    assert f["fee_drag_pnl_usdt"] == pytest.approx(-1.2)
    assert cum["fee_breakdown"]["maker_fills"] == 1
    assert cum["fee_breakdown"]["taker_fills"] == 1

    drift = compute_implementation_shortfall(db_p)
    assert drift["ok"] is True
    assert drift["maker_fills"] == 1
    assert drift["taker_fills"] == 1
    assert drift["maker_ratio_pct"] == pytest.approx(50.0)
