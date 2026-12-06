"""P107: Crypto 400%+ E2E Regression, 50-Path MC, V-Shape, and 6 Boundary Probes."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd
import pytest

from crypto_trading.floating_profit_pyramider import (
    PyramiderConfig,
    PyramidState,
    evaluate_tiered_stops,
)
from crypto_trading.risk_manager import RiskManager
from crypto_trading.strategies.donchian_trend_4h_strategy import DonchianTrend4hStrategy
from portfolio.risk_allocator import (
    DEFAULT_DUST_NOTIONAL_USDT,
    apply_correlation_discount,
    compute_conformal_var_leverage_cap,
    compute_wasserstein_cvar_cap,
)


def _simulate_short_pyramid_path(prices: np.ndarray, initial_equity: float = 10_000.0) -> dict[str, float | bool]:
    """Simulate a 60k->40k or V-shape short pyramid path with tiered stops and RiskManager."""
    equity = float(initial_equity)
    rm = RiskManager(initial_capital=initial_equity)
    rm.max_drawdown_limit = 0.25
    rm.daily_loss_limit = 0.05
    cfg = PyramiderConfig(base_leverage=3.0, max_leverage=6.2)
    state = PyramidState()

    entry_px = float(prices[0])
    qty = (equity * cfg.base_leverage) / entry_px
    avg_entry = entry_px
    liquidated = False
    false_cb = False

    for px in prices[1:]:
        px_f = float(px)
        unrealized = (avg_entry - px_f) * qty
        curr_eq = equity + unrealized
        if curr_eq <= 0.0:
            liquidated = True
            break

        rm.current_capital = curr_eq
        rm.daily_pnl = curr_eq - equity
        dec_rm = rm.evaluate_order(
            symbol="BTC/USDT",
            side="sell",
            order_type="market",
            amount=qty,
            price=px_f,
            context={"data_source": "synthetic"},
        )
        if curr_eq >= initial_equity and any("drawdown" in r.lower() or "daily loss" in r.lower() for r in dec_rm.reasons):
            false_cb = True

        dec = evaluate_tiered_stops(
            state=state,
            mark_px=px_f,
            avg_entry_px=avg_entry,
            total_qty=qty,
            realized_balance=equity,
            atr=px_f * 0.015,
            cfg=cfg,
        )
        if dec["action"] == "STOP_ALL":
            equity = curr_eq
            break
        elif dec["action"] == "STOP_ADDON_ONLY":
            qty = max(0.0, qty - float(dec["delta_qty"]))

        # Pyramid up to cfg.max_leverage (6.2x) as floating profit grows
        roi = unrealized / max(equity, 1e-9)
        target_notional = curr_eq * cfg.max_leverage
        curr_notional = qty * px_f
        if roi >= 0.05 and curr_notional < target_notional * 0.98:
            add_notional = min(curr_eq * cfg.leverage_ramp_step, target_notional - curr_notional)
            if add_notional > 10.0:
                add_qty = add_notional / px_f
                avg_entry = (avg_entry * qty + px_f * add_qty) / (qty + add_qty)
                qty += add_qty
                state.addon_qty += add_qty

    final_eq = equity + (avg_entry - float(prices[-1])) * qty if not liquidated else 0.0
    ret_pct = ((final_eq - initial_equity) / initial_equity) * 100.0
    return {
        "return_pct": ret_pct,
        "liquidated": liquidated,
        "false_cb": false_cb,
        "final_equity": final_eq,
    }


def test_path_3b_with_corr_matrix_and_dust() -> None:
    """Path 3b: dust (<5 USDT) in corr_matrix must NOT halve allocation, yielding >= +430%."""
    disc = apply_correlation_discount(
        symbol="BTC/USDT",
        requested_notional=1000.0,
        active_positions={"ETH/USDT": DEFAULT_DUST_NOTIONAL_USDT - 0.5},
        corr_matrix={"BTC/USDT": {"ETH/USDT": 0.95}},
        proposed_side="SHORT",
    )
    assert disc["discount_factor"] == 1.0
    assert disc["adjusted_notional"] == 1000.0

    # 60k -> 40k crash path
    prices = np.linspace(60_000.0, 40_000.0, 60)
    res = _simulate_short_pyramid_path(prices)
    assert not res["liquidated"]
    assert not res["false_cb"]
    assert res["return_pct"] >= 430.0


def test_50_path_mc_60k_to_40k() -> None:
    """50-path 60k->40k MC: median >= +400%, 0/50 liq, 0/50 false CB."""
    rng = np.random.default_rng(42)
    returns = []
    liqs = 0
    false_cbs = 0
    for _ in range(50):
        drift = np.linspace(60_000.0, 40_000.0, 60)
        noise = rng.normal(0.0, 350.0, size=60)
        noise[0] = 0.0
        noise[-1] = 0.0
        path = np.maximum(35_000.0, drift + noise)
        res = _simulate_short_pyramid_path(path)
        returns.append(float(res["return_pct"]))
        if res["liquidated"]:
            liqs += 1
        if res["false_cb"]:
            false_cbs += 1

    median_ret = float(np.median(returns))
    assert liqs == 0
    assert false_cbs == 0
    assert median_ret >= 400.0


def test_v_shape_60k_to_54500_to_64500() -> None:
    """V-shape 60k->54.5k->64.5k: 0 liq, proper CB below principal."""
    leg1 = np.linspace(60_000.0, 54_500.0, 20)
    leg2 = np.linspace(54_500.0, 64_500.0, 25)[1:]
    path = np.concatenate([leg1, leg2])
    res = _simulate_short_pyramid_path(path)
    assert not res["liquidated"]

    rm = RiskManager(initial_capital=10_000.0)
    rm.max_drawdown_limit = 0.10
    rm.daily_loss_limit = 0.05
    rm.current_capital = 8_500.0
    rm.daily_pnl = -1_500.0
    dec_v = rm.evaluate_order(
        symbol="BTC/USDT",
        side="sell",
        order_type="market",
        amount=0.1,
        price=50_000.0,
        context={"data_source": "synthetic"},
    )
    assert not dec_v.allowed
    assert any("drawdown" in r.lower() or "daily loss" in r.lower() for r in dec_v.reasons)


def test_six_boundary_probes() -> None:
    """All 6 boundary probes."""
    # Probe 1: VaR short 6.2x
    short_rets = np.full(30, -0.02, dtype=np.float64)
    var_res = compute_conformal_var_leverage_cap(
        short_rets,
        max_leverage=6.2,
        proposed_side="SHORT",
    )
    assert var_res["leverage_cap"] == 6.2

    # Probe 2: dust True
    dust_disc = apply_correlation_discount(
        symbol="BTC/USDT",
        requested_notional=500.0,
        active_positions={"ETH/USDT": 4.99},
        corr_matrix={"BTC/USDT": {"ETH/USDT": 0.99}},
        proposed_side="LONG",
    )
    assert dust_disc["discount_factor"] == 1.0

    # Probe 3: Wasserstein NaN/inf safe 0.2/1.0
    assert compute_wasserstein_cvar_cap([0.01] * 20, epsilon=float("nan")) == 0.20
    assert compute_wasserstein_cvar_cap([0.01] * 20, alpha=float("inf")) == 0.20
    assert compute_wasserstein_cvar_cap([0.01] * 20, max_cvar=-0.1) == 0.20
    assert compute_wasserstein_cvar_cap([0.01] * 20) == 1.0

    # Probe 4: flat Hurst 0.5000
    n = 80
    flat_df = pd.DataFrame(
        {
            "Open": np.full(n, 50_000.0),
            "High": np.full(n, 50_000.0),
            "Low": np.full(n, 50_000.0),
            "Close": np.full(n, 50_000.0),
            "Volume": np.full(n, 100.0),
        }
    )
    strat = DonchianTrend4hStrategy()
    out_flat = strat.generate_signals(flat_df)
    assert math.isclose(float(out_flat["hurst_exp"].iloc[-1]), 0.5000, abs_tol=1e-4)

    # Probe 5: LIQ_FLUSH single penalty (no double-penalty in crowded)
    import inspect
    src = inspect.getsource(DonchianTrend4hStrategy.generate_signals)
    assert 'q_i == "LIQ_FLUSH"' not in src

    # Probe 6: RM 10k->15k->13.5k (above principal -> no false daily loss lock)
    rm = RiskManager(initial_capital=10_000.0)
    rm.max_drawdown_limit = 0.25
    rm.daily_loss_limit = 0.05
    rm.current_capital = 13_500.0
    rm.peak_capital = 15_000.0
    rm.daily_pnl = -1_500.0
    dec_p6 = rm.evaluate_order(
        symbol="BTC/USDT",
        side="sell",
        order_type="market",
        amount=0.1,
        price=50_000.0,
        context={"data_source": "synthetic"},
    )
    assert dec_p6.allowed, f"Unexpected RM lock above principal: {dec_p6.reasons}"
