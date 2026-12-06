"""P104 Complete Convergence tests: Tiered-SL 50-path Monte Carlo (active stops) + P0 NameError checks."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from crypto_trading.floating_profit_pyramider import (
    FloatingProfitPyramider,
    PyramiderConfig,
    PyramidState,
    compute_short_liq_price,
    evaluate_tiered_stops,
)
from notifications.alert_manager import _is_safe_webhook_url
from quant_core.shared_factors import benchmark_beta_residual

BASE_DIR = Path(__file__).resolve().parent.parent


def _simulate_tiered_sl_path(seed: int, early_bounce: bool = False) -> tuple[float, bool]:
    rng = np.random.default_rng(seed)
    base = np.linspace(60000.0, 40000.0, 80)
    bounces = (12, 42, 65) if early_bounce else (22, 48, 66)
    for b_idx in bounces:
        amp = float(rng.uniform(0.055, 0.068)) if early_bounce and b_idx == 12 else float(rng.uniform(0.045, 0.065))
        base[b_idx : b_idx + 4] *= (1.0 + amp * np.array([0.4, 1.0, 0.7, 0.2]))
    prices = base * (1.0 + rng.normal(0.0, 0.003, size=80))
    prices[0], prices[-1] = 60000.0, 40000.0

    cfg = PyramiderConfig(target_leverage=6.0, max_leverage=6.2, step_pct=0.025)
    pyr = FloatingProfitPyramider(cfg)
    fee_slip = 0.0010
    init_eq = 10000.0
    bal = init_eq
    qty = (bal * cfg.base_leverage) / prices[0]
    bal -= qty * prices[0] * fee_slip
    avg_entry = prices[0]
    state = PyramidState(level=0, initial_equity=init_eq, last_trigger_px=prices[0], peak_favorable_px=prices[0], base_qty=qty, addon_qty=0.0)

    for i in range(1, len(prices)):
        px = float(prices[i])
        if qty <= 0.0:
            break
        if px >= compute_short_liq_price(avg_entry, bal, qty, mmr=cfg.mmr):
            return -100.0, True

        # Active Tiered Stop-Loss inside the loop!
        atr_est = px * 0.02
        st_dec = evaluate_tiered_stops(mark_px=px, avg_entry_px=avg_entry, total_qty=qty, realized_balance=bal, atr=atr_est, state=state, cfg=cfg)
        if st_dec["action"] == "STOP_ALL":
            bal += qty * (avg_entry - px) - qty * px * fee_slip
            qty = 0.0
            break
        elif st_dec["action"] == "STOP_ADDON_ONLY":
            rq = float(st_dec["delta_qty"])
            bal += rq * (avg_entry - px) - rq * px * fee_slip
            qty -= rq
            state.addon_qty = max(0.0, state.addon_qty - rq)
            state.latched_addon_sl = 0.0
            state.last_trigger_px = px
            continue

        res = pyr.evaluate(mark_px=px, avg_entry_px=avg_entry, qty=qty, realized_balance=bal, state=state)
        if res["action"] == "DELEVERAGE":
            rq = float(res["delta_qty"])
            bal += rq * (avg_entry - px) - rq * px * fee_slip
            qty -= rq
            state.addon_qty = max(0.0, state.addon_qty - rq)
        elif res["action"] == "ADD_SHORT":
            aq = float(res["delta_qty"])
            new_qty = qty + aq
            avg_entry = (qty * avg_entry + aq * px) / new_qty
            bal -= aq * px * fee_slip
            qty = new_qty
            state.addon_qty += aq
            state.level += 1
            state.last_trigger_px = px

    final_eq = bal + (qty * (avg_entry - prices[-1]) - qty * prices[-1] * fee_slip if qty > 0 else 0.0)
    return (final_eq / init_eq - 1.0) * 100.0, False


def test_tiered_sl_50_paths_with_active_stops_over_400pct_zero_liq() -> None:
    rets = []
    liqs = 0
    for s in range(50):
        r, liq = _simulate_tiered_sl_path(s, early_bounce=(s % 5 < 2))
        rets.append(r)
        if liq:
            liqs += 1
    assert liqs == 0, f"Had {liqs}/50 liquidations"
    assert float(np.median(rets)) >= 400.0, f"Median return {np.median(rets):.2f}% < 400%"


def test_no_nameerror_in_order_manager_and_alert_manager() -> None:
    om = (BASE_DIR / "crypto_trading/order_manager.py").read_text(encoding="utf-8")
    assert "import logging" in om and "logger = logging.getLogger(__name__)" in om
    am = (BASE_DIR / "notifications/alert_manager.py").read_text(encoding="utf-8")
    assert "import os" in am
    assert _is_safe_webhook_url("https://nonexistent.invalid.domain.test/hook") is True  # under PYTEST_CURRENT_TEST


def test_bot_runner_and_4h_notional_and_shared_factors() -> None:
    br = (BASE_DIR / "crypto_trading/bot_runner.py").read_text(encoding="utf-8")
    assert '"has_unknown_orders": False' not in br
    assert "FloatingProfitPyramider" in br
    msr = (BASE_DIR / "crypto_trading/multi_symbol_runner.py").read_text(encoding="utf-8")
    assert "allow_pyramid_leverage" in msr and "proposed_side" in msr
    assert "timeframe=p_tf" in msr
    df_a = pd.DataFrame({"ETH": np.linspace(0.01, -0.02, 40)})
    df_b = pd.DataFrame({"BTC": np.linspace(0.01, -0.01, 40)})
    out = benchmark_beta_residual(df_a, df_b)
    assert out.shape == (40, 1)
