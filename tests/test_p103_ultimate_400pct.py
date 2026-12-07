"""P103 Ultimate 60k->40k >=400% Pyramider & Deep Rebuild verification tests (100% offline)."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from crypto_trading.floating_profit_pyramider import (
    FloatingProfitPyramider,
    PyramiderConfig,
    PyramidState,
    compute_crash_short_trailing_stop,
    compute_short_liq_price,
)
from crypto_trading.risk_manager import compute_cvar_position_cap
from notifications.alert_manager import _is_safe_webhook_url
from quant_core.shared_factors import benchmark_beta_residual, rolling_skewness_and_vov, signed_amihud
from worldquant_brain.osmosis_and_superalpha_optimizer import build_superalpha_basket

BASE_DIR = Path(__file__).resolve().parent.parent


def _simulate_crash_path(seed: int) -> tuple[float, bool]:
    rng = np.random.default_rng(seed)
    # 60k -> 40k over 80 4h bars with 3 dead-cat bounces of 4.5%-6.8%
    base = np.linspace(60000.0, 40000.0, 80)
    for b_idx in (20, 45, 65):
        amp = float(rng.uniform(0.045, 0.068))
        base[b_idx : b_idx + 4] *= (1.0 + amp * np.array([0.4, 1.0, 0.7, 0.2]))
    prices = base * (1.0 + rng.normal(0.0, 0.004, size=80))
    prices[0], prices[-1] = 60000.0, 40000.0

    cfg = PyramiderConfig(target_leverage=6.0, max_leverage=6.2, step_pct=0.025)
    pyr = FloatingProfitPyramider(cfg)
    fee_slip = 0.0010  # 10 bps per side (20 bps RT)
    init_eq = 10000.0
    bal = init_eq
    qty = (bal * cfg.base_leverage) / prices[0]
    bal -= qty * prices[0] * fee_slip
    avg_entry = prices[0]
    state = PyramidState(level=0, initial_equity=init_eq, last_trigger_px=prices[0], peak_favorable_px=prices[0])
    liquidated = False

    for i in range(1, len(prices)):
        px = float(prices[i])
        liq_px = compute_short_liq_price(avg_entry, bal, qty, mmr=cfg.mmr)
        if px >= liq_px:
            liquidated = True
            return -100.0, True
        res = pyr.evaluate(mark_px=px, avg_entry_px=avg_entry, qty=qty, realized_balance=bal, state=state)
        if res["action"] == "DELEVERAGE":
            rq = float(res["delta_qty"])
            bal += rq * (avg_entry - px) - rq * px * fee_slip
            qty -= rq
        elif res["action"] == "ADD_SHORT":
            aq = float(res["delta_qty"])
            new_qty = qty + aq
            avg_entry = (qty * avg_entry + aq * px) / new_qty
            bal -= aq * px * fee_slip
            qty = new_qty
            state.level += 1
            state.last_trigger_px = px

    final_eq = bal + qty * (avg_entry - prices[-1]) - qty * prices[-1] * fee_slip
    return (final_eq / init_eq - 1.0) * 100.0, liquidated


def test_crash_60k_to_40k_50_paths_over_400pct_zero_liquidations() -> None:
    rets = []
    liqs = 0
    for s in range(50):
        r, liq = _simulate_crash_path(s)
        rets.append(r)
        if liq:
            liqs += 1
    assert liqs == 0, f"Had {liqs}/50 liquidations!"
    assert float(np.median(rets)) >= 400.0, f"Median return {np.median(rets):.2f}% < 400%"


def test_cvar_short_direction_sign_and_nan_safety() -> None:
    crash_rets = [-0.08] * 15 + [0.005] * 5 + [float("nan")]
    # For SHORT, -8% market crash is +8% profit -> scale must stay 1.0 (not crushed to 0.20!)
    assert compute_cvar_position_cap(crash_rets, proposed_side="SHORT") == 1.0
    assert compute_cvar_position_cap(crash_rets, proposed_side="LONG") < 0.5


def test_shared_factors_support_1d_and_2d() -> None:
    s_close = pd.Series(np.linspace(100.0, 90.0, 40))
    s_vol = pd.Series(np.full(40, 1000.0))
    assert len(signed_amihud(s_close, s_vol)) == 40
    df_close = pd.DataFrame({"A": s_close, "B": s_close * 1.1})
    df_vol = pd.DataFrame({"A": s_vol, "B": s_vol})
    res_2d = signed_amihud(df_close, df_vol)
    assert isinstance(res_2d, pd.DataFrame) and res_2d.shape == (40, 2)
    sk, vov = rolling_skewness_and_vov(df_close.pct_change().fillna(0.0))
    assert sk.shape == (40, 2) and vov.shape == (40, 2)
    resid = benchmark_beta_residual(df_close.pct_change().fillna(0.0), s_close.pct_change().fillna(0.0))
    assert resid.shape == (40, 2)


def test_order_manager_and_auth_and_prescreener_and_pnl_fixes() -> None:
    om = (BASE_DIR / "crypto_trading/order_manager.py").read_text(encoding="utf-8")
    assert "order_idempotency" not in om and "idempotent_orders" in om
    rm = (BASE_DIR / "crypto_trading/risk_manager.py").read_text(encoding="utf-8")
    assert "if db_path and not is_reduce_only:" in rm
    auth = (BASE_DIR / "worldquant_brain/auth_session.py").read_text(encoding="utf-8")
    assert "_last_jwt_probe_monotonic" in auth
    pre = (BASE_DIR / "worldquant_brain/local_alpha_prescreener.py").read_text(encoding="utf-8")
    assert 'panel["volume"].astype(float).rolling(20, min_periods=5).mean()' in pre
    pnl = (BASE_DIR / "scripts/export_crypto_pnl_to_drive.py").read_text(encoding="utf-8")
    assert 'os.getenv("DATA_DIR"' in pnl
    assert _is_safe_webhook_url("http://127.0.0.1/hook") is False


def test_0014_audit_regressions_fixed() -> None:
    from web_ui.sse_hub import SSEHub
    from worldquant_brain.consultant_rules import get_quarter_submission_days_status
    from worldquant_brain.two_stage_funnel import classify_field_semantic_role

    # 1. No vec_avg(vec_avg(...)) double wrapping
    assert classify_field_semantic_role("VEC:anl4_est") == "vector"
    assert classify_field_semantic_role("vec_avg(anl4_est)") != "vector"

    # 2. Non-SuperAlpha daily quota filter in submit_api.py (P108: Regular + Power Pool share daily slot)
    sa = (BASE_DIR / "worldquant_brain/submit_api.py").read_text(encoding="utf-8")
    assert "COALESCE(UPPER(submission_type), 'REGULAR') != 'SUPERALPHA'" in sa
    assert "def patch_alpha_description(" in sa

    # 3. reserve_retest_engine has enqueue_job()
    rre = (BASE_DIR / "worldquant_brain/reserve_retest_engine.py").read_text(encoding="utf-8")
    assert "def enqueue_job(" in rre

    # 4. BrainClient has db_path parameter
    bc = (BASE_DIR / "worldquant_brain/brain_client.py").read_text(encoding="utf-8")
    assert "self.db_path" in bc

    # 5. Dynamic quarter dates (no hardcoded 2026-12-05)
    q = get_quarter_submission_days_status(["2027-01-10", "2027-01-12"], today_iso="2027-02-01")
    assert q["distinct_days_completed"] == 2
    assert q["quarter_end"] == "2027-03-31"

    # 6. SSEHub publish/subscribe
    hub = SSEHub()
    q_sub = hub.subscribe()
    hub.publish("crypto.pyramid", {"level": 3})
    assert "crypto.pyramid" in q_sub.get_nowait()

    # 7. Thin README.md & GEMINI.md SSOT pointers
    readme = (BASE_DIR / "README.md").read_text(encoding="utf-8")
    gemini = (BASE_DIR / "GEMINI.md").read_text(encoding="utf-8")
    assert len(readme.splitlines()) < 60 and "AGENTS.md" in readme
    assert len(gemini.splitlines()) <= 80 and "AGENTS.md" in gemini
    assert "11 區域" not in gemini
