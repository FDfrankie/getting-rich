"""Unit tests for P279 rollup (P285-P288 audit fixes)."""
from __future__ import annotations

from crypto_trading.execution_cost_filter import CentralRateLimitBudget
from crypto_trading.floating_profit_pyramider import (
    FloatingProfitPyramider,
    PyramidState,
    commit_tiered_stop_fill,
    evaluate_tiered_stops,
)
from crypto_trading.timeframe_policy import TimeframePolicy, TimeframeStatus
from scripts.build_consultant_action_plans import _normalize_record
from web_ui.auth import AuthManager, Role


def test_p279_auth_manager_nonfinite_ttl() -> None:
    am = AuthManager(max_sessions=float("inf"))
    sid = am.create_session("u1", Role.ADMIN, ttl=float("nan"))
    sess = am.get_session(sid)
    assert sess is not None and sess["role"] == Role.ADMIN


def test_p279_delay0_and_timeframe_none() -> None:
    rec = _normalize_record({"alpha_id": "a1", "delay": 0, "decay": 0, "sharpe": float("nan")})
    assert rec["delay"] == 0 and rec["decay"] == 0 and rec["sharpe"] == 0.0
    assert TimeframePolicy.get_status(None) == TimeframeStatus.EXPERIMENTAL_RESEARCH_ONLY


def test_p279_pyramider_and_rate_limit_nonfinite() -> None:
    fpp = FloatingProfitPyramider()
    st = PyramidState()
    ev = fpp.evaluate(state=st, mark_px=float("nan"), avg_entry_px=100.0, qty=1.0, realized_balance=1000.0)
    assert ev["reason"] == "NON_FINITE_INPUT"
    ts = evaluate_tiered_stops(state=st, mark_px=float("inf"), avg_entry_px=100.0, total_qty=1.0, realized_balance=1000.0, atr=1.0)
    assert ts["action"] == "HOLD"
    commit_tiered_stop_fill(st, action="STOP_ADDON_ONLY", filled_qty=float("nan"), mark_px=float("nan"))

    rl = CentralRateLimitBudget("binance")
    rl.record_response(status_code=200, used_weight_header="N/A", now=float("nan"))
