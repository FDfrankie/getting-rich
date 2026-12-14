"""Unit tests for P280 (Round P290) portfolio, gate, recon & auth safety."""
from __future__ import annotations

import math

import pandas as pd

from crypto_trading.reconciliation_service import ReconciliationService
from portfolio.multi_engine_allocator import optimize_multi_engine_portfolio
from portfolio.risk_allocator import PortfolioRiskAllocator, apply_correlation_discount
from worldquant_brain.auth_session import extract_jwt_exp


def test_p280_risk_allocator_bool_and_nonfinite_init() -> None:
    alloc = PortfolioRiskAllocator(
        total_equity_usdt=float("nan"),
        hard_drawdown_pct=float("nan"),
    )
    assert alloc.total_equity_usdt == 0.0
    assert math.isfinite(alloc.hard_drawdown_pct)
    alloc.update_equity(None)
    assert alloc.total_equity_usdt == 0.0
    res = apply_correlation_discount("BTC/USDT", 100.0, {"ETH/USDT": True}, {"BTC/USDT": {"ETH/USDT": 0.9}})
    assert res.get("error") == "NON_FINITE_INPUT"


def test_p280_multi_engine_short_history_and_cagr_guard() -> None:
    short = pd.Series([0.01] * 5)
    st_short = optimize_multi_engine_portfolio({"e1": short}, max_gross_leverage=0.0)
    assert st_short.gross_leverage == 0.0

    booming = pd.Series([0.20] * 25)
    st_boom = optimize_multi_engine_portfolio({"e1": booming}, bars_per_year=2190.0, max_gross_leverage=1.0)
    assert math.isfinite(st_boom.cagr_pct) and math.isfinite(st_boom.calmar)


def test_p280_recon_rejects_bool_and_jwt_exp_sanitized() -> None:
    svc = ReconciliationService()
    rep = svc.reconcile(
        local_positions={"BTC/USDT": True},
        remote_positions=[],
        local_orders=[],
        remote_orders=[],
        local_balance=False,
        remote_balance=100.0,
    )
    assert not rep["is_reconciled"]
    assert any("local position" in d.lower() or "balance" in d.lower() for d in rep["discrepancies"])

    import base64, json
    hdr = base64.urlsafe_b64encode(b"{}").decode().rstrip("=")
    bad_pay = base64.urlsafe_b64encode(json.dumps([1, 2, 3]).encode()).decode().rstrip("=")
    assert extract_jwt_exp(f"{hdr}.{bad_pay}.sig") is None
