from __future__ import annotations

from types import SimpleNamespace

from crypto_trading.multi_symbol_runner import MultiSymbolBotManager
from worldquant_brain.ai_tuned_pool_loader import compute_candidate_ev_score
from worldquant_brain.multi_sim_client import _has_full_item


def test_compute_portfolio_equity_does_not_dilute_live_unrealized_drawdown() -> None:
    mgr = MultiSymbolBotManager.__new__(MultiSymbolBotManager)
    mgr.exchange_adapter = object()
    eth_bot = SimpleNamespace(
        symbol="ETH/USDT",
        balance_usdt=4950.0,
        last_price=1600.0,
        entry_price=1564.3,
        get_equity=lambda px: 4750.0,
    )
    xrp_bot = SimpleNamespace(
        symbol="XRP/USDT",
        balance_usdt=4950.0,
        last_price=2.0,
        entry_price=0.0,
        get_equity=lambda px: 4950.0,
    )
    mgr.bots = {"ETH/USDT": eth_bot, "XRP/USDT": xrp_bot}

    eq = mgr._compute_portfolio_equity({"ETH/USDT": 1600.0, "XRP/USDT": 2.0})
    assert eq == 4750.0


def test_ev_score_preserves_saturated_usa_d1_penalty_and_quick_stage_is_not_full() -> None:
    usa_d1_ev = compute_candidate_ev_score(0.5, 0.2, pyramid_deficit=0.7, region_unlock_value=1.0)
    uncovered_ev = compute_candidate_ev_score(0.5, 0.2, pyramid_deficit=1.0, region_unlock_value=1.0)
    assert usa_d1_ev < uncovered_ev
    assert round(usa_d1_ev, 4) == 0.28

    quick_batch = [{"stage": "AI_TUNED_QUICK", "settings": {"simulationMode": "QUICK", "testPeriod": "P1Y"}}]
    full_batch = [{"stage": "AI_TUNED_RESCUE", "settings": {"simulationMode": "FULL", "testPeriod": "P0Y"}}]
    assert _has_full_item(quick_batch) is False
    assert _has_full_item(full_batch) is True
