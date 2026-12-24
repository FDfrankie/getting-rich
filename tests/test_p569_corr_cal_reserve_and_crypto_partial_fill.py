from __future__ import annotations

from crypto_trading.risk_manager import RiskManager
from worldquant_brain.reserve_retest_engine import _job_id
from worldquant_brain.shared_constants import REGION_CONFIGS


def test_p569_risk_manager_daily_loss_applies_above_principal() -> None:
    rm = RiskManager(initial_capital=5000.0)
    rm.daily_loss_limit = 0.05
    rm.max_drawdown_limit = 0.15
    rm.current_capital = 5800.0
    rm.peak_capital = 6400.0
    rm.daily_pnl = -400.0
    dec = rm.evaluate_order(
        symbol="BTC/USDT",
        side="buy",
        order_type="market",
        amount=0.01,
        price=50_000.0,
        context={"data_source": "synthetic"},
    )
    assert dec.allowed is False
    assert any("Daily loss limit reached" in str(r) for r in dec.reasons)


def test_p569_reserve_retest_job_id_distinguishes_settings() -> None:
    j1 = _job_id("RESERVE_FULL_RETEST", "USA", "rank(close)", 'FULL|{"decay": 4}')
    j2 = _job_id("RESERVE_FULL_RETEST", "USA", "rank(close)", 'FULL|{"decay": 6}')
    assert j1 != j2


def test_p569_shared_constants_hkg_universe_parity() -> None:
    assert REGION_CONFIGS["HKG"]["universe"] == "TOP800"
