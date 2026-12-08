import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def test_p129_risk_manager_profit_locked_liq_guard():
    from crypto_trading.risk_manager import RiskManager

    rm = RiskManager()
    # Profitable crash short: entry=58000, trailing stop ratcheted below entry to 52200, exchange liq=61500
    res = rm.verify_exchange_liquidation_price(
        side="SHORT",
        entry_price=58000.0,
        stop_loss_price=52200.0,
        exchange_liq_price=61500.0,
    )
    assert res["allowed"] is True, res
    assert res["reason"] == "EXCHANGE_LIQUIDATION_CONFIRMED_PROFIT_LOCKED"

    # Must still fail-closed if liquidation is inside 5% of stop
    bad = rm.verify_exchange_liquidation_price(
        side="SHORT",
        entry_price=58000.0,
        stop_loss_price=57500.0,
        exchange_liq_price=58100.0,
    )
    assert bad["allowed"] is False


def test_p129_quant_core_exports_and_v228_rules():
    import quant_core
    from worldquant_brain import consultant_rules as cr

    assert callable(quant_core.hump_deadband)
    assert callable(quant_core.vol_scaled_decay)
    assert callable(quant_core.regime_split_sharpe_gate)
    assert cr.P129_V214_V228_RULES["POOL_ORTHOGONAL_MIN_SHARPE"] == 1.58
    assert cr.P129_V214_V228_RULES["POWER_POOL_VOL_RETURN_EXPONENT"] == 0.80
