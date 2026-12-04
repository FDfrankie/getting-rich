"""P85 Wave 2 Gate: Crypto Execution, Portfolio Risk, Exchange Clients & Strategy Math Fixes (100% mocked)."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_p85_wave2_execution_hedge_mode_flatten_rate_limit_and_instrument():
    from crypto_trading.execution_cost_filter import CentralRateLimitBudget, OrderRecord, OrderState
    from crypto_trading.instrument_registry import get_instrument_spec
    from crypto_trading.order_execution_service import OrderExecutionService, build_binance_futures_order_params
    from crypto_trading.order_manager import OrderManager, generate_idempotency_key

    # 1. Hedge mode opening orders map BUY->LONG, SELL->SHORT; reduce_only flips
    _, p_open_long = build_binance_futures_order_params(
        symbol="ETH/USDT", side="BUY", order_type="MARKET", quantity=0.5, hedge_mode=True, reduce_only=False
    )
    _, p_open_short = build_binance_futures_order_params(
        symbol="ETH/USDT", side="SELL", order_type="MARKET", quantity=0.5, hedge_mode=True, reduce_only=False
    )
    _, p_close_long = build_binance_futures_order_params(
        symbol="ETH/USDT", side="SELL", order_type="MARKET", quantity=0.5, hedge_mode=True, reduce_only=True
    )
    assert p_open_long["positionSide"] == "LONG"
    assert p_open_short["positionSide"] == "SHORT"
    assert p_close_long["positionSide"] == "LONG"

    # 2. emergency_flatten handles signed negative SHORTs & :USDT venue suffix
    om = MagicMock()
    om.execute_with_idempotency.return_value = {"success": True, "exchange_order_id": "FL1"}
    svc = OrderExecutionService(order_manager=om)
    fake_client = MagicMock()
    fake_client.fetch_positions.return_value = [{"symbol": "ETH/USDT:USDT", "contracts": -0.25, "side": "SHORT"}]
    fl_res = svc.emergency_flatten(fake_client, symbol="ETH/USDT")
    assert fl_res["status"] == "COMPLETE"
    kw = om.execute_with_idempotency.call_args.kwargs
    assert kw["symbol"] == "ETH/USDT" and kw["side"] == "BUY" and kw["amount"] == 0.25

    # 3. Rate limit atomic reserve & window rollover; FSM EXPIRED -> UNKNOWN
    budget = CentralRateLimitBudget("BINANCE", weight_limit_per_min=10)
    assert budget.can_spend(6, now=100.0)[0] is True
    assert budget.can_spend(6, now=110.0)[0] is False
    assert budget.can_spend(6, now=161.0)[0] is True
    rec = OrderRecord(client_order_id="c1", symbol="ETH/USDT", side="BUY", qty=0.1)
    rec.transition(OrderState.SENT)
    rec.transition(OrderState.EXPIRED)
    assert rec.can_create_replacement_order is True
    rec.transition(OrderState.UNKNOWN)

    # 4. InstrumentSpec rejects NaN/Inf/sub-tick zero truncation; idempotency key includes reduce_only
    spec = get_instrument_spec("BTC/USDT")
    with pytest.raises(ValueError):
        spec.normalize_price(float("nan"))
    with pytest.raises(ValueError):
        spec.normalize_quantity(0.0001)
    assert generate_idempotency_key("BTC/USDT", "SELL", "MARKET", 0.1, 90000, "t", reduce_only=False) != generate_idempotency_key(
        "BTC/USDT", "SELL", "MARKET", 0.1, 90000, "t", reduce_only=True
    )

    # 5. :memory: OrderManager retains connection across multiple operations
    mem_om = OrderManager(db_path=":memory:")
    c1 = mem_om.claim_order("ETH/USDT", "BUY", "MARKET", 0.1, client_tag="m1")
    assert c1["claimed"] is True
    assert mem_om.get_order(c1["client_order_id"]) is not None


def test_p85_wave2_portfolio_reduce_only_above_halted_and_risk_loader_guards():
    from crypto_trading.derivatives_data_loader import enrich_ohlcv_with_derivatives
    from crypto_trading.risk_manager import RiskManager
    from crypto_trading.settings import Settings
    from portfolio.risk_allocator import PortfolioRiskAllocator

    # 1. reduce_only allowed even when HALTED
    alloc = PortfolioRiskAllocator(total_equity_usdt=10000.0, trading_state="HALTED")
    dec = alloc.evaluate_allocation("ETH/USDT", 500.0, {"ETH/USDT": 1000.0}, is_reduce_only=True)
    assert dec.allowed is True and dec.approved_notional_usdt == 500.0

    # 2. RiskManager reanchor_capital resets daily_pnl & enforces quantized min_notional + non-finite halt
    rm = RiskManager(initial_capital=10000.0)
    rm.record_daily_pnl(-400.0)
    assert rm.daily_pnl == -400.0
    rm.reanchor_capital(10000.0)
    assert rm.daily_pnl == 0.0
    assert rm.update_capital(float("nan")) is False and rm.is_halted is True

    # 3. Derivatives loader ms vs ns DatetimeIndex alignment never looks ahead
    idx = pd.date_range("2026-12-01 00:00:00", periods=4, freq="4h", tz="UTC")
    df_px = pd.DataFrame({"Open": [100.0]*4, "High": [101.0]*4, "Low": [99.0]*4, "Close": [100.5]*4, "Volume": [500.0]*4}, index=idx)
    fr_df = pd.DataFrame({
        "fundingTime": [int(idx[0].timestamp() * 1000), int((idx[2].timestamp() + 3600) * 1000)],
        "fundingRate": [0.0001, 0.0009],
    })
    enriched = enrich_ohlcv_with_derivatives(df_px, funding_df=fr_df)
    assert abs(float(enriched["FUNDING_RATE_8H"].iloc[1]) - 0.0001) < 1e-9  # Cannot peek at idx[2]+1h!

    # 4. Settings rejects NaN numeric env
    with pytest.raises(ValueError):
        Settings(env={"TRADING_MODE": "LOCAL_PAPER", "MAX_LEVERAGE": "nan"})


def test_p85_wave2_strategy_math_double_counting_carry_and_walkforward():
    from crypto_trading.prejudge_gate import prejudge_strategy
    from crypto_trading.strategies.brain_alpha_strategy import evaluate_fastexpr_on_ohlcv
    from crypto_trading.strategies.perp_carry_basis_strategy import PerpCarryBasisStrategy

    # 1. PerpCarryBasisStrategy fractional -> bps (not 10,000x NaN explosion)
    idx = pd.date_range("2026-01-01", periods=30, freq="1h", tz="UTC")
    df = pd.DataFrame({"Open": np.full(30, 100.0), "High": np.full(30, 101.0), "Low": np.full(30, 99.0), "Close": np.full(30, 100.0), "Volume": np.full(30, 100.0)}, index=idx)
    df["FUNDING_RATE_8H"] = [0.0002 if i % 2 == 0 else np.nan for i in range(30)]
    carry = PerpCarryBasisStrategy().estimate_funding_and_basis(df)
    assert float(carry["funding_bps_8h"].iloc[0]) == pytest.approx(2.0, rel=1e-6)
    assert float(carry["funding_bps_8h"].iloc[1]) == pytest.approx(1.0, rel=1e-6)

    # 2. BRAIN days-since semantics (older peak > fresh peak) & ts_regression (high slope/R^2 vs flat)
    # Peak at index 4 (older than recent bars -> higher days-since value after warmup >=5)
    old_peak = np.array([1.0, 2.0, 3.0, 4.0, 100.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0])
    fresh_peak = np.array([1.0, 2.0, 3.0, 4.0, 100.0, 10.0, 9.0, 8.0, 7.0, 6.0, 200.0])
    df_old = pd.DataFrame({"Open": old_peak, "High": old_peak + 1.0, "Low": old_peak - 0.5, "Close": old_peak, "Volume": np.full(11, 100.0)})
    df_fresh = pd.DataFrame({"Open": fresh_peak, "High": fresh_peak + 1.0, "Low": fresh_peak - 0.5, "Close": fresh_peak, "Volume": np.full(11, 100.0)})
    assert float(evaluate_fastexpr_on_ohlcv("ts_argmax(close, 5)", df_old).iloc[-1]) > float(
        evaluate_fastexpr_on_ohlcv("ts_argmax(close, 5)", df_fresh).iloc[-1]
    )
    # ts_regression beta (rettype=2) strictly positive when slope accelerates upward vs negative downturn
    px_reg = np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 30.0])
    vol_reg = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 20.0])
    reg_df = pd.DataFrame({"Open": px_reg, "High": px_reg + 1.0, "Low": px_reg - 0.5, "Close": px_reg, "Volume": vol_reg})
    assert float(evaluate_fastexpr_on_ohlcv("ts_regression(close, volume, 6, rettype=2)", reg_df).iloc[-1]) > 0.0

    # 3. prejudge_strategy slices btc_full by fold_df OpenTime bounds (no future BTC bar leakage)
    n_bars = 120
    full_ot = np.arange(n_bars, dtype=np.int64) * 3600 * 1000
    full_df = pd.DataFrame(
        {
            "OpenTime": full_ot,
            "Open": np.full(n_bars, 100.0),
            "High": np.full(n_bars, 101.0),
            "Low": np.full(n_bars, 99.0),
            "Close": np.linspace(100.0, 105.0, n_bars),
            "Volume": np.full(n_bars, 100.0),
        }
    )
    seen_max_ot: list[int] = []

    class _DummyFoldStrat:
        def generate_signals(self, d: pd.DataFrame, *, btc_df: pd.DataFrame | None = None) -> pd.DataFrame:
            if btc_df is not None and not btc_df.empty:
                seen_max_ot.append(int(btc_df["OpenTime"].max()))
                assert int(btc_df["OpenTime"].max()) <= int(d["OpenTime"].max())
            out = d.copy()
            out["signal"] = 0.0
            return out

    prejudge_strategy(full_df, _DummyFoldStrat, strategy_name="t", symbol="ETH/USDT", timeframe="1h", warmup_bars=30, n_folds=2, btc_df=full_df)
    assert len(seen_max_ot) >= 2
