from __future__ import annotations

from pathlib import Path

import pandas as pd

from crypto_trading.backtest_engine import BacktestEngine, FeeSchedule
from crypto_trading.shadow_trading import ShadowTradingService


def test_p382_backtest_engine_handles_dirty_series_and_bad_cap() -> None:
    df = pd.DataFrame(
        {
            "Close": ["100.0", "bad", "105.0", None, "110.0"],
            "signal": ["1", "bad", "1", None, "0"],
        }
    )
    engine = BacktestEngine(initial_capital="bad", fee_schedule=FeeSchedule(delay_bars="bad"))
    res = engine.run(df, timeframe="1h")
    assert res["initial_capital"] == "bad"
    assert res["final_equity"] > 0.0
    assert res["total_bars_tested"] == 5
    assert res["signal_delay"] == 1


def test_p382_shadow_trading_fails_closed_on_non_numeric_inputs(tmp_path: Path) -> None:
    svc = ShadowTradingService(tmp_path / "shadow.db")
    bad_intent = svc.create_order_intent(
        strategy="DonchianTrend4hStrategy",
        model_version="v1",
        symbol="BTC/USDT",
        features={"k": 1},
        signal="bad-signal",
        confidence=None,
        target_position=True,
        current_price="bad-price",
        next_realized_price="bad-next",
        cost_estimate_bps="bad-cost",
    )
    assert bad_intent.risk_decision == "BLOCKED_INVALID_INPUT"
    assert bad_intent.signal == 0.0
    assert bad_intent.target_position == 0.0
    assert bad_intent.expected_fill_price == 0.0
    assert bad_intent.counterfactual_pnl == 0.0

    ok_intent = svc.create_order_intent(
        strategy="DonchianTrend4hStrategy",
        model_version="v1",
        symbol="ETH/USDT",
        features={"k": 2},
        signal=1.0,
        confidence=0.8,
        target_position=0.5,
        current_price=2000.0,
        next_realized_price="bad-next",
    )
    assert ok_intent.risk_decision == "SHADOW_APPROVED"
    assert ok_intent.counterfactual_pnl == 0.0
