from __future__ import annotations

from crypto_trading.position_lifecycle import PositionLifecycleMixin
from crypto_trading.strategies.conditional_prob_rl_strategy import (
    BeliefSnapshot,
    BeliefStateContextualRLPolicy,
    ConditionalProbRLStrategy,
)


class _DummyRiskManager:
    def calculate_position_size(self, price: float, atr: float) -> dict[str, float]:
        return {
            "stop_loss_long": price - 2.0 * atr,
            "take_profit_long": price + 4.0 * atr,
            "stop_loss_short": price + 2.0 * atr,
            "take_profit_short": price - 4.0 * atr,
        }


class _DummyBot(PositionLifecycleMixin):
    def __init__(self, strategy: object) -> None:
        self.strategy = strategy
        self.risk_manager = _DummyRiskManager()
        self.exchange_adapter = None
        self.exec_timeframe = "3m"
        self.position = 10.0
        self.position_side = "LONG"
        self.entry_price = 100.0
        self.active_stop_loss = 98.5
        self.active_take_profit = 106.0
        self.partial_tp_taken = False
        self.pyramided = False
        self.pyramid_managed_stop = False
        self.pyramid_level = 0
        self._bars_held = 0
        self._peak_favorable_px = 100.0
        self.orders: list[tuple[str, float, float, str]] = []

    def execute_order(
        self,
        side: str,
        qty: float,
        price: float,
        *,
        reason: str = "",
        reduce_only: bool = False,
        prefer_maker: bool = False,
    ) -> bool:
        self.orders.append((side, qty, price, reason))
        self.position = 0.0
        self.position_side = "FLAT"
        return True


def test_dynamic_breakeven_and_chandelier_profit_lock() -> None:
    strat = ConditionalProbRLStrategy(timeframe="3m")
    bot = _DummyBot(strat)
    bot._init_or_ratchet_stops("LONG", 101.25, 1.0)
    assert bot.active_stop_loss >= 100.16

    bot._init_or_ratchet_stops("LONG", 102.0, 1.0)
    assert bot.active_stop_loss >= 100.50


def test_max_hold_underwater_exit_closes_stagnant_loser() -> None:
    strat = ConditionalProbRLStrategy(timeframe="3m")
    bot = _DummyBot(strat)
    bot._bars_held = strat.max_hold_bars
    closed = bot._manage_open_position(
        side="LONG",
        current_price=99.6,
        bar_high=99.8,
        bar_low=99.5,
        atr=1.0,
        min_qty=0.1,
        partial_tp_mult=2.0,
        use_intrabar=False,
    )
    assert closed is True
    assert len(bot.orders) == 1
    assert "超時水下強制出場" in bot.orders[0][3]


def test_max_hold_does_not_force_close_profitable_position() -> None:
    strat = ConditionalProbRLStrategy(timeframe="3m")
    bot = _DummyBot(strat)
    bot._bars_held = strat.max_hold_bars
    closed = bot._manage_open_position(
        side="LONG",
        current_price=100.5,
        bar_high=100.6,
        bar_low=100.2,
        atr=1.0,
        min_qty=0.1,
        partial_tp_mult=2.0,
        use_intrabar=False,
    )
    assert closed is False
    assert len(bot.orders) == 0


def test_conditional_prob_conviction_gate_and_strategy_defaults() -> None:
    strat = ConditionalProbRLStrategy(timeframe="3m")
    assert strat.breakeven_trigger_atr == 1.20
    assert strat.max_stop_loss_pct == 0.015

    policy = BeliefStateContextualRLPolicy()
    low_conf = BeliefSnapshot(
        p_long_short_h=0.80,
        p_short_short_h=0.20,
        p_long_long_h=0.80,
        p_short_long_h=0.20,
        ev_atr_long=2.0,
        ev_atr_short=-1.0,
        posterior_confidence=0.25,
        trend_z=1.5,
        vol_regime=0.0,
        current_pos=0.0,
        ofi_score=0.5,
    )
    act_low, _ = policy.select_action(low_conf)
    assert act_low == 0.0

    high_conf = BeliefSnapshot(
        p_long_short_h=0.80,
        p_short_short_h=0.20,
        p_long_long_h=0.80,
        p_short_long_h=0.20,
        ev_atr_long=2.0,
        ev_atr_short=-1.0,
        posterior_confidence=0.55,
        trend_z=1.5,
        vol_regime=0.0,
        current_pos=0.0,
        ofi_score=0.5,
    )
    act_high, _ = policy.select_action(high_conf)
    assert act_high > 0.0
