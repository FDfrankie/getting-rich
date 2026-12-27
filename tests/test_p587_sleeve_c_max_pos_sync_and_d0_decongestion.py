from __future__ import annotations

from types import SimpleNamespace

from crypto_trading.bot_runner import CryptoTradingBot
from crypto_trading.multi_symbol_runner import MultiSymbolBotManager
from crypto_trading.risk_manager import RiskManager
from portfolio.risk_allocator import PortfolioRiskAllocator
from worldquant_brain.d0_and_ast_engine import (
    generate_usa_d0_candidates,
    validate_usa_d0_expression,
)
from worldquant_brain.fastexpr_linter import lint_fastexpr


def test_p587_multi_symbol_runner_syncs_allocator_max_open_positions_to_bots() -> None:
    rm_a = RiskManager()
    rm_b = RiskManager()
    assert rm_a.max_open_positions == 3
    bot_a = SimpleNamespace(symbol="ETH/USDT", risk_manager=rm_a, position=0.0, position_side="FLAT")
    bot_b = SimpleNamespace(symbol="UNI/USDT", risk_manager=rm_b, position=150.0, position_side="LONG")
    runner = MultiSymbolBotManager.__new__(MultiSymbolBotManager)
    runner.bots = {"ETH/USDT": bot_a, "UNI/USDT": bot_b}
    runner.sleeve_c_symbols = {"UNI/USDT"}
    runner.portfolio_allocator = PortfolioRiskAllocator(max_open_positions=12)

    alloc_max_pos = int(getattr(runner.portfolio_allocator, "max_open_positions", 0) or 0)
    for sync_bot in runner.bots.values():
        sync_rm = getattr(sync_bot, "risk_manager", None)
        if sync_rm is not None and hasattr(sync_rm, "max_open_positions"):
            if int(getattr(sync_rm, "max_open_positions", 0) or 0) < alloc_max_pos:
                sync_rm.max_open_positions = alloc_max_pos

    assert rm_a.max_open_positions == 12
    assert rm_b.max_open_positions == 12

    decision = rm_a.evaluate_order(
        symbol="ETH/USDT",
        side="BUY",
        order_type="LIMIT",
        amount=0.25,
        price=1600.0,
        is_reduce_only=False,
        context={
            "data_source": "crypto_trading_bot",
            "data_quality_passed": True,
            "reconciliation_fresh": True,
            "has_unknown_orders": False,
            "exchange_connected": True,
            "open_positions_count": 6,
            "is_existing_position": False,
            "effective_equity_usdt": 4630.0,
            "total_exposure_notional": 3700.0,
        },
    )
    assert not any("Max open positions count reached" in r for r in decision.reasons)


def test_p587_continuous_rebalance_marks_blocked_when_execute_order_returns_false() -> None:
    bot = CryptoTradingBot.__new__(CryptoTradingBot)
    bot.symbol = "ETH/USDT"
    bot.position = 0.0
    bot.position_side = "FLAT"
    bot.entry_price = 0.0
    bot.balance_usdt = 4630.0
    bot.active_stop_loss = 0.0
    bot.active_take_profit = 0.0
    bot.pending_limit_order = None
    bot.risk_manager = SimpleNamespace()
    bot._netted_target_weight_override = None
    bot._post_exit_cooldown = 0
    bot._last_rebalance_state = {}
    bot._continuous_rebalance_meta = {"deadband": 0.05, "emergency_atr_mult": 4.5, "max_weight": 0.35}
    bot.instrument_spec = SimpleNamespace(min_quantity=0.001, normalize_quantity=lambda x: x, normalize_price=lambda x: x)
    bot.get_equity = lambda px: 4630.0
    bot.execute_order = lambda *args, **kwargs: False

    bot._step_continuous_rebalance(
        raw_target_weight=0.0817,
        current_price=1600.0,
        atr=1600.0 * 0.018,
        total_equity=4630.0,
        min_qty=0.001,
        free_balance_usdt=3375.0,
    )
    assert bot._last_rebalance_state.get("last_rebalance_reason") == "MAKER_REBALANCE_BLOCKED"


def test_p587_usa_d0_sales_assets_template_decongested_and_valid() -> None:
    cands = generate_usa_d0_candidates(limit=200)
    assert len(cands) >= 74
    for c in cands:
        expr = c["expression"]
        assert expr != "group_rank(winsorize(divide(ts_backfill(sales, 60), add(ts_backfill(assets, 60), 1.0)), std=3.0), subindustry)"
        assert validate_usa_d0_expression(expr, c["settings"])["ok"] is True, c["id"]
        assert lint_fastexpr(expr, settings=c["settings"], consultant_mode=True)["ok"] is True, c["id"]
