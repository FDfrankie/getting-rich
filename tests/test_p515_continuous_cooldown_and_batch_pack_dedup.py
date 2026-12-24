from pathlib import Path
from unittest.mock import MagicMock

from crypto_trading.bot_runner import CryptoTradingBot


def test_p515_bot_runner_continuous_emergency_exit_sets_and_enforces_cooldown():
    bot = object.__new__(CryptoTradingBot)
    bot.symbol = "ETH/USDT"
    bot.balance_usdt = 5000.0
    bot.position = 1.0
    bot.position_side = "LONG"
    bot.entry_price = 2000.0
    bot.active_stop_loss = 0.0
    bot.active_take_profit = 0.0
    bot.pending_limit_order = None
    bot._post_exit_cooldown = 0
    bot._continuous_rebalance_meta = {"deadband": 0.05, "emergency_atr_mult": 4.5, "emergency_exit_cooldown_bars": 2}
    bot.risk_manager = MagicMock()
    bot.risk_manager.get_daily_drawdown_pct.return_value = 0.0
    executed = []

    def _fake_exec(side, qty, price, **kwargs):
        executed.append((side, qty, price, kwargs))
        bot.position = 0.0
        bot.position_side = "FLAT"
        bot.entry_price = 0.0

    bot.execute_order = _fake_exec

    dec_exit = bot._step_continuous_rebalance(
        raw_target_weight=0.30,
        current_price=1700.0,
        atr=40.0,
        total_equity=5000.0,
        min_qty=0.001,
    )
    assert dec_exit["action"] == "EMERGENCY_EXIT"
    assert len(executed) == 1
    assert bot._post_exit_cooldown == 2

    dec_cd = bot._step_continuous_rebalance(
        raw_target_weight=0.30,
        current_price=1720.0,
        atr=40.0,
        total_equity=5000.0,
        min_qty=0.001,
    )
    assert dec_cd["action"] == "HOLD"
    assert "EMERGENCY_EXIT_COOLDOWN" in dec_cd["reason"]
    assert len(executed) == 1


def test_p515_alpha_factory_quick_topup_dedup_and_fallback_full_guard():
    src = Path("worldquant_brain/alpha_factory_v2.py").read_text(encoding="utf-8")
    assert "if not expr_s or expr_s in existing_exprs:" in src
    assert '_fb_q_types = ("FULL_PROMOTE", "HEALER", "PAIRWISE", "STAGE2_EXPLOIT") if allow_full else ("PAIRWISE", "STAGE2_EXPLOIT")' in src
    assert 'if _fb_mode == "FULL":' in src
    assert "fb = self._top_up_full_batch(fb[:full_lim], region_datasets_fields, full_lim)" in src
