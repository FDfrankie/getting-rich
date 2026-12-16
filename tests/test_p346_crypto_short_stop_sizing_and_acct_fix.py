from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crypto_trading.position_lifecycle import PositionLifecycleMixin
from crypto_trading.risk_manager import RiskManager


class _DummyShortBot(PositionLifecycleMixin):
    def __init__(self) -> None:
        self.entry_price = 57.17
        self.active_stop_loss = 59.7426
        self.active_take_profit = 0.0
        self.pyramid_managed_stop = True
        self.pyramid_level = 0
        self._peak_favorable_px = 58.0
        self.strategy = SimpleNamespace(sl_atr_mult=2.5, tp_atr_mult=0.0, trail_atr_mult=0.0)
        self.risk_manager = SimpleNamespace(
            calculate_position_size=lambda px, atr: {
                "stop_loss_long": px * 0.96,
                "stop_loss_short": px * 1.04,
                "take_profit_long": px * 1.08,
                "take_profit_short": px * 0.92,
            }
        )


def test_short_breakeven_and_trailing_runs_when_pyramid_level_zero() -> None:
    bot = _DummyShortBot()
    bot._init_or_ratchet_stops("SHORT", 54.0, atr=1.0)
    assert bot._peak_favorable_px == 54.0
    assert bot.active_stop_loss <= 57.17 * 0.9984
    assert bot.active_stop_loss == 54.0 + 1.5 * 1.0


def test_risk_manager_single_symbol_cap_tightened() -> None:
    rm = RiskManager(initial_capital=5000.0)
    res = rm.calculate_position_size(current_price=50.0, atr=0.2)
    assert res["size"] * 50.0 <= 5000.0 * 0.35 + 1e-6


def test_headless_heartbeat_and_statarb_order_id_wired() -> None:
    hb_src = (ROOT / "scripts" / "headless_crypto_bot.py").read_text(encoding="utf-8")
    assert "exchange_equity_usdt: float | None = None" in hb_src
    assert 'setattr(recon_svc, "_last_remote_equity", rem_eq)' in hb_src
    cs_src = (ROOT / "crypto_trading" / "strategies" / "cross_sectional_crypto_alpha.py").read_text(encoding="utf-8")
    assert "exchange_order_id=exch_oid or None" in cs_src
