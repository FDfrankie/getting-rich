from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_p566_multi_symbol_runner_close_column_and_continuous_rebalance_gate() -> None:
    from crypto_trading.multi_symbol_runner import MultiSymbolBotManager

    class _FakeBot:
        def __init__(self, sym: str, pos: float, price: float) -> None:
            self.symbol = sym
            self.exec_timeframe = "4h"
            self.position = pos
            self.position_side = "SHORT" if pos > 0 else "FLAT"
            self.entry_price = price
            self.balance_usdt = 5000.0
            self.strategy_execution_mode = "CONTINUOUS_REBALANCE_MAKER"
            self.strategy = SimpleNamespace(enable_pyramiding=False, min_history_bars=50)
            self.risk_manager = SimpleNamespace(initial_capital=5000.0)
            self._last_signal_dir = -1
            self.seen_max_notional = None
            closes = [100.0 * (1.0 + 0.01 * ((i % 3) - 1)) for i in range(40)]
            self._last_exec_df = pd.DataFrame({"Close": closes})

        def get_equity(self, px: float = 0.0) -> float:
            return 5000.0

        def step(self, max_notional_usdt=None, btc_df=None, free_balance_usdt=None):
            self.seen_max_notional = max_notional_usdt

    b1 = _FakeBot("ETH/USDT", 1.0, 1500.0)
    b2 = _FakeBot("LINK/USDT", 100.0, 8.0)
    mgr = MultiSymbolBotManager(symbols=("ETH/USDT", "LINK/USDT"))
    mgr.bots = {"ETH/USDT": b1, "LINK/USDT": b2}
    called_args = []

    orig_gate = mgr.evaluate_portfolio_gate

    def _spy_gate(*args, **kwargs):
        called_args.append((args[0], kwargs.get("avg_pairwise_corr"), kwargs.get("realized_ann_vol")))
        return orig_gate(*args, **kwargs)

    mgr.evaluate_portfolio_gate = _spy_gate
    mgr.step_all(mark_prices={"ETH/USDT": 1500.0, "LINK/USDT": 8.0})
    assert len(called_args) == 2
    assert all(corr is not None and corr > 0.99 for _, corr, _ in called_args)
    assert all(vol is not None and vol > 0.0 for _, _, vol in called_args)
    assert b1.seen_max_notional is not None


def test_p566_bot_runner_profile_symbol_param_and_maker_counter_defaults() -> None:
    from crypto_trading.bot_runner import CryptoTradingBot, _build_strategy_for_profile_name

    assert hasattr(CryptoTradingBot, "_maker_fills_count")
    assert CryptoTradingBot._maker_fills_count == 0
    with patch("crypto_trading.bot_runner._resolve_profile_execution_mode") as mock_res:
        mock_res.return_value = (
            "CONTINUOUS_REBALANCE_MAKER",
            {"target_ann_vol": 0.33, "max_leverage_scale": 1.2, "lookback_bars": 180, "vol_window_bars": 60},
        )
        st = _build_strategy_for_profile_name("vol_target_tsmom_4h", exec_timeframe="4h", strict=True, symbol="ETH/USDT")
        mock_res.assert_called_once_with("ETH/USDT")
        assert abs(float(st.target_ann_vol) - 0.33) < 1e-9
        assert int(st.lookback_bars) == 180
        assert int(st.vol_window_bars) == 60


def test_p566_whitelist_blocks_paper_only_in_bitunix_live_mode() -> None:
    from crypto_trading.bot_runner import CryptoTradingBot, TradingMode

    with patch("crypto_trading.bot_runner.get_settings", return_value=SimpleNamespace(trading_mode=TradingMode.BITUNIX_LIVE)):
        assert CryptoTradingBot._is_symbol_whitelisted_for_entry("XRP/USDT") is False
        assert CryptoTradingBot._is_symbol_whitelisted_for_entry("SOL/USDT") is False
        assert CryptoTradingBot._is_symbol_whitelisted_for_entry("ETH/USDT") is True
        assert CryptoTradingBot._is_symbol_whitelisted_for_entry("SUI/USDT") is True
        assert CryptoTradingBot._is_symbol_whitelisted_for_entry("LINK/USDT") is True
    with patch("crypto_trading.bot_runner.get_settings", return_value=SimpleNamespace(trading_mode=TradingMode.BINANCE_TESTNET)):
        assert CryptoTradingBot._is_symbol_whitelisted_for_entry("SUI/USDT") is True


def test_p566_line_deep_diag_no_nameerror_and_reads_sqlite_adjusted_key(tmp_path: Path) -> None:
    from notifications.line_bot_handler import _build_deep_diagnostic_report

    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    (dp / "crypto_pnl_status.json").write_text(
        json.dumps(
            {
                "reconciliation": {
                    "sqlite_clean_realized_pnl_usdt": -180.03,
                    "reconciliation_adjustment_usdt": 230.80,
                    "sqlite_adjusted_realized_pnl_usdt": 50.77,
                    "exchange_recent_net_usdt": 81.78,
                    "partial_fill_qty_mismatches": 0,
                }
            }
        ),
        encoding="utf-8",
    )
    (dp / "continuous_feedback_state.json").write_text(
        json.dumps(
            {
                "brain": {
                    "cooled_down_region_delays": ["DEU|D1", "USA|D1"],
                    "usa_d0_exempt_from_cooldown": True,
                    "whitespace_discovery": {"skipped": False, "enqueued": 5},
                },
                "crypto": {"symbol_risk_multipliers": {"SUI/USDT": 1.0}},
            }
        ),
        encoding="utf-8",
    )
    out = _build_deep_diagnostic_report(root=tmp_path, state_dir=tmp_path)
    assert "50.77" in out
    assert "+230.80" in out
    assert "持續回饋" in out
    assert "空白補血 5筆" in out
