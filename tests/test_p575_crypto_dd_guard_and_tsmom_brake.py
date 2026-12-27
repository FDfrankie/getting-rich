from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from crypto_trading.multi_symbol_runner import MultiSymbolBotManager
from crypto_trading.strategies.vol_target_tsmom_strategy import VolTargetTSMOMStrategy
from portfolio.risk_allocator import PortfolioAllocationDecision, PortfolioRiskAllocator


class _FakeContBot:
    def __init__(self, symbol: str, pos: float, price: float, balance_usdt: float, equity_usdt: float) -> None:
        self.symbol = symbol
        self.position = abs(pos)
        self.position_side = "SHORT" if pos < 0 else ("LONG" if pos > 0 else "FLAT")
        self.last_price = price
        self.entry_price = price
        self.balance_usdt = balance_usdt
        self._equity_usdt = equity_usdt
        self.strategy_execution_mode = "CONTINUOUS_REBALANCE_MAKER"
        self.exec_timeframe = "4h"
        self.strategy = SimpleNamespace(enable_pyramiding=False)
        self.risk_manager = SimpleNamespace(initial_capital=balance_usdt)
        self.pyramid_level = 0
        self._last_signal_dir = -1
        self._last_exec_df = None
        self.captured_max_notional: float | None = None

    def get_equity(self, px: float) -> float:
        del px
        return float(self._equity_usdt)

    def step(self, max_notional_usdt=None, btc_df=None, free_balance_usdt=None):
        del btc_df, free_balance_usdt
        self.captured_max_notional = max_notional_usdt
        return {"ok": True, "max_notional_usdt": max_notional_usdt}


def test_tsmom_default_yz_and_counter_trend_brake() -> None:
    strat = VolTargetTSMOMStrategy(timeframe="4h", lookback_bars=60, vol_window_bars=20, fast_lookback_bars=10)
    assert strat.vol_estimator == "yz"
    n = 120
    prices = np.linspace(200.0, 140.0, n)
    prices_soft = prices.copy()
    prices_soft[-11:] = np.linspace(140.0, 145.6, 11)
    prices_hard = prices.copy()
    prices_hard[-11:] = np.linspace(140.0, 151.2, 11)

    def _make_df(arr: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame({
            "Open": arr * 0.998,
            "High": arr * 1.005,
            "Low": arr * 0.995,
            "Close": arr,
        })

    out_agree = strat.generate_signals(_make_df(prices))
    assert float(out_agree["trend_agreement_scale"].iloc[-1]) == 1.0
    assert float(out_agree["target_weight"].iloc[-1]) < 0.0

    out_soft = strat.generate_signals(_make_df(prices_soft))
    assert 0.0 < float(out_soft["trend_agreement_scale"].iloc[-1]) < 1.0
    assert abs(float(out_soft["target_weight"].iloc[-1])) < abs(float(out_agree["target_weight"].iloc[-1]))

    out_hard = strat.generate_signals(_make_df(prices_hard))
    assert float(out_hard["trend_agreement_scale"].iloc[-1]) == 0.0
    assert float(out_hard["target_weight"].iloc[-1]) == 0.0


def _make_mgr(bots: dict, equity: float) -> MultiSymbolBotManager:
    mgr = MultiSymbolBotManager.__new__(MultiSymbolBotManager)
    mgr.bots = bots
    mgr.portfolio_allocator = PortfolioRiskAllocator(total_equity_usdt=equity)
    mgr.external_positions_notional = {}
    mgr.statarb_symbols = set()
    mgr.exchange_adapter = object()
    mgr._btc_df_ttl_cache = {}
    mgr._btc_df_ttl_sec = 300.0
    mgr.sync_external_positions = lambda: None
    return mgr


def test_dd_breaker_persists_across_restart_and_flattens(tmp_path, monkeypatch) -> None:
    state_file = tmp_path / "daily_risk.json"
    monkeypatch.setenv("CRYPTO_DAILY_RISK_STATE_PATH", str(state_file))
    monkeypatch.setenv("CRYPTO_TREND_SLEEVE_TESTNET_ENABLED", "true")
    monkeypatch.setenv("CRYPTO_DAILY_DD_COOLDOWN_HOURS", "6.0")

    from datetime import datetime, timezone
    state_file.write_text(json.dumps({"daily_eq_day": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "daily_eq_peak": 4750.0, "dd_breaker_until_ts": 0.0}), encoding="utf-8")
    bot = _FakeContBot("ETH/USDT", pos=-0.8, price=1500.0, balance_usdt=4750.0, equity_usdt=4600.0)
    mgr = _make_mgr({"ETH/USDT": bot}, 4600.0)
    mgr.step_all(mark_prices={"ETH/USDT": 1500.0})
    assert bot.captured_max_notional == 0.0
    saved = json.loads(state_file.read_text(encoding="utf-8"))
    assert float(saved["daily_eq_peak"]) >= 4750.0
    assert float(saved["dd_breaker_until_ts"]) > 0.0

    bot2 = _FakeContBot("ETH/USDT", pos=-0.8, price=1500.0, balance_usdt=4600.0, equity_usdt=4600.0)
    mgr2 = _make_mgr({"ETH/USDT": bot2}, 4600.0)
    mgr2.step_all(mark_prices={"ETH/USDT": 1500.0})
    assert bot2.captured_max_notional == 0.0


def test_trend_sleeve_bucket_cap_trims_oversized_same_side_shorts(tmp_path, monkeypatch) -> None:
    state_file = tmp_path / "daily_risk_trim.json"
    monkeypatch.setenv("CRYPTO_DAILY_RISK_STATE_PATH", str(state_file))
    monkeypatch.setenv("CRYPTO_TREND_SLEEVE_TESTNET_ENABLED", "true")
    monkeypatch.setenv("CRYPTO_TREND_SLEEVE_SAME_SIDE_NET_CAP_PCT", "0.60")

    eth = _FakeContBot("ETH/USDT", pos=-1.3, price=1000.0, balance_usdt=5000.0, equity_usdt=5000.0)
    link = _FakeContBot("LINK/USDT", pos=-130.0, price=10.0, balance_usdt=5000.0, equity_usdt=5000.0)
    sui = _FakeContBot("SUI/USDT", pos=-1300.0, price=1.0, balance_usdt=5000.0, equity_usdt=5000.0)
    mgr = _make_mgr({"ETH/USDT": eth, "LINK/USDT": link, "SUI/USDT": sui}, 5000.0)
    mgr.step_all(mark_prices={"ETH/USDT": 1000.0, "LINK/USDT": 10.0, "SUI/USDT": 1.0})
    for b in (eth, link, sui):
        assert b.captured_max_notional is not None
        assert abs(b.captured_max_notional - 1000.0) < 1.0
