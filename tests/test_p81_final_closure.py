"""P81-Final Closure Verification Suite (100% offline/mocked, zero live auth calls)."""
from __future__ import annotations

import os
import sys
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _make_ohlcv(n: int = 120, start_price: float = 100.0) -> pd.DataFrame:
    ts = pd.date_range("2026-01-01", periods=n, freq="4h", tz="UTC")
    closes = np.linspace(start_price, start_price * 1.05, n)
    return pd.DataFrame(
        {
            "Open": closes * 0.999,
            "High": closes * 1.005,
            "Low": closes * 0.995,
            "Close": closes,
            "Volume": np.full(n, 1000.0),
        },
        index=ts,
    )


def test_p81_final_workflows_disable_colliding_crons_and_compile_scripts():
    bm = (ROOT / ".github" / "workflows" / "brain_miner.yml").read_text(encoding="utf-8")
    assert "schedule:" not in bm
    assert "cron:" not in bm
    assert "workflow_dispatch:" in bm

    cc = (ROOT / ".github" / "workflows" / "crypto_and_taiwan_cron.yml").read_text(encoding="utf-8")
    assert 'cron: "15 * * * *"' not in cc
    assert 'cron: "0 0 * * 1-5"' in cc
    assert 'cron: "40 8 * * 1-5"' in cc
    assert "if: github.event_name == 'workflow_dispatch' && inputs.run_crypto" in cc

    ci = (ROOT / ".github" / "workflows" / "future-offline-ci.yml").read_text(encoding="utf-8")
    compile_line = [ln for ln in ci.splitlines() if "compileall" in ln]
    assert compile_line and "scripts" in compile_line[0].split()


def test_p81_final_multi_symbol_instrument_precision_and_order_service():
    from crypto_trading.instrument_registry import get_instrument_spec
    from crypto_trading.order_execution_service import OrderExecutionService, OrderIntent

    cases = [
        ("ETH/USDT", Decimal("0.01"), Decimal("0.001"), 2500.1234, Decimal("2500.12"), 1.2349, Decimal("1.234")),
        ("SOL/USDT", Decimal("0.01"), Decimal("0.01"), 150.456, Decimal("150.45"), 2.349, Decimal("2.34")),
        ("XRP/USDT", Decimal("0.0001"), Decimal("0.1"), 2.34567, Decimal("2.3456"), 10.78, Decimal("10.7")),
        ("DOGE/USDT", Decimal("0.00001"), Decimal("1"), 0.345678, Decimal("0.34567"), 50.9, Decimal("50")),
        ("AVAX/USDT", Decimal("0.01"), Decimal("0.1"), 35.678, Decimal("35.67"), 3.49, Decimal("3.4")),
        ("LINK/USDT", Decimal("0.001"), Decimal("0.01"), 18.2349, Decimal("18.234"), 1.567, Decimal("1.56")),
    ]
    for sym, tick, step, raw_p, exp_p, raw_q, exp_q in cases:
        spec = get_instrument_spec(sym)
        assert spec.price_tick == tick
        assert spec.quantity_step == step
        assert spec.normalize_price(raw_p) == exp_p
        assert spec.normalize_quantity(raw_q) == exp_q

    unk = get_instrument_spec("NEWCOIN/USDT")
    assert unk.display_symbol == "NEWCOIN/USDT"
    assert unk.price_tick == Decimal("0.01")

    rm = MagicMock()
    rm.evaluate_order.return_value = MagicMock(allowed=False, action=MagicMock(value="REJECT"), reasons=["TEST_STOP"])
    om = MagicMock()
    mc = MagicMock()
    mc.is_symbol_locked.return_value = False
    svc = OrderExecutionService(risk_manager=rm, order_manager=om, manual_controller=mc)

    svc.submit(
        OrderIntent(symbol="XRP/USDT", side="BUY", order_type="LIMIT", quantity=10.78, price=2.34567),
        client=object(),
        mark_price=2.34567,
    )
    kw = rm.evaluate_order.call_args.kwargs
    assert kw["symbol"] == "XRP/USDT"
    assert kw["amount"] == 10.7
    assert kw["price"] == 2.3456
    assert kw["context"]["tick_size"] == 0.0001
    assert kw["context"]["step_size"] == 0.1

    svc.submit(
        OrderIntent(symbol="DOGE/USDT", side="BUY", order_type="LIMIT", quantity=50.9, price=0.345678),
        client=object(),
        mark_price=0.345678,
    )
    kw2 = rm.evaluate_order.call_args.kwargs
    assert kw2["symbol"] == "DOGE/USDT"
    assert kw2["amount"] == 50.0
    assert kw2["price"] == 0.34567
    assert kw2["context"]["tick_size"] == 0.00001
    assert kw2["context"]["step_size"] == 1.0


def test_p81_final_headless_crypto_defaults_and_interval_resolver():
    from scripts.headless_crypto_bot import resolve_default_interval_sec

    hb_src = (ROOT / "scripts" / "headless_crypto_bot.py").read_text(encoding="utf-8")
    assert '"CRYPTO_STRATEGY_PROFILE", "cta_trend_4h"' in hb_src
    assert resolve_default_interval_sec(profile="cta_trend_4h", env_interval="") == 60.0
    assert resolve_default_interval_sec(profile="fib_condprob_3m", env_interval="") == 15.0
    assert resolve_default_interval_sec(profile="cta_trend_4h", env_interval="22") == 22.0


def test_p81_final_bot_runner_passes_btc_4h_benchmark_to_altcoins():
    from crypto_trading.bot_runner import CryptoTradingBot
    from crypto_trading.strategies.donchian_trend_4h_strategy import DonchianTrend4hStrategy

    strat = DonchianTrend4hStrategy()
    bot = CryptoTradingBot(
        symbol="ETH/USDT",
        strategy=strat,
        exec_timeframe="4h",
    )
    eth_df = _make_ohlcv(120, 3000.0)
    btc_df = _make_ohlcv(120, 95000.0)
    btc_calls: list[str] = []

    class _FakeLoader:
        def __init__(self, df_ret: pd.DataFrame, is_btc: bool = False):
            self._df = df_ret
            self._is_btc = is_btc

        def fetch_ohlcv(self, limit: int = 250, timeframe: str = "4h", **kwargs):
            if self._is_btc:
                btc_calls.append(timeframe)
            return self._df

    bot.loader = _FakeLoader(eth_df)
    bot._btc_loader = _FakeLoader(btc_df, is_btc=True)

    captured: dict[str, object] = {}
    orig_gen = strat.generate_signals

    def _spy_generate_signals(df_in, *, btc_df=None, **kwargs):
        captured["btc_df"] = btc_df
        return orig_gen(df_in, btc_df=btc_df)

    bot.strategy.generate_signals = _spy_generate_signals  # type: ignore[method-assign]
    bot.step()

    assert btc_calls == ["4h"]
    assert captured["btc_df"] is not None
    assert len(captured["btc_df"]) == len(btc_df)  # type: ignore[arg-type]


def test_p81_final_watchdog_threshold_alerts_and_single_vault():
    wd = (ROOT / "scripts" / "watchdog_check.ps1").read_text(encoding="utf-8")
    assert "$ageSec -lt 600" in wd
    assert "$ageSec -lt 280" not in wd

    vault_path = ROOT / "data_persistence" / "qualified_alpha_formulas_vault.json"
    assert not (ROOT / "observability" / "qualified_alpha_formulas_vault.json").exists()
    if vault_path.exists() or not os.getenv("CI"):
        assert vault_path.exists()

    from notifications.alert_manager import _DEFAULT_ALERT_MANAGER, AlertSeverity, notify_alert

    _DEFAULT_ALERT_MANAGER._last_sent.clear()
    _DEFAULT_ALERT_MANAGER._history.clear()
    with patch.dict(os.environ, {"ALERT_WEBHOOK_URL": ""}, clear=False):
        assert notify_alert("BRAIN_AUTH_429", "test message", severity=AlertSeverity.CRITICAL) is False

    _DEFAULT_ALERT_MANAGER._last_sent.clear()
    _DEFAULT_ALERT_MANAGER._history.clear()
    with patch.dict(os.environ, {"ALERT_WEBHOOK_URL": "https://example.invalid/webhook"}, clear=False):
        with patch("notifications.alert_manager.send_webhook_notification", return_value=True) as mock_send:
            assert notify_alert("BRAIN_AUTH_429", "first", severity=AlertSeverity.CRITICAL, cooldown_seconds=60.0) is True
            assert notify_alert("BRAIN_AUTH_429", "duplicate", severity=AlertSeverity.CRITICAL, cooldown_seconds=60.0) is False
            assert mock_send.call_count == 1
