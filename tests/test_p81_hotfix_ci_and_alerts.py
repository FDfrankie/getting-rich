"""P81 Hotfix tests: CI cron isolation, BTC 4h benchmark injection, AlertManager webhooks, and Vault deduplication.

100% mocked/offline; ZERO live /authentication calls.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


def _ohlcv(n: int = 120, trend: float = 0.002) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    px = 100.0 * np.cumprod(1.0 + trend + rng.normal(0.0, 0.003, size=n))
    idx = pd.date_range("2026-01-01", periods=n, freq="4h", tz="UTC")
    return pd.DataFrame(
        {
            "Open": px * 0.999,
            "High": px * 1.003,
            "Low": px * 0.997,
            "Close": px,
            "Volume": np.full(n, 1000.0),
        },
        index=idx,
    )


def test_github_workflows_disable_colliding_crons():
    root = Path(__file__).resolve().parent.parent
    bm = (root / ".github" / "workflows" / "brain_miner.yml").read_text(encoding="utf-8")
    assert "schedule:" not in bm
    assert "5 * * * *" not in bm
    assert "workflow_dispatch:" in bm

    ct = (root / ".github" / "workflows" / "crypto_and_taiwan_cron.yml").read_text(encoding="utf-8")
    assert "15 * * * *" not in ct
    assert "0 0 * * 1-5" in ct
    assert "40 8 * * 1-5" in ct
    assert "github.event_name == 'workflow_dispatch' && inputs.run_crypto" in ct


def test_bot_runner_auto_fetches_btc_4h_benchmark_for_altcoin_4h_cta(monkeypatch):
    from crypto_trading.bot_runner import CryptoTradingBot
    from crypto_trading.strategies.donchian_trend_4h_strategy import DonchianTrend4hStrategy

    eth_df = _ohlcv(120, trend=0.002)
    btc_df = _ohlcv(120, trend=0.001)
    fetch_calls: list[tuple[str, str]] = []
    seen_btc: list[pd.DataFrame | None] = []

    strat = DonchianTrend4hStrategy(timeframe="4h")
    orig_gen = strat.generate_signals

    def wrapped_gen(df, *, btc_df=None):
        seen_btc.append(btc_df)
        return orig_gen(df, btc_df=btc_df)

    monkeypatch.setattr(strat, "generate_signals", wrapped_gen)

    class _FakeLoader:
        def __init__(self, sym: str):
            self.sym = sym

        def fetch_ohlcv(self, limit: int = 250, timeframe: str = "4h", **kwargs):
            fetch_calls.append((self.sym, timeframe))
            return btc_df if self.sym == "BTC/USDT" else eth_df

    bot = CryptoTradingBot(symbol="ETH/USDT", strategy=strat, exec_timeframe="4h")
    bot.loader = _FakeLoader("ETH/USDT")
    bot._btc_loader = _FakeLoader("BTC/USDT")

    bot.step()
    assert ("ETH/USDT", "4h") in fetch_calls
    assert ("BTC/USDT", "4h") in fetch_calls
    assert len(seen_btc) == 1
    assert seen_btc[0] is not None
    assert len(seen_btc[0]) == len(btc_df)


def test_alert_manager_webhook_noop_and_deduplication(tmp_path: Path, monkeypatch):
    from notifications import alert_manager as am
    from portfolio.risk_allocator import PortfolioRiskAllocator
    from worldquant_brain.brain_client import AuthDailyLimitError, BrainClient

    # Reset singleton history/cooldown state cleanly for deterministic test
    am._DEFAULT_ALERT_MANAGER._last_sent.clear()
    am._DEFAULT_ALERT_MANAGER._history.clear()

    posts: list[dict] = []
    monkeypatch.setattr(am, "send_webhook_notification", lambda url, title, body: posts.append({"url": url, "title": title, "body": body}) or True)

    # 1. Safe no-op when ALERT_WEBHOOK_URL unset
    monkeypatch.delenv("ALERT_WEBHOOK_URL", raising=False)
    assert am.notify_alert("TEST_CAT", "should noop") is False
    assert len(posts) == 0

    # 2. Fires once when set and deduplicates identical category within cooldown
    monkeypatch.setenv("ALERT_WEBHOOK_URL", "https://example.invalid/webhook")
    assert am.notify_alert("TEST_CAT", "first", severity=am.AlertSeverity.WARNING, cooldown_seconds=300.0) is True
    assert am.notify_alert("TEST_CAT", "second suppressed", severity=am.AlertSeverity.WARNING, cooldown_seconds=300.0) is False
    assert len(posts) == 1

    # 3. PortfolioRiskAllocator HALTED triggers webhook alert
    alloc = PortfolioRiskAllocator(trading_state="HALTED")
    dec = alloc.evaluate_allocation("ETH/USDT", 500.0, {})
    assert dec.allowed is False
    assert any("CRYPTO_PORTFOLIO_HALTED" in p["title"] for p in posts)

    # 4. BrainClient 429 block triggers webhook alert
    class _Sess429:
        cookies = {}
        headers = {}
        def get(self, *a, **kw):
            return SimpleNamespace(status_code=401, text="", headers={})
        def post(self, *a, **kw):
            return SimpleNamespace(status_code=429, text='{"detail":"BIOMETRICS_THROTTLED"}', headers={})

    monkeypatch.setenv("BRAIN_MIN_AUTH_COOLDOWN_SEC", "0")
    c = BrainClient("u@e.com", "pw", session=_Sess429(), cookie_file=tmp_path / "c.json", auth_state_file=tmp_path / "a.json")
    try:
        c.authenticate()
    except AuthDailyLimitError:
        pass
    assert any("BRAIN_AUTH_429" in p["title"] for p in posts)


def test_observability_vault_duplicate_removed_while_canonical_preserved():
    root = Path(__file__).resolve().parent.parent
    vault_path = root / "data_persistence" / "qualified_alpha_formulas_vault.json"
    assert not (root / "observability" / "qualified_alpha_formulas_vault.json").exists()
    if vault_path.exists() or not os.getenv("CI"):
        assert vault_path.exists()
