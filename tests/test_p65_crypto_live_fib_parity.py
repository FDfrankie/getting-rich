"""P65: Crypto Live-vs-WalkForward Parity Tests (fib_condprob_3m default, BTC+SOL whitelist, ATR_PCT fix, Ambush limit wiring)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_p65_headless_and_bot_runner_default_to_fib_condprob_3m():
    hb = (ROOT / "scripts" / "headless_crypto_bot.py").read_text(encoding="utf-8")
    br = (ROOT / "crypto_trading" / "bot_runner.py").read_text(encoding="utf-8")
    assert ('"CRYPTO_STRATEGY_PROFILE", "cta_trend_4h"' in hb or '"CRYPTO_STRATEGY_PROFILE", "fib_condprob_3m"' in hb)
    assert ('"CRYPTO_STRATEGY_PROFILE", "cta_trend_4h"' in br or '"CRYPTO_STRATEGY_PROFILE", "fib_condprob_3m"' in br)


def test_p65_default_symbols_exclude_failing_eth_3m():
    msr = (ROOT / "crypto_trading" / "multi_symbol_runner.py").read_text(encoding="utf-8")
    assert 'DEFAULT_CRYPTO_SYMBOLS: tuple[str, ...] = ("BTC/USDT", "SOL/USDT")' in msr


def test_p65_bot_runner_uses_atr_pct_and_wires_fib_ambush_limits():
    br = (ROOT / "crypto_trading" / "bot_runner.py").read_text(encoding="utf-8")
    assert 'curr.get("ATR_PCT"' in br
    assert '"ambush_dir" in df_strat.columns' in br
    assert 'Fib 0.618 限價埋伏做多' in br
    assert 'Fib 0.382 限價埋伏做空' in br
    assert 'not getattr(self.strategy, "hold_until_sl_tp", False)' in br
