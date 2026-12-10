"""P144 tests: CrossSectionalCryptoAlpha fib_trend_invvol + non-overlapping StatArb runner + APT FibCondProb."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from crypto_trading.multi_symbol_runner import MultiSymbolBotManager
from crypto_trading.strategies.cross_sectional_crypto_alpha import (
    CrossSectionalCryptoAlpha,
    CrossSectionalStatArbRunner,
)


def _synth_ohlcv(n: int = 200, *, trend: float = 0.001, base: float = 100.0) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rets = trend + rng.normal(0.0, 0.01, size=n)
    close = base * np.cumprod(1.0 + rets)
    high = close * 1.005
    low = close * 0.995
    idx = pd.date_range("2026-01-01", periods=n, freq="4h", tz="UTC")
    return pd.DataFrame(
        {"Open": close, "High": high, "Low": low, "Close": close, "Volume": np.full(n, 1000.0)},
        index=idx,
    )


def test_cross_sectional_fib_trend_invvol_dollar_neutral() -> None:
    panel = {
        "ADA/USDT": _synth_ohlcv(200, trend=0.004, base=1.0),
        "LTC/USDT": _synth_ohlcv(200, trend=0.002, base=80.0),
        "DOT/USDT": _synth_ohlcv(200, trend=0.000, base=7.0),
        "UNI/USDT": _synth_ohlcv(200, trend=-0.002, base=10.0),
        "NEAR/USDT": _synth_ohlcv(200, trend=-0.004, base=5.0),
        "SUI/USDT": _synth_ohlcv(200, trend=0.001, base=2.0),
    }
    engine = CrossSectionalCryptoAlpha(alpha_mode="fib_trend_invvol", fib_window=120, max_weight_per_asset=0.25)
    w = engine.compute_target_weights(panel)
    assert set(w.keys()) == set(panel.keys())
    assert abs(sum(w.values())) < 1e-3
    assert any(v > 0 for v in w.values())
    assert any(v < 0 for v in w.values())
    assert all(abs(v) <= 0.25 for v in w.values())


def test_statarb_runner_excludes_directional_symbols_and_places_rebalance(tmp_path: Path) -> None:
    excluded = ("ETH/USDT", "SOL/USDT", "APT/USDT", "XRP/USDT", "DOGE/USDT", "LINK/USDT", "BTC/USDT")
    runner = CrossSectionalStatArbRunner(
        excluded_symbols=excluded,
        state_path=tmp_path / "statarb_state.json",
    )
    assert set(runner.universe).isdisjoint(set(excluded))

    ohlcv = {
        sym: _synth_ohlcv(200, trend=0.003 * (idx - 4), base=10.0 + idx)
        for idx, sym in enumerate(runner.universe)
    }
    adapter = MagicMock()
    adapter.mock_mode = False
    adapter.is_connected = True
    adapter.fetch_positions.return_value = []
    recon = MagicMock()
    recon.is_ready_for_trading.return_value = True

    weights = runner.maybe_rebalance(
        adapter=adapter,
        recon_svc=recon,
        account_equity=5000.0,
        mode_str="TradingMode.BINANCE_TESTNET",
        ohlcv_map=ohlcv,
    )
    assert weights is not None
    assert adapter.place_order.called
    for call_kw in adapter.place_order.call_args_list:
        assert call_kw.kwargs["symbol"] not in excluded
    # Second call immediately after must skip (72h rebalance cooldown)
    assert (
        runner.maybe_rebalance(
            adapter=adapter,
            recon_svc=recon,
            account_equity=5000.0,
            mode_str="TradingMode.BINANCE_TESTNET",
            ohlcv_map=ohlcv,
        )
        is None
    )


def test_apt_mounts_fib_condprob_5m(monkeypatch) -> None:
    monkeypatch.setenv("CRYPTO_SYMBOL_PROFILES", "APT/USDT:fib_condprob_5m:5m")
    monkeypatch.setenv("CRYPTO_SYMBOL_TIMEFRAMES", "APT/USDT:5m")
    mgr = MultiSymbolBotManager(symbols=["APT/USDT"])
    assert type(mgr.bots["APT/USDT"].strategy).__name__ == "FibCondProbKLineStrategy"
    assert mgr.bots["APT/USDT"].exec_timeframe == "5m"
