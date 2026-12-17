from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from crypto_trading.strategies.cross_sectional_crypto_alpha import (
    CrossSectionalCryptoAlpha,
    CrossSectionalStatArbRunner,
)
from crypto_trading.strategies.donchian_trend_4h_strategy import DonchianTrend4hStrategy
from scripts.kb_pipeline import (
    _build_local_fts5_index,
    _canonical_survey_theme,
    search_kb,
)


def test_p410_donchian_tightened_defaults_and_cost_gate() -> None:
    strat = DonchianTrend4hStrategy(timeframe="4h")
    assert strat.min_er >= 0.24
    assert strat.max_leverage_scale <= 0.60
    assert strat.fast_crash_base_leverage <= 0.65
    assert strat.cost_gated is True


def test_p410_statarb_defaults_and_maker_only_non_reduce_open(tmp_path: Path) -> None:
    runner = CrossSectionalStatArbRunner(
        universe=("AAA/USDT", "BBB/USDT", "CCC/USDT", "DDD/USDT"),
        state_path=tmp_path / "sa_state.json",
    )
    assert runner.rebalance_interval_sec == 12.0 * 3600.0
    assert runner.max_leg_loss_usdt == 12.0
    assert runner.engine.ic_threshold == 0.04

    idx = pd.date_range("2026-12-01", periods=100, freq="4h", tz="UTC")
    rng = np.random.default_rng(7)
    panel = {}
    for sym, drift in (("AAA/USDT", 0.004), ("BBB/USDT", 0.002), ("CCC/USDT", -0.002), ("DDD/USDT", -0.004)):
        rets = drift + rng.normal(0.0, 0.005, size=len(idx))
        px = 100.0 * np.cumprod(1.0 + rets)
        panel[sym] = pd.DataFrame(
            {"Open": px, "High": px * 1.005, "Low": px * 0.995, "Close": px, "Volume": 1000.0},
            index=idx,
        )

    runner.engine.ic_threshold = 0.0
    adapter = MagicMock()
    adapter.mock_mode = False
    adapter.is_connected = True
    adapter.fetch_positions.return_value = []
    adapter.fetch_ticker.return_value = {"bid": 99.9, "ask": 100.1, "last": 100.0}
    adapter.place_order.return_value = {"success": False, "error": "-5022 post only rejected"}

    runner.maybe_rebalance(
        adapter=adapter,
        account_equity=5000.0,
        mode_str="BINANCE_TESTNET",
        ohlcv_map=panel,
    )
    if adapter.place_order.call_count > 0:
        for call in adapter.place_order.call_args_list:
            assert call.kwargs.get("post_only") is True
            assert call.kwargs.get("order_type") == "limit"


def test_p410_survey_canonical_theme_mapping_and_verbatim_fts_query(tmp_path: Path) -> None:
    assert _canonical_survey_theme("CRYPTO", "unknown", "CRYPTO-1", "Perp Funding Basis", "carry arbitrage") == "CRYPTO_FUNDING_BASIS"
    assert _canonical_survey_theme("CRYPTO", "訂單簿微結構與執行降滑點", "", "OFI Post-Only", "maker quotes") == "CRYPTO_ORDERBOOK_EXEC"
    assert _canonical_survey_theme("BRAIN", "個股期權IV偏斜與借券費率", "BRAIN-2", "25d skew", "option vrp") == "BRAIN_OPTIONS_IV_SHORT"
    assert _canonical_survey_theme("BRAIN", "null", "", "Delay-0 auction", "Europe intraday") == "BRAIN_NONUS_DELAY0"

    db_p = tmp_path / "kb_search_index.sqlite"
    docs = [
        (
            "crypto",
            "CRYPTO_FUNDING_BASIS",
            "Funding Deadband Paper",
            "CRYPTO CRYPTO_FUNDING_BASIS",
            "https://example.com/funding",
            "CRYPTO_FUNDING_BASIS | Exact deadband 0.0005 funding rate crowding filter verbatim body.",
        ),
        (
            "brain",
            "BRAIN_NONUS_DELAY0",
            "Spanish Delay0 Auction",
            "BRAIN BRAIN_NONUS_DELAY0",
            "https://example.com/d0",
            "BRAIN_NONUS_DELAY0 | Delay-0 imbalance tie-breaker verbatim summary.",
        ),
    ]
    stats = _build_local_fts5_index(db_p, docs, preserve_existing=False)
    assert stats["total_indexed_docs"] == 2

    hits = search_kb("deadband", kb="crypto", theme="CRYPTO_FUNDING_BASIS", index_path=db_p)
    assert len(hits) == 1
    assert "0.0005" in hits[0]["body"]
    assert hits[0]["formula"] == "https://example.com/funding"

    theme_only = search_kb("", kb="all", theme="BRAIN_NONUS_DELAY0", index_path=db_p)
    assert len(theme_only) == 1
    assert theme_only[0]["title"] == "Spanish Delay0 Auction"
