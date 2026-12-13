"""Unit tests for P270: Crypto StatArb slot decoupling, ledger/fee recording, dashboard enrichment & profitability."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from crypto_trading.strategies.cross_sectional_crypto_alpha import (
    CrossSectionalCryptoAlpha,
    CrossSectionalStatArbRunner,
)
from portfolio.risk_allocator import PortfolioRiskAllocator
from scripts.export_crypto_pnl_to_drive import (
    _extract_position_leverage,
    export_crypto_pnl_to_drive,
)


def _make_ohlcv(prices: np.ndarray) -> pd.DataFrame:
    idx = pd.date_range("2026-10-01", periods=len(prices), freq="4h", tz="UTC")
    return pd.DataFrame(
        {
            "Open": prices,
            "High": prices * 1.01,
            "Low": prices * 0.99,
            "Close": prices,
            "Volume": np.full(len(prices), 1000.0),
        },
        index=idx,
    )


def test_p270_risk_allocator_slot_exempt_unlocks_directional_while_keeping_exposure_cap() -> None:
    alloc = PortfolioRiskAllocator(
        total_equity_usdt=5000.0,
        max_open_positions=4,
        max_total_exposure_pct=1.50,
        max_single_symbol_pct=0.50,
    )
    statarb_positions = {
        "BNB/USDT": -220.0,
        "UNI/USDT": -220.0,
        "NEAR/USDT": -155.0,
        "SUI/USDT": 200.0,
        "ADA/USDT": 210.0,
        "LTC/USDT": 240.0,
    }
    # Without slot exemption, 6 positions block a new directional BTC/USDT entry
    blocked = alloc.evaluate_allocation("BTC/USDT", 1000.0, statarb_positions)
    assert blocked.allowed is False
    assert "MAX_OPEN_POSITIONS_REACHED" in blocked.reason

    # With StatArb symbols exempt from slot count, BTC/USDT is allowed AND exposure cap still respects 1245 USDT StatArb notional
    allowed = alloc.evaluate_allocation(
        "BTC/USDT",
        1000.0,
        statarb_positions,
        slot_exempt_symbols=set(statarb_positions.keys()),
    )
    assert allowed.allowed is True
    assert allowed.approved_notional_usdt == 1000.0

    # Directional cap of 4 still holds when 4 directional positions are open alongside 6 StatArb positions
    full_positions = {
        **statarb_positions,
        "BTC/USDT": 500.0,
        "ETH/USDT": 500.0,
        "SOL/USDT": 500.0,
        "DOGE/USDT": 500.0,
    }
    dir_blocked = alloc.evaluate_allocation(
        "XRP/USDT",
        500.0,
        full_positions,
        slot_exempt_symbols=set(statarb_positions.keys()),
    )
    assert dir_blocked.allowed is False
    assert "MAX_OPEN_POSITIONS_REACHED:4/4" in dir_blocked.reason


def test_p270_trend_aligned_fib_alpha_avoids_shorting_breakout_leaders() -> None:
    n = 180
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 0.005, size=n)
    # Leader breaks out strongly; laggard collapses to 20d low; middle coins range
    panel = {
        "LEADER/USDT": _make_ohlcv(100.0 * np.exp(np.cumsum(0.006 + noise))),
        "MID1/USDT": _make_ohlcv(100.0 * np.exp(np.cumsum(0.001 + noise * 0.8))),
        "MID2/USDT": _make_ohlcv(100.0 * np.exp(np.cumsum(-0.001 + noise * 0.8))),
        "LAGGARD/USDT": _make_ohlcv(100.0 * np.exp(np.cumsum(-0.006 + noise))),
    }
    engine = CrossSectionalCryptoAlpha(alpha_mode="fib_trend_invvol", long_short_quantile=0.25)
    weights = engine.compute_target_weights(panel)
    assert weights["LEADER/USDT"] > 0.0, f"Expected breakout leader to be LONG, got {weights}"
    assert weights["LAGGARD/USDT"] < 0.0, f"Expected falling knife laggard to be SHORT, got {weights}"
    assert abs(sum(weights.values())) < 0.02


def test_p270_statarb_leg_stop_loss_and_sqlite_order_and_trade_log(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "system_state.db"
    monkeypatch.setenv("STATE_DB_PATH", str(db_path))

    placed_orders: list[dict] = []

    class DummyAdapter:
        mock_mode = False
        is_connected = True

        def fetch_positions(self):
            return [
                {
                    "symbol": "UNI/USDT:USDT",
                    "side": "SHORT",
                    "contracts": 50.0,
                    "entryPrice": 4.00,
                    "markPrice": 4.40,  # -10% adverse move on short -> triggers -8% SL
                },
                {
                    "symbol": "LTC/USDT:USDT",
                    "side": "LONG",
                    "contracts": 5.0,
                    "entryPrice": 40.00,
                    "markPrice": 42.00,  # +5% profit -> must NOT be cut
                },
            ]

        def place_order(self, **kwargs):
            placed_orders.append(kwargs)
            return {
                "success": True,
                "order_id": "TEST_SL_001",
                "average": 4.40,
                "fee": {"cost": 0.11},
            }

    runner = CrossSectionalStatArbRunner(
        state_path=tmp_path / "sa_state.json",
        leg_stop_loss_pct=0.08,
    )
    cuts = runner.check_and_cut_losers(
        adapter=DummyAdapter(),
        recon_svc=None,
        mode_str="BINANCE_TESTNET",
    )
    assert len(cuts) == 1
    assert cuts[0]["symbol"] == "UNI/USDT"
    assert cuts[0]["side"] == "BUY"
    assert placed_orders[0]["reduce_only"] is True

    # Verify SQLite orders (with fee) and trade_logs (net PnL)
    conn = sqlite3.connect(str(db_path))
    ord_row = conn.execute("SELECT symbol, side, status, fee, reason FROM orders").fetchone()
    tl_row = conn.execute("SELECT symbol, action, side, pnl, reason FROM trade_logs").fetchone()
    conn.close()
    assert ord_row is not None
    assert ord_row[0] == "UNI/USDT"
    assert ord_row[2] == "FILLED"
    assert abs(float(ord_row[3]) - 0.11) < 1e-6
    assert tl_row is not None
    assert tl_row[0] == "UNI/USDT"
    assert tl_row[1] == "CLOSE_SHORT"
    assert float(tl_row[3]) < -20.0  # gross -20.0 minus 0.11 fee = -20.11


def test_p270_dashboard_enriches_strategies_and_resolves_leverage(tmp_path: Path, monkeypatch) -> None:
    assert _extract_position_leverage({"leverage": None, "info": {"leverage": "5"}}) == 5
    assert _extract_position_leverage({"leverage": None, "notional": 600.0, "initialMargin": 200.0}) == 3
    assert _extract_position_leverage({"leverage": 2}) == 2

    hb_path = tmp_path / "crypto_bot_heartbeat.json"
    hb_path.write_text(
        json.dumps(
            {
                "updated_at_utc": "2026-12-13T06:23:00Z",
                "total_equity_usdt": 4869.84,
                "pnl_usdt": -10.79,
                "symbols": [
                    {"symbol": "ETH/USDT", "strategy": "DonchianTrend4hStrategy", "position_side": "FLAT", "position": 0.0, "balance_usdt": 4869.84, "equity_usdt": 4869.84},
                    {"symbol": "APT/USDT", "strategy": "FibCondProbKLineStrategy", "position_side": "FLAT", "position": 0.0, "balance_usdt": 4869.84, "equity_usdt": 4869.84},
                ],
            }
        ),
        encoding="utf-8",
    )
    db_path = tmp_path / "system_state.db"
    json_out = tmp_path / "crypto_pnl_status.json"
    md_out = tmp_path / "CRYPTO_PNL_DASHBOARD.md"

    payload = export_crypto_pnl_to_drive(
        json_path=json_out,
        md_path=md_out,
        db_path=db_path,
        heartbeat_path=hb_path,
        exchange_override={
            "trading_mode": "BINANCE_TESTNET",
            "connected": True,
            "total_equity_usdt": 4869.84,
            "free_balance_usdt": 4806.43,
            "unrealized_pnl_usdt": 18.29,
            "open_positions": [],
            "exchange_error": None,
            "exchange_income": {
                "realized_pnl_usdt": -25.0,
                "commission_usdt": -3.5,
                "funding_fee_usdt": -0.58,
                "net_income_usdt": -29.08,
                "records_count": 42,
            },
        },
    )
    assert "DonchianTrend4hStrategy" in payload["active_strategies"]
    assert "CrossSectionalStatArbRunner" in payload["active_strategies"]
    assert payload["exchange"]["monitored_symbols"] == ["ETH/USDT", "APT/USDT"]
    assert payload["exchange"]["session_pnl_usdt"] == -10.79
    md_text = md_out.read_text(encoding="utf-8")
    assert "DonchianTrend4hStrategy" in md_text
    assert "Exchange Income (Recent 42)" in md_text
