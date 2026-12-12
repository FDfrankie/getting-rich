from __future__ import annotations

import logging
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from crypto_trading.order_manager import OrderManager, OrderState, generate_idempotency_key
from crypto_trading.risk_manager import RiskManager
from data_persistence.env_loader import resolve_quant_env_path
from quant_core.bcave_detector import BCaveChangePointDetector
from quant_core.cross_domain_signals import ts_rank_series, winsorize_series
from quant_core.multiple_testing import cauchy_combination_pvalue
from quant_core.turnover_control import trade_when_mask
from scripts.headless_crypto_bot import build_pnl_snapshot, _sync_headless_reconciliation
from web_ui.telemetry_reader import TelemetryReaderMixin, TradingMode
from worldquant_brain.alpha_vault import AlphaVault
from worldquant_brain.miner_service import _next_est_sim_reset_utc_iso


def test_live_entry_guard_and_reconciliation_preserves_halt() -> None:
    rm = RiskManager(initial_capital=1000.0)
    rm.is_halted = True
    rm.kill_switch_triggered = True
    bot = SimpleNamespace(
        symbol="BTC/USDT",
        balance_usdt=1000.0,
        position=0.0,
        position_side="FLAT",
        entry_price=0.0,
        risk_manager=rm,
    )
    mgr = SimpleNamespace(bots={"BTC/USDT": bot})
    adapter = MagicMock()
    adapter.fetch_balance.return_value = {"total_equity": 1200.0}
    adapter.fetch_positions.return_value = []
    recon_svc = MagicMock()
    _sync_headless_reconciliation(mgr, adapter, recon_svc, "BITUNIX_LIVE", logging.getLogger("test"))
    assert rm.is_halted is True


def test_build_pnl_snapshot_shared_equity_preserves_full_upnl() -> None:
    bots = {}
    for sym, eq in [("BTC/USDT", 4887.0), ("ETH/USDT", 4880.0), ("SOL/USDT", 4880.0)]:
        bots[sym] = SimpleNamespace(symbol=sym, position=0.0, position_side="FLAT", entry_price=0.0)
    mgr = SimpleNamespace(
        bots=bots,
        status_summary=lambda: [
            {"symbol": "BTC/USDT", "strategy": "s", "position_side": "LONG", "position": 0.1, "entry_price": 100.0, "balance_usdt": 4880.0, "equity_usdt": 4887.0},
            {"symbol": "ETH/USDT", "strategy": "s", "position_side": "FLAT", "position": 0.0, "entry_price": 0.0, "balance_usdt": 4880.0, "equity_usdt": 4880.0},
            {"symbol": "SOL/USDT", "strategy": "s", "position_side": "FLAT", "position": 0.0, "entry_price": 0.0, "balance_usdt": 4880.0, "equity_usdt": 4880.0},
        ],
    )
    snap = build_pnl_snapshot(mgr, initial_total_equity=4880.0, cycle=1, trading_mode="BINANCE_TESTNET")
    assert snap["total_equity_usdt"] == 4887.0
    assert snap["pnl_usdt"] == 7.0


def test_order_manager_rejected_reclaim_and_submitting_unknown(tmp_path: Path) -> None:
    om = OrderManager(str(tmp_path / "orders.db"))
    om._init_db()
    k1 = generate_idempotency_key("BTC/USDT", "BUY", "LIMIT", 0.1, 50000.0, post_only=True, time_in_force="GTX")
    k2 = generate_idempotency_key("BTC/USDT", "BUY", "LIMIT", 0.1, 50000.0, post_only=False, time_in_force="GTC")
    assert k1 != k2
    res1 = om.claim_order("BTC/USDT", "BUY", "LIMIT", 0.1, 50000.0, post_only=True, time_in_force="GTX")
    assert res1["claimed"] is True
    om.update_order_state(res1["client_order_id"], OrderState.UNKNOWN)
    assert om.has_unknown_orders("BTC/USDT") is True
    om.update_order_state(res1["client_order_id"], OrderState.REJECTED)
    res2 = om.claim_order("BTC/USDT", "BUY", "LIMIT", 0.1, 50000.0, post_only=True, time_in_force="GTX")
    assert res2["claimed"] is True


def test_risk_manager_low_price_and_nan_guards() -> None:
    rm = RiskManager(initial_capital=1000.0)
    assert rm.calculate_position_size(float("nan"), 0.5)["size"] == 0.0
    assert rm.calculate_position_size(0.005, 0.004)["size"] >= 0.0
    eval_res = rm.evaluate_order(symbol="BTC/USDT", side="BUY", order_type="MARKET", amount=1.0, price=float("nan"))
    assert eval_res.allowed is False


def test_miner_service_reset_iso_is_utc() -> None:
    iso = _next_est_sim_reset_utc_iso()
    assert iso.endswith("+00:00")


def test_alpha_vault_cross_region_dedup_and_non_finite(tmp_path: Path) -> None:
    assert AlphaVault.passes_qualification(float("inf"), 1.5, 0.2) is False
    v = AlphaVault(str(tmp_path / "vault.db"))
    r1 = v.save_alpha("A_USA", "rank(close)", 2.0, 1.5, 0.2, region="USA", universe="TOP3000", delay=1)
    r2 = v.save_alpha("A_EUR", "rank(close)", 2.0, 1.5, 0.2, region="EUR", universe="TOP2500", delay=1)
    assert r1["success"] is True
    assert r2["success"] is True


def test_webui_bitunix_live_never_falls_back_to_local_paper() -> None:
    class _Dummy(TelemetryReaderMixin):
        def __init__(self) -> None:
            self.execution_mode = "BITUNIX_LIVE"
            self.bot_strategy_name = "s"
            self.active_bot = SimpleNamespace(symbol="BTC/USDT", balance_usdt=1000.0, position=0.0, position_side="FLAT", entry_price=0.0)
            self.bitunix_client = SimpleNamespace(is_live=False)
            self.reconciliation_service = None

    snap = _Dummy().build_trading_snapshot()
    assert snap.context.requested_mode == TradingMode.BITUNIX_LIVE
    assert snap.context.venue == "BITUNIX_LIVE"
    assert snap.connection.public_connected is False


def test_quant_core_and_env_loader_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    idx = pd.date_range("2026-01-01", periods=4, freq="h")
    sig = pd.Series([1.0, 1.0, 1.0, 1.0], index=idx)
    trig = pd.Series([True, False, False, False], index=idx)
    ex = pd.Series([False, True, False, False], index=idx)
    res = trade_when_mask(trig, sig, ex)
    assert list(res) == [1.0, 0.0, 0.0, 0.0]

    s = pd.Series([1.0, 2.0, float("nan"), 4.0])
    assert math.isnan(float(ts_rank_series(s, window=3).iloc[2]))
    assert np.isfinite(winsorize_series(pd.Series([1.0, 2.0, float("inf")])).dropna()).all()

    p = cauchy_combination_pvalue([0.01, None, 0.5], weights=[0.9, 0.05, 0.05])
    assert 0.0 <= p <= 1.0
    assert BCaveChangePointDetector().update(None)["alarm"] is False  # type: ignore[arg-type]

    monkeypatch.setenv("QUANT_SECRETS_ENV_PATH", str(tmp_path / "missing.env"))
    with caplog.at_level(logging.WARNING):
        resolve_quant_env_path(repo_root=tmp_path)
    assert "not found" in caplog.text
