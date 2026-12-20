from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

from crypto_trading.strategies.cross_sectional_crypto_alpha import CrossSectionalStatArbRunner
from crypto_trading.testnet_client import BinanceTestnetClient
from data_persistence.gdrive_sync import LocalPersistenceService
from scripts.headless_crypto_bot import _enforce_exchange_leverage, _reap_unmanaged_orphan_positions


class _DummyExchange:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def fapiPrivatePostLeverage(self, params: dict) -> dict:
        self.calls.append(dict(params))
        return {"symbol": params["symbol"], "leverage": params["leverage"]}


class _DummyAdapter:
    def __init__(self, positions: list[dict] | None = None) -> None:
        self.mock_mode = False
        self.is_connected = True
        self._positions = list(positions or [])
        self.leverage_calls: list[tuple[str, int]] = []
        self.orders: list[dict] = []

    def set_leverage(self, symbol: str, leverage: int) -> dict:
        self.leverage_calls.append((symbol, leverage))
        return {"success": True, "symbol": symbol, "leverage": leverage}

    def fetch_positions(self) -> list[dict]:
        return list(self._positions)

    def place_order(self, **kwargs) -> dict:
        self.orders.append(dict(kwargs))
        return {"success": True, "exchange_order_id": "999001"}


def test_binance_testnet_client_set_leverage_live_and_mock() -> None:
    mock_client = BinanceTestnetClient(api_key=None, api_secret=None)
    res_mock = mock_client.set_leverage("SOL/USDT", 3)
    assert res_mock["success"] is True
    assert res_mock["leverage"] == 3
    assert res_mock["simulated"] is True

    live_client = BinanceTestnetClient(api_key=None, api_secret=None)
    ex = _DummyExchange()
    live_client.mock_mode = False
    live_client.is_connected = True
    live_client.exchange = ex
    res_live = live_client.set_leverage("SOL/USDT", 3)
    assert res_live["success"] is True
    assert ex.calls == [{"symbol": "SOLUSDT", "leverage": 3}]


def test_gdrive_sync_trade_log_persists_exchange_order_id(tmp_path: Path) -> None:
    db_dir = tmp_path / "data_persistence"
    db_dir.mkdir(parents=True, exist_ok=True)
    db_file = db_dir / "state.db"
    svc = LocalPersistenceService(db_path=str(db_file))
    svc.record_trade_log(
        symbol="SOL/USDT",
        action="CLOSE",
        side="BUY",
        price=55.2,
        amount=10.0,
        pnl=12.5,
        pnl_pct=2.2,
        reason="test_close",
        exchange_order_id="EX_ORD_7788",
    )
    logs = svc.get_trade_logs(limit=5)
    assert len(logs) == 1
    assert logs[0]["exchange_order_id"] == "EX_ORD_7788"


def test_statarb_record_fill_extracts_nested_avg_price_and_exchange_order_id(tmp_path: Path, monkeypatch) -> None:
    db_dir = tmp_path / "data_persistence"
    db_dir.mkdir(parents=True, exist_ok=True)
    db_file = db_dir / "state.db"
    svc = LocalPersistenceService(db_path=str(db_file))
    monkeypatch.setattr("data_persistence.gdrive_sync.LocalPersistenceService", lambda: svc)

    ord_res = {
        "success": True,
        "client_order_id": "cid_1",
        "exchange_order_id": "BIN_556677",
        "state": "FILLED",
        "raw": {
            "success": True,
            "exchange_order_id": "BIN_556677",
            "order": {
                "orderId": 556677,
                "status": "FILLED",
                "avgPrice": "2.4000",
                "executedQty": "100",
            },
        },
    }
    rec = CrossSectionalStatArbRunner._record_statarb_fill(
        sym="NEAR/USDT",
        side="BUY",
        qty=100.0,
        ref_px=2.50,
        cur_qty=-100.0,
        entry_px=2.60,
        ord_res=ord_res,
        is_maker=False,
        reason="statarb_rebalance",
    )
    assert rec["order_recorded"] is True
    assert rec["close_recorded"] is True
    logs = svc.get_trade_logs(limit=5)
    assert len(logs) == 1
    assert logs[0]["exchange_order_id"] == "BIN_556677"
    assert abs(float(logs[0]["price"]) - 2.4) < 1e-6


def test_enforce_exchange_leverage_and_reap_unmanaged_orphan_positions(monkeypatch) -> None:
    logger = logging.getLogger("test_p311")
    adapter = _DummyAdapter(
        positions=[
            {"symbol": "SOL/USDT:USDT", "side": "SHORT", "contracts": 77.7, "markPrice": 55.0},
            {"symbol": "XRP/USDT:USDT", "side": "SHORT", "contracts": 5629.2, "markPrice": 0.74},
        ]
    )
    lev_res = _enforce_exchange_leverage(
        adapter,
        ["BTC/USDT", "SOL/USDT", "NEAR/USDT"],
        logger,
        settings=SimpleNamespace(max_leverage=4.0),
        target_leverage=3,
    )
    assert lev_res["target_leverage"] == 3
    assert len(adapter.leverage_calls) == 3

    monkeypatch.delenv("CRYPTO_AUTO_CLOSE_ORPHAN_POSITIONS", raising=False)
    monkeypatch.setattr(
        "scripts.headless_crypto_bot.load_approved_crypto_profiles",
        lambda: [{"symbol": "BTC/USDT"}, {"symbol": "SOL/USDT"}],
    )
    actions_testnet = _reap_unmanaged_orphan_positions(
        adapter,
        {"BTC/USDT", "SOL/USDT"},
        "BINANCE_TESTNET",
        logger,
    )
    assert len(actions_testnet) == 1
    assert actions_testnet[0]["symbol"] == "XRP/USDT"
    assert actions_testnet[0]["action"] == "CLOSED"
    assert len(adapter.orders) == 1
    assert adapter.orders[0]["side"] == "BUY"
    assert adapter.orders[0]["reduce_only"] is True

    adapter_live = _DummyAdapter(
        positions=[
            {"symbol": "XRP/USDT:USDT", "side": "SHORT", "contracts": 5629.2, "markPrice": 0.74},
        ]
    )
    actions_live = _reap_unmanaged_orphan_positions(
        adapter_live,
        {"BTC/USDT", "SOL/USDT"},
        "BITUNIX_LIVE",
        logger,
    )
    assert len(actions_live) == 1
    assert actions_live[0]["action"] == "ALERT_ONLY"
    assert adapter_live.orders == []
