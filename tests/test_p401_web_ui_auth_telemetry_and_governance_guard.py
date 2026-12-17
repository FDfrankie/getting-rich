from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

from crypto_trading.settings import TradingMode
from model_governance.governance import (
    ArtifactRegistry,
    validate_ppo_action_distribution,
)
from web_ui.auth import AuthManager, Role
from web_ui.telemetry_reader import TelemetryReaderMixin


def test_auth_nan_monotonic_expiry_fails_closed_and_non_ascii_csrf_safe() -> None:
    mgr = AuthManager(secret_key="test-secret-key")
    sid = mgr.create_session("alice", role=Role.OPERATOR, ttl=3600)
    sess = mgr.get_session(sid)
    assert sess is not None
    assert mgr.validate_csrf(sid, sess["csrf_token"]) is True
    assert mgr.validate_csrf(sid, "\u4e2d\u6587-token") is False

    mgr.sessions[sid]["_expires_mono"] = float("nan")
    assert mgr.get_session(sid) is None

    sid2 = mgr.create_session("bob", role=Role.ADMIN, ttl=3600)
    mgr.sessions[sid2]["_expires_mono"] = "corrupted"
    assert mgr.get_session(sid2) is None


class _DummyReconService:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def get_latest_result(self) -> dict:
        return self._payload


class _DummyTestnetClient:
    def __init__(self, *, probe_raises: bool = False, last_price: object = "") -> None:
        self._probe_raises = probe_raises
        self._last_price = last_price
        self.is_connected = True
        self.mock_mode = False

    def probe_authenticated_connection(self):
        if self._probe_raises:
            raise ConnectionError("timeout")
        return SimpleNamespace(authenticated=True)

    def fetch_ticker(self, symbol: str) -> dict:
        return {"symbol": symbol, "last": self._last_price}

    def fetch_balance(self) -> dict:
        return {"USDT": {"total": 1000.0, "free": 900.0, "used": 100.0}}

    def fetch_positions(self) -> list:
        return []


class _DummyContext(TelemetryReaderMixin):
    def __init__(self, recon_payload: dict, testnet_client: _DummyTestnetClient) -> None:
        self.reconciliation_service = _DummyReconService(recon_payload)
        self.execution_mode = TradingMode.BINANCE_TESTNET
        self.testnet_client = testnet_client
        self.active_bot = SimpleNamespace(symbol="BTC/USDT", position=0.0, balance_usdt=1000.0)
        self.bot_strategy_name = "test_strategy"


def test_telemetry_reader_malformed_recon_and_testnet_guards() -> None:
    now = datetime.now(timezone.utc)
    ctx_bad_recon = _DummyContext(
        {
            "completed_at": now.isoformat(),
            "discrepancy_count": "N/A",
            "unknown_order_count": True,
            "in_sync": True,
        },
        _DummyTestnetClient(probe_raises=True),
    )
    recon = ctx_bad_recon._parse_recon_snapshot(now)
    assert recon.status == "OK"
    assert recon.discrepancy_count == 0

    snap_probe_err = ctx_bad_recon.build_trading_snapshot()
    assert snap_probe_err.connection.authenticated is False
    assert snap_probe_err.connection.error_code == "AUTH_FAILED"

    ctx_bad_price = _DummyContext(
        {
            "completed_at": now.isoformat(),
            "discrepancy_count": "2",
            "unknown_order_count": 0,
            "in_sync": False,
        },
        _DummyTestnetClient(probe_raises=False, last_price=""),
    )
    snap_bad_price = ctx_bad_price.build_trading_snapshot()
    assert snap_bad_price.connection.public_connected is True
    assert snap_bad_price.market.last_price is None
    assert snap_bad_price.reconciliation.status == "DRIFT"
    assert snap_bad_price.reconciliation.discrepancy_count == 2

    ctx_good_price = _DummyContext(
        {
            "completed_at": now.isoformat(),
            "discrepancy_count": 0,
            "unknown_order_count": 0,
            "in_sync": True,
        },
        _DummyTestnetClient(probe_raises=False, last_price="95000.5"),
    )
    snap_good = ctx_good_price.build_trading_snapshot()
    assert snap_good.market.last_price == Decimal("95000.5")


def test_model_governance_directory_and_ppo_input_guards(tmp_path: Path) -> None:
    registry = ArtifactRegistry(str(tmp_path / "artifacts"))
    fake_dir = tmp_path / "not_a_file"
    fake_dir.mkdir()
    ok, reason = registry.verify_and_quarantine_if_untrusted(str(fake_dir))
    assert ok is False
    assert reason == "ARTIFACT_NOT_FOUND"

    model_file = tmp_path / "model.bin"
    model_file.write_bytes(b"weights")
    manifest_dir = tmp_path / "manifest_dir"
    manifest_dir.mkdir()
    ok2, reason2 = registry.verify_and_quarantine_if_untrusted(
        str(model_file),
        str(manifest_dir),
        quarantine_move=False,
    )
    assert ok2 is False
    assert reason2.startswith("QUARANTINED_TO_")
    assert Path(registry.legacy_unverified_dir, "model.bin").exists()

    assert validate_ppo_action_distribution([0.5, 0.5], min_entropy_threshold=True) == (False, 0.0)
    assert validate_ppo_action_distribution("0.5", min_entropy_threshold=0.1) == (False, 0.0)
    assert validate_ppo_action_distribution(123, min_entropy_threshold=0.1) == (False, 0.0)
    valid, ent = validate_ppo_action_distribution([0.5, 0.5], min_entropy_threshold=0.1)
    assert valid is True
    assert ent > 0.6
