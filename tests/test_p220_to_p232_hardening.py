from __future__ import annotations

import hashlib
import json
import math
from types import SimpleNamespace

import pandas as pd
import pytest

from crypto_trading.backtest_engine import BacktestEngine
from crypto_trading.execution_cost_filter import CentralRateLimitBudget, evaluate_cost_barrier
from data_persistence.repositories import SQLiteRepository
from model_governance.governance import ArtifactRegistry, validate_model_manifest
from portfolio.risk_allocator import compute_conformal_var_leverage_cap, compute_hrp_herc_weights
from quant_core.db import open_managed_connection
from quant_core.multiple_testing import cauchy_combination_pvalue, stepwise_cauchy_fwer
from quant_core.turnover_control import (
    emit_brain_cusum_trade_when,
    hump_deadband,
    trade_when_mask,
    turnover_kink_penalty,
)
from web_ui.control_routes import ControlRoutesMixin, _norm_perp_symbol
from worldquant_brain.sim_api import BrainSimAPIMixin


def test_governance_case_insensitive_sha256_and_same_path_quarantine(tmp_path):
    reg = ArtifactRegistry(str(tmp_path))
    art = tmp_path / "model.bin"
    art.write_bytes(b"quant-model-v1")
    digest_upper = hashlib.sha256(b"quant-model-v1").hexdigest().upper()
    manifest_payload = json.dumps(
        {
            "model_name": "alpha_clf",
            "version": "1.0.0",
            "weights_sha256": digest_upper,
            "sha256": digest_upper,
            "artifact_sha256": digest_upper,
            "framework": "lightgbm",
            "weights_only": True,
            "signature_verified": True,
            "training_end_date": "2026-12-01",
            "feature_schema_version": "v1",
            "dataset_version": "v1",
            "approved_for_inference": True,
            "approved_for_order_entry": False,
        }
    )
    manifest = tmp_path / "model.manifest.json"
    manifest.write_text(manifest_payload, encoding="utf-8")
    (tmp_path / "model_manifest.json").write_text(manifest_payload, encoding="utf-8")

    ok, msg = reg.verify_and_quarantine_if_untrusted(str(art), str(manifest), quarantine_move=True)
    assert ok is True, msg
    decision = validate_model_manifest(art, require_inference_approval=True, require_order_approval=False)
    assert decision.allowed is True, decision

    qdir = tmp_path / "legacy_unverified"
    qdir.mkdir(parents=True, exist_ok=True)
    qfile = qdir / "bad_artifact.bin"
    qfile.write_bytes(b"tampered")

    ok_bad, _ = reg.verify_and_quarantine_if_untrusted(str(qfile), None, quarantine_move=True)
    assert ok_bad is False
    assert qfile.exists()


def test_control_routes_validation_and_symbol_norm(monkeypatch):
    assert _norm_perp_symbol("BTC/USDT:USDT") == "BTCUSDT"
    assert _norm_perp_symbol(" eth-usdt ") == "ETHUSDT"

    fake_state = SimpleNamespace(
        _state_lock=SimpleNamespace(__enter__=lambda s: None, __exit__=lambda s, *a: None),
        execution_mode="PAPER_SANDBOX",
        bot_running=False,
        bot_strategy_name="cta_trend_4h",
        active_bot=SimpleNamespace(symbol=""),
        switch_bot_strategy=lambda *a, **k: None,
        start_bot=lambda: None,
        stop_bot=lambda: None,
        add_log=lambda *a, **k: None,
    )
    import threading

    fake_state._state_lock = threading.Lock()
    monkeypatch.setattr("web_ui.control_routes.APP_STATE", fake_state)

    class _DummyHandler(ControlRoutesMixin):
        def __init__(self, path: str, body: dict):
            self.path = path
            self._body = body
            self.responses = []
            self.audits = []
            self.headers = {}

        def _check_write_auth(self, path: str, *, require_session: bool = True):
            return {"username": "tester"}

        def _read_json_body(self):
            return True, self._body

        def _write_audit(self, *args, **kwargs):
            self.audits.append((args, kwargs))

        def _publish_sse(self, *args, **kwargs):
            return None

        def _send_json_response(self, payload, status=200, extra_headers=None):
            self.responses.append((status, payload))
            return status

    h1 = _DummyHandler("/api/crypto/bot_control", {"action": "reboot"})
    h1.do_POST()
    assert h1.responses[-1][0] == 400
    assert h1.responses[-1][1]["error"]["code"] == "INVALID_ACTION"

    h2 = _DummyHandler("/api/crypto/order", {"action": "partial_close", "pct": 0.5, "symbol": "   "})
    h2.do_POST()
    assert h2.responses[-1][0] == 400
    assert h2.responses[-1][1]["error"]["code"] == "INVALID_ORDER_PARAMS"


def test_sim_api_bfs_number_op_limit_and_get_reauth():
    assert BrainSimAPIMixin._number({"bad": float("nan"), "nested": [{"fitness": "bad"}, {"fitness": 1.45}]}, "fitness") == pytest.approx(1.45)
    assert BrainSimAPIMixin._number({"bad": float("inf")}, "bad") is None

    class _DummySim(BrainSimAPIMixin):
        BASE_URL = "https://api.worldquantbrain.com"
        timeout = 10.0

        def __init__(self):
            self.offline_mode = False
            self.authenticated = True
            self.calls = []
            self.reauthed = 0
            self.cookies_cleared = 0
            self.session = self

        @property
        def is_authenticated(self):
            return self.authenticated

        def authenticate(self):
            self.authenticated = True
            self.reauthed += 1
            return True

        def _clear_session_cookies(self):
            self.cookies_cleared += 1

        def get(self, url, params=None, timeout=None):
            self.calls.append((url, params, timeout))
            if len(self.calls) == 1:
                return SimpleNamespace(status_code=401, headers={}, json=lambda: {})
            return SimpleNamespace(status_code=200, headers={}, json=lambda: {"results": [{"id": "close"}]})

    client = _DummySim()
    many_ops = " + ".join(["rank(close)"] * 35)
    res_limit = client.simulate_alpha(many_ops, settings={"region": "USA"})
    assert res_limit["success"] is False
    assert res_limit["status"] == "OPERATOR_LIMIT_EXCEEDED"

    fields = client.fetch_data_fields(region="USA", universe="TOP3000", delay=1, limit=500, offset=-10)
    assert fields == [{"id": "close"}]
    assert client.reauthed == 1
    assert client.cookies_cleared == 1
    assert client.calls[-1][1]["limit"] == 100
    assert client.calls[-1][1]["offset"] == 0


def test_backtest_timeframe_funding_and_flat_returns():
    n = 12
    df = pd.DataFrame(
        {
            "Close": [100.0] * n,
            "signal": [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "funding_rate": [0.004] * n,
        }
    )
    res = BacktestEngine(initial_capital=1000.0).run(df, timeframe="4h")
    assert math.isfinite(res["sharpe_ratio"])
    assert math.isfinite(res["calmar_ratio"])
    assert res["net_return_pct"] < 0.0


def test_execution_cost_multiple_testing_turnover_and_risk_allocator():
    gate = evaluate_cost_barrier(expected_return=0.05, minimum_edge_multiple=-0.5)
    assert gate.trade_allowed is False
    assert gate.reason == "NO_TRADE_NEGATIVE_EDGE_MULTIPLE"

    budget = CentralRateLimitBudget("BINANCE", weight_limit_per_min=10)
    budget.record_response(status_code=429, retry_after_seconds=float("nan"), now=10.0)
    ok, wait_s = budget.can_spend(1, now=12.0)
    assert ok is False and wait_s == pytest.approx(28.0)

    assert math.isfinite(cauchy_combination_pvalue([1e-16, 0.5]))
    assert stepwise_cauchy_fwer([0.001, "bad", None, 0.5], alpha=float("nan")) == []

    band = hump_deadband(pd.Series([0.0, 0.02, 0.2]), hump=float("nan"))
    assert list(band) == pytest.approx([0.0, 0.0, 0.2])
    masked = trade_when_mask(pd.Series([True, None, False]), pd.Series([1.0, "2.0", 3.0]), pd.Series([False, False, True]))
    assert list(masked) == pytest.approx([1.0, 1.0, 0.0])
    assert turnover_kink_penalty(float("nan")) == pytest.approx(1.0)
    assert "ts_zscore(returns, 2)" in emit_brain_cusum_trade_when("rank(close)", z_window=1, z_thresh=2.0)

    weights = compute_hrp_herc_weights(
        {"BTC": [0.01, -0.02, 0.03, -0.01, 0.02], "ETH": [0.02, -0.01, 0.01, 0.02, -0.01], "SOL": [0.03, -0.03, 0.02, 0.01, -0.02]},
        shrinkage=float("nan"),
    )
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-6)
    var_res = compute_conformal_var_leverage_cap([0.01, -0.02, 0.005, -0.01, 0.003], decay=float("nan"))
    assert math.isfinite(var_res["leverage_cap"]) and var_res["leverage_cap"] > 0.0


def test_sqlite_repository_and_managed_connection(tmp_path):
    conn = open_managed_connection(":memory:", timeout=float("nan"))
    conn.close()

    repo = SQLiteRepository(tmp_path / "repo.db")
    assert repo.acquire_advisory_lock("test", "k1", "owner1") is True
    assert repo.acquire_advisory_lock("test", "k1", "owner2") is False
    repo.release_advisory_lock("test", "k1", "owner1")
    assert repo.acquire_advisory_lock("test", "k1", "owner2") is True

    with pytest.raises(ValueError):
        repo.upsert_alpha({"expression": "   "})

    inserted = repo.upsert_alpha(
        {
            "expression": "rank(close)",
            "utility_components": {"raw": float("nan"), "ok": 1.5},
        }
    )
    assert inserted["idempotent_duplicate"] is False
    assert '"raw": null' in inserted["utility_components_json"]
