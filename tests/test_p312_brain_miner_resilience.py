from __future__ import annotations

import json
import tempfile
import threading
import types
from pathlib import Path

from worldquant_brain.alpha_factory_v2 import AlphaFactoryV2
from worldquant_brain.auth_session import BrainAuthSessionMixin
from worldquant_brain.miner_service import dedup_and_filter_dispatch_batch
from worldquant_brain.sim_api import BrainSimAPIMixin
from worldquant_brain.throughput_and_prescreen import (
    FATAL_CHECK_CODES,
    FeedbackCircuitBreaker,
    _canonical_dataset_id,
)


class _DummyAuthClient(BrainAuthSessionMixin):
    def __init__(self) -> None:
        self._auth_lock = threading.RLock()
        self._fixed_session = None
        self._thread_local = threading.local()
        self._shared_cookies = {"t": "old_token"}
        self._shared_headers = {}
        self._auth_generation = 1
        self.authenticated = True
        self.clear_calls = 0
        self.auth_calls = 0

    def _clear_session_cookies(self) -> None:
        self.clear_calls += 1
        self._shared_cookies.clear()
        self._auth_generation += 1

    def authenticate(self) -> bool:
        self.auth_calls += 1
        self._shared_cookies["t"] = f"fresh_{self.auth_calls}"
        self._auth_generation += 1
        self.authenticated = True
        return True


def test_reauthenticate_if_stale_prevents_concurrent_cookie_wipe() -> None:
    client = _DummyAuthClient()
    old_gen = client._auth_generation
    assert client.reauthenticate_if_stale(old_gen) is True
    assert client.clear_calls == 1
    assert client.auth_calls == 1
    assert client._auth_generation > old_gen

    assert client.reauthenticate_if_stale(old_gen) is True
    assert client.clear_calls == 1
    assert client.auth_calls == 1


class _FakeResp:
    def __init__(self, status_code: int, payload: dict | None = None) -> None:
        self.status_code = status_code
        self._payload = payload or {}
        self.content = b"{}" if payload is not None else b""
        self.headers = {}
        self.text = ""

    def json(self) -> dict:
        return dict(self._payload)


class _DummySimClient(BrainSimAPIMixin):
    BASE_URL = "https://api.worldquantbrain.com"

    def __init__(self) -> None:
        self.timeout = 5.0
        self.authenticated = True
        self._auth_generation = 1
        self.reauth_calls = 0
        self.clear_calls = 0
        self.session = types.SimpleNamespace(
            get=lambda url, **kw: _FakeResp(403, {}),
        )

    @property
    def offline_mode(self) -> bool:
        return False

    @property
    def is_authenticated(self) -> bool:
        return self.authenticated

    def _clear_session_cookies(self) -> None:
        self.clear_calls += 1

    def authenticate(self) -> bool:
        return True

    def reauthenticate_if_stale(self, failed_generation: int) -> bool:
        self.reauth_calls += 1
        return True


def test_score_endpoint_403_does_not_wipe_session_cookies() -> None:
    client = _DummySimClient()
    res = client.fetch_challenge_score()
    assert isinstance(res, dict)
    assert client.reauth_calls == 0
    assert client.clear_calls == 0


def test_feedback_circuit_breaker_self_corr_and_symmetric_pairs() -> None:
    assert "CONCENTRATED_WEIGHT" in FATAL_CHECK_CODES
    assert "LOW_SUB_UNIVERSE_SHARPE" in FATAL_CHECK_CODES
    assert _canonical_dataset_id("model176_x_model240") == _canonical_dataset_id("model240_x_model176")

    with tempfile.TemporaryDirectory() as td:
        fb_path = Path(td) / "failed_checks_feedback.json"
        fb_data = {
            "recent_failures": [
                {"region": "USA", "dataset_id": "model176_x_model240", "failed_codes": ["CONCENTRATED_WEIGHT"]},
                {"region": "USA", "dataset_id": "model240_x_model176", "failed_codes": ["LOW_SUB_UNIVERSE_SHARPE"]},
                {"region": "USA", "dataset_id": "model176_x_model240", "failed_codes": ["LOW_2Y_SHARPE"]},
                {"region": "IND", "dataset_id": "ai_tuned_pool", "failed_codes": ["CONCENTRATED_WEIGHT"]},
                {"region": "IND", "dataset_id": "ai_tuned_pool", "failed_codes": ["LOW_2Y_SHARPE"]},
                {"region": "IND", "dataset_id": "ai_tuned_pool", "failed_codes": ["LOW_SUB_UNIVERSE_SHARPE"]},
                {"region": "IND", "dataset_id": "ai_tuned_pool", "failed_codes": ["LOW_DURATION"]},
            ]
        }
        fb_path.write_text(json.dumps(fb_data), encoding="utf-8")
        cb = FeedbackCircuitBreaker(fb_path, ttl_seconds=10.0)
        cb.refresh(force=True)
        blocked_fwd, _ = cb.is_blocked("USA", "model176_x_model240")
        blocked_rev, _ = cb.is_blocked("USA", "model240_x_model176")
        blocked_syn, _ = cb.is_blocked("IND", "ai_tuned_pool")
        assert blocked_fwd is True
        assert blocked_rev is True
        assert blocked_syn is False
        assert cb.penalty_multiplier("IND", "ai_tuned_pool") == 1.0


def test_dedup_and_filter_drops_nan_and_unbalanced_parens() -> None:
    batch = [
        {"expression": "rank(close + nan)", "settings": {"region": "USA"}, "stage": "STAGE1"},
        {"expression": "rank(close", "settings": {"region": "USA"}, "stage": "STAGE1"},
        {"expression": "rank(close)", "settings": {"region": "USA"}, "stage": "STAGE1"},
    ]
    kept, dropped = dedup_and_filter_dispatch_batch(
        batch,
        seen_exact_keys=set(),
        blocked_region_skeletons=set(),
    )
    assert len(kept) == 1
    assert dropped == 2
    assert kept[0]["expression"] == "rank(close)"


def test_alpha_factory_v2_targets_usa_d0_pv_and_fundamental() -> None:
    with tempfile.TemporaryDirectory() as td:
        db_p = Path(td) / "afv2_test.db"
        af = AlphaFactoryV2(db_path=db_p, batch_size=4)
        af._dispatch_counter = 4
        b0 = af._build_stage1_discovery_batch(
            "USA",
            {"fundamental6": ["assets", "liabilities", "ebitda", "sales"]},
            batch_size=4,
        )
        assert len(b0) > 0
        assert all(int(item["settings"]["delay"]) == 0 for item in b0)

        af._dispatch_counter = 5
        b1 = af._build_stage1_discovery_batch(
            "USA",
            {"fundamental6": ["assets", "liabilities", "ebitda", "sales"]},
            batch_size=4,
        )
        assert len(b1) > 0
        assert all(int(item["settings"]["delay"]) == 1 for item in b1)
