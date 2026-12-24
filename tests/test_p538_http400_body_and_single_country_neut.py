"""Regression tests for P538 HTTP 400 body propagation, unavailable neut pre-caching, and single-country COUNTRY neut guard."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import requests

from worldquant_brain.consultant_rules import (
    get_region_profile,
    sanitize_regional_sim_settings,
)
from worldquant_brain.multi_sim_client import sanitize_sim_settings, simulate_multi_alpha
from worldquant_brain.sim_api import BrainSimAPIMixin


class _FakeResp:
    def __init__(self, status_code: int, text: str, reason: str = "Bad Request", headers: dict[str, str] | None = None) -> None:
        self.status_code = status_code
        self.text = text
        self.reason = reason
        self.headers = headers or {"Content-Type": "application/json"}
        self.content = text.encode("utf-8")

    def raise_for_status(self) -> None:
        raise requests.HTTPError(f"{self.status_code} Client Error: {self.reason}", response=self)

    def json(self) -> Any:
        import json
        return json.loads(self.text) if self.text else {}


class _DummySimClient(BrainSimAPIMixin):
    BASE_URL = "https://api.worldquantbrain.com"

    def __init__(self, resp: _FakeResp) -> None:
        self.offline_mode = False
        self.authenticated = True
        self.timeout = 10.0
        self.poll_interval = 0.05
        self._auth_generation = 1
        self._resp = resp
        self.session = SimpleNamespace(post=lambda *a, **kw: self._resp)

    def _get_cached_submitted(self, key: str) -> Any:
        return None

    def _cache_submitted(self, key: str, result: Any) -> None:
        return None

    def authenticate(self) -> bool:
        self.authenticated = True
        return True


def test_p538_sim_api_http_400_includes_response_body() -> None:
    resp = _FakeResp(400, '{"settings":{"neutralization":["Neutralization COUNTRY is not available for USA"]}}')
    client = _DummySimClient(resp)
    with pytest.raises(requests.HTTPError) as exc_info:
        client.submit_and_poll_simulation({"type": "REGULAR", "settings": {"region": "USA"}, "regular": "rank(close)"})
    err_str = str(exc_info.value)
    assert "400 Client Error" in err_str
    assert "Neutralization COUNTRY is not available" in err_str
    assert exc_info.value.response is resp


def test_p538_multi_sim_400_precaches_unavailable_neut_before_single_fallback(monkeypatch) -> None:
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    single_calls: list[dict[str, Any]] = []

    class _FakeMultiClient:
        BASE_URL = "https://api.worldquantbrain.com"
        offline_mode = False
        is_authenticated = True
        timeout = 10.0

        def __init__(self) -> None:
            self.session = SimpleNamespace(
                request=lambda *a, **kw: _FakeResp(
                    400,
                    '{"settings":{"neutralization":["Neutralization STATISTICAL is not available in this region"]}}',
                )
            )

        def simulate_alpha(self, expr: str, settings: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
            single_calls.append({"expr": expr, "settings": dict(settings or {})})
            return {"success": True, "status": "COMPLETE", "alpha_id": "ok1"}

    client = _FakeMultiClient()
    items = [
        {"expression": "rank(close)", "settings": {"region": "USA", "neutralization": "STATISTICAL"}},
        {"expression": "rank(open)", "settings": {"region": "USA", "neutralization": "STATISTICAL"}},
    ]
    res = simulate_multi_alpha(client, items, max_wait_seconds=30.0, poll_interval=0.05, fallback_item_delay=0.0)
    assert len(res) == 2
    assert "STATISTICAL" in getattr(client, "_unavailable_neutralizations", set())
    assert len(single_calls) == 0
    assert all(r.get("status") == "SKIPPED" for r in res)


def test_p538_single_country_regions_reject_country_neut_and_strip_test_period(monkeypatch) -> None:
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    for reg in ("USA", "JPN", "GBR", "DEU", "IND", "CHN", "KOR", "TWN", "HKG"):
        prof = get_region_profile(reg)
        assert "COUNTRY" in prof.unsupported_neutralizations, reg
        san = sanitize_regional_sim_settings({"region": reg, "neutralization": "COUNTRY", "test_period": "P1Y"}, consultant_mode=True)
        assert san["neutralization"] != "COUNTRY", reg
        assert "test_period" not in san
        assert san.get("testPeriod") == "P1Y"

    for multi_reg in ("GLB", "EUR", "ASI", "AMR"):
        prof_m = get_region_profile(multi_reg)
        assert "COUNTRY" not in prof_m.unsupported_neutralizations, multi_reg

    san_ms = sanitize_sim_settings({"region": "USA", "neutralization": "COUNTRY", "simulationMode": "QUICK", "test_period": "P2Y0M"})
    assert san_ms["neutralization"] != "COUNTRY"
    assert "test_period" not in san_ms
    assert san_ms["testPeriod"] == "P2Y0M"
