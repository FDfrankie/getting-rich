"""P114 behavioral tests: Live Pyramid EV ranking, VF two-tier, async prod_corr polling, Genius tie-breaker & Power Pool AC guard."""
from __future__ import annotations

from worldquant_brain.consultant_rules import order_candidates_cluster_ladder
from worldquant_brain.submit_api import BrainSubmitAPIMixin as BrainSubmitMixin


def test_p114_live_pyramid_ev_and_value_factor_tier_ranking() -> None:
    cands = [
        # Crowded USA PV, high turnover (Tier 2 VF)
        {
            "alpha_id": "usa_hi_to",
            "expression": "rank(ts_delta(close, 5))",
            "sharpe": 2.30,
            "fitness": 1.40,
            "turnover": 0.55,
            "margin": 0.0008,
            "settings": {"region": "USA", "delay": 1},
            "category": "pv",
        },
        # Crowded USA PV, Tier 1 VF, low multiplier 0.8
        {
            "alpha_id": "usa_vf",
            "expression": "rank(ts_mean(volume, 20))",
            "sharpe": 2.10,
            "fitness": 1.35,
            "turnover": 0.18,
            "margin": 0.0012,
            "settings": {"region": "USA", "delay": 1},
            "category": "pv",
        },
        # Scarce EUR fundamental, Tier 1 VF, high multiplier 3.2
        {
            "alpha_id": "eur_vf_high_mult",
            "expression": "rank(assets / (liabilities + 1))",
            "sharpe": 1.95,
            "fitness": 1.35,
            "turnover": 0.15,
            "margin": 0.0015,
            "settings": {"region": "EUR", "delay": 1},
            "category": "fundamental",
        },
    ]
    live_mults = {("EUR", 1, "fundamental"): 3.2, ("USA", 1, "pv"): 0.8}
    ordered = order_candidates_cluster_ladder(
        cands,
        require_value_factor=False,
        live_pyramid_multipliers=live_mults,
        prioritize_value_factor=True,
    )
    ids = [r["alpha_id"] for r in ordered]
    assert ids[0] == "eur_vf_high_mult"
    assert ids[1] == "usa_vf"
    assert ids[2] == "usa_hi_to"


def test_p114_power_pool_ac_safe_and_genius_field_tie_breaker() -> None:
    cands = [
        {
            "alpha_id": "complex_many_fields",
            "expression": "group_neutralize(rank(assets / (liabilities + sales + ebitda + capex + 1)), subindustry)",
            "sharpe": 2.00,
            "fitness": 1.40,
            "turnover": 0.15,
            "margin": 0.0012,
            "settings": {"region": "ASI", "delay": 1},
            "category": "fundamental",
            "local_self_correlation": 0.20,
        },
        {
            "alpha_id": "simple_pp_gem",
            "expression": "rank(assets / (liabilities + 1))",
            "sharpe": 2.00,
            "fitness": 1.40,
            "turnover": 0.15,
            "margin": 0.0012,
            "settings": {"region": "ASI", "delay": 1},
            "category": "fundamental",
            "local_self_correlation": 0.18,
        },
    ]
    ordered = order_candidates_cluster_ladder(
        cands,
        require_value_factor=False,
        live_pyramid_multipliers={("ASI", 1, "fundamental"): 1.5},
        prioritize_value_factor=True,
    )
    assert ordered[0]["alpha_id"] == "simple_pp_gem"
    assert ordered[0]["p114_power_pool_ac_safe"] is True


def test_p114_async_prod_corr_retry_after_polling() -> None:
    class _Resp:
        def __init__(self, code: int, body: bytes, ra: str | None = None, payload: dict | None = None):
            self.status_code = code
            self.content = body
            self.headers = {"Retry-After": ra} if ra else {}
            self._payload = payload or {}

        def json(self):
            return self._payload

    calls = {"n": 0}

    class _Sess:
        def get(self, url, timeout=20.0):
            calls["n"] += 1
            if calls["n"] < 3:
                return _Resp(200, b"", ra="1.0")
            return _Resp(200, b'{"max": 0.42, "min": -0.11}', payload={"max": 0.42, "min": -0.11})

    class _FakeSubmit(BrainSubmitMixin):
        offline_mode = False
        base_url = "https://api.worldquantbrain.com"
        session = _Sess()

    res = _FakeSubmit().fetch_prod_correlation("abc123", max_polls=5, max_wait_sec=30.0, sleep_fn=lambda _: None)
    assert res["ok"] is True
    assert abs(float(res["max_corr"]) - 0.42) < 1e-9
    assert res["polls"] == 3
