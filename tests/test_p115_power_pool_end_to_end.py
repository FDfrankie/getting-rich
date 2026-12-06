"""P115 regression tests: official 3-section description, PowerPoolSelected tag, and Pure Power Pool lane."""
from __future__ import annotations

from unittest.mock import MagicMock

from worldquant_brain.submit_api import BrainSubmitAPIMixin


def test_p115_official_three_section_description_format() -> None:
    desc = BrainSubmitAPIMixin.format_official_alpha_description(
        "Captures cross-sectional mispricing from analyst revisions.",
        "Uses eps_estimate field reflecting forward earnings expectations.",
        "Applies rank() and ts_backfill() to normalize scale and handle missing data.",
    )
    assert "Idea: " in desc
    assert "\n\nRationale for data used: " in desc
    assert "\n\nRationale for operators used: " in desc
    assert len(desc) >= 100


def test_p115_patch_alpha_description_sends_power_pool_tag() -> None:
    client = BrainSubmitAPIMixin.__new__(BrainSubmitAPIMixin)
    client.offline_mode = False
    client.is_authenticated = True
    client.timeout = 10.0
    client.BASE_URL = "https://api.worldquantbrain.com"
    client.session = MagicMock()
    resp = MagicMock()
    resp.status_code = 200
    client.session.patch.return_value = resp

    desc = BrainSubmitAPIMixin.format_official_alpha_description(
        "Short-term mean reversion in liquid equities.",
        "Uses close and volume fields from price-volume dataset.",
        "Uses rank and ts_zscore to neutralize scale and outliers.",
    )
    out = client.patch_alpha_description("abc123", desc, tags=["PowerPoolSelected"])
    assert out["success"] is True
    assert out["tags"] == ["PowerPoolSelected"]
    _, kwargs = client.session.patch.call_args
    assert kwargs["json"]["regular"]["description"] == desc
    assert kwargs["json"]["tags"] == ["PowerPoolSelected"]


def test_p115_verify_alpha_pure_power_pool_exemptions() -> None:
    client = BrainSubmitAPIMixin.__new__(BrainSubmitAPIMixin)
    client.offline_mode = True
    client.is_authenticated = True
    client.timeout = 10.0
    client.BASE_URL = "https://api.worldquantbrain.com"
    client._number = staticmethod(lambda blk, k: float(blk[k]) if isinstance(blk, dict) and blk.get(k) is not None else None)
    client.session = MagicMock()

    alpha_resp = MagicMock()
    alpha_resp.status_code = 200
    alpha_resp.content = b"{}"
    alpha_resp.json.return_value = {
        "regular": {"code": "rank(ts_delta(close, 5))"},
        "settings": {"region": "USA", "delay": 1, "neutralization": "NONE"},
        "is": {
            "sharpe": 1.22,
            "fitness": 0.72,
            "turnover": 0.42,
            "margin": 0.0012,
            "checks": [
                {"name": "LOW_SHARPE", "result": "FAIL", "value": 1.22, "limit": 1.58},
                {"name": "LOW_FITNESS", "result": "FAIL", "value": 0.72, "limit": 1.0},
                {"name": "PROD_CORRELATION", "result": "FAIL", "value": 0.75, "limit": 0.70},
                {"name": "LOW_SUB_UNIVERSE_SHARPE", "result": "PASS", "value": 0.95},
            ],
        },
    }
    chk_resp = MagicMock()
    chk_resp.status_code = 200
    chk_resp.content = b"{}"
    chk_resp.headers = {}
    chk_resp.json.return_value = {"is": {"checks": alpha_resp.json.return_value["is"]["checks"]}}
    client.session.get.side_effect = [alpha_resp, chk_resp]

    res_pp = client.verify_alpha_for_submission("pp_001", is_power_pool=True)
    assert res_pp["passed"] is True, f"Expected Pure Power Pool pass, got: {res_pp}"

    client.session.get.side_effect = [alpha_resp, chk_resp]
    res_reg = client.verify_alpha_for_submission("pp_001", is_power_pool=False)
    assert res_reg["passed"] is False
