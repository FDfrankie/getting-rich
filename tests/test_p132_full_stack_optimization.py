"""P132 offline verification suite: pyramid API fix, real GICS groups, 12-region panels, CHN Robust probes, campaign rotation."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd

from scripts.build_regional_panel_caches import ACTIVE_PANEL_REGIONS, REGIONAL_TICKERS
from worldquant_brain.consultant_rules import (
    CONSULTANT_REGION_PROFILES,
    GOLD_CONSULTANT_REGIONS,
    GRAND_MASTER_ONLY_REGIONS,
)
from worldquant_brain.local_cs_screener import (
    attach_panel_groups,
    infer_panel_groups,
    reload_ticker_groups_cache,
)
from worldquant_brain.fastexpr_linter import lint_fastexpr
from worldquant_brain.submit_api import BrainSubmitAPIMixin
from worldquant_brain.two_stage_funnel import (
    CHN_ROBUST_PROBES,
    TwoStageAlphaFunnel,
    build_chn_d0_cac_candidates,
)


class _DummySubmitClient(BrainSubmitAPIMixin):
    BASE_URL = "https://api.worldquantbrain.com"

    def __init__(self, session) -> None:
        self.offline_mode = False
        self.session = session


def test_fetch_pyramid_live_state_uses_live_activities_endpoints() -> None:
    calls: list[str] = []

    def _fake_get(url: str, timeout: float = 20.0):
        calls.append(url)
        resp = MagicMock()
        resp.status_code = 200
        if url.endswith("/users/self/activities/pyramid-multipliers"):
            payload = {"pyramids": [{"region": "CHN", "delay": 1, "category": {"id": "pv"}, "multiplier": 1.6}]}
        else:
            payload = {"pyramids": [{"region": "CHN", "delay": 1, "category": {"id": "pv"}, "alphaCount": 0}]}
        resp.content = json.dumps(payload).encode("utf-8")
        resp.json.return_value = payload
        return resp

    client = _DummySubmitClient(SimpleNamespace(get=_fake_get))
    res = client.fetch_pyramid_live_state(timeout=5.0)
    assert res["ok"] is True
    assert any(u.endswith("/users/self/activities/pyramid-multipliers") for u in calls)
    assert any(u.endswith("/users/self/activities/pyramid-alphas") for u in calls)
    assert res["multipliers"]["pyramids"][0]["multiplier"] == 1.6
    assert res["summary"]["pyramids"][0]["alphaCount"] == 0


def test_real_gics_groups_and_synthetic_fallback(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("QUANT_LOCAL_STATE_DIR", str(tmp_path))
    cache_file = tmp_path / "ticker_groups_cache.json"
    cache_file.write_text(
        json.dumps(
            {
                "TEST.KS": {
                    "sector": "Information Technology",
                    "industry": "Semiconductors",
                    "subindustry": "Memory Chips",
                }
            }
        ),
        encoding="utf-8",
    )
    reload_ticker_groups_cache()
    try:
        cols = ["TEST.KS", "AAPL", "STK00", "STK01"]
        groups = infer_panel_groups(cols)
        assert groups["sector"]["TEST.KS"] == "Information Technology"
        assert groups["industry"]["TEST.KS"] == "Semiconductors"
        assert groups["subindustry"]["TEST.KS"] == "Memory Chips"
        assert groups["sector"]["AAPL"] == "Technology"
        # Synthetic tickers remain deterministic across calls
        groups_2 = infer_panel_groups(["STK00", "STK01"])
        assert groups["sector"]["STK00"] == groups_2["sector"]["STK00"]

        panel = {"close": pd.DataFrame([[1.0, 2.0, 3.0]], columns=["TEST.KS", "AAPL", "STK00"])}
        with_groups = attach_panel_groups(panel)
        assert "_groups" in with_groups
        assert with_groups["_groups"]["sector"]["TEST.KS"] == "Information Technology"
    finally:
        reload_ticker_groups_cache()


def test_12_region_panel_builder_includes_campaign_unlocks() -> None:
    for reg in ("USA", "CHN", "ASI", "KOR", "TWN", "HKG", "EUR", "JPN", "IND", "GBR", "DEU", "GLB"):
        assert reg in ACTIVE_PANEL_REGIONS
        assert len(REGIONAL_TICKERS[reg]) >= 30
    assert "AMR" not in ACTIVE_PANEL_REGIONS
    # Verify P79 / test_consultant_rules contracts remain untouched
    assert len(GOLD_CONSULTANT_REGIONS) == 10
    assert len(CONSULTANT_REGION_PROFILES) == 10
    assert set(GRAND_MASTER_ONLY_REGIONS) == {"KOR", "TWN", "HKG"}


def test_chn_robust_probes_lint_clean_and_funnel_injects(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "1")
    assert len(CHN_ROBUST_PROBES) >= 3
    cands_d0 = build_chn_d0_cac_candidates(["fnd_eps", "anl_rev"], dataset_id="china_funda_data", delay=0, limit=3)
    cands_d1 = build_chn_d0_cac_candidates(["fnd_eps", "anl_rev"], dataset_id="fundamental6", delay=1, limit=3)
    assert len(cands_d0) == 2
    assert all(c["settings"]["region"] == "CHN" and c["settings"]["universe"] == "TOP2000U" for c in cands_d0)
    assert all(c["settings"]["delay"] == 0 and c["settings"]["decay"] >= 6 for c in cands_d0)
    assert all(c["settings"]["delay"] == 1 for c in cands_d1)
    for cand in cands_d0 + cands_d1:
        assert "0.095" in cand["expression"]
        assert lint_fastexpr(cand["expression"], cand["settings"], consultant_mode=True).get("ok", False) is True

    funnel = TwoStageAlphaFunnel(
        db_path=tmp_path / "funnel.db",
        base_settings={"region": "CHN", "universe": "TOP2000U", "delay": 1, "decay": 4, "neutralization": "SUBINDUSTRY"},
    )
    batch = funnel.next_batch({"fundamental6": ["fnd_roe", "fnd_eps", "fnd_cf"]}, batch_size=6)
    assert len(batch) > 0
    assert all((item.get("settings") or {}).get("region") == "CHN" for item in batch)


def test_miner_campaign_rotation_covers_kor_twn_hkg_and_chn() -> None:
    src = Path("worldquant_brain/miner_service.py").read_text(encoding="utf-8")
    assert "_CAMPAIGN_REGION_DEFAULTS" in src
    for token in ('"KOR"', '"TWN"', '"HKG"', '"TOP600"', '"TOP500"', '"TOP800"'):
        assert token in src
    assert "_campaign_cycle" in src
