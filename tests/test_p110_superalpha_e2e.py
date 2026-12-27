"""P110 behavioral end-to-end tests for SuperAlpha generation, validation, and auto-submission."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest


def _sample_pool(region: str = "USA", n: int = 12) -> list[dict[str, Any]]:
    return [
        {
            "alpha_id": f"{region}_A{i}",
            "expression": f"rank(ts_delta(close, {i + 2}))",
            "sharpe": 1.65 + i * 0.05,
            "fitness": 1.30 + i * 0.04,
            "turnover": 0.12,
            "margin": 0.0025,
            "self_correlation": 0.15,
            "region": region,
            "settings": {"region": region, "universe": "TOP3000", "delay": 1},
            "ast_family_hash": f"fam_{region}_{i}",
        }
        for i in range(n)
    ]


def test_build_superalpha_selection_plan_auto_region_and_continuous_weight():
    from worldquant_brain.consultant_rules import build_superalpha_selection_plan

    usa_plan = build_superalpha_selection_plan(_sample_pool("USA", 12), combo_mode="combo_a", region="AUTO")
    assert usa_plan["region"] == "USA"
    assert "? (sharpe * fitness) : 0" in usa_plan["selection_expression"]
    assert usa_plan["settings"]["selectionLimit"] >= 10
    assert usa_plan["settings"]["selectionHandling"] == "POSITIVE"
    assert usa_plan["settings"]["componentActivation"] == "IS"
    assert usa_plan["settings"]["neutralization"] != "COUNTRY"

    glb_plan = build_superalpha_selection_plan(_sample_pool("GLB", 12), combo_mode="combo_a_algo2", region="AUTO")
    assert glb_plan["region"] == "GLB"
    assert glb_plan["settings"]["neutralization"] in ("FAST", "CROWDING", "COUNTRY")
    assert "mode='algo2'" in glb_plan["combo_expression"]


def test_simulate_super_alpha_builds_complete_official_payload():
    from worldquant_brain.sim_api import BrainSimAPIMixin

    class _DummySim(BrainSimAPIMixin):
        def __init__(self) -> None:
            self.captured: dict[str, Any] = {}

        def submit_and_poll_simulation(self, payload, **kwargs):
            self.captured = dict(payload)
            return {"success": True, "alpha_id": "SA_TEST_01", "sharpe": 2.1, "fitness": 1.6, "turnover": 0.15}

    dummy = _DummySim()
    res = dummy.simulate_super_alpha(
        combo="combo_a(alpha, nlength=255, mode='algo1')",
        selection="own && (turnover >= 0.02) && (turnover <= 0.40) ? (sharpe * fitness) : 0",
        settings={"region": "USA", "universe": "TOP3000"},
    )
    assert res["success"] is True
    assert dummy.captured["type"] == "SUPER"
    sett = dummy.captured["settings"]
    assert sett["region"] == "USA"
    assert sett["neutralization"] == "SUBINDUSTRY"
    assert sett["selectionLimit"] >= 10
    assert sett["selectionHandling"] == "POSITIVE"
    assert sett["componentActivation"] == "IS"


def test_maybe_run_daily_super_alpha_retries_then_submits_and_locks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from worldquant_brain.miner_service import maybe_run_daily_super_alpha

    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "true")
    monkeypatch.setenv("BRAIN_SUPERALPHA_ENABLED", "true")

    db_path = tmp_path / "vault.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE brain_daily_submissions (alpha_id TEXT PRIMARY KEY, submitted_date TEXT, created_at TEXT)")
    for i in range(12):
        conn.execute("INSERT INTO brain_daily_submissions VALUES (?, '2026-12-06', '2026-12-06T00:00:00Z')", (f"SUB_{i}",))
    conn.commit()
    conn.close()

    class _FakeClient:
        offline_mode = False

        def __init__(self) -> None:
            self.sim_calls: list[dict[str, Any]] = []
            self.archived: list[str] = []
            self.submitted: list[tuple[str, str]] = []

        def simulate_super_alpha(self, *, combo: str, selection: str, settings: Any = None):
            self.sim_calls.append({"combo": combo, "selection": selection, "settings": settings})
            if len(self.sim_calls) == 1:
                return {"success": False, "status": "FAILED"}
            return {"success": True, "alpha_id": "SA_WIN_99", "sharpe": 2.3, "fitness": 1.8, "turnover": 0.14, "margin": 0.003}

        def archive_qualified_alpha(self, alpha_id: str, *args: Any, **kwargs: Any):
            self.archived.append(alpha_id)

        def submit_daily_superalpha(self, alpha_id: str, *, region: str = "USA", day_str: str | None = None):
            self.submitted.append((alpha_id, region))
            return {"success": True, "alpha_id": alpha_id, "status": "SUBMITTED"}

    import json

    ready_path = tmp_path / "superalpha_ready_baskets.json"
    ready_path.write_text(
        json.dumps(
            {
                "ok": True,
                "live_submitted_baskets": [
                    {
                        "member_ids": [f"SUB_{i}" for i in range(10)],
                        "members": [{"alpha_id": f"SUB_{i}", "region": "USA", "delay": 1} for i in range(10)],
                        "recommended_weighting": "combo_a_algo2",
                        "combo_expression": "scale(combo_a(alpha, nlength=255, mode='algo2'))",
                        "consultant_payout_multiplier_lift": 1.50,
                        "max_pairwise_corr": 0.25,
                        "portfolio_turnover": 0.14,
                        "unlock_requires_regular_alphas": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    client = _FakeClient()

    r1 = maybe_run_daily_super_alpha(client, db_path, day_str="2026-12-06", ready_baskets_path=ready_path)
    assert r1["ran"] is True and r1["success"] is False and r1["attempts"] == 1

    r2 = maybe_run_daily_super_alpha(client, db_path, day_str="2026-12-06", ready_baskets_path=ready_path)
    assert r2["ran"] is True and r2["success"] is True and r2["submitted"] is True
    assert r2["combo_mode"] == "combo_a_algo2"
    assert client.archived == ["SA_WIN_99"]
    assert client.submitted == [("SA_WIN_99", "USA")]

    r3 = maybe_run_daily_super_alpha(client, db_path, day_str="2026-12-06", ready_baskets_path=ready_path)
    assert r3["ran"] is False and r3["reason"] == "ALREADY_SUBMITTED_TODAY"

def test_pre_dispatch_dedup_drops_exact_and_same_region_corr_clones_but_allows_cross_region():
    from worldquant_brain.canonical_ast import parse_fastexpr
    from worldquant_brain.miner_service import dedup_and_filter_dispatch_batch

    seen: set = set()
    blocked_skel = parse_fastexpr("rank(ts_delta(close, 5))").structural_expression
    blocked = {("USA", blocked_skel)}

    batch = [
        {"expression": "rank(vwap / close)", "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "SUBINDUSTRY", "simulationMode": "FULL"}},
        {"expression": "rank( vwap / close )", "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "SUBINDUSTRY", "simulationMode": "FULL"}},
        {"expression": "rank(ts_delta(close, 10))", "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "SUBINDUSTRY", "simulationMode": "FULL"}},
        {"expression": "rank(ts_delta(close, 10))", "settings": {"region": "JPN", "universe": "TOP1600", "delay": 1, "neutralization": "SUBINDUSTRY", "simulationMode": "FULL"}},
        {"expression": "rank(vwap / close)", "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "SUBINDUSTRY", "simulationMode": "QUICK"}},
    ]
    kept, dropped = dedup_and_filter_dispatch_batch(batch, seen_exact_keys=seen, blocked_region_skeletons=blocked)
    assert dropped == 2
    assert len(kept) == 3
    assert kept[0]["settings"]["region"] == "USA" and kept[0]["settings"]["simulationMode"] == "FULL"
    assert kept[1]["settings"]["region"] == "JPN"
    assert kept[2]["settings"]["simulationMode"] == "QUICK"

def test_verify_alpha_does_not_block_on_uncomputed_self_corr():
    from types import SimpleNamespace
    from worldquant_brain.sim_api import BrainSimAPIMixin
    from worldquant_brain.submit_api import BrainSubmitAPIMixin

    class _FakeResp:
        def __init__(self, status_code=200, payload=None):
            self.status_code = status_code
            self._payload = payload
            self.content = b"{}" if payload is not None else b""
            self.headers = {}
        def json(self):
            return self._payload

    class _FakeSubmit(BrainSimAPIMixin, BrainSubmitAPIMixin):
        BASE_URL = "https://api.worldquantbrain.com"
        timeout = 10.0
        offline_mode = False
        is_authenticated = True
        def __init__(self):
            alpha_doc = {
                "id": "WP_TEST",
                "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "SUBINDUSTRY"},
                "regular": {"code": "rank(-ts_delta(close, 5))"},
                "is": {
                    "sharpe": 2.10, "fitness": 2.48, "turnover": 0.0756, "margin": 0.0020,
                    "checks": [
                        {"name": "LOW_SHARPE", "result": "PASS", "value": 2.10},
                        {"name": "LOW_FITNESS", "result": "PASS", "value": 2.48},
                        {"name": "SELF_CORRELATION", "result": "PENDING"},
                    ],
                },
            }
            self.session = SimpleNamespace(get=lambda url, **kw: _FakeResp(200, alpha_doc))
        def fetch_self_correlation(self, alpha_id, **kw):
            return {"checked": False, "passed": False, "self_correlation": None, "prod_correlation": None, "reasons": ["SELF_CORRELATION_UNAVAILABLE"]}
        def check_local_active_self_correlation(self, *a, **kw):
            return {"blocked": False}

    chk = _FakeSubmit().verify_alpha_for_submission("WP_TEST")
    assert chk["passed"] is True, f"Should allow POST /submit when checked=False, got: {chk}"


