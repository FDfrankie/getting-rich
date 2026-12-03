"""Offline unit tests for read-only Consultant Retest Master Vault exporter."""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import export_consultant_retest_vault as exp


def _make_api_item(
    alpha_id: str,
    *,
    status: str = "UNSUBMITTED",
    sharpe: float = 1.60,
    fitness: float = 1.10,
    turnover: float = 0.25,
    margin: float = 0.0012,
    returns: float = 0.14,
    drawdown: float = 0.06,
    expression: str = "rank(close)",
    fail_checks: list[str] | None = None,
    warn_checks: list[str] | None = None,
    sub_universe_sharpe: float | None = 0.92,
) -> dict:
    checks = []
    if sub_universe_sharpe is not None:
        checks.append({"name": "LOW_SUB_UNIVERSE_SHARPE", "result": "PASS", "value": sub_universe_sharpe})
    for fc in fail_checks or []:
        checks.append({"name": fc, "result": "FAIL"})
    for wc in warn_checks or []:
        checks.append({"name": wc, "result": "WARNING"})
    return {
        "id": alpha_id,
        "status": status,
        "dateCreated": "2026-12-03T10:00:00Z",
        "regular": {"code": expression},
        "is": {
            "sharpe": sharpe,
            "fitness": fitness,
            "turnover": turnover,
            "margin": margin,
            "returns": returns,
            "drawdown": drawdown,
            "checks": checks,
        },
        "settings": {
            "region": "USA",
            "universe": "TOP3000",
            "delay": 1,
            "decay": 4,
            "neutralization": "SUBINDUSTRY",
            "truncation": 0.08,
            "pasteurization": "ON",
            "unitHandling": "VERIFY",
            "nanHandling": "OFF",
            "language": "FASTEXPR",
            "testPeriod": "P0Y0M",
        },
    }


def test_read_only_guard_blocks_submit_and_writes():
    exp.assert_read_only_request("POST", "https://api.worldquantbrain.com/authentication")
    exp.assert_read_only_request("GET", "https://api.worldquantbrain.com/users/self/alphas")

    with pytest.raises(RuntimeError):
        exp.assert_read_only_request("POST", "https://api.worldquantbrain.com/alphas/abc/submit")
    with pytest.raises(RuntimeError):
        exp.assert_read_only_request("GET", "https://api.worldquantbrain.com/alphas/abc/submit")
    with pytest.raises(RuntimeError):
        exp.assert_read_only_request("POST", "https://api.worldquantbrain.com/simulations")
    with pytest.raises(RuntimeError):
        exp.assert_read_only_request("DELETE", "https://api.worldquantbrain.com/users/self/alphas/abc")
    with pytest.raises(RuntimeError):
        exp.assert_read_only_request("PUT", "https://api.worldquantbrain.com/alphas/abc")


def test_tier_classification_and_priority_sorting():
    records = [
        {"alpha_id": "A_NEAR", "status": "UNSUBMITTED", "sharpe": 1.20, "fitness": 0.95, "fail_count": 0, "expression": "x"},
        {"alpha_id": "A_T2B", "status": "UNSUBMITTED", "sharpe": 1.35, "fitness": 1.05, "fail_count": 1, "expression": "x"},
        {"alpha_id": "A_T2_LO", "status": "UNSUBMITTED", "sharpe": 1.30, "fitness": 1.02, "fail_count": 0, "expression": "x"},
        {"alpha_id": "A_T2_HI", "status": "UNSUBMITTED", "sharpe": 1.40, "fitness": 1.15, "fail_count": 0, "expression": "x"},
        {"alpha_id": "A_T1B_1", "status": "UNSUBMITTED", "sharpe": 1.80, "fitness": 1.40, "fail_count": 1, "expression": "x"},
        {"alpha_id": "A_T1B_2", "status": "UNSUBMITTED", "sharpe": 2.10, "fitness": 1.50, "fail_count": 2, "expression": "x"},
        {"alpha_id": "A_T1_SH", "status": "UNSUBMITTED", "sharpe": 1.55, "fitness": 0.98, "fail_count": 0, "expression": "x"},
        {"alpha_id": "A_T1_FIT", "status": "UNSUBMITTED", "sharpe": 1.40, "fitness": 1.25, "fail_count": 0, "expression": "x"},
        {"alpha_id": "A_ACT", "status": "ACTIVE", "sharpe": 1.26, "fitness": 1.01, "fail_count": 0, "expression": "x"},
    ]
    ranked = exp.build_master_records(records, [])
    ordered = [(r["alpha_id"], r["tier"]) for r in ranked]
    assert ordered == [
        ("A_ACT", exp.TIER_SUBMITTED_ACTIVE),
        ("A_T1_FIT", exp.TIER_1_RESERVE_0FAIL),
        ("A_T1_SH", exp.TIER_1_RESERVE_0FAIL),
        ("A_T1B_1", exp.TIER_1B_HIGH_POTENTIAL_REVIEW),
        ("A_T1B_2", exp.TIER_1B_HIGH_POTENTIAL_REVIEW),
        ("A_T2_HI", exp.TIER_2_STANDARD_PASSED_0FAIL),
        ("A_T2_LO", exp.TIER_2_STANDARD_PASSED_0FAIL),
        ("A_T2B", exp.TIER_2B_STANDARD_METRICS),
        ("A_NEAR", exp.TIER_3_NEAR_MISS_OR_OTHER),
    ]


def test_union_deduplication_and_sqlite_merge(tmp_path: Path):
    db_file = tmp_path / "alpha_vault.db"
    conn = sqlite3.connect(str(db_file))
    conn.execute(
        "CREATE TABLE qualified_alpha_archive ("
        "alpha_id TEXT PRIMARY KEY, expression TEXT NOT NULL, settings_json TEXT NOT NULL, "
        "sharpe REAL NOT NULL, fitness REAL NOT NULL, turnover REAL NOT NULL, margin REAL NOT NULL, "
        "returns REAL NOT NULL, drawdown REAL NOT NULL, sub_universe_sharpe REAL, tier TEXT NOT NULL, "
        "submit_status TEXT NOT NULL, source TEXT NOT NULL, archived_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
    )
    conn.execute(
        "INSERT INTO qualified_alpha_archive VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "LOCAL_ONLY_1",
            "ts_rank(close, 5)",
            json.dumps({"region": "USA", "universe": "TOP3000", "delay": 1}),
            1.72,
            1.31,
            0.22,
            0.001,
            0.12,
            0.05,
            0.85,
            "CONSULTANT_RESERVE",
            "CONSULTANT_RESERVE",
            "MINER",
            "2026-11-28T00:00:00Z",
            "2026-11-28T00:00:00Z",
        ),
    )
    conn.commit()
    conn.close()

    api_item_1 = exp.parse_api_alpha_record(_make_api_item("np6e7PK8", sharpe=1.95, fitness=1.35), query_tag="Q1")
    api_item_dup = exp.parse_api_alpha_record(_make_api_item("np6e7PK8", sharpe=1.95, fitness=1.35), query_tag="Q2")
    assert api_item_1 is not None and api_item_dup is not None

    local_recs = exp.load_local_vault_records(db_file)
    master = exp.build_master_records([api_item_1, api_item_dup], local_recs)
    ids = [r["alpha_id"] for r in master]
    assert ids.count("np6e7PK8") == 1
    assert "LOCAL_ONLY_1" in ids
    merged_rec = next(r for r in master if r["alpha_id"] == "np6e7PK8")
    assert "BRAIN_API:Q1" in merged_rec["source"] and "BRAIN_API:Q2" in merged_rec["source"]


def test_429_retry_after_and_full_export_idempotent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls: list[tuple[str, dict]] = []
    sleeps: list[float] = []

    class FakeResp:
        def __init__(self, status_code: int, json_data=None, headers=None, text: str = ""):
            self.status_code = status_code
            self._json = json_data or {}
            self.headers = headers or {}
            self.text = text

        def json(self):
            return self._json

    class FakeSession:
        def post(self, url, auth=None, timeout=30.0):
            calls.append(("POST", {"url": url}))
            return FakeResp(201, {"user": {"id": "FJ10089"}})

        def get(self, url, params=None, timeout=30.0):
            p = dict(params or {})
            calls.append(("GET", p))
            if len([c for c in calls if c[0] == "GET"]) == 1:
                return FakeResp(429, headers={"Retry-After": "1.5"}, text="rate limit")
            if p.get("status") == "ACTIVE":
                return FakeResp(
                    200,
                    {
                        "count": 1,
                        "results": [_make_api_item("ACT01", status="ACTIVE", sharpe=1.32, fitness=1.05)],
                    },
                )
            if p.get("is.sharpe>") == 1.4999 and p.get("offset", 0) == 0:
                return FakeResp(
                    200,
                    {
                        "count": 2,
                        "results": [
                            _make_api_item("np6e7PK8", sharpe=2.05, fitness=1.42, warn_checks=["CONCENTRATED_WEIGHT"]),
                            _make_api_item("mLK7M8o5", sharpe=1.68, fitness=1.18, fail_checks=["LOW_TURNOVER"]),
                        ],
                    },
                )
            if p.get("is.fitness>") == 1.1999:
                return FakeResp(
                    200,
                    {"count": 1, "results": [_make_api_item("N1KKGoRw", sharpe=1.44, fitness=1.28)]},
                )
            return FakeResp(200, {"count": 0, "results": []})

    fake_sess = FakeSession()
    ro = exp.ReadOnlyBrainSession(client=SimpleNamespace(session=fake_sess, is_authenticated=True, authenticate=lambda: True), sleep_fn=sleeps.append)
    monkeypatch.setenv("BRAIN_EMAIL", "u@example.com")
    monkeypatch.setenv("BRAIN_PASSWORD", "pw")

    db_file = tmp_path / "alpha_vault.db"
    master_json = tmp_path / "master.json"
    master_csv = tmp_path / "master.csv"
    obs_vault = tmp_path / "obs_vault.json"
    dp_vault = tmp_path / "dp_vault.json"

    monkeypatch.setattr(exp.BrainClient, "_quota_db", lambda self: str(db_file))
    res1 = exp.run_export(
        db_path=db_file,
        json_path=master_json,
        csv_path=master_csv,
        vault_json_paths=(obs_vault, dp_vault),
        xlsx_path=None,
        ro_session=ro,
    )
    assert res1["ok"] is True
    assert res1["read_only_verified"] is True
    assert sleeps == [1.5]
    assert res1["total_unique_alphas"] == 4
    assert res1["dual_passing_count"] == 4
    assert res1["high_potential_count"] == 3

    # Re-run to verify SQLite archive upsert idempotency
    res2 = exp.run_export(
        db_path=db_file,
        json_path=master_json,
        csv_path=master_csv,
        vault_json_paths=(obs_vault, dp_vault),
        xlsx_path=None,
        ro_session=ro,
    )
    assert res2["db_stats"]["inserted_new"] == 0
    assert res2["db_stats"]["archive_total"] == 4

    # Validate JSON & UTF-8-SIG CSV completeness
    payload = json.loads(master_json.read_text(encoding="utf-8"))
    assert [a["alpha_id"] for a in payload["alphas"]] == ["ACT01", "np6e7PK8", "N1KKGoRw", "mLK7M8o5"]
    with open(master_csv, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    assert set(exp.SETTINGS_KEYS).issubset(rows[0].keys())
    assert rows[1]["alpha_id"] == "np6e7PK8"
    assert rows[1]["warn_checks"] == "CONCENTRATED_WEIGHT"
    assert rows[3]["fail_checks"] == "LOW_TURNOVER"

    # Validate synced qualified_alpha_formulas_vault.json
    v_obs = json.loads(obs_vault.read_text(encoding="utf-8"))
    v_dp = json.loads(dp_vault.read_text(encoding="utf-8"))
    assert v_obs["summary"] == v_dp["summary"]
    assert v_obs["summary"]["total_archived"] == 4
    assert v_obs["summary"]["consultant_reserve_count"] == 3
    assert v_obs["summary"]["submitted_count"] == 1


def test_cap_1000_adaptive_slice():
    seen_params: list[dict] = []

    class FakeSession:
        def get(self, url, params=None, timeout=30.0):
            p = dict(params or {})
            seen_params.append(p)
            off = int(p.get("offset", 0))
            assert off < 1000

            class Resp:
                status_code = 200
                headers = {}
                text = ""

                def __init__(self, data):
                    self._d = data

                def json(self):
                    return self._d

            if "is.sharpe<" not in p:
                # Simulate hitting 1,000-offset cap when limit=100 -> 10 pages of 100 items
                start_idx = off
                items = [
                    _make_api_item(f"A{i:04d}", sharpe=round(2.50 - i * 0.0005, 4), fitness=1.10)
                    for i in range(start_idx, start_idx + 100)
                ]
                return Resp({"count": 1050, "results": items})
            # Child slice fetches tail 50 items below upper Sharpe pivot
            items = [
                _make_api_item(f"A{i:04d}", sharpe=round(2.50 - i * 0.0005, 4), fitness=1.10)
                for i in range(1000, 1050)
            ]
            return Resp({"count": 50, "results": items})

    ro = exp.ReadOnlyBrainSession(client=SimpleNamespace(session=FakeSession(), is_authenticated=True, authenticate=lambda: True))
    recs, counts = exp.fetch_all_api_alphas(
        ro,
        query_specs=(("TEST_CAP", {"status": "UNSUBMITTED", "order": "-is.sharpe", "is.sharpe>": 1.4999}),),
        page_size=100,
    )
    unique_ids = {r["alpha_id"] for r in recs}
    assert counts["TEST_CAP"] == 1050
    assert len(unique_ids) == 1050
    assert any("is.sharpe<" in p for p in seen_params)
