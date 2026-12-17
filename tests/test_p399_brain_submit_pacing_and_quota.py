from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from worldquant_brain.brain_client import BrainClient


def test_daily_submission_count_excludes_power_pool_pure_and_superalpha(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "quota_test.db"
    client = BrainClient(email="", password="")
    client._quota_db_override = str(db_path)
    day = "2026-12-17"
    now_iso = datetime.now(timezone.utc).isoformat()
    client._record_daily_submission("REG_1", day_str=day, submission_type="REGULAR", region="USA", delay=1, pyramid_category="pv")
    client._record_daily_submission("CMB_1", day_str=day, submission_type="POWER_POOL_COMBINED", region="IND", delay=1, pyramid_category="fundamental")
    client._record_daily_submission("PURE_1", day_str=day, submission_type="POWER_POOL_PURE", region="EUR", delay=1, pyramid_category="analyst")
    client._record_daily_submission("SUP_1", day_str=day, submission_type="SUPERALPHA", region="USA", delay=1, pyramid_category="pv")
    assert client.get_daily_submission_count(day) == 2


def test_flush_unlocks_four_per_day_and_spaces_submits(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "spacing_test.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE brain_candidate_pool (alpha_id TEXT PRIMARY KEY, expression TEXT NOT NULL, sharpe REAL NOT NULL, fitness REAL NOT NULL, turnover REAL NOT NULL, margin REAL NOT NULL, score REAL NOT NULL, candidate_date TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'PENDING', created_at TEXT NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE brain_daily_submissions (alpha_id TEXT PRIMARY KEY, submitted_date TEXT NOT NULL, created_at TEXT NOT NULL, submission_type TEXT, region TEXT, delay INTEGER, pyramid_category TEXT, universe TEXT)"
        )
        conn.execute(
            "CREATE TABLE qualified_alpha_archive (alpha_id TEXT PRIMARY KEY, expression TEXT NOT NULL, sharpe REAL, fitness REAL, turnover REAL, margin REAL, submit_status TEXT, source TEXT, settings_json TEXT, sub_universe_sharpe REAL, archived_at TEXT, updated_at TEXT)"
        )
        old_iso = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()
        conn.execute(
            "INSERT INTO brain_daily_submissions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("DONE_0", "2026-12-17", old_iso, "POWER_POOL_COMBINED", "GBR", 1, "pv", "TOP700"),
        )
        for idx, (aid, reg) in enumerate((("ELITE_1", "IND"), ("ELITE_2", "EUR"), ("ELITE_3", "JPN"))):
            sett = json.dumps({"region": reg, "delay": 1, "universe": "TOP1200"})
            conn.execute(
                "INSERT INTO brain_candidate_pool VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (aid, f"rank(ts_zscore(close / vwap, {10 + idx}))", 2.4 - idx * 0.1, 1.7, 0.18, 0.002, 85.0 - idx, "2026-12-17", "PENDING", old_iso),
            )
            conn.execute(
                "INSERT INTO qualified_alpha_archive VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (aid, f"rank(ts_zscore(close / vwap, {10 + idx}))", 2.4 - idx * 0.1, 1.7, 0.18, 0.002, "PENDING", "MINER", sett, 1.3, old_iso, old_iso),
            )
        conn.commit()

    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "true")
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.setenv("BRAIN_SUBMIT_ORDER", "best_first")
    monkeypatch.setenv("BRAIN_MAX_DAILY_SUBMISSIONS", "4")
    monkeypatch.setenv("BRAIN_ROLLOUT_DAILY_CAP", "4")
    monkeypatch.setenv("BRAIN_SLOT2_MIN_BUFFER", "0")
    monkeypatch.setenv("BRAIN_ELITE_DAILY_MAX", "4")
    monkeypatch.setenv("BRAIN_MIN_SUBMIT_INTERVAL_SEC", "180")

    client = BrainClient(email="", password="")
    client._quota_db_override = str(db_path)
    calls: list[str] = []

    def _fake_submit(aid: str, **kwargs):
        calls.append(aid)
        client._record_daily_submission(aid, day_str="2026-12-17", submission_type="REGULAR", region="IND", delay=1, pyramid_category="pv")
        return {"success": True, "status": "SUBMITTED", "alpha_id": aid, "region": "IND", "delay": 1}

    client.submit_alpha = _fake_submit

    first = client.flush_daily_candidates(day_str="2026-12-17", max_daily_submissions=4)
    assert len(first) == 1
    assert calls == ["ELITE_1"]

    second = client.flush_daily_candidates(day_str="2026-12-17", max_daily_submissions=4)
    assert second == []
    assert client._last_flush_debug.get("stage") == "SUBMIT_PACING_COOLDOWN"


def test_funnel_indexes_and_near_miss_robust_and_spike_rescue(tmp_path: Path) -> None:
    from worldquant_brain.near_miss_rescuer import build_near_miss_rescue_mutations
    from worldquant_brain.two_stage_funnel import TwoStageAlphaFunnel

    db_path = tmp_path / "funnel_idx.db"
    TwoStageAlphaFunnel(db_path=str(db_path))
    with sqlite3.connect(db_path) as conn:
        idxs = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='funnel_reference_db'").fetchall()}
    assert "idx_funnel_ref_alpha_id" in idxs
    assert "idx_funnel_ref_updated_at" in idxs

    spike_muts = build_near_miss_rescue_mutations(
        "group_neutralize(sigmoid(ts_zscore(close, 60)), subindustry)",
        sharpe=3.5,
        fitness=4.0,
        turnover=1.0,
        fail_reason="TURNOVER_OUT_OF_RANGE(1.000);FAILED_CHECKS(HIGH_TURNOVER,CONCENTRATED_WEIGHT)",
        region="USA",
    )
    assert any(m["strategy"] == "tvr_spike_rank_decay12" for m in spike_muts)

    robust_muts = build_near_miss_rescue_mutations(
        "group_zscore(ts_av_diff(capex, 63), subindustry)",
        sharpe=2.09,
        fitness=2.23,
        turnover=0.12,
        fail_reason="FAILED_CHECKS(LOW_ROBUST_UNIVERSE_SHARPE)",
        region="IND",
    )
    assert any(m["strategy"] == "check_robust_winsor_rank" for m in robust_muts)

    corr_muts = build_near_miss_rescue_mutations(
        "group_rank(close / vwap, subindustry)",
        sharpe=2.40,
        fitness=1.80,
        turnover=0.18,
        fail_reason="PROD_CORRELATION=0.82",
        region="USA",
    )
    assert all(m["strategy"] != "vol_regime_gate" for m in corr_muts)


def test_sync_corr_pnl_caches_backfills_active_alphas_from_api(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "sync_active.db"
    client = BrainClient(email="a@b.com", password="x")
    client._quota_db_override = str(db_path)
    client.authenticated = True

    class _FakeResp:
        def __init__(self, code: int, body: dict) -> None:
            self.status_code = code
            self._body = body

        def json(self) -> dict:
            return self._body

    class _FakeSess:
        def get(self, url: str, params=None, timeout=None):
            if url.endswith("/users/self/alphas"):
                return _FakeResp(
                    200,
                    {
                        "results": [
                            {
                                "id": "ACT_IND_1",
                                "settings": {"region": "IND", "delay": 1},
                                "tags": ["PowerPoolSelected"],
                            }
                        ]
                    },
                )
            return _FakeResp(404, {})

    client.session = _FakeSess()
    pnl_series = [float(i) * 100.0 for i in range(40)]
    monkeypatch.setattr(client, "fetch_alpha_pnl", lambda aid: pnl_series if aid == "ACT_IND_1" else [])
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)

    res = client.sync_corr_pnl_caches(max_active_fetch=20, max_failed_fetch=0)
    assert res["active_cached"] == 1
    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT region, is_power_pool FROM active_alpha_pnl_cache WHERE alpha_id='ACT_IND_1'").fetchone()
    assert row == ("IND", 1)


def test_one_per_day_submit_cap_and_8x10_aimd_hooks(monkeypatch) -> None:
    from worldquant_brain.pre_submission_gate import resolve_effective_daily_submission_cap

    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.setenv("BRAIN_MAX_DAILY_SUBMISSIONS", "1")
    monkeypatch.setenv("BRAIN_ROLLOUT_DAILY_CAP", "1")
    assert resolve_effective_daily_submission_cap() == 1

    miner_src = (Path(__file__).resolve().parents[1] / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
    assert "BRAIN_AIMD_INIT_CAP" in miner_src
    assert "_ai_pad_cap = max(_ai_pad_cap, _ai_batch_cap)" in miner_src


def test_full_10_cancelled_multi_sim_splits_into_halves(monkeypatch) -> None:
    from worldquant_brain.multi_sim_client import is_non_numeric_metadata_field, simulate_multi_alpha

    assert is_non_numeric_metadata_field("top_300_equity_513_grouping_2_clusters") is True
    assert is_non_numeric_metadata_field("in_universe") is True

    monkeypatch.setenv("BRAIN_FORCE_MULTI_SIM", "true")
    monkeypatch.setenv("BRAIN_MULTI_SIM_DISABLE", "false")

    class _FakeResp:
        def __init__(self, status_code: int, body: dict, headers: dict | None = None) -> None:
            self.status_code = status_code
            self._body = body
            self.headers = headers or {}
            self.content = json.dumps(body).encode("utf-8") if body is not None else b""
            self.text = self.content.decode("utf-8", errors="ignore")

        def json(self) -> dict:
            return self._body

    class _StubSess:
        def __init__(self) -> None:
            import threading

            self.post_lengths: list[int] = []
            self._counter = 0
            self._lock = threading.Lock()

        def request(self, method: str, url: str, json: object = None, params: object = None, timeout: float = 30.0):
            if str(method).upper() == "POST":
                return self.post(url, json=json, timeout=timeout)
            return self.get(url, timeout=timeout)

        def post(self, url: str, json: object = None, timeout: float = 30.0):
            if isinstance(json, list):
                with self._lock:
                    self.post_lengths.append(len(json))
                    self._counter += 1
                    pid = f"P_{self._counter}_{len(json)}"
                return _FakeResp(201, {"id": pid}, {"Location": f"https://api.worldquantbrain.com/simulations/{pid}"})
            return _FakeResp(404, {})

        def get(self, url: str, timeout: float = 30.0):
            if "/simulations/P_1_10" in url:
                return _FakeResp(
                    200,
                    {"status": "COMPLETE", "children": [f"C1_{i}" for i in range(10)]},
                )
            if "/simulations/C1_" in url:
                return _FakeResp(200, {"status": "CANCELLED", "message": "Child simulation CANCELLED"})
            if "/simulations/P_2_5" in url or "/simulations/P_3_5" in url:
                tag = "A" if "/simulations/P_2_5" in url else "B"
                return _FakeResp(
                    200,
                    {"status": "COMPLETE", "children": [f"C_{tag}_{i}" for i in range(5)]},
                )
            if "/simulations/C_A_" in url or "/simulations/C_B_" in url:
                cid = url.rsplit("/", 1)[-1]
                return _FakeResp(200, {"status": "COMPLETE", "alpha": f"AL_{cid}"})
            if "/alphas/AL_" in url:
                aid = url.rsplit("/", 1)[-1]
                return _FakeResp(
                    200,
                    {
                        "id": aid,
                        "is": {"sharpe": 1.65, "fitness": 1.15, "turnover": 0.25, "margin": 0.002, "checks": []},
                    },
                )
            return _FakeResp(404, {})

    class _StubClient:
        BASE_URL = "https://api.worldquantbrain.com"
        offline_mode = False
        is_authenticated = True
        authenticated = True

        def __init__(self) -> None:
            self.session = _StubSess()

        def authenticate(self) -> bool:
            return True

        def verify_session_authenticated(self) -> bool:
            return True

    client = _StubClient()

    items = [
        {"expression": f"rank(ts_delta(close, {i + 5}))", "settings": {"region": "USA", "universe": "TOP3000"}}
        for i in range(10)
    ]
    out = simulate_multi_alpha(client, items, max_wait_seconds=10.0, poll_interval=0.0, fallback_item_delay=0.0)
    assert client.session.post_lengths == [10, 5, 5]
    assert len(out) == 10
    assert all(r["success"] is True for r in out)


def test_fe21_blocks_universe_and_grouping_fields_and_factory_skips_univ1(tmp_path: Path) -> None:
    from worldquant_brain.alpha_factory_v2 import AlphaFactoryV2, is_usable_numeric_field
    from worldquant_brain.fastexpr_linter import lint_fastexpr

    res_corr = lint_fastexpr("ts_corr(close, top500, 20)", settings={"region": "USA"})
    assert res_corr["ok"] is False
    assert "FE21" in res_corr["rules_triggered"]

    res_grp = lint_fastexpr("rank(top_300_equity_513_grouping_2_clusters)", settings={"region": "GLB"})
    assert res_grp["ok"] is False
    assert "FE21" in res_grp["rules_triggered"]

    assert is_usable_numeric_field("top_300_equity_513_grouping_2_clusters") is False
    assert is_usable_numeric_field("in_universe") is False
    assert is_usable_numeric_field("anl10_est_eps") is True

    fac = AlphaFactoryV2(tmp_path / "vault.db")
    batch = fac._build_stage1_discovery_batch(
        region="GLB",
        datasets_fields={
            "univ1": ["close", "in_universe", "top_300_equity_513_grouping_2_clusters"],
            "analyst10_x_univ1": ["top_300_equity_513_grouping_2_clusters"],
        },
        batch_size=4,
    )
    assert batch == []


def test_line_today_brain_submissions_uses_resolved_daily_cap(tmp_path: Path, monkeypatch) -> None:
    from notifications.line_bot_handler import _load_today_brain_submissions

    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.setenv("BRAIN_MAX_DAILY_SUBMISSIONS", "1")
    monkeypatch.setenv("BRAIN_ROLLOUT_DAILY_CAP", "1")
    res = _load_today_brain_submissions(tmp_path, state_dir=tmp_path)
    assert res["daily_cap"] == 1



