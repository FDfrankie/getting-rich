import json
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from worldquant_brain.ai_tuned_pool_loader import load_ai_tuned_pool_batch
from worldquant_brain.alpha_factory_v2 import AlphaFactoryV2
from worldquant_brain.multi_sim_client import simulate_multi_alpha
from worldquant_brain.throughput_and_prescreen import DailySimBudgetPacer


def test_pacer_high_throughput_defaults() -> None:
    pacer = DailySimBudgetPacer()
    assert pacer.target_rate_24h >= 28800
    assert pacer.active_daily_cap >= 18000
    dec = pacer.evaluate(est_date="2026-12-16", daily_sims_done=1200)
    assert dec["allow_stage1"] is True
    assert dec["sleep_sec"] == 0.0


def test_miner_service_uncapped_multisim_and_fair_turn_contract() -> None:
    src = Path("worldquant_brain/miner_service.py").read_text(encoding="utf-8")
    assert "min(eff_workers, _aimd[\"cap\"], _max_ms_cap)" in src
    assert "min(eff_workers, int(_aimd.get(\"cap\", eff_workers)), _max_ms_cap)" in src
    assert "min(eff_workers, _aimd[\"cap\"], 3)" not in src
    assert "in_flight_modes" in src
    assert "_drive_sync_state" in src
    assert "\"dispatched_batches\"" in src


def test_multi_sim_split_rescue_runs_halves_concurrently() -> None:
    class _FakeResp:
        def __init__(self, code: int, body: dict, headers: dict | None = None) -> None:
            self.status_code = code
            self._body = body
            self.headers = headers or {}
            self.content = json.dumps(body).encode("utf-8")
            self.text = json.dumps(body)

        def json(self) -> dict:
            return dict(self._body)

    import threading as _th
    overlap_event = _th.Event()
    in_flight_lock = _th.Lock()
    in_flight_box = [0]
    max_in_flight = [0]

    class _FakeSession:
        def __init__(self) -> None:
            self.seq = 0

        def request(self, method: str, url: str, json=None, params=None, timeout=30.0):
            if method == "POST" and url.endswith("/simulations"):
                with in_flight_lock:
                    self.seq += 1
                    cur_seq = self.seq
                if isinstance(json, list) and len(json) >= 4:
                    return _FakeResp(201, {}, {"Location": "https://api.worldquantbrain.com/simulations/parent_fail"})
                with in_flight_lock:
                    in_flight_box[0] += 1
                    if in_flight_box[0] > max_in_flight[0]:
                        max_in_flight[0] = in_flight_box[0]
                    if in_flight_box[0] >= 2:
                        overlap_event.set()
                try:
                    overlap_event.wait(timeout=0.30)
                finally:
                    with in_flight_lock:
                        in_flight_box[0] -= 1
                n = len(json) if isinstance(json, list) else 1
                loc_id = f"split_{cur_seq}_{n}"
                return _FakeResp(201, {}, {"Location": f"https://api.worldquantbrain.com/simulations/{loc_id}"})
            if url.endswith("/parent_fail"):
                return _FakeResp(200, {"status": "ERROR", "message": "batch failed"})
            if "/simulations/split_" in url:
                n = int(url.rsplit("_", 1)[-1])
                return _FakeResp(200, {"status": "COMPLETE", "children": [f"child_{i}" for i in range(n)]})
            if "/simulations/child_" in url:
                idx = url.rsplit("_", 1)[-1]
                return _FakeResp(200, {"status": "COMPLETE", "alpha": f"A_{idx}"})
            if "/alphas/" in url:
                return _FakeResp(200, {"is": {"sharpe": 1.6, "fitness": 1.1, "turnover": 0.25, "margin": 0.002, "checks": [{"name": "SUB_UNIVERSE", "result": "PASS"}]}})
            return _FakeResp(404, {})

    class _FakeClient:
        BASE_URL = "https://api.worldquantbrain.com"
        offline_mode = False
        authenticated = True
        timeout = 10.0

        def __init__(self) -> None:
            self.session = _FakeSession()

        def is_authenticated(self) -> bool:
            return True

    items = [
        {"expression": f"rank(ts_delta(close, {i + 2}))", "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "simulationMode": "QUICK"}}
        for i in range(4)
    ]
    with patch.dict(
        os.environ,
        {
            "BRAIN_CONSULTANT_MODE": "true",
            "BRAIN_FORCE_MULTI_SIM": "true",
            "BRAIN_MAX_CONCURRENT_SIMS": "8",
        },
    ), patch("worldquant_brain.multi_sim_client.api_min_spacing_seconds", return_value=0.0):
        res = simulate_multi_alpha(_FakeClient(), items, poll_interval=0.05, fallback_item_delay=0.0)
    assert len(res) == 4
    assert all(r.get("success") is True for r in res)
    assert max_in_flight[0] >= 2


def test_ai_tuned_loader_blocks_quarantined_fields_and_bloated_expr(tmp_path: Path) -> None:
    db_path = tmp_path / "vault.db"
    pool_dir = tmp_path / "pool"
    pool_dir.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute(
            "CREATE TABLE afv2_quarantine (quarantine_key TEXT PRIMARY KEY, fail_count INTEGER, reason TEXT, quarantined_at TEXT)"
        )
        conn.execute(
            "INSERT INTO afv2_quarantine VALUES ('fld:CHN:anl10_bpspast_det_estvalue_6397', 1, 'UNKNOWN_VAR', '2026-12-16T00:00:00Z')"
        )
        conn.commit()

    heavy_expr = "+".join([f"rank(ts_delta(close, {i + 1}))" for i in range(16)])
    payload = {
        "batch_id": "20261216_0100",
        "candidates": [
            {
                "expression": "group_rank(anl10_bpspast_det_estvalue_6397, subindustry)",
                "settings": {"region": "CHN", "universe": "TOP2000U", "delay": 1, "neutralization": "SECTOR"},
                "priority": 100,
            },
            {
                "expression": heavy_expr,
                "settings": {"region": "GLB", "universe": "TOP3000", "delay": 1, "neutralization": "COUNTRY"},
                "priority": 99,
            },
            {
                "expression": "group_rank(ts_zscore(close / open, 10), subindustry)",
                "settings": {"region": "JPN", "universe": "TOP1600", "delay": 1, "neutralization": "SUBINDUSTRY"},
                "priority": 90,
            },
        ],
    }
    (pool_dir / "ai_tuned_batch_20261216_0100.json").write_text(json.dumps(payload), encoding="utf-8")
    picked = load_ai_tuned_pool_batch(db_path, limit=10, pool_dir=pool_dir)
    assert len(picked) == 1
    assert picked[0]["settings"]["region"] == "JPN"
    assert "close / open" in picked[0]["expression"]


def test_afv2_queue_skips_and_marks_inactive_amr_rows(tmp_path: Path) -> None:
    db_path = tmp_path / "vault.db"
    afv2 = AlphaFactoryV2(db_path, batch_size=5)
    with closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute(
            "INSERT INTO afv2_queue (sim_hash, queue_type, region, universe, delay, sim_mode, priority, dataset_id, archetype, expression, settings_json, status, created_at) "
            "VALUES ('h_amr', 'FULL_PROMOTE', 'AMR', 'TOP600', 1, 'FULL', 200.0, 'pv1', 'TEST', 'rank(close/open)', ?, 'PENDING', '2026-12-16T00:00:00Z')",
            (json.dumps({"region": "AMR", "universe": "TOP600", "delay": 1, "neutralization": "COUNTRY", "decay": 4, "nanHandling": "ON", "simulationMode": "FULL"}),),
        )
        conn.execute(
            "INSERT INTO afv2_queue (sim_hash, queue_type, region, universe, delay, sim_mode, priority, dataset_id, archetype, expression, settings_json, status, created_at) "
            "VALUES ('h_jpn', 'STAGE2_EXPLOIT', 'JPN', 'TOP1600', 1, 'QUICK', 100.0, 'pv1', 'TEST', 'rank(-ts_delta(close, 5))', ?, 'PENDING', '2026-12-16T00:00:00Z')",
            (json.dumps({"region": "JPN", "universe": "TOP1600", "delay": 1, "neutralization": "SUBINDUSTRY", "decay": 4, "nanHandling": "ON", "simulationMode": "QUICK"}),),
        )
        conn.commit()
    popped = afv2._pop_homogeneous_queue_batch(("FULL_PROMOTE", "STAGE2_EXPLOIT"), batch_size=5)
    assert len(popped) == 1
    assert popped[0]["settings"]["region"] == "AMR"
    with closing(sqlite3.connect(str(db_path))) as conn:
        row = conn.execute("SELECT status FROM afv2_queue WHERE sim_hash='h_amr'").fetchone()
        assert row is not None and row[0] != "SKIPPED_LOCKED"
