from __future__ import annotations

import json
import sqlite3
from pathlib import Path


def test_p358_gold_progress_line_no_false_unsynced() -> None:
    from worldquant_brain.account_telemetry import format_account_progress_line

    line_synced = format_account_progress_line(
        {
            "ok": True,
            "live_fetched": True,
            "level": "GOLD",
            "rank": None,
            "pyramid_filled": 15,
            "pyramid_total": 211,
            "osmosis_regions": 10,
            "next_goal": {"next_target": "Expert", "gaps": ["Alpha差16支"]},
        },
        submitted_count=24,
        today_count=0,
        daily_cap=2,
    )
    assert "GOLD 未同步" not in line_synced
    assert "帳號進度：GOLD｜Pyramid 15/211" in line_synced

    line_ranked = format_account_progress_line(
        {"ok": True, "level": "GOLD", "rank": 42, "pyramid_filled": 15, "pyramid_total": 211},
        submitted_count=24,
    )
    assert "GOLD #42｜" in line_ranked

    line_unsynced = format_account_progress_line(
        {"ok": False, "live_fetched": False, "level": "GOLD", "rank": None, "pyramid_filled": 0, "pyramid_total": 0},
        submitted_count=0,
    )
    assert "GOLD 未同步｜" in line_unsynced


def test_p358_nearmiss_pending_prioritized_ahead_of_failed_corr(tmp_path: Path) -> None:
    from worldquant_brain.alpha_factory_v2 import AlphaFactoryV2

    db_path = tmp_path / "vault.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE brain_candidate_pool ("
        "alpha_id TEXT PRIMARY KEY, expression TEXT, sharpe REAL, fitness REAL, "
        "status TEXT, region TEXT, settings_json TEXT, dataset_id TEXT)"
    )
    for i in range(20):
        conn.execute(
            "INSERT INTO brain_candidate_pool VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                f"fc_{i}",
                f"rank(ts_delta(close, {i + 5}))",
                2.20,
                1.50,
                "FAILED_CORR",
                "USA",
                json.dumps({"region": "USA", "neutralization": "SUBINDUSTRY"}),
                "pv1",
            ),
        )
    conn.execute(
        "INSERT INTO brain_candidate_pool VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "nm_usa_156",
            "rank(ts_zscore(operating_income / assets, 63))",
            1.56,
            1.38,
            "PENDING",
            "USA",
            json.dumps({"region": "USA", "neutralization": "SUBINDUSTRY"}),
            "fundamental6",
        ),
    )
    conn.commit()

    eng = AlphaFactoryV2.__new__(AlphaFactoryV2)
    eng.db_path = db_path
    eng._quarantined_fields = set()
    eng._strong_fields_by_region = {}
    eng.metrics = {"healer_enqueued": 0}
    enqueued: list[dict] = []

    class _DummyCorr:
        def should_block_candidate(self, *a, **k):
            return False, ""

    def _fake_enqueue(_conn, **kw):
        enqueued.append(kw)
        return True

    eng._corr_immune = _DummyCorr()
    eng._enqueue_item = _fake_enqueue

    seeded = eng._seed_corr_and_near_miss_rescues(conn, max_seed=4)
    conn.close()
    assert seeded >= 2
    archs = [x["archetype"] for x in enqueued]
    src_ids = [x["source_alpha_id"] for x in enqueued]
    assert "nm_usa_156" in src_ids
    assert "DB_NEARMISS_SHARPE_BOOST" in archs
