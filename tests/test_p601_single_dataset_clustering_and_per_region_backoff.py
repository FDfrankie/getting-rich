from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from worldquant_brain import ai_tuned_triage_index as ti
from worldquant_brain import underutilized_free_track as uft


def _create_triage_db(db_path: Path, rows: list[tuple]) -> None:
    with closing(sqlite3.connect(str(db_path))) as conn:
        conn.execute(
            """
            CREATE TABLE ai_tuned_triage (
                candidate_hash TEXT PRIMARY KEY,
                tier TEXT NOT NULL,
                reason TEXT NOT NULL,
                region TEXT NOT NULL,
                delay INTEGER NOT NULL,
                dataset_id TEXT NOT NULL,
                ev_score REAL NOT NULL,
                corr_risk REAL NOT NULL,
                pass_prob REAL NOT NULL,
                batch_file TEXT NOT NULL,
                indexed_at_utc TEXT NOT NULL,
                canon_norm TEXT,
                expression TEXT,
                last_eval_at_utc TEXT
            )
            """
        )
        conn.execute("CREATE TABLE triage_meta (key TEXT PRIMARY KEY, value TEXT)")
        conn.execute("INSERT INTO triage_meta VALUES ('indexed_at_utc', '2099-01-01T00:00:00+00:00')")
        conn.executemany("INSERT INTO ai_tuned_triage VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
        conn.commit()


def test_p601_infer_expr_dataset_cluster():
    assert ti._infer_expr_dataset_cluster("rank(close)", "fundamental5") == "fundamental5"
    assert ti._infer_expr_dataset_cluster("group_rank(ts_rank(fnd6_ebitda, 20), subindustry)", "ai_tuned_pool") == "fnd6"
    assert ti._infer_expr_dataset_cluster("rank(ts_delta(mdl175_score, 5))", "ai_tuned_pool") == "mdl175"
    assert ti._infer_expr_dataset_cluster("winsorize(zscore(ts_rank(close / vwap, 10)), std=3.0)", "ai_tuned_pool") == "pv1_core"
    assert ti._infer_expr_dataset_cluster("group_rank(vec_avg(analyst_rev_est), industry)", "ai_tuned_pool") == "analyst"


def test_p601_turbo_picks_single_dataset_cluster_and_skips_glb_oom(tmp_path: Path):
    idx_db = tmp_path / "triage.sqlite"
    rows = []
    for i in range(5):
        expr = f"group_rank(ts_rank(anl4_eps_{i}, {10 + i}), subindustry)"
        rows.append((
            f"anl_{i}", "A", "A:BLUE", "USA", 1, "ai_tuned_pool",
            0.99 - i * 0.01, 0.15, 0.55, "b.json", "2099-01-01T00:00:00+00:00",
            expr.replace(" ", ""), expr, None,
        ))
    for i in range(12):
        expr = f"group_rank(ts_rank(fnd6_cf_{i}, {20 + i}), subindustry)"
        rows.append((
            f"fnd_{i}", "A", "A:BLUE", "USA", 1, "ai_tuned_pool",
            0.80 - i * 0.01, 0.15, 0.50, "b.json", "2099-01-01T00:00:00+00:00",
            expr.replace(" ", ""), expr, None,
        ))
    _create_triage_db(idx_db, rows)
    ti._TURBO_RR_STATE["idx"] = 0
    picked = ti.pop_triage_turbo_candidates(idx_db, set(), limit=10)
    assert len(picked) == 10
    assert {p["dataset_id"] for p in picked} == {"fnd6"}

    glb_db = tmp_path / "triage_glb.sqlite"
    glb_rows = []
    for i in range(6):
        bad_expr = f"group_rank(vec_avg(relation_strength_{i}), country)"
        glb_rows.append((
            f"g_bad_{i}", "A", "A:BLUE", "GLB", 1, "ai_tuned_pool",
            0.99, 0.1, 0.5, "b.json", "2099-01-01T00:00:00+00:00",
            bad_expr.replace(" ", ""), bad_expr, None,
        ))
    for i in range(6):
        ok_expr = f"group_rank(ts_rank(fnd6_assets_{i}, {10 + i}), country)"
        glb_rows.append((
            f"g_ok_{i}", "A", "A:BLUE", "GLB", 1, "fnd6",
            0.70 - i * 0.01, 0.1, 0.5, "b.json", "2099-01-01T00:00:00+00:00",
            ok_expr.replace(" ", ""), ok_expr, None,
        ))
    _create_triage_db(glb_db, glb_rows)
    picked_glb = ti.pop_triage_turbo_candidates(
        glb_db, set(), limit=10,
        exclude_regions=("USA", "EUR", "CHN", "IND", "ASI", "DEU", "JPN"),
    )
    assert len(picked_glb) == 5
    assert all("relation_strength_" not in p["expression"] for p in picked_glb)
    assert all(p["dataset_id"] == "fnd6" for p in picked_glb)


def test_p601_underutilized_oom_bans_and_runtime_quarantine(tmp_path: Path):
    for pair in (
        ("GLB", "event_relation"),
        ("JPN", "pattern_scores"),
        ("IND", "pv106"),
        ("EUR", "multifactor_return_pred"),
    ):
        assert pair in uft._BANNED_FREE_REGION_DATASETS

    assert uft._ONE_SLOT_PRIORITY_TARGETS.count(("USA", 0)) == 1
    assert uft._ONE_SLOT_PRIORITY_TARGETS.count(("EUR", 1)) >= 3
    assert ("GLB", 1) in uft._ONE_SLOT_PRIORITY_TARGETS
    assert ("JPN", 1) in uft._ONE_SLOT_PRIORITY_TARGETS

    cat_path = tmp_path / "cat.json"
    cat_path.write_text(
        json.dumps({
            "by_region_delay": {
                "EUR_D1": ["mfrp_sig_1", "good_sig_1", "brt_sig_1"],
            },
            "by_region_dataset": {
                "EUR_D1": {
                    "multifactor_return_pred": [{"id": "mfrp_sig_1", "type": "MATRIX"}],
                    "good_ds": [{"id": "good_sig_1", "type": "MATRIX"}],
                    "bad_runtime_ds": [{"id": "brt_sig_1", "type": "MATRIX"}],
                }
            }
        }),
        encoding="utf-8",
    )
    prod = uft.UnderutilizedFreeTrackProducer(catalog_path=cat_path)
    prod.quarantine_dataset("EUR", 1, "bad_runtime_ds")
    batch = prod.next_batch(batch_size=5, preferred_region="EUR", preferred_delay=1)
    assert batch
    assert all(item["dataset_id"] == "good_ds" for item in batch)

    padded = prod.next_padding_items(
        region="EUR", delay=1, universe="TOP2500", needed=2,
    )
    assert padded
    assert all(item["dataset_id"] == "good_ds" for item in padded)


def test_p601_miner_service_per_region_timeout_backoff_and_quarantine_wired():
    src = (Path(__file__).resolve().parents[1] / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
    assert "_timeout_backoff_regions: set[str] = set()" in src
    assert "_timeout_backoff_regions.update(_batch_res_regs)" in src
    assert "_b0_pad_reg in _timeout_backoff_regions" in src
    assert "_pre_b0_reg in _timeout_backoff_regions" in src
    assert "_underutil_producer.quarantine_dataset" in src
