from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path

from scripts.archive_and_prune_ai_tuned_pool import _candidate_hash, archive_and_prune_pool


def test_p407_archive_stale_and_prune_active_batches(tmp_path: Path) -> None:
    pool = tmp_path / "ai_tuned_alphas"
    pool.mkdir(exist_ok=True)
    dp = tmp_path / "data_persistence"
    dp.mkdir(exist_ok=True)

    fb = {
        "recent_failures": [
            {
                "region": "USA",
                "status": "FAILED_CORR",
                "failed_codes": ["PROD_CORRELATION"],
                "expression": "rank(ts_backfill(bad_corr_field_xyz, 20))",
            },
            {
                "region": "USA",
                "status": "FAILED_CORR",
                "failed_codes": ["PROD_CORRELATION"],
                "expression": "zscore(bad_corr_field_xyz)",
            },
        ]
    }
    (dp / "failed_checks_feedback.json").write_text(json.dumps(fb), encoding="utf-8")

    db_p = dp / "alpha_vault.db"
    conn = sqlite3.connect(db_p)
    conn.execute("CREATE TABLE ai_tuned_ingest_history (candidate_hash TEXT PRIMARY KEY)")
    tested_hash = _candidate_hash("IND", "rank(good_tested_field_1)", 8, "SUBINDUSTRY", 0.08)
    conn.execute("INSERT INTO ai_tuned_ingest_history VALUES (?)", (tested_hash,))
    conn.commit()
    conn.close()

    old_ts = time.time() - 72 * 3600.0
    for idx in range(1, 5):
        p = pool / f"ai_tuned_batch_20261214_0{idx}00.json"
        p.write_text(
            json.dumps({"candidates": [{"expression": f"rank(old_field_{idx})", "settings": {"region": "IND"}}]}),
            encoding="utf-8",
        )
        os.utime(p, (old_ts, old_ts))

    fresh_untested = pool / "ai_tuned_batch_20261218_0055.json"
    fresh_untested.write_text(
        json.dumps(
            {
                "candidates": [
                    {
                        "expression": "rank(ebitda / cap)",
                        "settings": {"region": "AMR", "decay": 6, "neutralization": "COUNTRY", "truncation": 0.06},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    newest = {
        "batch_id": "newest_batch",
        "candidates": [
            {"expression": "rank(good_ind_field_alpha)", "settings": {"region": "IND", "decay": 8, "neutralization": "SUBINDUSTRY", "truncation": 0.08}},
            {"expression": "rank(good_ind_field_alpha)", "settings": {"region": "IND", "decay": 8, "neutralization": "SUBINDUSTRY", "truncation": 0.08}},
            {"expression": "rank(good_tested_field_1)", "settings": {"region": "IND", "decay": 8, "neutralization": "SUBINDUSTRY", "truncation": 0.08}},
            {"expression": "rank(locked_kor_field_1)", "settings": {"region": "KOR", "decay": 8, "neutralization": "SUBINDUSTRY", "truncation": 0.08}},
            {"expression": "rank(bad_corr_field_xyz)", "settings": {"region": "USA", "decay": 8, "neutralization": "SUBINDUSTRY", "truncation": 0.08}},
            {"expression": "ts_ir(good_field_unsafe, 20)", "settings": {"region": "USA", "decay": 8, "neutralization": "SUBINDUSTRY", "truncation": 0.08}},
        ],
    }
    newest_p = pool / "ai_tuned_batch_20261218_0103.json"
    newest_p.write_text(json.dumps(newest), encoding="utf-8")

    res = archive_and_prune_pool(
        tmp_path,
        keep_latest=2,
        max_untested_hours=48.0,
        dry_run=False,
        vault_db_path=db_p,
    )
    assert res["archived_stale_files"] == 4
    assert res["active_files_after"] == 2
    assert res["pruned_reasons"]["duplicate"] == 1
    assert res["pruned_reasons"]["already_tested"] == 1
    assert res["pruned_reasons"]["locked_region"] == 1
    assert res["pruned_reasons"]["corr_blacklist"] == 1
    assert res["pruned_reasons"]["unsafe_syntax"] == 1
    assert len(json.loads(newest_p.read_text(encoding="utf-8"))["candidates"]) == 1
    assert len(json.loads(fresh_untested.read_text(encoding="utf-8"))["candidates"]) == 1
    assert (pool / "_archive" / "20261214").exists()

    res2 = archive_and_prune_pool(
        tmp_path,
        keep_latest=2,
        max_untested_hours=48.0,
        dry_run=False,
        vault_db_path=db_p,
    )
    assert res2["archived_stale_files"] == 0
    assert res2["candidates_after"] == res["candidates_after"]
