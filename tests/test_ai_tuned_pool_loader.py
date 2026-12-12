"""Behavioral tests for the 15-minute AI-tuned alpha drop-in pool bridge."""
from __future__ import annotations

import json
from pathlib import Path

from worldquant_brain.ai_tuned_pool_loader import (
    get_ai_tuned_pool_stats,
    load_ai_tuned_pool_batch,
)


def _write_batch(pool_dir: Path, name: str, candidates: list[dict]) -> Path:
    p = pool_dir / name
    p.write_text(
        json.dumps({"schema_version": 1, "batch_id": name, "candidates": candidates}, indent=2),
        encoding="utf-8",
    )
    return p


def test_homogeneous_batching_dedup_and_guardrails(tmp_path: Path) -> None:
    pool_dir = tmp_path / "ai_tuned_alphas"
    pool_dir.mkdir()
    db_path = tmp_path / "alpha_vault.db"

    _write_batch(
        pool_dir,
        "ai_tuned_batch_20261212_1915.json",
        [
            {
                "parent_alpha_id": "P0xdA0vM",
                "expression": "group_rank(ts_rank(close / cap, 5), industry)",
                "settings": {"region": "ASI", "universe": "MINVOL1M", "decay": 6, "neutralization": "COUNTRY", "maxTrade": "OFF", "simulationMode": "QUICK"},
                "priority": 100,
            },
            {
                "parent_alpha_id": "blJbQArK",
                "expression": "winsorize(rank(close / vwap), std=4)",
                "settings": {"region": "ASI", "universe": "MINVOL1M", "decay": 2, "neutralization": "CROWDING"},
                "priority": 98,
            },
            {
                "parent_alpha_id": "zqg369jR",
                "expression": "hump(ts_zscore(close / vwap, 20), hump=0.002)",
                "settings": {"region": "EUR", "universe": "TOP2500", "decay": 10, "neutralization": "SECTOR"},
                "priority": 95,
            },
            # Locked Expert+ operator must be rejected
            {
                "parent_alpha_id": "BAD_LOCKED",
                "expression": "regression_neut(close, volume)",
                "settings": {"region": "ASI", "universe": "MINVOL1M", "decay": 4},
                "priority": 120,
            },
            # Scientific notation must be rejected
            {
                "parent_alpha_id": "BAD_SCI",
                "expression": "close / (cap + 1e-6)",
                "settings": {"region": "ASI", "universe": "MINVOL1M", "decay": 4},
                "priority": 120,
            },
        ],
    )

    stats0 = get_ai_tuned_pool_stats(db_path, pool_dir=pool_dir)
    assert stats0["batch_files"] == 1
    assert stats0["total_valid"] == 3
    assert stats0["pending"] == 3

    # First pop: highest-priority region is ASI -> returns both ASI items homogeneously
    b1 = load_ai_tuned_pool_batch(db_path, limit=10, pool_dir=pool_dir)
    assert len(b1) == 2
    assert all(x["settings"]["region"] == "ASI" for x in b1)
    assert all(x["settings"]["maxTrade"] == "ON" for x in b1)
    assert all(x["settings"]["simulationMode"] == "FULL" for x in b1)
    assert all(x["stage"] == "AI_TUNED_RESCUE" for x in b1)

    # Second pop: ASI already ingested -> returns EUR item
    b2 = load_ai_tuned_pool_batch(db_path, limit=10, pool_dir=pool_dir)
    assert len(b2) == 1
    assert b2[0]["settings"]["region"] == "EUR"
    assert b2[0]["settings"]["maxTrade"] == "OFF"
    assert b2[0]["settings"]["simulationMode"] == "FULL"

    # Third pop: everything ingested -> returns empty list (no infinite loop)
    b3 = load_ai_tuned_pool_batch(db_path, limit=10, pool_dir=pool_dir)
    assert b3 == []

    stats1 = get_ai_tuned_pool_stats(db_path, pool_dir=pool_dir)
    assert stats1["dispatched"] == 3
    assert stats1["pending"] == 0


def test_malformed_json_does_not_crash_loader(tmp_path: Path) -> None:
    pool_dir = tmp_path / "ai_tuned_alphas"
    pool_dir.mkdir()
    db_path = tmp_path / "alpha_vault.db"
    (pool_dir / "ai_tuned_batch_20261212_1900.json").write_text("{broken json", encoding="utf-8")
    assert load_ai_tuned_pool_batch(db_path, limit=10, pool_dir=pool_dir) == []


def test_equal_priority_prefers_newest_batch_id_and_rescue_bypasses_skeleton_dedup(tmp_path: Path) -> None:
    from worldquant_brain.miner_service import dedup_and_filter_dispatch_batch

    pool_dir = tmp_path / "ai_tuned_alphas"
    pool_dir.mkdir()
    db_path = tmp_path / "alpha_vault.db"

    _write_batch(
        pool_dir,
        "ai_tuned_batch_20261212_1800.json",
        [
            {
                "parent_alpha_id": "OLD_ID",
                "expression": "rank(close / vwap)",
                "settings": {"region": "USA", "universe": "TOP3000", "decay": 4, "neutralization": "SUBINDUSTRY"},
                "priority": 100,
            }
        ],
    )
    _write_batch(
        pool_dir,
        "ai_tuned_batch_20261212_1915.json",
        [
            {
                "parent_alpha_id": "NEW_ID_A",
                "expression": "group_rank(ts_rank(close / cap, 5), industry)",
                "settings": {"region": "ASI", "universe": "MINVOL1M", "decay": 6, "neutralization": "COUNTRY"},
                "priority": 100,
            },
            {
                "parent_alpha_id": "NEW_ID_B",
                "expression": "group_rank(ts_rank(close / cap, 5), industry)",
                "settings": {"region": "ASI", "universe": "MINVOL1M", "decay": 6, "neutralization": "CROWDING"},
                "priority": 100,
            },
        ],
    )

    first = load_ai_tuned_pool_batch(db_path, limit=10, pool_dir=pool_dir)
    assert len(first) == 2
    assert all(item["ai_tuned_batch_id"] == "ai_tuned_batch_20261212_1915.json" for item in first)

    # AI_TUNED_RESCUE must bypass skeleton blocklist and keep distinct neutralization variants
    from worldquant_brain.canonical_ast import parse_fastexpr

    skel = parse_fastexpr(first[0]["expression"]).structural_expression
    blocked_skeleton = {("ASI", skel)}
    kept, dropped = dedup_and_filter_dispatch_batch(
        first,
        seen_exact_keys=set(),
        blocked_region_skeletons=blocked_skeleton,
    )
    assert dropped == 0
    assert len(kept) == 2


def test_chn_maxtrade_64op_cap_and_prune_old_batches(tmp_path: Path) -> None:
    import os
    from datetime import datetime, timedelta, timezone
    from worldquant_brain.ai_tuned_pool_loader import prune_dispatched_ai_tuned_batches

    pool_dir = tmp_path / "ai_tuned_alphas"
    pool_dir.mkdir()
    db_path = tmp_path / "alpha_vault.db"

    old_file = _write_batch(
        pool_dir,
        "ai_tuned_batch_20261201_0100.json",
        [
            {
                "parent_alpha_id": "CHN_1",
                "expression": "rank(close / vwap)",
                "settings": {"region": "CHN", "decay": 4, "maxTrade": "OFF"},
                "priority": 100,
            },
            {
                "parent_alpha_id": "TOO_LONG",
                "expression": " + ".join(["rank(close)"] * 35),
                "settings": {"region": "CHN", "decay": 4},
                "priority": 110,
            },
        ],
    )
    loaded = load_ai_tuned_pool_batch(db_path, limit=10, pool_dir=pool_dir)
    assert len(loaded) == 1
    assert loaded[0]["settings"]["region"] == "CHN"
    assert loaded[0]["settings"]["maxTrade"] == "ON"

    stale_ts = (datetime.now(timezone.utc) - timedelta(days=5)).timestamp()
    os.utime(old_file, (stale_ts, stale_ts))
    pruned = prune_dispatched_ai_tuned_batches(db_path, pool_dir=pool_dir, max_age_days=3)
    assert pruned == ["ai_tuned_batch_20261201_0100.json"]
    assert not old_file.exists()


def test_release_unsimulated_ai_tuned_and_multisim_metadata_carry(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from worldquant_brain.ai_tuned_pool_loader import release_unsimulated_ai_tuned
    from worldquant_brain.multi_sim_client import simulate_multi_alpha

    pool_dir = tmp_path / "ai_tuned_alphas"
    pool_dir.mkdir()
    db_path = tmp_path / "alpha_vault.db"

    _write_batch(
        pool_dir,
        "ai_tuned_batch_20261212_1930.json",
        [
            {
                "parent_alpha_id": "RETRY_ME",
                "expression": "rank(close / vwap)",
                "settings": {"region": "USA", "universe": "TOP3000", "decay": 4},
                "priority": 100,
            }
        ],
    )
    loaded = load_ai_tuned_pool_batch(db_path, limit=10, pool_dir=pool_dir)
    assert len(loaded) == 1
    assert load_ai_tuned_pool_batch(db_path, limit=10, pool_dir=pool_dir) == []

    # Offline simulation preserves ai_tuned_hash across result dict
    sim_res = simulate_multi_alpha(SimpleNamespace(offline_mode=True), loaded)
    assert sim_res[0]["ai_tuned_hash"] == loaded[0]["ai_tuned_hash"]

    # Releasing allows retry on the next dispatch cycle
    released = release_unsimulated_ai_tuned(db_path, [sim_res[0]["ai_tuned_hash"]])
    assert released == 1
    retried = load_ai_tuned_pool_batch(db_path, limit=10, pool_dir=pool_dir)
    assert len(retried) == 1
    assert retried[0]["ai_tuned_hash"] == loaded[0]["ai_tuned_hash"]
