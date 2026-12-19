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
            {
                "parent_alpha_id": "BAD_LOCKED",
                "expression": "regression_neut(close, volume)",
                "settings": {"region": "ASI", "universe": "MINVOL1M", "decay": 4},
                "priority": 120,
            },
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

    b1 = load_ai_tuned_pool_batch(db_path, limit=10, pool_dir=pool_dir)
    assert len(b1) in (1, 2)
    assert all(x["settings"]["region"] == "ASI" for x in b1)
    assert all(x["settings"]["maxTrade"] == "ON" for x in b1)
    assert all(x["stage"] == "AI_TUNED_RESCUE" for x in b1)

    b2 = load_ai_tuned_pool_batch(db_path, limit=10, pool_dir=pool_dir)
    assert len(b2) in (1, 2)
    if len(b1) == 1:
        b3 = load_ai_tuned_pool_batch(db_path, limit=10, pool_dir=pool_dir)
        assert {b1[0]["settings"]["region"], b2[0]["settings"]["region"], b3[0]["settings"]["region"]} == {"ASI", "EUR"}
    else:
        assert b2[0]["settings"]["region"] == "EUR"
        assert b2[0]["settings"]["maxTrade"] == "OFF"
        assert b2[0]["settings"]["simulationMode"] == "FULL"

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

    sim_res = simulate_multi_alpha(SimpleNamespace(offline_mode=True), loaded)
    assert sim_res[0]["ai_tuned_hash"] == loaded[0]["ai_tuned_hash"]

    released = release_unsimulated_ai_tuned(db_path, [sim_res[0]["ai_tuned_hash"]])
    assert released == 1
    retried = load_ai_tuned_pool_batch(db_path, limit=10, pool_dir=pool_dir)
    assert len(retried) == 1
    assert retried[0]["ai_tuned_hash"] == loaded[0]["ai_tuned_hash"]


def test_full_batch_packing_and_region_rotation_over_orphan_high_prio(tmp_path: Path) -> None:
    pool_dir = tmp_path / "ai_tuned_alphas"
    pool_dir.mkdir()
    db_path = tmp_path / "alpha_vault.db"

    cands: list[dict] = [
        {
            "parent_alpha_id": "IND_ORPHAN_1",
            "expression": "group_rank(ts_zscore(close / vwap, 10), industry)",
            "settings": {"region": "IND", "universe": "TOP500", "decay": 4, "neutralization": "SUBINDUSTRY"},
            "priority": 100,
        },
        {
            "parent_alpha_id": "IND_ORPHAN_2",
            "expression": "winsorize(rank(ts_delta(close, 5)), std=3.0)",
            "settings": {"region": "IND", "universe": "TOP500", "decay": 4, "neutralization": "SUBINDUSTRY"},
            "priority": 100,
        },
    ]
    usa_exprs = [
        "winsorize(group_rank(ts_zscore(close / (vwap + 0.0001), 10), subindustry), std=3.0)",
        "winsorize(group_rank(ts_delta(high - low, 5) / (close + 0.0001), subindustry), std=3.0)",
        "winsorize(group_rank(ts_rank(volume / (adv20 + 1.0), 15), subindustry), std=3.0)",
        "winsorize(group_rank(ts_corr(returns, volume, 12), subindustry), std=3.0)",
        "winsorize(group_rank(ts_skewness(returns, 20), subindustry), std=3.0)",
        "winsorize(group_rank((open - close) / (cap + 1.0), subindustry), std=3.0)",
    ]
    for i, uexpr in enumerate(usa_exprs):
        cands.append(
            {
                "parent_alpha_id": f"USA_A_{i}",
                "expression": uexpr,
                "settings": {"region": "USA", "universe": "TOP3000", "decay": 4, "neutralization": "SUBINDUSTRY"},
                "priority": 90,
            }
        )
    gbr_exprs = [
        "hump(group_neutralize(ts_rank(volume / (adv20 + 1.0), 12), industry), hump=0.002)",
        "hump(group_neutralize(ts_zscore(close / (vwap + 0.0001), 14), industry), hump=0.002)",
        "hump(group_neutralize(ts_delta(high / (low + 0.0001), 5), industry), hump=0.002)",
        "hump(group_neutralize(ts_corr(open, volume, 10), industry), hump=0.002)",
        "hump(group_neutralize(ts_std_dev(returns, 20) * sign(close - open), industry), hump=0.002)",
        "hump(group_neutralize(ts_mean(cap / (volume * close + 1.0), 10), industry), hump=0.002)",
    ]
    for i, gexpr in enumerate(gbr_exprs):
        cands.append(
            {
                "parent_alpha_id": f"GBR_B_{i}",
                "expression": gexpr,
                "settings": {"region": "GBR", "universe": "TOP700", "decay": 6, "neutralization": "INDUSTRY"},
                "priority": 88,
            }
        )
    _write_batch(pool_dir, "ai_tuned_batch_20261218_0050.json", cands)

    b1 = load_ai_tuned_pool_batch(db_path, limit=10, pool_dir=pool_dir)
    assert len(b1) == 6
    assert all(x["settings"]["region"] == "USA" for x in b1)

    b2 = load_ai_tuned_pool_batch(db_path, limit=10, pool_dir=pool_dir)
    assert len(b2) == 6
    assert all(x["settings"]["region"] == "GBR" for x in b2)

    b3 = load_ai_tuned_pool_batch(db_path, limit=10, pool_dir=pool_dir)
    assert len(b3) == 2
    assert all(x["settings"]["region"] == "IND" for x in b3)

