from __future__ import annotations

from pathlib import Path

from worldquant_brain import ai_tuned_pool_loader as loader
from worldquant_brain.corr_immune import CorrImmuneTracker


def test_rescue_blocks_cosmetic_corr_clone_without_orth_or_novel_2x_neut(monkeypatch, tmp_path: Path) -> None:
    tracker = CorrImmuneTracker(db_path=tmp_path / "empty_brain.db")
    monkeypatch.setattr(tracker, "corr_counts_for", lambda region, expr: (1, 0, {"SUBINDUSTRY"}))

    blocked_cosmetic, reason_cosmetic = tracker.should_block_candidate(
        "USA",
        "rank(close / open)",
        is_rescue=True,
        neutralization="INDUSTRY",
    )
    assert blocked_cosmetic is True
    assert reason_cosmetic.startswith("RESCUE_COSMETIC_CORR_CLONE")

    blocked_orth, reason_orth = tracker.should_block_candidate(
        "USA",
        "vector_neut(rank(close / open), rank(returns))",
        is_rescue=True,
        neutralization="INDUSTRY",
    )
    assert blocked_orth is False
    assert reason_orth == "OK"

    blocked_novel, reason_novel = tracker.should_block_candidate(
        "USA",
        "rank(close / open)",
        is_rescue=True,
        neutralization="CROWDING",
    )
    assert blocked_novel is False
    assert reason_novel == "OK"


def test_apply_turnover_floor_if_raw_pv_raises_decay_only_when_unsmoothed_d1() -> None:
    raw_d1 = {"delay": 1, "decay": 0, "region": "USA"}
    loader._apply_turnover_floor_if_raw_pv("rank(close / open)", raw_d1, {"close", "open"})
    assert raw_d1["decay"] == 4

    smoothed_d1 = {"delay": 1, "decay": 0, "region": "USA"}
    loader._apply_turnover_floor_if_raw_pv("ts_decay_linear(rank(close / open), 5)", smoothed_d1, {"close", "open"})
    assert smoothed_d1["decay"] == 0

    non_pv_d1 = {"delay": 1, "decay": 0, "region": "USA"}
    loader._apply_turnover_floor_if_raw_pv("rank(fnd6_ebitda / assets)", non_pv_d1, {"fnd6_ebitda", "assets"})
    assert non_pv_d1["decay"] == 0

    raw_d0 = {"delay": 0, "decay": 0, "region": "USA"}
    loader._apply_turnover_floor_if_raw_pv("rank(close / open)", raw_d0, {"close", "open"})
    assert raw_d0["decay"] == 0


def test_compute_anti_crowding_score_prioritizes_orth_2x_neut_and_non_usa() -> None:
    high = loader._compute_anti_crowding_score(
        "vector_neut(rank(fnd6_ebitda / assets), rank(returns))",
        {"region": "EUR", "neutralization": "CROWDING"},
        True,
    )
    mid = loader._compute_anti_crowding_score(
        "ts_regression(rank(fnd6_ebitda), rank(returns), 20)",
        {"region": "USA", "neutralization": "FAST"},
        True,
    )
    low = loader._compute_anti_crowding_score(
        "rank(close / open)",
        {"region": "USA", "neutralization": "SUBINDUSTRY"},
        False,
    )
    assert high == 6
    assert mid == 3
    assert low == 0
    assert high > mid > low


def test_large_batch_cursor_loop_is_deduplicated_and_sort_prefers_anti_crowding() -> None:
    src = Path(loader.__file__).read_text(encoding="utf-8")
    assert src.count("_RAW_LARGE_BATCH_CURSOR[_bf_cache_k] =") == 1
    assert "(t[0], t[1], t[2], t[3]), reverse=True" in src
    assert "_apply_turnover_floor_if_raw_pv" in src
