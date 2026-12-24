from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from worldquant_brain.ai_tuned_pool_loader import _read_batch_json_safe
from worldquant_brain.consultant_rules import (
    ACTIVE_POWER_POOL_THEMES,
    JAN27_PP_EXCLUDED_REGIONS,
    JAN27_PP_RECOMMENDED_DATASETS,
    is_jan27_underutilized_pp_active,
    is_quota_free_underutilized_alpha,
)
from worldquant_brain.d0_and_ast_engine import SQLiteEVPriorityQueue
from worldquant_brain.multi_sim_client import _resolve_default_batch_timeout
from worldquant_brain.two_stage_funnel import contains_locked_above_gold_operator
from crypto_trading.continuous_rebalance_engine import ContinuousRebalanceConfig, compute_rebalance_order


def test_p567_jan27_underutilized_power_pool_and_quota_free_validator() -> None:
    assert is_jan27_underutilized_pp_active("2026-12-23") is True
    assert is_jan27_underutilized_pp_active("2027-01-18") is False
    assert ("USA", 1) in ACTIVE_POWER_POOL_THEMES
    assert ("ASI", 1) in ACTIVE_POWER_POOL_THEMES
    assert ("EUR", 1) in ACTIVE_POWER_POOL_THEMES
    assert ("GLB", 1) in ACTIVE_POWER_POOL_THEMES
    for excl in JAN27_PP_EXCLUDED_REGIONS:
        assert (excl, 1) not in ACTIVE_POWER_POOL_THEMES
    assert "equity_forum_data" in JAN27_PP_RECOMMENDED_DATASETS["USA"]

    cached = frozenset({"news_sent_score", "forum_bull_ratio"})
    assert is_quota_free_underutilized_alpha("group_neutralize(ts_rank(news_sent_score, 20), subindustry)", cached) is True
    assert is_quota_free_underutilized_alpha("ts_rank(news_sent_score, 20) + rank(close)", cached) is False
    assert is_quota_free_underutilized_alpha("trade_when(abs(returns) < 0.095, news_sent_score, -1)", cached) is False
    assert is_quota_free_underutilized_alpha("rank(market)", cached) is False
    assert is_quota_free_underutilized_alpha("ts_rank(news_sent_score, 20)", frozenset()) is False


def test_p567_ai_tuned_loader_reads_alphas_and_candidates_keys(tmp_path: Path) -> None:
    p_alphas = tmp_path / "ai_tuned_batch_test_alphas.json"
    p_alphas.write_text(
        json.dumps({"batch_id": "test_p567", "alphas": [{"expression": "rank(close)", "region": "USA", "delay": 0}]}),
        encoding="utf-8",
    )
    parsed = _read_batch_json_safe(p_alphas)
    assert parsed is not None
    assert parsed[0] == "test_p567"
    assert len(parsed[1]) == 1


def test_p567_usa_d0_heavy_timeout_and_locked_op_case_insensitive() -> None:
    d0_items = [{"settings": {"region": "USA", "delay": 0}}]
    assert _resolve_default_batch_timeout(d0_items) == 300.0
    five_d1 = [{"settings": {"region": "USA", "delay": 1}} for _ in range(5)]
    assert _resolve_default_batch_timeout(five_d1) == 240.0
    assert contains_locked_above_gold_operator("TS_MAX(close, 20)") is True
    assert contains_locked_above_gold_operator("ts_rank(close, 20)") is False


def test_p567_evq_sql_exclude_regions_preserves_usa_d0(tmp_path: Path) -> None:
    db_p = tmp_path / "evq.db"
    q = SQLiteEVPriorityQueue(db_p)
    q.enqueue_batch([
        {"queue_id": f"usa_d1_{i}", "expression": f"rank(close + {i})", "region": "USA", "delay": 1, "ev_per_sec": 100.0 - i * 0.1}
        for i in range(130)
    ] + [
        {"queue_id": "usa_d0_1", "expression": "ts_rank(close, 5)", "region": "USA", "delay": 0, "ev_per_sec": 5.0},
        {"queue_id": "glb_d1_1", "expression": "ts_rank(close, 10)", "region": "GLB", "delay": 1, "ev_per_sec": 4.0},
    ])
    popped = q.pop_top_slots(n_slots=4, homogeneous_region=True, exclude_regions=["USA"])
    qids = {r["queue_id"] for r in popped}
    assert "usa_d0_1" in qids
    assert not any(x.startswith("usa_d1_") for x in qids)


def test_p567_cross_zero_flip_not_skipped_below_min_notional() -> None:
    cfg = ContinuousRebalanceConfig(min_rebalance_notional_usdt=25.0, deadband=0.01)
    dec = compute_rebalance_order(
        current_weight=0.001,
        target_weight=-0.001,
        equity_usdt=1000.0,
        mark_price=100.0,
        config=cfg,
    )
    assert dec["action"] != "HOLD"
