from __future__ import annotations

import json
from pathlib import Path

from worldquant_brain.ai_tuned_pool_loader import load_ai_tuned_pool_batch
from worldquant_brain.pre_sim_guard import PreSimSevenGateGuard


def _build_guard(tmp_path: Path) -> PreSimSevenGateGuard:
    vault_p = tmp_path / "vault.json"
    fb_p = tmp_path / "feedback.json"
    vault_p.write_text(
        json.dumps(
            {
                "submitted": [
                    {
                        "alpha_id": "sub1",
                        "expression": "rank(ts_zscore(fnd6_ebit, 60))",
                        "settings": {"region": "USA", "delay": 1},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    fb_p.write_text(
        json.dumps(
            {
                "recent_failures": [
                    {
                        "region": "IND",
                        "settings": {"delay": 1},
                        "failed_codes": ["SELF_CORRELATION"],
                        "expression": "group_rank(mdl110_score, industry)",
                    },
                    *[
                        {
                            "region": "EUR",
                            "settings": {"delay": 1},
                            "failed_codes": ["PROD_CORRELATION"],
                            "expression": f"rank(ts_zscore(anl8_crowded_field, {20 + i}))",
                        }
                        for i in range(3)
                    ],
                ]
            }
        ),
        encoding="utf-8",
    )
    return PreSimSevenGateGuard(vault_path=vault_p, feedback_path=fb_p, prod_corr_crowd_min_count=3)


def test_p489_all_seven_gates_block_and_pass(tmp_path: Path) -> None:
    guard = _build_guard(tmp_path)

    r1 = guard.evaluate("group_rank(fnd6_ebit, industry)", {"region": "USA", "delay": 1, "decay": 4, "truncation": 0.05})
    assert r1["passed"] is False and r1["blocked_gate"] == "SELF_CORRELATION"

    r1b = guard.evaluate("rank(mdl110_score)", {"region": "IND", "delay": 1, "decay": 4, "truncation": 0.05})
    assert r1b["passed"] is False and r1b["blocked_gate"] == "SELF_CORRELATION"

    r2_blk = guard.evaluate("rank(anl8_crowded_field)", {"region": "EUR", "delay": 1, "decay": 4, "truncation": 0.05})
    assert r2_blk["passed"] is False and r2_blk["blocked_gate"] == "PROD_CORRELATION"

    r2_pen = guard.evaluate(
        "winsorize(vector_neut(rank(anl8_crowded_field), rank(returns)), std=3.0)",
        {"region": "EUR", "delay": 1, "decay": 4, "truncation": 0.05},
    )
    assert r2_pen["passed"] is True and r2_pen["penalty"] == -2

    r3 = guard.evaluate("ts_delta(fnd109_new_score, 10)", {"region": "JPN", "delay": 1, "decay": 4, "truncation": 0.05})
    assert r3["passed"] is False and r3["blocked_gate"] == "CONCENTRATED_WEIGHT_NAKED"

    r4 = guard.evaluate("rank(ts_zscore(fnd109_new_score, 20))", {"region": "JPN", "delay": 1, "decay": 4, "truncation": 0.12})
    assert r4["passed"] is False and r4["blocked_gate"] == "CONCENTRATED_WEIGHT_TRUNC"

    r5 = guard.evaluate("rank(ts_delta(fnd109_new_score, 2))", {"region": "JPN", "delay": 1, "decay": 0, "truncation": 0.05})
    assert r5["passed"] is False and r5["blocked_gate"] == "HIGH_TURNOVER_D1_DIFF"

    r6 = guard.evaluate("rank(ts_zscore(fnd109_new_score, 20))", {"region": "GBR", "delay": 1, "decay": 4, "truncation": 0.05})
    assert r6["passed"] is False and r6["blocked_gate"] == "GBR_SHORT_WINDOW"

    r7 = guard.evaluate("rank(ts_mean(fnd109_new_score, 3))", {"region": "USA", "delay": 1, "decay": 4, "truncation": 0.05})
    assert r7["passed"] is False and r7["blocked_gate"] == "ULTRA_SHORT_WINDOW"

    ok_gbr = guard.evaluate(
        "ts_decay_linear(group_rank(ts_zscore(fnd109_new_score, 63), industry), 6)",
        {"region": "GBR", "delay": 1, "decay": 4, "truncation": 0.05},
    )
    assert ok_gbr["passed"] is True and ok_gbr["penalty"] == 0


def test_p489_ai_tuned_pool_loader_applies_pre_sim_guard(tmp_path: Path) -> None:
    guard = _build_guard(tmp_path)
    pool_dir = tmp_path / "pool"
    pool_dir.mkdir(parents=True, exist_ok=True)
    items = [
        {
            "expression": "rank(ts_delta(close, 2))",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "decay": 0, "neutralization": "SUBINDUSTRY", "truncation": 0.05},
            "dataset_id": "pv1",
            "priority": 95,
        },
        {
            "expression": "group_rank(ts_zscore(close, 20), industry)",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "decay": 4, "neutralization": "SUBINDUSTRY", "truncation": 0.15},
            "dataset_id": "pv1",
            "priority": 95,
        },
        {
            "expression": "ts_decay_linear(group_rank(ts_zscore(close, 20), industry), 6)",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "decay": 4, "neutralization": "SUBINDUSTRY", "truncation": 0.05},
            "dataset_id": "pv1",
            "priority": 90,
        },
    ]
    (pool_dir / "ai_tuned_batch_20261220.json").write_text(json.dumps({"batch_id": "b1", "candidates": items}), encoding="utf-8")
    batch = load_ai_tuned_pool_batch(
        tmp_path / "vault.db",
        limit=10,
        pool_dir=pool_dir,
        max_surrogate_corr_risk=0.0,
        pre_sim_guard=guard,
    )
    assert len(batch) == 1
    assert "ts_decay_linear" in batch[0]["expression"]
