"""Regression tests for P525 TwoStageAlphaFunnel Stage-2 hygiene and CrowdedFactorBank auto_orthogonalize."""
from __future__ import annotations

from pathlib import Path


def test_p525_stage2_refinement_avoids_double_decay_non_usa_top1000_and_d0_high_decay(tmp_path: Path) -> None:
    from worldquant_brain.two_stage_funnel import TwoStageAlphaFunnel

    funnel = TwoStageAlphaFunnel(db_path=str(tmp_path / "funnel_p525.db"))

    ind_expr = "trade_when(volume > adv20, ts_decay_linear(group_rank(-ts_delta(close, 5), subindustry), 6), -1)"
    added_ind = funnel.enqueue_stage2_variants(
        {
            "expression": ind_expr,
            "sharpe": 1.45,
            "fitness": 0.85,
            "turnover": 5.0,
            "dataset_id": "pv1",
            "settings": {"region": "IND", "universe": "TOP500", "delay": 1, "decay": 4, "neutralization": "SECTOR"},
        },
        reason="LOW_FITNESS HIGH_TURNOVER",
    )
    assert added_ind > 0
    for item in funnel._session_refinement_queue:
        ex_low = item["expression"].lower()
        assert ex_low.count("ts_decay_linear(") <= 1
        assert ex_low.count("trade_when(") <= 1
        assert item["settings"].get("universe") != "TOP1000"

    funnel._session_refinement_queue.clear()
    added_d0 = funnel.enqueue_stage2_variants(
        {
            "expression": "group_rank(-ts_delta(close, 5) / adv20, subindustry)",
            "sharpe": 2.1,
            "fitness": 1.1,
            "turnover": 0.18,
            "dataset_id": "pv1",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 0, "decay": 0, "neutralization": "SUBINDUSTRY"},
        },
        reason="QUICK_BORDERLINE",
    )
    assert added_d0 > 0
    for item in funnel._session_refinement_queue:
        if int(item["settings"].get("delay") or 0) == 0:
            assert int(item["settings"].get("decay") or 0) <= 4


def test_p525_crowded_factor_bank_auto_orthogonalize_avoids_unsafe_ref_and_dup_group_neut() -> None:
    from worldquant_brain.crowded_factor_bank import CrowdedFactorBank

    bank = CrowdedFactorBank()
    unsafe_ref = "ts_target_tvr_decay(group_neutralize(rank(returns), sector), lambda_min=0, lambda_max=1, target_tvr=0.15)"
    out = bank.auto_orthogonalize("rank(-ts_delta(close, 5))", unsafe_ref)
    assert "ts_target_tvr_decay(" not in out
    assert "ts_zscore(returns, 20)" in out

    already_gn = "group_neutralize(vector_neut(rank(close), rank(returns)), subindustry)"
    out2 = bank.auto_orthogonalize(already_gn, "")
    assert out2.lower().count("group_neutralize(") == 1
