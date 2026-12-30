from __future__ import annotations

from pathlib import Path

from worldquant_brain.ai_tuned_pool_loader import _is_gold_safe_expression
from worldquant_brain.crowded_factor_bank import CrowdedFactorBank
from worldquant_brain.d0_and_ast_engine import SQLiteEVPriorityQueue
from worldquant_brain.fastexpr_linter import lint_fastexpr
from worldquant_brain.post_mortem_repair import build_failure_repair_mutations


def test_p610_fe10_and_pool_loader_block_brace_template_leak() -> None:
    bad = "reverse(group_neutralize(power(rank(anl69_eps), 252), {p['grp']}))"
    sett = {"region": "ASI", "delay": 1, "universe": "MINVOL1M", "decay": 4, "neutralization": "SUBINDUSTRY", "truncation": 0.04}
    lr = lint_fastexpr(bad, sett, consultant_mode=True)
    assert not lr["ok"]
    assert "FE10" in lr["rules_triggered"]
    assert any("brace" in e.lower() for e in lr["errors"])
    assert _is_gold_safe_expression(bad) is False


def test_p610_evq_pop_top_slots_usa_d0_exempt_and_batch_ev(tmp_path: Path) -> None:
    q = SQLiteEVPriorityQueue(tmp_path / "evq.db")
    q.enqueue_batch([
        {"queue_id": f"usa_d1_{i}", "expression": f"rank(close + {i})", "region": "USA", "delay": 1, "ev_per_sec": 100.0 - i * 0.1}
        for i in range(5)
    ] + [
        {"queue_id": "usa_d0_1", "expression": "ts_rank(close, 5)", "region": "USA", "delay": 0, "ev_per_sec": 5.0},
        {"queue_id": "glb_d1_1", "expression": "ts_rank(close, 10)", "region": "GLB", "delay": 1, "ev_per_sec": 4.0},
    ])
    popped = q.pop_top_slots(n_slots=4, homogeneous_region=True, exclude_regions=["USA"])
    assert {r["queue_id"] for r in popped} == {"usa_d0_1"}
    q.close()

    q2 = SQLiteEVPriorityQueue(tmp_path / "evq2.db")
    q2.enqueue_batch([
        {"expression": "rank(close)", "region": "GBR", "delay": 1, "universe": "TOP500", "ev_per_sec": 1.20}
    ] + [
        {"expression": f"rank(ts_mean(returns, {20 + i}))", "region": "USA", "delay": 1, "universe": "TOP3000", "ev_per_sec": 0.90}
        for i in range(8)
    ])
    picked = q2.pop_top_slots(n_slots=8, homogeneous_region=True)
    assert len(picked) == 8
    assert all(p["region"] == "USA" for p in picked)
    q2.close()


def test_p610_post_mortem_semicolon_crowding_ortho() -> None:
    bank = CrowdedFactorBank(vault_path=None)
    semi_expr = "a = rank(close); b = rank(volume); a - b"
    muts = build_failure_repair_mutations(
        semi_expr,
        {"region": "EUR", "delay": 1, "neutralization": "CROWDING", "decay": 4, "truncation": 0.04},
        ["PROD_CORRELATION"],
        bank,
    )
    by_tag = {t: (e, s) for t, e, s in muts}
    assert "FIX_CORR_ORTHO_CROWDING" in by_tag
    m_expr, m_sett = by_tag["FIX_CORR_ORTHO_CROWDING"]
    assert m_expr.startswith("a = rank(close); b = rank(volume); ")
    assert m_sett["neutralization"] != "CROWDING"
