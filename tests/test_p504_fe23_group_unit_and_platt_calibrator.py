from __future__ import annotations

from worldquant_brain.fastexpr_linter import lint_fastexpr
from worldquant_brain.local_alpha_prescreener import resolve_effective_corr_threshold


def test_fe23_blocks_top_level_group_unit_expressions() -> None:
    bad_exprs = [
        "densify(pv13_h_f1_sector)",
        "bucket(rank(cap), range='0, 1, 0.1')",
        'bucket(rank(cap), range="a)b")',
        "a = rank(close); densify(pv13_h_f1_sector)",
        "g = densify(pv13_h_f1_sector)",
        "subindustry",
        "pv13_h_f1_sector",
        "(densify(pv13_h_f1_sector))",
        "( + ( sector ) )",
        "a = b = sector",
        "g = densify(subindustry); g",
    ]
    for expr in bad_exprs:
        res = lint_fastexpr(expr, {"region": "USA", "delay": 1, "neutralization": "SUBINDUSTRY"})
        assert not res["ok"], f"Expected FE23 failure for {expr}"
        assert "FE23" in res["rules_triggered"], f"Missing FE23 in {res} for {expr}"


def test_fe23_allows_valid_group_ops_and_numeric_pv13_fields() -> None:
    good_exprs = [
        "group_rank(ts_delta(close, 20), densify(pv13_h_f1_sector))",
        "group_neutralize(rank(returns), bucket(rank(cap), range='0, 1, 0.2'))",
        "g = densify(pv13_h_f1_sector); group_zscore(rank(close / vwap), g)",
        "pv13_com_page_rank",
        "pv13_custretsig_retsig",
        "pv13_revere_index_cap",
        "g = densify(subindustry); g = rank(close); g",
    ]
    for expr in good_exprs:
        res = lint_fastexpr(expr, {"region": "USA", "delay": 1, "neutralization": "SUBINDUSTRY"})
        assert "FE23" not in res["rules_triggered"], f"Unexpected FE23 for {expr}: {res}"


def test_resolve_effective_corr_threshold_skips_untrusted_regions() -> None:
    assert resolve_effective_corr_threshold(0.88, {"recommended_corr_threshold": 0.72, "corr_gate_trusted": False}) == 0.88
    assert resolve_effective_corr_threshold(0.88, {"recommended_corr_threshold": 0.72, "corr_gate_trusted": True}) == 0.72
    assert resolve_effective_corr_threshold(0.88, {"recommended_corr_threshold": 0.72}) == 0.72
