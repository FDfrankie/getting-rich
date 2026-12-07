"""P121 regression tests: v184-v186 Value Factor priority, ProdCorr rescue, 63-alpha SuperAlpha max()."""
from __future__ import annotations

from worldquant_brain.consultant_rules import (
    build_compact_superalpha_selection,
    is_prod_corr_rescuable,
    score_v186_value_factor_priority,
)


def test_p121_value_factor_region_dataset_and_cap() -> None:
    s_asi_model = score_v186_value_factor_priority(
        {"region": "ASI", "category": "model", "sharpe": 2.2, "fitness": 2.1, "margin": 0.0012},
        current_dataset_share=0.05,
    )
    s_amr_earn = score_v186_value_factor_priority(
        {"region": "AMR", "category": "earnings", "sharpe": 2.2, "fitness": 2.1, "margin": 0.0012},
        current_dataset_share=0.05,
    )
    s_overcap = score_v186_value_factor_priority(
        {"region": "ASI", "category": "model", "sharpe": 2.2, "fitness": 2.1, "margin": 0.0012},
        current_dataset_share=0.25,
    )
    assert s_asi_model > s_amr_earn
    assert s_asi_model > s_overcap


def test_p121_prod_corr_rescue_rule() -> None:
    assert is_prod_corr_rescuable(0.75, 40) is True
    assert is_prod_corr_rescuable(0.75, 150) is False
    assert is_prod_corr_rescuable(0.82, 5) is False


def test_p121_superalpha_max_selection_fits_63() -> None:
    names = [f"A{i}" for i in range(65)]
    expr = build_compact_superalpha_selection(names)
    assert expr.startswith("max(")
    assert expr.count("name ==") == 63
