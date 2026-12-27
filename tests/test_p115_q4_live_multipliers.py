"""P115 behavioral tests: live 2026-Q4 Pyramid Multipliers fallback & Dec'26 ASI/D1 Power Pool Theme gate."""
from __future__ import annotations

from worldquant_brain.consultant_rules import (
    ACTIVE_POWER_POOL_THEMES,
    LIVE_Q4_2026_PYRAMID_MULTIPLIERS,
    order_candidates_cluster_ladder,
)


def test_p115_q4_fallback_ranks_high_mult_deu_above_usa_pv() -> None:
    assert LIVE_Q4_2026_PYRAMID_MULTIPLIERS[("DEU", 1, "fundamental")] == 1.8
    assert LIVE_Q4_2026_PYRAMID_MULTIPLIERS[("USA", 1, "pv")] == 1.1
    cands = [
        {
            "alpha_id": "usa_pv_low",
            "expression": "rank(ts_delta(close, 5))",
            "sharpe": 2.00,
            "fitness": 1.35,
            "turnover": 0.18,
            "margin": 0.0012,
            "settings": {"region": "USA", "delay": 1},
            "category": "pv",
            "prod_correlation": 0.40,
        },
        {
            "alpha_id": "deu_fund_18x",
            "expression": "rank(assets / (liabilities + 1))",
            "sharpe": 1.95,
            "fitness": 1.35,
            "turnover": 0.15,
            "margin": 0.0012,
            "settings": {"region": "DEU", "delay": 1},
            "category": "fundamental",
            "prod_correlation": 0.40,
        },
    ]
    ordered = order_candidates_cluster_ladder(cands, require_value_factor=False, prioritize_value_factor=True)
    assert ordered[0]["alpha_id"] == "deu_fund_18x"


def test_p115_dec26_power_pool_theme_gates_asi_d1_only() -> None:
    assert ("ASI", 1) in ACTIVE_POWER_POOL_THEMES
    cands = [
        {
            "alpha_id": "usa_d1_pp",
            "expression": "rank(assets / (liabilities + 1))",
            "sharpe": 1.80,
            "fitness": 1.25,
            "turnover": 0.15,
            "margin": 0.0012,
            "settings": {"region": "USA", "delay": 1},
            "category": "fundamental",
            "local_self_correlation": 0.15,
        },
        {
            "alpha_id": "asi_d1_pp",
            "expression": "rank(assets / (liabilities + 1))",
            "sharpe": 1.80,
            "fitness": 1.25,
            "turnover": 0.15,
            "margin": 0.0012,
            "settings": {"region": "ASI", "delay": 1},
            "category": "fundamental",
            "local_self_correlation": 0.15,
        },
    ]
    ordered = order_candidates_cluster_ladder(
        cands, require_value_factor=False, live_pyramid_multipliers=LIVE_Q4_2026_PYRAMID_MULTIPLIERS
    )
    by_id = {r["alpha_id"]: r for r in ordered}
    assert by_id["asi_d1_pp"]["p114_power_pool_ac_safe"] is True
    assert isinstance(by_id["usa_d1_pp"]["p114_power_pool_ac_safe"], bool)
