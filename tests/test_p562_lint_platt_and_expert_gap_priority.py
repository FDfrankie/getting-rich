from __future__ import annotations

from pathlib import Path

from worldquant_brain.consultant_rules import order_candidates_cluster_ladder
from worldquant_brain.crowded_factor_bank import CrowdedFactorBank
from worldquant_brain.fastexpr_linter import lint_fastexpr
from worldquant_brain.post_mortem_repair import build_failure_repair_mutations


def test_post_mortem_trade_when_tail_passes_gold_lint_and_avoids_double_group_neut() -> None:
    bank = CrowdedFactorBank(vault_path=None)
    muts = build_failure_repair_mutations(
        "rank(close / open)",
        {"region": "USA", "delay": 1, "neutralization": "SUBINDUSTRY"},
        ["PROD_CORRELATION"],
        bank,
    )
    tw_muts = [m for m in muts if m[0] == "FIX_CORR_TRADE_WHEN_TAIL"]
    assert tw_muts, "Expected FIX_CORR_TRADE_WHEN_TAIL mutation"
    _, tw_expr, tw_sett = tw_muts[0]
    assert "greater(" not in tw_expr
    assert "ts_median(" not in tw_expr
    assert "ts_mean(adv20, 20)" in tw_expr
    lr = lint_fastexpr(tw_expr, tw_sett, consultant_mode=True)
    assert lr.get("ok") is True, f"Unexpected lint failure: {lr}"

    already_gn = build_failure_repair_mutations(
        "group_neutralize(winsorize(zscore(returns), std=3.0), subindustry)",
        {"region": "USA", "delay": 1, "neutralization": "SUBINDUSTRY"},
        ["PROD_CORRELATION"],
        bank,
    )
    q_muts = [m for m in already_gn if m[0] == "FIX_CORR_QUANTILE_GAUSS_L3"]
    assert not q_muts, "Should skip redundant FIX_CORR_QUANTILE_GAUSS_L3 when already group_neutralized"
    tw_gn_muts = [m for m in already_gn if m[0] == "FIX_CORR_TRADE_WHEN_TAIL"]
    assert tw_gn_muts
    assert tw_gn_muts[0][1].count("group_neutralize(") == 1


def test_submit_api_passes_telemetry_to_cluster_ladder() -> None:
    src = Path("worldquant_brain/submit_api.py").read_text(encoding="utf-8")
    assert "telemetry=(_p296_tel_snap or None)" in src


def test_order_candidates_cluster_ladder_prioritizes_usa_d0_missing_expert_theme() -> None:
    cands = [
        {
            "alpha_id": "d1_chn",
            "region": "CHN",
            "delay": 1,
            "category": "pv",
            "expression": "rank(close / open)",
            "sharpe": 2.4,
            "fitness": 2.1,
            "turnover": 0.12,
            "margin": 0.0020,
        },
        {
            "alpha_id": "d0_usa_pv",
            "region": "USA",
            "delay": 0,
            "category": "pv",
            "expression": "ts_rank(volume / adv20, 20)",
            "sharpe": 1.9,
            "fitness": 1.4,
            "turnover": 0.18,
            "margin": 0.0010,
        },
    ]
    tel = {"pyramid_missing_themes": ["USA D0 pv", "USA D0 fundamental"]}
    ordered = order_candidates_cluster_ladder(
        cands,
        require_value_factor=False,
        interleave_families=True,
        prioritize_value_factor=True,
        telemetry=tel,
    )
    assert ordered[0]["alpha_id"] == "d0_usa_pv"


def test_local_alpha_prescreener_compares_platt_and_temperature() -> None:
    src = Path("worldquant_brain/local_alpha_prescreener.py").read_text(encoding="utf-8")
    assert "_platt_clf = LogisticRegression(C=1.0, max_iter=500, random_state=42)" in src
    assert 'corr_calibrator = {"kind": "platt", "model": _platt_clf}' in src
