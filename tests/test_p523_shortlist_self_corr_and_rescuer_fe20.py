"""Regression tests for P523 submit_api shortlist self-corr guard and near_miss_rescuer FE20/alt_neut fixes."""
from __future__ import annotations

from pathlib import Path


def test_p523_near_miss_rescuer_prevents_fe20_nested_turnover_wrapper() -> None:
    from worldquant_brain.fastexpr_linter import has_nested_turnover_wrapper
    from worldquant_brain.near_miss_rescuer import build_near_miss_rescue_mutations

    wrapped_expr = "ts_target_tvr_decay(group_neutralize(rank(returns), sector), lambda_min=0, lambda_max=1, target_tvr=0.15)"
    variants = build_near_miss_rescue_mutations(
        wrapped_expr,
        sharpe=1.85,
        fitness=1.25,
        turnover=0.35,
        fail_reason="PROD_CORRELATION=FAIL; HIGH_TURNOVER=FAIL",
        region="GBR",
        current_neutralization="CROWDING",
    )
    by_strat = {v["strategy"]: v for v in variants}

    assert "corr_double_vneut_mom_vol" in by_strat
    dbl_expr = by_strat["corr_double_vneut_mom_vol"]["expression"]
    assert not dbl_expr.startswith("hump(")
    assert not has_nested_turnover_wrapper(dbl_expr)

    assert "tvr_decay6" not in by_strat
    assert "tvr_decay8_trunc05" not in by_strat
    assert "tvr_decay10_trunc04" not in by_strat

    plain_expr = "group_rank(-ts_delta(close, 5) / adv20, subindustry)"
    plain_variants = build_near_miss_rescue_mutations(
        plain_expr,
        sharpe=1.85,
        fitness=1.25,
        turnover=0.18,
        fail_reason="PROD_CORRELATION=FAIL",
        region="USA",
        current_neutralization="SUBINDUSTRY",
    )
    plain_by_strat = {v["strategy"]: v for v in plain_variants}
    assert plain_by_strat["corr_double_vneut_mom_vol"]["expression"].startswith("hump(")
    assert not has_nested_turnover_wrapper(plain_by_strat["corr_double_vneut_mom_vol"]["expression"])


def test_p523_near_miss_rescuer_check_fail_rotates_distinct_alt_neut() -> None:
    from worldquant_brain.near_miss_rescuer import build_near_miss_rescue_mutations

    variants = build_near_miss_rescue_mutations(
        "group_rank(-ts_std_dev(volume / sharesout, 20), subindustry)",
        sharpe=2.1,
        fitness=1.4,
        turnover=0.18,
        fail_reason="CONCENTRATED_WEIGHT=FAIL; SUB_UNIVERSE_SHARPE=FAIL",
        region="CHN",
        current_neutralization="SECTOR",
    )
    by_strat = {v["strategy"]: v for v in variants}
    assert by_strat["check_neut_sector_trunc04"]["neutralization"] == "SECTOR"
    assert by_strat["check_winsorize_trunc04"]["neutralization"] != "SECTOR"


def test_p523_submit_api_shortlist_self_corr_guards_checked_delay_and_block() -> None:
    root = Path(__file__).resolve().parent.parent
    src = (root / "worldquant_brain" / "submit_api.py").read_text(encoding="utf-8")
    assert 'if isinstance(_lsc, dict) and _lsc.get("checked", True) and _lsc.get("max_corr") is not None:' in src
    assert "region=_reg_d, delay=_dly_d, threshold=0.70" in src
    assert "P523_LSC_SHORTLIST_BLOCK" in src
    assert "_p523_lsc_blocked" in src
