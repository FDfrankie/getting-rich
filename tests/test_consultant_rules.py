"""Unit tests for P94 10-region Gold Consultant profiles & Power Pool limits."""
from __future__ import annotations

from worldquant_brain.consultant_rules import (
    CONSULTANT_REGION_PROFILES,
    GOLD_CONSULTANT_REGIONS,
    GOLD_UNLOCKED_OPERATORS,
    GRAND_MASTER_ONLY_REGIONS,
    GRAND_MASTER_REGION_PROFILES,
    POWER_POOL_LIMITS,
    get_region_profile,
    parse_enabled_regions,
    sanitize_regional_sim_settings,
    tag_special_alpha_programs,
)
from worldquant_brain.fastexpr_linter import lint_fastexpr


def test_gold_consultant_10_regions_and_grand_master_split(monkeypatch) -> None:
    expected_gold = {"USA", "GLB", "EUR", "ASI", "CHN", "JPN", "AMR", "IND", "DEU", "GBR"}
    assert set(GOLD_CONSULTANT_REGIONS) == expected_gold
    assert set(CONSULTANT_REGION_PROFILES.keys()) == expected_gold

    assert set(GRAND_MASTER_ONLY_REGIONS) == {"KOR", "TWN", "HKG"}
    assert set(GRAND_MASTER_REGION_PROFILES.keys()) == {"KOR", "TWN", "HKG"}
    for locked_reg in GRAND_MASTER_ONLY_REGIONS:
        assert locked_reg not in CONSULTANT_REGION_PROFILES
        assert get_region_profile(locked_reg).require_max_trade_on is True

    assert "REVERSION_AND_MOMENTUM" in CONSULTANT_REGION_PROFILES["USA"].preferred_neutralizations
    assert "TOP2000" in CONSULTANT_REGION_PROFILES["USA"].universes
    assert "TOP200" in CONSULTANT_REGION_PROFILES["USA"].universes
    assert "TOP700" in CONSULTANT_REGION_PROFILES["GBR"].universes
    assert "TOP500" in CONSULTANT_REGION_PROFILES["DEU"].universes
    assert CONSULTANT_REGION_PROFILES["JPN"].require_max_trade_on is True
    assert CONSULTANT_REGION_PROFILES["ASI"].require_max_trade_on is True
    assert "COUNTRY" in CONSULTANT_REGION_PROFILES["CHN"].unsupported_neutralizations
    assert "STATISTICAL" in CONSULTANT_REGION_PROFILES["CHN"].unsupported_neutralizations

    san_chn = sanitize_regional_sim_settings(
        {"region": "CHN", "neutralization": "COUNTRY"},
        consultant_mode=True,
    )
    assert san_chn["neutralization"] not in {"COUNTRY", "STATISTICAL"}
    san_usa = sanitize_regional_sim_settings(
        {"region": "USA", "neutralization": "RAM"},
        consultant_mode=True,
    )
    assert san_usa["neutralization"] == "REVERSION_AND_MOMENTUM"

    monkeypatch.setenv("BRAIN_INCLUDE_CAMPAIGN_REGIONS", "false")
    monkeypatch.setenv("BRAIN_REGIONS", "USA,GLB,KOR,AMR,GBR,TWN,HKG")
    parsed = parse_enabled_regions()
    assert parsed == ("USA", "GLB", "AMR", "GBR")

    monkeypatch.delenv("BRAIN_REGIONS", raising=False)
    monkeypatch.setenv("BRAIN_ENABLE_MULTI_REGION", "true")
    assert parse_enabled_regions() == GOLD_CONSULTANT_REGIONS

    monkeypatch.setenv("BRAIN_INCLUDE_CAMPAIGN_REGIONS", "true")
    monkeypatch.setenv("BRAIN_REGIONS", "USA,GLB,KOR,AMR,GBR,TWN,HKG")
    assert parse_enabled_regions() == ("USA", "GLB", "KOR", "AMR", "GBR", "TWN", "HKG")


def test_gold_85_unlocked_operators_and_linter_gate() -> None:
    assert len(GOLD_UNLOCKED_OPERATORS) == 85
    for locked_op in (
        "regression_neut",
        "ts_ir",
        "ts_decay_exp_window",
        "clamp",
        "keep",
        "convert",
    ):
        assert locked_op not in GOLD_UNLOCKED_OPERATORS
        res = lint_fastexpr(f"rank({locked_op}(close, 5))", consultant_mode=True)
        assert res["ok"] is False
        assert any("FE08" in err for err in res["errors"]), (locked_op, res)


def test_power_pool_limits_and_backfill_grouping_exclusions() -> None:
    assert POWER_POOL_LIMITS["min_sharpe"] == 1.0
    assert POWER_POOL_LIMITS["max_total_operators"] == 8
    assert set(POWER_POOL_LIMITS["excluded_operators"]) == {"ts_backfill", "group_backfill"}
    assert POWER_POOL_LIMITS["max_unique_fields"] == 3
    for gf in ("country", "industry", "subindustry", "currency", "market", "sector", "exchange"):
        assert gf in POWER_POOL_LIMITS["grouping_fields"]

    # 8 counted operators + ts_backfill + group_backfill + 3 non-grouping fields + exchange grouping -> ELIGIBLE
    expr_ok = (
        "group_neutralize("
        "rank(ts_mean(ts_backfill(f1, 5), 10) + group_backfill(f2, exchange, 5)) - zscore(ts_delta(f3, 5)), "
        "exchange)"
    )
    res_ok = tag_special_alpha_programs(
        expr_ok,
        datasets_used=["fundamental6"],
        sharpe=1.05,
        self_correlation=0.25,
        region="EUR",
    )
    assert res_ok["operator_count"] <= 8
    assert res_ok["unique_field_count"] == 3
    assert res_ok["power_pool_eligible"] is True

    # 4 unique non-grouping fields -> NOT Power Pool eligible
    res_too_many_fields = tag_special_alpha_programs(
        "rank(f1 + f2 + f3 + f4)",
        datasets_used=["fundamental6"],
        sharpe=1.50,
        self_correlation=0.10,
    )
    assert res_too_many_fields["unique_field_count"] == 4
    assert res_too_many_fields["power_pool_eligible"] is False
