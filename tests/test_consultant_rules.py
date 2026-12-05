"""Unit tests for P94 10-region Gold Consultant profiles & Power Pool limits."""
from __future__ import annotations

from worldquant_brain.consultant_rules import (
    CONSULTANT_REGION_PROFILES,
    GOLD_CONSULTANT_REGIONS,
    GRAND_MASTER_ONLY_REGIONS,
    GRAND_MASTER_REGION_PROFILES,
    POWER_POOL_LIMITS,
    get_region_profile,
    parse_enabled_regions,
    tag_special_alpha_programs,
)


def test_gold_consultant_10_regions_and_grand_master_split(monkeypatch) -> None:
    expected_gold = {"USA", "GLB", "EUR", "ASI", "CHN", "JPN", "AMR", "IND", "DEU", "GBR"}
    assert set(GOLD_CONSULTANT_REGIONS) == expected_gold
    assert set(CONSULTANT_REGION_PROFILES.keys()) == expected_gold

    assert set(GRAND_MASTER_ONLY_REGIONS) == {"KOR", "TWN", "HKG"}
    assert set(GRAND_MASTER_REGION_PROFILES.keys()) == {"KOR", "TWN", "HKG"}
    for locked_reg in GRAND_MASTER_ONLY_REGIONS:
        assert locked_reg not in CONSULTANT_REGION_PROFILES
        assert get_region_profile(locked_reg).require_max_trade_on is True

    assert "RAM" in CONSULTANT_REGION_PROFILES["USA"].preferred_neutralizations
    assert "TOP2000" in CONSULTANT_REGION_PROFILES["USA"].universes
    assert "TOP200" in CONSULTANT_REGION_PROFILES["USA"].universes

    monkeypatch.setenv("BRAIN_REGIONS", "USA,GLB,KOR,AMR,GBR,TWN,HKG")
    parsed = parse_enabled_regions()
    assert parsed == ("USA", "GLB", "AMR", "GBR")

    monkeypatch.delenv("BRAIN_REGIONS", raising=False)
    monkeypatch.setenv("BRAIN_ENABLE_MULTI_REGION", "true")
    assert parse_enabled_regions() == GOLD_CONSULTANT_REGIONS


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
