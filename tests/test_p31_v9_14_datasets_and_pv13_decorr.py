"""Regression tests for P31 (v9 14/14 Verified Field Catalog + pv13 Cross-Group De-Correlation + Power Pool)."""
from __future__ import annotations


def test_all_32_economic_seeds_are_bronze_unlocked_and_valid(monkeypatch):
    monkeypatch.delenv("BRAIN_CONSULTANT_MODE", raising=False)
    from worldquant_brain.multi_sim_client import (
        BRONZE_ALLOWED_NEUTRALIZATIONS,
        CURATED_DATASET_FIELDS,
        find_locked_bronze_operators,
    )
    from worldquant_brain.two_stage_funnel import V8_ECONOMIC_HYPOTHESIS_SEEDS

    assert len(V8_ECONOMIC_HYPOTHESIS_SEEDS) >= 32
    assert "analyst_revision_rank_derivative" in CURATED_DATASET_FIELDS["model16"]
    assert "pv13_custretsig_retsig" in CURATED_DATASET_FIELDS["pv13"]
    assert "implied_volatility_call_120" in CURATED_DATASET_FIELDS["option8"]

    for seed in V8_ECONOMIC_HYPOTHESIS_SEEDS:
        locked = find_locked_bronze_operators(seed["expression"])
        assert not locked, f"Seed {seed['name']} uses locked Bronze ops: {locked}"
        assert seed["neutralization"] in BRONZE_ALLOWED_NEUTRALIZATIONS


def test_decorrelation_variants_no_longer_emit_locked_ts_median_or_crowding(monkeypatch):
    monkeypatch.delenv("BRAIN_CONSULTANT_MODE", raising=False)
    from worldquant_brain.alpha_yield_booster import generate_decorrelation_variants
    from worldquant_brain.multi_sim_client import (
        BRONZE_ALLOWED_NEUTRALIZATIONS,
        find_locked_bronze_operators,
    )

    variants = generate_decorrelation_variants(
        "rank(ts_mean(close, 20))",
        {"neutralization": "SUBINDUSTRY", "decay": 2},
        max_variants=6,
    )
    assert variants
    for v in variants:
        assert "ts_median" not in v["expression"]
        assert v["settings"]["neutralization"] in BRONZE_ALLOWED_NEUTRALIZATIONS
        assert not find_locked_bronze_operators(v["expression"])
    assert any("pv13_h2_sector" in v["expression"] for v in variants)


def test_power_pool_eligibility_excludes_backfill_and_groups():
    from worldquant_brain.multi_sim_client import check_power_pool_eligibility

    ok = check_power_pool_eligibility("group_rank(ts_backfill(cashflow_efficiency_rank_derivative, 5), pv13_h2_sector)")
    assert ok["eligible"] is True
    assert ok["operator_count"] == 1  # ts_backfill excluded
    assert ok["unique_field_count"] == 1  # pv13_h2_sector group excluded

    too_many_fields = check_power_pool_eligibility("rank(a + b + c + d)")
    assert too_many_fields["eligible"] is False
    assert too_many_fields["unique_field_count"] == 4
