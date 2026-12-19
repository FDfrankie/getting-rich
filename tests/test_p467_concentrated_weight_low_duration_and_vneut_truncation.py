from __future__ import annotations

from worldquant_brain.near_miss_rescuer import build_rescue_mutations


def test_corr_breaker_vneut_caps_truncation_and_winsorizes_rank() -> None:
    muts = build_rescue_mutations(
        "ts_backfill(fnd109_quantitative_target_score, 60)",
        sharpe=3.94,
        turnover=0.16,
        reason="PROD_CORRELATION=FAIL",
        region="JPN",
    )
    by_strat = {m["strategy"]: m for m in muts}
    assert "corr_breaker_vneut" in by_strat
    cb = by_strat["corr_breaker_vneut"]
    assert cb["truncation"] == 0.04
    assert "vector_neut(winsorize(rank((" in cb["expression"]


def test_concentrated_weight_and_low_duration_emit_targeted_rescues() -> None:
    muts = build_rescue_mutations(
        "vector_neut(ts_decay_linear(fnd109_quantitative_target_score, 6), rank(returns))",
        sharpe=3.94,
        turnover=0.16,
        reason="CONCENTRATED_WEIGHT=FAIL (value=0.275614); LOW_DURATION=FAIL (value=26)",
        region="JPN",
    )
    by_strat = {m["strategy"]: m for m in muts}
    assert "conc_weight_rank_trunc03" in by_strat
    cw = by_strat["conc_weight_rank_trunc03"]
    assert cw["truncation"] == 0.03
    assert cw["decay"] == 6
    assert "winsorize(rank((" in cw["expression"]

    assert "low_duration_decay12" in by_strat
    ld = by_strat["low_duration_decay12"]
    assert ld["decay"] == 10
    assert ld["truncation"] == 0.04
    assert "ts_decay_linear(winsorize(rank((" in ld["expression"]
