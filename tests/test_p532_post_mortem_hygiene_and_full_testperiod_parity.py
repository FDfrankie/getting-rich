from __future__ import annotations

from pathlib import Path

from worldquant_brain.crowded_factor_bank import CrowdedFactorBank
from worldquant_brain.post_mortem_repair import build_failure_repair_mutations


def test_p532_post_mortem_avoids_fe20_nested_tvr_and_semicolon_breakage() -> None:
    bank = CrowdedFactorBank(vault_path=None)
    jpn_tvr_expr = (
        "vector_neut((ts_target_tvr_decay(ts_decay_linear(-(group_neutralize("
        "tanh(ts_zscore(ts_backfill(fnd109_quantitative_target_score, 60), 20)), "
        "subindustry)), 6), lambda_min=0, lambda_max=1, target_tvr=0.14)), rank(returns))"
    )
    muts = build_failure_repair_mutations(
        jpn_tvr_expr,
        {"region": "JPN", "delay": 1, "neutralization": "SUBINDUSTRY", "decay": 4, "truncation": 0.08},
        ["LOW_DURATION", "IS_LADDER_SHARPE", "CONCENTRATED_WEIGHT"],
        bank,
    )
    by_tag = {tag: (expr, sett) for tag, expr, sett in muts}
    assert "FIX_LADDER_DUAL_HORIZON" in by_tag
    assert "FIX_LOW_DURATION_BACKFILL12" in by_tag
    assert not by_tag["FIX_LADDER_DUAL_HORIZON"][0].startswith("winsorize(zscore(ts_decay_linear(")
    assert not by_tag["FIX_LOW_DURATION_BACKFILL12"][0].startswith("winsorize(zscore(ts_decay_linear(ts_backfill(")

    semi_expr = "a = rank(close); b = rank(volume); a - b"
    semi_muts = build_failure_repair_mutations(
        semi_expr,
        {"region": "EUR", "delay": 1, "neutralization": "CROWDING", "decay": 4, "truncation": 0.04},
        ["PROD_CORRELATION", "CONCENTRATED_WEIGHT", "HIGH_TURNOVER", "LOW_DURATION", "LOW_SUB_UNIVERSE_SHARPE"],
        bank,
    )
    for _tag, m_expr, _sett in semi_muts:
        assert not m_expr.startswith("winsorize(")
        assert not m_expr.startswith("hump(")
        assert not m_expr.startswith("group_neutralize(")
    corr_mut = dict((t, (e, s)) for t, e, s in semi_muts)["FIX_CORR_ORTHO_CROWDING"]
    assert corr_mut[1]["neutralization"] != "CROWDING"


def test_p532_post_mortem_usa_d0_decay_clamp_and_old_sim_testperiod() -> None:
    bank = CrowdedFactorBank(vault_path=None)
    muts = build_failure_repair_mutations(
        "rank(close / ts_mean(close, 20))",
        {
            "region": "USA",
            "delay": 0,
            "neutralization": "SUBINDUSTRY",
            "decay": 6,
            "truncation": 0.04,
            "testPeriod": "P2Y0M",
            "test_period": "P2Y0M",
        },
        ["HIGH_TURNOVER", "IS_LADDER_SHARPE", "OLD_SIMULATION"],
        bank,
    )
    by_tag = {tag: (expr, sett) for tag, expr, sett in muts}
    assert by_tag["FIX_HIGH_TVR_DECAY8_HUMP"][1]["decay"] <= 4
    assert ("FIX_LADDER_DUAL_HORIZON" in by_tag) or ("FIX_D0_DESMOOTH_FAST_REACTION" in by_tag)
    old_sett = by_tag["FIX_OLD_SIM_REFRESH"][1]
    assert old_sett["simulationMode"] == "FULL"
    assert old_sett["testPeriod"] == "P0Y0M"
    assert "test_period" not in old_sett


def test_p532_direct_full_sites_reset_testperiod_p0y0m() -> None:
    for rel in (
        "worldquant_brain/miner_service.py",
        "worldquant_brain/alpha_factory_v2.py",
        "worldquant_brain/near_miss_rescuer.py",
    ):
        txt = Path(rel).read_text(encoding="utf-8")
        assert '"testPeriod"] = "P0Y0M"' in txt
