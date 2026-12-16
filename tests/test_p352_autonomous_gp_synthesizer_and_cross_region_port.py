from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from worldquant_brain.gp_alpha_synthesizer import (
    build_cross_region_port_specs,
    count_power_pool_ops,
    record_gp_elite,
    synthesize_gp_candidates,
)


def test_p352_gp_synthesizer_produces_diverse_power_pool_expressions() -> None:
    conn = sqlite3.connect(":memory:")
    ds_fields = {
        "analyst4": ["anl4_eps_mean", "anl4_rev_est", "anl4_target_px"],
        "model16": ["mdl16_score_a", "mdl16_score_b"],
        "risk69": ["rsk69_beta_1y", "rsk69_ivol_60d"],
        "pv1": ["close", "volume"],
    }
    cands = synthesize_gp_candidates(conn, region="EUR", datasets_fields=ds_fields, count=8, max_ops=8, seed=42)
    assert len(cands) >= 6
    exprs = [e for e, _, _ in cands]
    assert len(set(exprs)) == len(exprs)
    for expr, _, _ in cands:
        assert count_power_pool_ops(expr) <= 8


def test_p352_gp_elites_crossover_and_mutation() -> None:
    conn = sqlite3.connect(":memory:")
    assert record_gp_elite(
        conn,
        region="EUR",
        dataset_id="analyst4",
        expression="group_rank(ts_zscore(ts_backfill(anl4_eps_mean, 60), 20), country)",
        sharpe=1.95,
        fitness=1.30,
        prod_corr=0.45,
    ) is True
    assert record_gp_elite(
        conn,
        region="EUR",
        dataset_id="risk69",
        expression="group_zscore(ts_rank(ts_backfill(rsk69_ivol_60d, 60), 63), sector)",
        sharpe=1.80,
        fitness=1.15,
        prod_corr=0.40,
    ) is True
    # High prod_corr >= 0.70 must be rejected from Hall of Fame
    assert record_gp_elite(
        conn,
        region="EUR",
        dataset_id="model53",
        expression="group_rank(ts_rank(annualized_pd_10_year_jc7, 20), sector)",
        sharpe=2.60,
        fitness=1.50,
        prod_corr=0.78,
    ) is False

    cands = synthesize_gp_candidates(
        conn,
        region="EUR",
        datasets_fields={"analyst4": ["anl4_eps_mean"], "risk69": ["rsk69_ivol_60d"]},
        count=10,
        max_ops=8,
        seed=7,
    )
    tags = {t for _, _, t in cands}
    assert any(t.startswith(("GP_MUT_", "GP_XOVER_")) for t in tags)


def test_p352_cross_region_port_clones_winner_to_blue_ocean_regions() -> None:
    ports = build_cross_region_port_specs(
        source_region="USA",
        expression="group_rank(vector_neut(ts_zscore(returns, 20), rank(volume)), subindustry)",
        dataset_id="pv1",
        region_catalog=None,
        active_regions=("USA", "EUR", "GBR", "IND", "GLB", "ASI", "JPN"),
        max_ports=4,
    )
    assert len(ports) == 4
    regs = [p["region"] for p in ports]
    assert "USA" not in regs
    assert regs == ["EUR", "GBR", "IND", "GLB"]
    assert ports[0]["neutralization"] == "COUNTRY"
    assert ports[1]["neutralization"] == "SUBINDUSTRY"


def test_p352_alpha_factory_v2_wired() -> None:
    src = (ROOT / "worldquant_brain" / "alpha_factory_v2.py").read_text(encoding="utf-8")
    assert "synthesize_gp_candidates" in src
    assert "build_cross_region_port_specs" in src


def test_p352_gp_synthesizer_gold_safe_vec_stddev_and_vector_neut(monkeypatch) -> None:
    monkeypatch.setenv("BRAIN_UNLOCK_EXPERT", "false")
    cands = synthesize_gp_candidates(
        None,
        region="USA",
        datasets_fields={"news18": ["vec:nws18_buzz", "vec:nws18_sent"], "pv1": ["close", "volume", "cap"]},
        count=40,
        max_ops=8,
        seed=123,
    )
    assert cands
    for expr, _ds, _tag in cands:
        assert "vec_std(" not in expr
        assert "regression_neut(" not in expr
        assert " < " not in expr
