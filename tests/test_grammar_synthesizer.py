"""Unit tests for compositional economic grammar synthesizer and AlphaFactoryV2 integration."""
from __future__ import annotations

from pathlib import Path

from worldquant_brain.alpha_factory_v2 import AlphaFactoryV2
from worldquant_brain.fastexpr_linter import lint_fastexpr
from worldquant_brain.grammar_synthesizer import (
    grammar_cardinality_estimate,
    structural_fingerprint,
    synthesize_power_pool_pairwise,
    synthesize_power_pool_single,
    synthesize_regular_grammar,
)
from worldquant_brain.throughput_and_prescreen import PreFlightAlphaScreener


def test_power_pool_grammar_strictly_obeys_budget_and_diversity() -> None:
    single_exprs = [synthesize_power_pool_single("fnd86_score", region="IND", variant=i)[0] for i in range(16)]
    vec_exprs = [synthesize_power_pool_single("vec:anl8_eps", region="EUR", variant=i)[0] for i in range(16)]
    pair_exprs = [synthesize_power_pool_pairwise("fnd86_a", "anl10_b", region="IND", variant=i)[0] for i in range(12)]
    for expr in single_exprs + vec_exprs + pair_exprs:
        ok, reason, _ = PreFlightAlphaScreener.check_expression(expr, require_power_pool=True)
        assert ok, f"Power Pool budget failed for {expr}: {reason}"
        assert lint_fastexpr(expr, {"region": "USA", "universe": "TOP3000", "delay": 1}, consultant_mode=True).get("ok")

    skels_single = {structural_fingerprint(e) for e in single_exprs}
    skels_pair = {structural_fingerprint(e) for e in pair_exprs}
    assert len(skels_single) >= 14
    assert len(skels_pair) >= 11


def test_regular_grammar_generates_diverse_multi_horizon_and_bucket_asts() -> None:
    exprs = [synthesize_regular_grammar("mdl240_x", "mdl176_y" if i % 2 == 0 else None, region="USA", variant=i)[0] for i in range(180)]
    skels = {structural_fingerprint(e) for e in exprs}
    assert len(skels) >= 60
    assert any("bucket(" in e for e in exprs)
    assert any("126" in e and "252" in e for e in exprs)
    assert any("ts_regression(" in e for e in exprs)
    assert any("log(cap + 1.0)" in e for e in exprs)
    for e in exprs[:30]:
        assert "1e-" not in e.lower()
        assert lint_fastexpr(e, {"region": "USA", "universe": "TOP3000", "delay": 1}, consultant_mode=True).get("ok")
    card = grammar_cardinality_estimate()
    assert card["theoretical_combinations"] >= 10000


def test_afv2_stage1_emits_power_pool_and_grammar_mix(tmp_path: Path) -> None:
    db_path = tmp_path / "vault.db"
    af = AlphaFactoryV2(db_path, batch_size=10)
    catalog = {
        "IND": {
            "fundamental86": ["fnd86_a", "fnd86_b", "fnd86_c", "fnd86_d"],
            "analyst_base_ref": ["anl_a", "anl_b", "anl_c", "anl_d"],
            "model307": ["mdl_a", "mdl_b", "mdl_c", "mdl_d"],
        }
    }
    batches = [af._build_stage1_discovery_batch("IND", catalog["IND"], batch_size=10) for _ in range(4)]
    all_exprs = [it["expression"] for b in batches for it in b]
    assert len(all_exprs) >= 20
    pp_cnt = sum(1 for e in all_exprs if PreFlightAlphaScreener.check_expression(e, require_power_pool=True)[0])
    assert pp_cnt / float(len(all_exprs)) >= 0.35
    probes_and_archs = {str(it.get("probe") or it.get("archetype") or "") for b in batches for it in b}
    assert any(a.startswith("G_PP") or a.startswith("GP_") for a in probes_and_archs)
    assert len({structural_fingerprint(e) for e in all_exprs}) >= 12
