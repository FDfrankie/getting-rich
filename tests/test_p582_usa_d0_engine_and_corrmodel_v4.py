from __future__ import annotations

import json
from pathlib import Path

from worldquant_brain.ai_tuned_pool_loader import (
    compute_eiv_priority_score,
    compute_freshness_decay,
)
from worldquant_brain.d0_and_ast_engine import (
    generate_usa_d0_candidates,
    validate_usa_d0_expression,
)
from worldquant_brain.fastexpr_linter import lint_fastexpr
from worldquant_brain.post_mortem_repair import build_failure_repair_mutations
from worldquant_brain.crowded_factor_bank import CrowdedFactorBank
from worldquant_brain.underutilized_free_track import (
    UnderutilizedFreeTrackProducer,
    _BANNED_FREE_USA_D0_DATASETS,
    _TEMPLATES_D0_MATRIX,
    _USA_D0_NEUT_ROTATION,
)


def test_p582_underutilized_usa_d0_skips_dead_ends_and_rotates_neut(tmp_path: Path) -> None:
    cat = {
        "by_region_dataset": {
            "USA_D0": {
                "forward_beta_risk": [{"id": "beta_lower_confidence_band", "type": "MATRIX"}],
                "ai_news_scores": [{"id": "aggregate_sentiment_score_2", "type": "MATRIX"}],
                "alpha_clean_d0": [
                    {"id": "clean_d0_sig_a", "type": "MATRIX"},
                    {"id": "clean_d0_sig_b", "type": "MATRIX"},
                ],
            },
            "USA_D1": {
                "forward_beta_risk": [{"id": "beta_lower_confidence_band", "type": "MATRIX"}],
            },
        },
        "by_region_delay": {
            "USA_D0": ["beta_lower_confidence_band", "aggregate_sentiment_score_2", "clean_d0_sig_a", "clean_d0_sig_b"],
            "USA_D1": ["beta_lower_confidence_band"],
        },
    }
    cp = tmp_path / "cat.json"
    cp.write_text(json.dumps(cat), encoding="utf-8")
    prod = UnderutilizedFreeTrackProducer(catalog_path=cp)

    b_d0 = prod.next_batch(batch_size=6, preferred_region="USA", preferred_delay=0)
    assert len(b_d0) >= 4
    for item in b_d0:
        assert item["dataset_id"] == "alpha_clean_d0"
        assert item["dataset_id"] not in _BANNED_FREE_USA_D0_DATASETS
        assert item["settings"]["neutralization"] in _USA_D0_NEUT_ROTATION
        assert "ts_zscore" not in item["expression"]
        assert "group_zscore" not in item["expression"]
        assert lint_fastexpr(item["expression"], settings=item["settings"], consultant_mode=True)["ok"] is True

    neuts_seen = {x["settings"]["neutralization"] for x in b_d0}
    assert len(neuts_seen) >= 2
    assert all("ts_zscore" not in t[0] for t in _TEMPLATES_D0_MATRIX)

    b_d1 = prod.next_batch(batch_size=4, preferred_region="USA", preferred_delay=1)
    assert len(b_d1) >= 1
    assert b_d1[0]["dataset_id"] == "forward_beta_risk"


def test_p582_post_mortem_usa_d0_generalized_mutations() -> None:
    bank = CrowdedFactorBank()
    muts = build_failure_repair_mutations(
        "ts_decay_linear(group_rank(ts_rank(ts_backfill(vec_avg(mdl176_metrics), 60), 120), subindustry), 8)",
        {"region": "USA", "delay": 0, "neutralization": "SUBINDUSTRY", "decay": 6, "truncation": 0.05},
        ["LOW_SHARPE", "IS_LADDER_SHARPE", "LOW_SUB_UNIVERSE_SHARPE"],
        bank,
    )
    by_tag = {m[0]: (m[1], m[2]) for m in muts}
    assert "FIX_D0_DESMOOTH_FAST_REACTION" in by_tag
    assert "FIX_D0_SHARPE_ZSCORE_ORTHO" in by_tag
    assert "FIX_D0_SUBUNIV_ROBUST" in by_tag

    ds_expr, ds_sett = by_tag["FIX_D0_DESMOOTH_FAST_REACTION"]
    assert not ds_expr.startswith("ts_decay_linear(")
    assert ds_sett["neutralization"] in ("CROWDING", "FAST", "REVERSION_AND_MOMENTUM", "INDUSTRY")
    assert ds_sett["decay"] == 2
    assert ds_sett["truncation"] == 0.04

    su_expr, su_sett = by_tag["FIX_D0_SUBUNIV_ROBUST"]
    assert "winsorize(" in su_expr
    assert su_sett["truncation"] == 0.03

    for tag, m_expr, m_sett in muts:
        if m_sett.get("delay") == 0:
            lr = lint_fastexpr(m_expr, settings=m_sett, consultant_mode=True)
            assert lr["ok"] is True, f"{tag}: {lr}"


def test_p582_d0_engine_all_templates_pass_lint_and_validation() -> None:
    cands = generate_usa_d0_candidates(limit=200)
    assert len(cands) >= 74
    datasets = {c["dataset_id"] for c in cands}
    assert "pv20_x_pv1" in datasets
    assert "pv20_x_fundamental2" in datasets
    assert "fundamental2_x_pv1" in datasets
    for c in cands:
        assert validate_usa_d0_expression(c["expression"], c["settings"])["ok"] is True, c["id"]
        assert lint_fastexpr(c["expression"], settings=c["settings"], consultant_mode=True)["ok"] is True, c["id"]


def test_p582_ai_pool_loader_usa_d0_ranking_logic() -> None:
    fd = compute_freshness_decay(0)
    crowd_score = compute_eiv_priority_score(0.20, 0.30, fd, 3.0 * 1.15)
    dead_score = compute_eiv_priority_score(0.20, 0.30, fd, 3.0 * 0.55)
    assert crowd_score > dead_score * 1.8
