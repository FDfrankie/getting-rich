from __future__ import annotations

import json
import random
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from worldquant_brain.gp_alpha_synthesizer import (
    apply_survey_regional_guardrails,
    build_cross_region_port_specs,
    count_power_pool_ops,
    extract_non_keyword_fields,
    load_survey_kb_seeds,
    pick_survey_neutralization,
    record_gp_elite,
    synthesize_gp_candidates,
)


def test_p353_survey_risk_handled_neutralizations_and_guardrails() -> None:
    assert pick_survey_neutralization("GLB") == "FAST"
    assert pick_survey_neutralization("ASI") == "CROWDING"
    assert pick_survey_neutralization("USA") == "CROWDING"
    assert pick_survey_neutralization("CHN") == "SUBINDUSTRY"

    twn_sett = apply_survey_regional_guardrails("TWN", {"truncation": 0.08, "decay": 2, "neutralization": "SUBINDUSTRY"})
    assert twn_sett["maxTrade"] == "ON"
    assert twn_sett["truncation"] == 0.05
    assert twn_sett["decay"] == 6

    chn_sett = apply_survey_regional_guardrails("CHN", {"truncation": 0.08, "decay": 4, "neutralization": "COUNTRY"})
    assert chn_sett["neutralization"] == "SUBINDUSTRY"
    assert chn_sett["truncation"] == 0.05


def test_p353_survey_grammar_motifs_power_pool_compliant() -> None:
    ds_fields = {
        "fundamental6": ["fnd6_ebitda", "fnd6_cash"],
        "analyst4": ["anl4_eps_mean", "anl4_target_px"],
        "pv1": ["close", "volume", "returns", "cap"],
    }
    cands = synthesize_gp_candidates(None, region="USA", datasets_fields=ds_fields, count=16, max_ops=8, seed=17)
    assert len(cands) >= 10
    survey_tags = {tag for _, _, tag in cands if tag.startswith("GP_SURVEY_")}
    assert len(survey_tags) >= 2
    for expr, _, _ in cands:
        assert count_power_pool_ops(expr) <= 8
        assert len(extract_non_keyword_fields(expr)) <= 3


def test_p353_kb_runtime_seeds_gen0_injection() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        sp = Path(tmp) / "kb_runtime_seeds.json"
        sp.write_text(
            json.dumps({
                "seeds": [
                    {
                        "expression": "group_rank(ts_backfill(snt1_d1_netearningsrevision, 20), subindustry)",
                        "power_pool_op_ok": True,
                    },
                    {
                        "expression": "group_rank(implied_volatility_put_60 - implied_volatility_call_60, subindustry)",
                        "power_pool_op_ok": True,
                    },
                ]
            }),
            encoding="utf-8",
        )
        matched = load_survey_kb_seeds({"snt1_d1_netearningsrevision"}, max_ops=8, seeds_path=sp)
        assert len(matched) == 1
        assert "snt1_d1_netearningsrevision" in matched[0]

        cands = synthesize_gp_candidates(
            None,
            region="USA",
            datasets_fields={"sentiment1": ["snt1_d1_netearningsrevision"], "pv1": ["close", "returns"]},
            count=12,
            max_ops=8,
            seed=7,
            seeds_path=sp,
        )
        kb_tags = [tag for _, _, tag in cands if tag.startswith("GP_KB_SEED_")]
        assert len(kb_tags) >= 1


def test_p353_twn_kor_never_naive_sign_flip() -> None:
    conn = sqlite3.connect(":memory:")
    record_gp_elite(
        conn,
        region="TWN",
        dataset_id="fundamental6",
        expression="group_rank(ts_zscore(fnd6_ebitda, 40), subindustry)",
        sharpe=2.10,
        fitness=1.30,
    )
    cands = synthesize_gp_candidates(
        conn,
        region="TWN",
        datasets_fields={"fundamental6": ["fnd6_ebitda", "fnd6_cash"]},
        count=20,
        max_ops=8,
        seed=99,
    )
    assert all(tag != "GP_MUT_SIGN" for _, _, tag in cands)
    conn.close()


def test_p353_cross_region_ports_apply_survey_defaults() -> None:
    ports = build_cross_region_port_specs(
        source_region="USA",
        expression="group_neutralize(ts_zscore(close, 20), subindustry)",
        dataset_id="pv1",
        region_catalog=None,
        active_regions=("USA", "GLB", "ASI", "TWN", "EUR"),
        max_ports=4,
    )
    by_reg = {p["region"]: p for p in ports}
    assert by_reg["GLB"]["neutralization"] == "FAST"
    assert by_reg["ASI"]["neutralization"] == "CROWDING"
    assert by_reg["ASI"]["maxTrade"] == "ON"
    assert by_reg["ASI"]["truncation"] == 0.05
    assert by_reg["ASI"]["decay"] == 6
    assert by_reg["EUR"]["neutralization"] in ("COUNTRY", "CROWDING", "SLOW_AND_FAST")
