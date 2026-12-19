from __future__ import annotations

import json
from pathlib import Path

from worldquant_brain.crowded_factor_bank import CrowdedFactorBank
from worldquant_brain.post_mortem_repair import build_failure_repair_mutations, run_post_mortem_auto_repair


def test_crowded_factor_bank_detection_and_auto_orthogonalize() -> None:
    bank = CrowdedFactorBank(crowding_threshold=0.65)
    hit = bank.evaluate_crowding("winsorize(zscore(-ts_delta(close, 5)), std=3.0)", region="USA")
    assert hit["is_crowded"] is True
    assert hit["max_crowding_score"] >= 0.65
    assert "vector_neut(" in hit["auto_orthogonalized_expr"]
    assert "winsorize(zscore(" in hit["auto_orthogonalized_expr"]

    novel = bank.evaluate_crowding("group_rank(ebitda / assets, industry)", region="USA")
    assert novel["is_crowded"] is False


def test_post_mortem_repair_mutations_and_loop(tmp_path: Path) -> None:
    bank = CrowdedFactorBank()
    muts = build_failure_repair_mutations(
        "ts_delta(close, 2)",
        {"region": "IND", "delay": 1, "decay": 2, "truncation": 0.08},
        ["LOW_ROBUST_UNIVERSE_SHARPE", "PROD_CORRELATION", "CONCENTRATED_WEIGHT", "HIGH_TURNOVER", "IS_LADDER_SHARPE"],
        bank,
    )
    tags = {m[0] for m in muts}
    assert "FIX_ROBUST_UNIV_GROUP_NEUT" in tags
    assert "FIX_CORR_ORTHO_CROWDING" in tags
    assert "FIX_CONC_WEIGHT_WINSOR25" in tags
    assert "FIX_HIGH_TVR_DECAY8_HUMP" in tags
    assert "FIX_LADDER_DUAL_HORIZON" in tags

    fb_p = tmp_path / "fb.json"
    fb_p.write_text(
        json.dumps(
            {
                "recent_failures": [
                    {
                        "alpha_id": "pm1",
                        "expression": "winsorize(zscore(divide(ebitda, add(assets, 1.0))), std=3.0)",
                        "settings": {"region": "IND", "universe": "TOP500", "delay": 1, "decay": 4, "neutralization": "SUBINDUSTRY", "truncation": 0.04},
                        "failed_codes": ["LOW_ROBUST_UNIVERSE_SHARPE", "CONCENTRATED_WEIGHT"],
                    }
                ]
            }
        ),
        encoding="utf-8",
        newline="\n",
    )
    rep = run_post_mortem_auto_repair(
        db_path=tmp_path / "missing.db",
        feedback_path=fb_p,
        queue_db_path=tmp_path / "evq.db",
        vault_path=tmp_path / "missing_vault.json",
        out_report_path=tmp_path / "rep.json",
        max_repairs=10,
    )
    assert rep["sources_scanned"] == 1
    assert (tmp_path / "rep.json").is_file()
