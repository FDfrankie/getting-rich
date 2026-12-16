from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from worldquant_brain import alpha_factory_v2 as afv2


def test_all_pairwise_synergy_variants_use_vector_neut() -> None:
    for v in range(14):
        expr, _ = afv2.build_pairwise_synergy_expr("fnd6_che", "fnd6_ceq", grp="subindustry", variant=v)
        assert "vector_neut(" in expr, f"variant {v} missing vector_neut: {expr}"
        assert "ts_regression(" not in expr, f"variant {v} still uses raw ts_regression: {expr}"


def test_feedback_extracts_hot_corr_fields(tmp_path: Path, monkeypatch) -> None:
    fb = tmp_path / "failed_checks_feedback.json"
    fb.write_text(
        json.dumps(
            {
                "failure_code_counts": {"PROD_CORRELATION": 10, "LOW_2Y_SHARPE": 2},
                "recent_failures": [
                    {"failed_codes": ["PROD_CORRELATION"], "expression": "rank(annualized_pd_10_year_jc7)"},
                    {"failed_codes": ["PROD_CORRELATION"], "expression": "ts_delta(annualized_pd_10_year_jc7, 5)"},
                    {"failed_codes": ["LOW_2Y_SHARPE"], "expression": "rank(unique_clean_field_abc)"},
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("BRAIN_FAILED_CHECKS_FEEDBACK_PATH", str(fb))
    afv2._FB_WEIGHTS_CACHE.clear()
    out = afv2.load_feedback_failure_weights()
    assert "annualized_pd_10_year_jc7" in out["hot_corr_fields"]
    assert "unique_clean_field_abc" not in out["hot_corr_fields"]


def test_stage2_and_healer_use_two_factor_ortho_and_single_loop_has_corr_immune() -> None:
    src = (ROOT / "worldquant_brain" / "alpha_factory_v2.py").read_text(encoding="utf-8")
    assert "S2_ORTHO_2F_MV" in src
    assert "S2_ORTHO_2F_SC" in src
    assert "HEAL_CORR_2F_MV" in src
    assert "HEAL_CORR_2F_SC" in src
    assert src.count("_corr_immune.should_block_candidate(") >= 7
