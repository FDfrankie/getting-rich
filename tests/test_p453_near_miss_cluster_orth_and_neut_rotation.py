from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from worldquant_brain.near_miss_rescuer import build_near_miss_rescue_mutations


def test_cluster_rescue_adds_structural_vector_neut_and_rotates_neutralization() -> None:
    muts = build_near_miss_rescue_mutations(
        "rank(fnd6_ebitda / assets)",
        sharpe=1.85,
        fitness=1.30,
        turnover=0.18,
        fail_reason="FAILED_CORR: CLUSTER_TEST=FAIL; PROD_CORRELATION=FAIL",
        region="GBR",
        current_neutralization="STATISTICAL",
    )
    cl_muts = [m for m in muts if m.get("strategy") == "corr_cluster_stat_decay8"]
    assert len(cl_muts) == 1
    assert "vector_neut(" in str(cl_muts[0]["expression"]).lower()
    assert cl_muts[0]["neutralization"] != "STATISTICAL"


def test_corr_rescue_rotates_away_from_failed_2x_neutralization() -> None:
    muts = build_near_miss_rescue_mutations(
        "rank(fnd90_qes_gamef_icfroe_1y)",
        sharpe=2.40,
        fitness=1.90,
        turnover=0.20,
        fail_reason="FAILED_CORR: SELF_CORRELATION=FAIL; PROD_CORRELATION=FAIL",
        region="IND",
        current_neutralization="REVERSION_AND_MOMENTUM",
    )
    neut_muts = [m for m in muts if m.get("strategy") in ("corr_neut_ortho", "corr_neut_risk_theme")]
    assert len(neut_muts) >= 1
    for m in neut_muts:
        assert m.get("neutralization") != "REVERSION_AND_MOMENTUM"
