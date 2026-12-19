from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from worldquant_brain.near_miss_rescuer import build_rescue_variants


def test_p459_old_sim_decorr_applies_vector_neut_and_rotates_neutralization() -> None:
    variants = build_rescue_variants(
        "rank(ts_zscore(fnd6_ebit, 63))",
        reason="OLD_SIMULATION | PROD_CORRELATION=FAIL",
        sharpe=1.85,
        turnover=0.18,
        region="USA",
        current_neutralization="STATISTICAL",
    )
    by_strat = {v["strategy"]: v for v in variants}
    old_v = by_strat["old_sim_fresh_decorr_resim"]
    assert "vector_neut(" in old_v["expression"]
    assert old_v["neutralization"] != "STATISTICAL"


def test_p459_double_vneut_never_reverts_to_failed_reversion_and_momentum() -> None:
    variants = build_rescue_variants(
        "rank(ts_av_diff(fnd90_qes_icfroe, 63))",
        reason="PROD_CORRELATION=FAIL",
        sharpe=2.10,
        turnover=0.20,
        region="IND",
        current_neutralization="REVERSION_AND_MOMENTUM",
    )
    by_strat = {v["strategy"]: v for v in variants}
    dbl_v = by_strat["corr_double_vneut_mom_vol"]
    assert dbl_v["neutralization"] != "REVERSION_AND_MOMENTUM"
