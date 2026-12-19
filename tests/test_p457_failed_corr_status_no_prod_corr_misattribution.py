from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from worldquant_brain.failed_checks_exporter import _extract_check_codes


def test_p457_failed_corr_self_or_cluster_not_misattributed_to_prod_corr() -> None:
    codes_self = _extract_check_codes(
        "FAILED_CORR",
        "SELF_CORRELATION=FAIL (value=0.842)",
        prod_corr=0.45,
        self_corr=0.842,
    )
    assert "SELF_CORRELATION" in codes_self
    assert "PROD_CORRELATION" not in codes_self

    codes_pp = _extract_check_codes(
        "FAILED_CORR",
        "POWER_POOL_CORRELATION=FAIL (value=0.62)",
        prod_corr=0.40,
        self_corr=0.62,
    )
    assert "SELF_CORRELATION" in codes_pp
    assert "PROD_CORRELATION" not in codes_pp

    codes_cluster = _extract_check_codes(
        "FAILED_CORR",
        "CLUSTER_TEST=FAIL (value=0.71)",
        prod_corr=0.52,
        self_corr=0.31,
    )
    assert "CLUSTER_TEST" in codes_cluster
    assert "PROD_CORRELATION" not in codes_cluster


def test_p457_failed_corr_without_specific_reason_falls_back_to_prod_corr() -> None:
    codes_unknown = _extract_check_codes("FAILED_CORR", "")
    assert codes_unknown == ["PROD_CORRELATION"]

    codes_explicit = _extract_check_codes(
        "FAILED_CORR",
        "PROD_CORRELATION=FAIL (value=0.81)",
        prod_corr=0.81,
    )
    assert "PROD_CORRELATION" in codes_explicit
