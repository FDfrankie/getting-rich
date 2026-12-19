from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from notifications.line_remote_ops import run_whitelisted_installer
from worldquant_brain.near_miss_rescuer import build_rescue_variants


def test_p460_corr_regneut_adv20_uses_vector_neut_on_gold_account(monkeypatch) -> None:
    monkeypatch.setenv("BRAIN_UNLOCK_EXPERT", "false")
    variants = build_rescue_variants(
        "rank(ts_zscore(fnd6_ebit, 63))",
        reason="PROD_CORRELATION=FAIL",
        sharpe=1.9,
        turnover=0.2,
        region="USA",
        current_neutralization="SUBINDUSTRY",
    )
    by_strat = {v["strategy"]: v for v in variants}
    reg_v = by_strat["corr_regneut_adv20"]
    assert "vector_neut(" in reg_v["expression"]
    assert "regression_neut(" not in reg_v["expression"]

    monkeypatch.setenv("BRAIN_UNLOCK_EXPERT", "true")
    variants_exp = build_rescue_variants(
        "rank(ts_zscore(fnd6_ebit, 63))",
        reason="PROD_CORRELATION=FAIL",
        sharpe=1.9,
        turnover=0.2,
        region="USA",
        current_neutralization="SUBINDUSTRY",
    )
    by_strat_exp = {v["strategy"]: v for v in variants_exp}
    assert "regression_neut(" in by_strat_exp["corr_regneut_adv20"]["expression"]


def test_p460_run_whitelisted_installer_skips_and_deletes_superseded_staging_patch(tmp_path: Path) -> None:
    (tmp_path / "PATCH_REGISTRY.json").write_text(
        json.dumps({"head_applied_patch": "P460", "next_patch_id": 461}),
        encoding="utf-8",
    )
    staging = tmp_path / "_staging"
    staging.mkdir(parents=True)
    obsolete = staging / "install_p456_live_dispatch_submitted_pyramid_ssot.py"
    obsolete.write_text("raise RuntimeError('should never execute')\n", encoding="utf-8")

    res = run_whitelisted_installer(tmp_path, obsolete)
    assert res["ok"] is True
    assert res["skipped_already_applied"] is True
    assert res["deleted_after_apply"] is True
    assert not obsolete.exists()
