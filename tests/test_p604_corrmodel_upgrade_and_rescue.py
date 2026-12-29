from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from worldquant_brain.osmosis_and_superalpha_optimizer import build_osmosis_allocation_plan


def test_p604_v5_upgrade_uses_within_region_auc_against_legacy_oracle() -> None:
    src = Path("worldquant_brain/local_alpha_prescreener.py").read_text(encoding="utf-8")
    assert '_prev_wr_raw = _prev_m.get("within_region_corr_auc")' in src
    assert 'and corr_estimator_kind in ("xgb_raw", "xgb_lr_blend_raw")' in src
    assert "and float(corr_ece) <= 0.10" in src
    assert "and float(corr_within_auc) >= _prev_wr + 0.05" in src
    assert "(_prev_brier is None or float(corr_brier) <= _prev_brier + 0.015)" in src


def test_p604_feedback_engine_builds_osmosis_from_active_pnl_cache(tmp_path: Path) -> None:
    src = Path("quant_core/continuous_feedback_engine.py").read_text(encoding="utf-8")
    idx = src.index("build_osmosis_allocation_plan(")
    call_block = src[idx : idx + 240]
    assert "vault_db_path=" not in call_block
    assert "FROM active_alpha_pnl_cache c" in src
    assert "LEFT JOIN qualified_alpha_archive q ON c.alpha_id = q.alpha_id" in src

    out_p = tmp_path / "osmosis_allocation_plan.json"
    alphas = [
        {"alpha_id": f"E{i}", "region": "EUR", "delay": 1, "sharpe": 2.0 + 0.1 * i, "fitness": 1.2, "turnover": 0.25}
        for i in range(10)
    ]
    alphas[0]["ic_sharpe"] = 0.5
    alphas[1]["ic_sharpe"] = 0.4
    plan = build_osmosis_allocation_plan(alphas, output_path=out_p)
    assert plan["ok"] is True
    assert out_p.is_file()
    eur = plan["scopes"]["EUR_D1"]
    assert eur["active_count"] == 10
    assert eur["gap_raw"] == 0
    assert eur["ic_clean_count"] == 8
    assert eur["gap_ic_clean"] == 2
