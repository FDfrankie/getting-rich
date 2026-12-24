from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.research_vt_tsmom_sleeve_ablation import (
    combine_trend_sleeve,
    compute_inverse_vol_weights,
    rolling_worst_return_pct,
)
from worldquant_brain.d0_and_ast_engine import SQLiteEVPriorityQueue
from worldquant_brain.fastexpr_linter import lint_fastexpr
from worldquant_brain.multi_sim_client import _classify_child_sim_error, _extract_child_sim_error


def test_p544_patch_registry_valid_json() -> None:
    root = Path(__file__).resolve().parents[1]
    raw = (root / "PATCH_REGISTRY.json").read_text(encoding="utf-8")
    parsed = json.loads(raw)
    assert isinstance(parsed, dict)
    assert parsed.get("head_applied_patch")


def test_p544_fe22_blocks_gold_banned_regional_datasets() -> None:
    r_jpn = lint_fastexpr(
        "rank(ts_backfill(fnd109_quantitative_target_score, 60))",
        settings={"region": "JPN", "delay": 1, "universe": "TOP1600"},
    )
    assert not r_jpn["ok"]
    assert any("FE22" in e and "fnd109_quantitative_target_score" in e for e in r_jpn["errors"])

    r_eur = lint_fastexpr(
        "rank(fnd17_ebitda)",
        settings={"region": "EUR", "delay": 1, "universe": "TOP2500"},
    )
    assert not r_eur["ok"]
    assert any("FE22" in e for e in r_eur["errors"])

    r_asi = lint_fastexpr(
        "rank(mdl68_score)",
        settings={"region": "ASI", "delay": 1, "universe": "MINVOL1M"},
    )
    assert not r_asi["ok"]
    assert any("FE22" in e for e in r_asi["errors"])


def test_p544_evq_bucket_coalescing_prefers_full_bucket_over_single_lead(tmp_path: Path) -> None:
    db_p = tmp_path / "evq_test.db"
    q = SQLiteEVPriorityQueue(db_path=str(db_p))
    items = [
        {
            "expression": "rank(close)",
            "region": "GBR",
            "delay": 1,
            "universe": "TOP500",
            "dataset_id": "pv1",
            "ev_per_sec": 1.20,
            "settings": {"region": "GBR", "delay": 1, "universe": "TOP500", "simulationMode": "QUICK"},
        }
    ]
    for i in range(8):
        items.append(
            {
                "expression": f"rank(ts_mean(returns, {20 + i}))",
                "region": "USA",
                "delay": 1,
                "universe": "TOP3000",
                "dataset_id": "pv1",
                "ev_per_sec": 0.90,
                "settings": {"region": "USA", "delay": 1, "universe": "TOP3000", "simulationMode": "QUICK"},
            }
        )
    q.enqueue_batch(items)
    picked = q.pop_top_slots(n_slots=8, homogeneous_region=True)
    assert len(picked) == 8
    assert all(p["region"] == "USA" for p in picked)


def test_p544_child_sim_error_extraction_and_classification() -> None:
    msg1 = _extract_child_sim_error({"errors": [{"message": "Unknown variable fnd109_score"}]}, "FAIL", 200)
    assert "Unknown variable" in msg1
    assert _classify_child_sim_error(msg1) == "UNKNOWN_FIELD"

    msg2 = _extract_child_sim_error({}, "FAIL", 502)
    assert "HTTP 502" in msg2
    assert _classify_child_sim_error(msg2) in ("HTTP_ERROR", "PARENT_OR_HTTP_ERROR")

    msg3 = _extract_child_sim_error({"detail": "Syntax error near line 1"}, "ERROR", 200)
    assert _classify_child_sim_error(msg3) == "SYNTAX"


def test_p544_inverse_vol_sleeve_and_worst_90d_stress() -> None:
    idx = pd.date_range("2025-01-01", periods=150, freq="1D", tz="UTC")
    rng = np.random.default_rng(11)
    eth = pd.Series(rng.normal(0.001, 0.01, size=150), index=idx)
    sui = pd.Series(rng.normal(0.001, 0.03, size=150), index=idx)
    iv = compute_inverse_vol_weights({"ETHUSDT": eth, "SUIUSDT": sui})
    assert iv["ETHUSDT"] > iv["SUIUSDT"]
    comb = combine_trend_sleeve({"ETHUSDT": eth, "SUIUSDT": sui}, sleeve_weights=iv)
    assert "worst_90d_pct" in comb["sleeve_metrics"]
    assert rolling_worst_return_pct(eth, 90) <= 100.0
