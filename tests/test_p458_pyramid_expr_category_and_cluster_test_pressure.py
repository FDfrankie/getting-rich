from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from worldquant_brain.alpha_factory_v2 import _FB_WEIGHTS_CACHE, load_feedback_failure_weights
from worldquant_brain.consultant_rules import compute_pyramid_coverage


def test_p458_pyramid_coverage_infers_category_from_expression_and_short_prefixes() -> None:
    submitted = [
        {"region": "USA", "delay": 1, "dataset_id": "ai_tuned_pool", "expression": "rank(ts_zscore(fnd6_ebit, 63))"},
        {"region": "USA", "delay": 1, "dataset_id": "", "expression": "rank(fnd90_qes_icfroe)"},
        {"region": "USA", "delay": 1, "dataset_id": "fnd2", "expression": ""},
        {"region": "USA", "delay": 1, "dataset_id": "ai_tuned_pool", "expression": "rank(ts_delta(close, 5) / adv20)"},
        {"region": "USA", "delay": 1, "dataset_id": "", "expression": "rank(vwap / open - 1)"},
        {"region": "USA", "delay": 1, "dataset_id": "unknown", "expression": "rank(ts_mean(returns, 20))"},
        {"region": "EUR", "delay": 1, "dataset_id": "anl4", "expression": ""},
    ]
    cov = compute_pyramid_coverage(submitted)
    assert cov["filled_pyramids"] == 2
    missing = {(t["region"], t["delay"], t["category"]): t["have"] for t in cov["missing_targets"]}
    assert ("USA", 1, "fundamental") not in missing
    assert ("USA", 1, "pv") not in missing
    assert missing.get(("EUR", 1, "analyst")) == 1


def test_p458_alpha_factory_feedback_counts_cluster_test_in_corr_pressure_and_hot_fields(
    monkeypatch, tmp_path: Path
) -> None:
    fb_file = tmp_path / "failed_checks_feedback.json"
    fb_file.write_text(
        json.dumps(
            {
                "failure_code_counts": {"CLUSTER_TEST": 6, "HIGH_TURNOVER": 4},
                "recent_failures": [
                    {
                        "failed_codes": ["CLUSTER_TEST"],
                        "expression": "rank(ts_zscore(fnd90_crowded_signal, 20))",
                    },
                    {
                        "failed_codes": ["CLUSTER_TEST"],
                        "expression": "group_rank(fnd90_crowded_signal, industry)",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("BRAIN_FAILED_CHECKS_FEEDBACK_PATH", str(fb_file))
    _FB_WEIGHTS_CACHE.clear()
    weights = load_feedback_failure_weights(root=tmp_path)
    assert weights["corr_pressure"] == 0.6
    assert "fnd90_crowded_signal" in weights["hot_corr_fields"]
