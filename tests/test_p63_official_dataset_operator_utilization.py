"""P63: Official 2026-11-28 WorldQuant BRAIN dataset & operator utilization tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from worldquant_brain.multi_sim_client import (
    BRONZE_UNLOCKED_OPERATORS,
    CURATED_DATASET_FIELDS,
    find_locked_bronze_operators,
)
from worldquant_brain.alpha_miner import (
    P63_OFFICIAL_OPERATOR_AND_UNIV1_SEEDS,
    validate_candidate_expression,
)


def test_p63_official_audit_manifest_has_14_datasets_and_66_operators():
    audit_path = ROOT / "docs" / "references" / "BRAIN_OFFICIAL_DATASETS_OPERATORS_AUDIT_2026_11_28.json"
    data = json.loads(audit_path.read_text(encoding="utf-8"))
    assert data["datasets_total"] == 14
    assert len(data["datasets"]) == 14
    assert data["datasets"]["univ1"]["value_score"] == 3
    assert data["operators_total_unlocked_bronze"] == 66
    assert "sentiment1" in data["unavailable_on_current_bronze_usa_top3000_d1"]


def test_p63_curated_fields_include_univ1_and_no_flag_metadata():
    assert "univ1" in CURATED_DATASET_FIELDS
    assert "topsp500" in CURATED_DATASET_FIELDS["univ1"]
    for ds, fields in CURATED_DATASET_FIELDS.items():
        for f in fields:
            assert not f.endswith("_flag"), f"Metadata flag field leaked in {ds}: {f}"


def test_p63_headless_default_datasets_clean_and_comprehensive():
    hb = ((ROOT / "scripts" / "headless_brain_miner.py").read_text(encoding="utf-8") + "\n" + (ROOT / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8"))
    assert '"sentiment1"' not in hb
    for ds in ("univ1", "model16", "socialmedia8", "model51", "news18", "socialmedia12", "option9", "fundamental2", "pv13"):
        assert f'"{ds}"' in hb, f"Missing unlocked dataset {ds} in headless_brain_miner.py"


def test_p63_alpha_miner_has_no_winsorize_rank_noop_or_locked_ts_ir():
    am = (ROOT / "worldquant_brain" / "alpha_miner.py").read_text(encoding="utf-8")
    assert "winsorize(rank(" not in am
    assert '"ts_ir("' not in am


def test_p63_seeds_are_100_percent_bronze_valid_and_activate_new_operators():
    assert len(P63_OFFICIAL_OPERATOR_AND_UNIV1_SEEDS) >= 7
    joined = " ".join(s["expression"] for s in P63_OFFICIAL_OPERATOR_AND_UNIV1_SEEDS)
    for expected_op in (
        "ts_arg_max(",
        "ts_arg_min(",
        "ts_step(",
        "ts_count_nans(",
        "ts_covariance(",
        "normalize(",
        "scale(",
        "is_nan(",
        "group_backfill(",
        "vec_avg(",
        "densify(",
    ):
        assert expected_op in joined, f"Expected Bronze operator {expected_op} not activated in P63 seeds"
    for seed in P63_OFFICIAL_OPERATOR_AND_UNIV1_SEEDS:
        expr = seed["expression"]
        locked = find_locked_bronze_operators(expr)
        assert locked == [], f"Locked operator(s) {locked} found in seed {seed['domain']}: {expr}"
        ok, reason = validate_candidate_expression(expr)
        assert ok, f"Seed {seed['domain']} failed validation: {reason}"
