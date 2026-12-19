from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from worldquant_brain.consultant_rules import (
    MASTER_30_PYRAMID_BLUEPRINT,
    compute_dynamic_slot_allocation,
    compute_pyramid_coverage,
)


def test_p455_pyramid_coverage_derives_category_from_dataset_id() -> None:
    submitted = [
        {"region": "USA", "delay": 1, "dataset_id": "fundamental6"},
        {"region": "USA", "delay": 1, "dataset_id": "fundamental2"},
        {"region": "USA", "delay": 1, "dataset_id": "fundamental90"},
    ]
    cov = compute_pyramid_coverage(submitted)
    assert cov["total_blueprint_pyramids"] == len(MASTER_30_PYRAMID_BLUEPRINT)
    assert cov["filled_pyramids"] == 1
    alloc = compute_dynamic_slot_allocation(submitted, unlocked_regions=["USA", "GLB", "EUR"], total_slots=8)
    assert alloc["coverage_summary"]["filled_pyramids"] == cov["filled_pyramids"]
    assert alloc["coverage_summary"]["total_blueprint_pyramids"] == cov["total_blueprint_pyramids"]


def test_p455_miner_service_uses_submitted_vault_alphas_for_pyramid_ssot() -> None:
    src = (ROOT / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
    assert "_submitted_vault_alphas" in src
    assert "WHERE UPPER(COALESCE(status, '')) = 'SUBMITTED'" in src
    assert "_live_cov = compute_pyramid_coverage(_submitted_vault_alphas)" in src
