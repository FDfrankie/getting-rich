from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from worldquant_brain.consultant_rules import compute_dynamic_slot_allocation


def test_p343_dynamic_slot_allocation_enforces_region_diversity() -> None:
    alloc = compute_dynamic_slot_allocation(
        submitted_records=[],
        unlocked_regions=["USA", "GLB", "ASI", "JPN", "EUR", "IND", "GBR", "CHN"],
        total_slots=8,
    )
    explore = alloc["exploration_slots"]
    assert len(explore) == 5
    regions = [s["region"] for s in explore]
    assert len(set(regions)) >= 3, f"Expected >=3 distinct regions with USA D0 priority, got {regions}"
    assert regions.count("GLB") <= 1


def test_p343_miner_consec_fail_recovery_never_clears_429_block_or_burns_auth_on_timeout() -> None:
    src = (ROOT / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
    idx = src.index('if _consec_zero["count"] >= 3:')
    block = src[idx : idx + 3800]
    assert "client._clear_auth_429_block()" not in block
    assert "multi_sim_timeout" in block.lower()
    assert "_probe_status in (401, 403)" in block


def test_p343_multi_sim_does_not_binary_split_on_timeout() -> None:
    src = (ROOT / "worldquant_brain" / "multi_sim_client.py").read_text(encoding="utf-8")
    assert '("MULTI_SIM_TIMEOUT" not in err_msg)' in src
    assert "_is_slow_timeout" not in src
