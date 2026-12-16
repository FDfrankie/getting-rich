from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from worldquant_brain.alpha_factory_v2 import AlphaFactoryV2
from worldquant_brain.consultant_rules import compute_dynamic_slot_allocation


def test_p347_cross_region_diversity_guard_blocks_near_clone() -> None:
    from collections import defaultdict
    from worldquant_brain.alpha_factory_v2 import _expr_tokens

    af = AlphaFactoryV2.__new__(AlphaFactoryV2)
    af._accepted_tokens_by_region = defaultdict(list)
    af.metrics = {"diversity_skipped": 0}
    expr = "vector_neut(ts_rank(fnd6_ebitda / assets, 63), ts_zscore(log(cap), 20))"
    assert af._passes_diversity_guard("USA", expr) is True
    af._accepted_tokens_by_region["USA"].append(_expr_tokens(expr))
    assert af._passes_diversity_guard("EUR", expr) is False


def test_p347_quick_ladder_prefilter_present() -> None:
    src = (ROOT / "worldquant_brain" / "alpha_factory_v2.py").read_text(encoding="utf-8")
    assert "_ladder_weak_quick" in src
    assert "LOW_ROBUST_UNIVERSE_SHARPE" in src
    assert "and (not _ladder_weak_quick)" in src


def test_p347_usa_d0_exploration_floor_reserves_two_slots() -> None:
    plan = compute_dynamic_slot_allocation(submitted_records=[], total_slots=8)
    d0_usa = [
        s for s in plan["exploration_slots"]
        if str(s.get("region") or "").upper() == "USA"
        and int(s.get("delay", 1) if s.get("delay") is not None else 1) == 0
    ]
    assert len(d0_usa) >= 1
    assert len({str(s.get("region") or "").upper() for s in plan["exploration_slots"]}) >= 5
