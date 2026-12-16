from __future__ import annotations

from pathlib import Path


def test_p361_miner_service_recomputes_live_dynamic_slot_allocation() -> None:
    root = Path(__file__).resolve().parents[1]
    src = (root / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
    assert "P361_LIVE_DYNAMIC_SLOT_ALLOCATION" in src
    assert "if _cons_active and not _dynamic_slot_allocation:" not in src
    assert "_live_alloc = compute_dynamic_slot_allocation(" in src
