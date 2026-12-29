from __future__ import annotations

import re
from pathlib import Path


def test_p406_miner_service_pack10_and_aimd8_knobs() -> None:
    root = Path(__file__).resolve().parent.parent
    src = (root / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
    assert "P406_5K_THROUGHPUT_PACK10_AIMD8" in src
    assert 'os.getenv("BRAIN_MAX_CONCURRENT_MULTISIMS", "8")' in src
    assert "_init_cap = _max_ms_cap" in src or "_init_cap = max(4, min(_max_ms_cap" in src
    assert (
        "_max_full_inflight = max(3, (dispatch_cap * 3) // 4) if dispatch_cap >= 4 else max(2, dispatch_cap - 1)" in src
        or "_max_full_inflight = max(2, min(3, dispatch_cap // 3)) if dispatch_cap >= 4 else max(1, dispatch_cap - 1)" in src
    )
    assert 'and (_producer_rr["ai_streak"] < _p420_ai_streak_cap)' in src
    assert 'os.getenv("BRAIN_MULTI_SIM_SAFE_BATCH_SIZE", "10")' in src
    assert "_ai_batch_cap = min(eff_batch, _ai_safe_cap)" in src
    assert "_ai_pad_cap = min(eff_batch, 10)" in src
    assert 'os.getenv("BRAIN_HEAVY_REGION_BATCH_SIZE", "8")' in src or 'os.getenv("BRAIN_HEAVY_REGION_BATCH_SIZE", "10")' in src
    assert 'os.getenv("BRAIN_GLB_BATCH_SIZE", "6")' in src or 'os.getenv("BRAIN_GLB_BATCH_SIZE", "8")' in src
    assert not re.search(r'BRAIN_MULTI_SIM_SAFE_BATCH_SIZE",\s*"6"', src)
