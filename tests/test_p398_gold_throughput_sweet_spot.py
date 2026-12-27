from __future__ import annotations

import ast
from pathlib import Path


def test_p398_gold_throughput_defaults_applied() -> None:
    target = Path(__file__).resolve().parents[1] / "worldquant_brain" / "miner_service.py"
    src = target.read_text(encoding="utf-8")
    ast.parse(src, filename=str(target))
    is_p406 = "P406_5K_THROUGHPUT_PACK10_AIMD8" in src
    assert ("P398_GOLD_THROUGHPUT_SWEET_SPOT" in src) or is_p406
    if is_p406:
        assert 'os.getenv("BRAIN_MULTI_SIM_SAFE_BATCH_SIZE", "10") or "10"' in src
        assert 'os.getenv("BRAIN_MAX_CONCURRENT_MULTISIMS", "8") or "8"' in src
        assert "_init_cap = _max_ms_cap" in src or "_init_cap = max(4, min(_max_ms_cap" in src
        assert '_producer_rr["ai_streak"] < _p420_ai_streak_cap' in src
        assert "_ai_pad_cap = min(eff_batch, 10)" in src
    else:
        assert 'os.getenv("BRAIN_MULTI_SIM_SAFE_BATCH_SIZE", "6") or "6"' in src
        assert 'os.getenv("BRAIN_MAX_CONCURRENT_MULTISIMS", "4") or "4"' in src
        assert "_init_cap = min(3, _max_ms_cap)" in src
        assert "_max_full_inflight = max(1, (dispatch_cap + 1) // 2) if dispatch_cap >= 3 else 1" in src
        assert '_producer_rr["ai_streak"] < 2' in src
        assert "_ai_pad_cap = min(eff_batch, 6)" in src


def test_p398_overloaded_defaults_removed() -> None:
    target = Path(__file__).resolve().parents[1] / "worldquant_brain" / "miner_service.py"
    src = target.read_text(encoding="utf-8")
    assert ("_init_cap = min(6, _max_ms_cap)" not in src) or ("P406_5K_THROUGHPUT_PACK10_AIMD8" in src)
