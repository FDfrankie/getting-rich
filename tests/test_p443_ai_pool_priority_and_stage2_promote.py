"""Tests for P443 Gemini AI pool priority over local mining and Stage-2 FULL promotion ordering."""

from __future__ import annotations

import py_compile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MINER_PATH = REPO_ROOT / "worldquant_brain" / "miner_service.py"


def test_miner_service_compiles_cleanly() -> None:
    py_compile.compile(str(MINER_PATH), doraise=True)


def test_p443_stage2_promote_precedes_ai_pool_and_local_afv2() -> None:
    src = MINER_PATH.read_text(encoding="utf-8")
    assert "P443_AI_POOL_PRIORITY_AND_STAGE2_PROMOTE_FIRST" in src
    assert 'BRAIN_AI_POOL_PRIORITY_ONLY' in src
    idx_s2 = src.index("if not batch and stage2_full_promote_queue and ((_active_full_count < _max_full_inflight)")
    idx_ai = src.index("if not batch and _allow_ai_tuned_turn:")
    idx_afv2 = src.index('if not batch and (not _p570_local_free_only) and not _daily_sim_guard["conserve_mode"] and _afv2_holder.get("engine") is not None:')
    assert idx_s2 < idx_ai < idx_afv2


def test_p443_ai_priority_bypasses_streak_and_local_topup() -> None:
    src = MINER_PATH.read_text(encoding="utf-8")
    assert (
        "(datasets is None)\n                            if (_p443_ai_priority_only or _p599_prefer_ai)" in src
        or "(datasets is None)\n                            if _p443_ai_priority_only" in src
    )
    assert "if (not _p443_ai_priority_only) and _afv2_holder.get(\"engine\") is not None:" in src
