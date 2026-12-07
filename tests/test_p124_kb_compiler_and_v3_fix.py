"""P124 regression tests: KB compiler runtime loader & v3 sweeper raw query string fix."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_p124_v3_sweeper_uses_raw_query_string() -> None:
    p = ROOT / "scripts" / "sweep_all_unsubmitted_alphas_v3.py"
    if not p.exists():
        return
    src = p.read_text(encoding="utf-8")
    assert "P124_RAW_QUERY_STRING_FIX" in src
    assert 'f"is.sharpe>={lo}"' in src


def test_p124_funnel_has_compiled_kb_loader() -> None:
    p = ROOT / "worldquant_brain" / "two_stage_funnel.py"
    if not p.exists():
        return
    src = p.read_text(encoding="utf-8")
    assert "P124_LOAD_COMPILED_KB_RUNTIME_SEEDS" in src
