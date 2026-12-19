"""Unit tests for P475 adaptive region ring dedup and watchdog secondary profile wiring."""
from __future__ import annotations

from pathlib import Path

from worldquant_brain.alpha_factory_v2 import AdaptivePyramidFeedbackScheduler


def test_p475_adaptive_weighted_ring_deduplicates_input_and_tails_cooled_regions() -> None:
    sched = AdaptivePyramidFeedbackScheduler(cache_ttl_sec=600.0)
    sched._last_ts = 1e18
    sched._snapshot = {
        "ranked_regions": ["EUR", "EUR", "GLB", "USA", "USA"],
        "region_scores": {
            "EUR": {"score": 1.2, "cooled_down": False},
            "GLB": {"score": 0.9, "cooled_down": False},
            "USA": {"score": 0.1, "cooled_down": True},
        },
    }
    ring = sched.build_weighted_ring(["EUR", "EUR", "GLB", "USA", "USA"])
    assert ring.count("USA") == 1
    assert ring[-1] == "USA"
    assert ring[0] == "EUR"
    assert ring[1] == "GLB"
    assert ring.count("EUR") <= 4
    assert ring.count("GLB") <= 4


def test_p475_watchdog_populates_crypto_secondary_profiles_for_same_symbol_families() -> None:
    root = Path(__file__).resolve().parent.parent
    src = (root / "scripts" / "watchdog_check.ps1").read_text(encoding="utf-8")
    assert "$secProfList = @()" in src
    assert '$secEntry = "${pName}:${sNorm}:${tfNorm}"' in src
    assert "$env:CRYPTO_SECONDARY_PROFILES = if ($chosenSecProfiles)" in src
