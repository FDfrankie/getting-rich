"""P120 tests: v180-v183 survey integration (KOR/HKG/TWN 3X unlock, D0 2.69/1.50, STAGE2_FULL_PROMOTE-only gate)."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from worldquant_brain.consultant_rules import (
    P120_OFFICIAL_D0_MIN_FITNESS,
    P120_OFFICIAL_D0_MIN_SHARPE,
    get_effective_unlocked_regions,
    is_kor_hkg_twn_campaign_active,
    sanitize_v183_regional_settings,
)

ROOT = Path(__file__).resolve().parent.parent


def test_p120_kor_hkg_twn_campaign_unlock_and_max_trade() -> None:
    assert is_kor_hkg_twn_campaign_active(datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)) is True
    regs = get_effective_unlocked_regions()
    for r in ("KOR", "TWN", "HKG", "ASI", "USA"):
        assert r in regs
    s = sanitize_v183_regional_settings({"region": "KOR", "delay": 1})
    assert s["maxTrade"] == "ON"


def test_p120_official_d0_thresholds() -> None:
    assert P120_OFFICIAL_D0_MIN_SHARPE == 2.69
    assert P120_OFFICIAL_D0_MIN_FITNESS == 1.50


def test_p120_miner_service_only_waits_stage2_full_promote() -> None:
    src = (ROOT / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
    assert "P120_ONLY_WAIT_STAGE2_FULL_PROMOTE" in src
    assert "job_type = 'STAGE2_FULL_PROMOTE'" in src
