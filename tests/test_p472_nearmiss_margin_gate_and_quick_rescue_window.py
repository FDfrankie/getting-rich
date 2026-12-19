"""Unit tests for P472 NEAR_MISS margin gate and STAGE2_QUICK_RESCUE routing."""
from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch


def test_p472_classify_verdict_accepts_sub_7bps_margin_as_near_miss() -> None:
    from worldquant_brain.two_stage_funnel import classify_verdict

    with patch.dict(os.environ, {"BRAIN_CONSULTANT_MODE": "true"}, clear=False):
        verdict, _ = classify_verdict(
            {
                "sharpe": 1.42,
                "fitness": 0.92,
                "turnover": 0.18,
                "margin": 0.00058,
                "checks_passed": True,
                "failed_checks": [],
                "settings": {"region": "EUR", "delay": 1},
            }
        )
        assert verdict == "NEAR_MISS"

        verdict_hi_to, _ = classify_verdict(
            {
                "sharpe": 1.38,
                "fitness": 0.78,
                "turnover": 0.34,
                "margin": 0.00038,
                "checks_passed": True,
                "failed_checks": [],
                "settings": {"region": "IND", "delay": 1},
            }
        )
        assert verdict_hi_to == "NEAR_MISS"

        verdict_tiny_margin, _ = classify_verdict(
            {
                "sharpe": 1.30,
                "fitness": 0.90,
                "turnover": 0.15,
                "margin": 0.00020,
                "checks_passed": True,
                "failed_checks": [],
                "settings": {"region": "USA", "delay": 1},
            }
        )
        assert verdict_tiny_margin == "REJECTED"


def test_p472_miner_service_quick_rescue_window_widened() -> None:
    root = Path(__file__).resolve().parent.parent
    src = (root / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
    assert "_q_sh >= 1.35 and _q_fit >= 0.80 and (0.01 <= _q_to <= 0.70)" in src
