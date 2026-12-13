"""Unit tests for P249 Full-10 Padding on AI_TUNED_POOL_BRIDGE & STAGE2_FULL_PROMOTE."""
from __future__ import annotations

from pathlib import Path


def test_miner_service_has_p249_full10_padding_hooks() -> None:
    ms_path = Path(__file__).resolve().parent.parent / "worldquant_brain" / "miner_service.py"
    raw = ms_path.read_bytes()
    assert b"\r\n" not in raw, "miner_service.py must stay strict LF"
    text = raw.decode("utf-8")
    assert "P249_PAD_AI_TUNED_FULL10" in text
    assert "P249_PAD_STAGE2_FULL10" in text


def test_p249_top_up_full_batch_preserves_ai_tuned_item_and_fills_to_10(tmp_path: Path) -> None:
    from worldquant_brain.alpha_factory_v2 import AlphaFactoryV2, _sanitize_settings

    af = AlphaFactoryV2(tmp_path / "p249_test.db", batch_size=10, target_usable_per_day=100)
    sett = _sanitize_settings(
        "JPN",
        neut="SUBINDUSTRY",
        decay=4,
        quick_mode=False,
        delay=1,
        dataset_id="fundamental6",
        nan_handling="ON",
    )
    ai_tuned_single = [
        {
            "expression": "group_rank(fnd6_ebitda / cap, industry)",
            "settings": dict(sett),
            "stage": "AI_TUNED_RESCUE",
            "dataset_id": "fundamental6",
        }
    ]
    catalog = {"JPN": {"fundamental6": [f"fnd6_field_{i}" for i in range(1, 25)]}}
    padded = af._top_up_full_batch(ai_tuned_single, catalog, 10)
    assert len(padded) == 10
    assert padded[0]["stage"] == "AI_TUNED_RESCUE"
    assert all(x["settings"]["simulationMode"] == "FULL" for x in padded)
    assert all(x["settings"]["region"] == "JPN" and x["settings"]["neutralization"] == "SUBINDUSTRY" for x in padded)
