from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

TAIPEI_TZ = timezone(timedelta(hours=8))


def test_p356_report_1am_taipei_rollover(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("BRAIN_REPORT_RESET_HOUR", "1")
    from notifications.line_bot_handler import (
        _build_report_glossary,
        _resolve_brain_report_reset_hour,
        _update_and_load_cumulative_miner_stats,
    )

    assert _resolve_brain_report_reset_hour() == 1
    assert "台北 01:00 自動重計" in _build_report_glossary()

    dt_day1 = datetime(2026, 12, 16, 15, 48, tzinfo=TAIPEI_TZ)
    rec1 = _update_and_load_cumulative_miner_stats(
        tmp_path,
        {"batches": 10, "mined": 60, "completed": 50, "seeds_promoted": 5, "accepted": 1, "failed": 2},
        now_taipei_dt=dt_day1,
    )
    assert rec1["active_day"] == "2026-12-16"
    assert rec1["started_at_taipei"] == "2026-12-16 01:00"
    assert rec1["totals"]["mined"] == 60

    dt_after_midnight_before_1am = datetime(2026, 12, 17, 0, 35, tzinfo=TAIPEI_TZ)
    rec2 = _update_and_load_cumulative_miner_stats(
        tmp_path,
        {"batches": 12, "mined": 72, "completed": 60, "seeds_promoted": 6, "accepted": 1, "failed": 2},
        now_taipei_dt=dt_after_midnight_before_1am,
    )
    assert rec2["active_day"] == "2026-12-16"
    assert rec2["totals"]["mined"] == 72

    dt_after_1am = datetime(2026, 12, 17, 1, 5, tzinfo=TAIPEI_TZ)
    rec3 = _update_and_load_cumulative_miner_stats(
        tmp_path,
        {"batches": 13, "mined": 78, "completed": 65, "seeds_promoted": 7, "accepted": 1, "failed": 2},
        now_taipei_dt=dt_after_1am,
    )
    assert rec3["active_day"] == "2026-12-17"
    assert rec3["started_at_taipei"] == "2026-12-17 01:00"
    assert rec3["totals"]["mined"] == 6
    assert rec3["daily_history"]["2026-12-16"]["mined"] == 72


def test_default_report_reset_hour_is_1pm_taipei(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("BRAIN_REPORT_RESET_HOUR", raising=False)
    from notifications.line_bot_handler import (
        _build_report_glossary,
        _resolve_brain_report_reset_hour,
        _update_and_load_cumulative_miner_stats,
    )

    assert _resolve_brain_report_reset_hour() == 13
    assert "台北 13:00 自動重計" in _build_report_glossary()

    rec_am = _update_and_load_cumulative_miner_stats(
        tmp_path,
        {"batches": 5, "mined": 30, "completed": 25, "seeds_promoted": 2, "accepted": 0, "failed": 1},
        now_taipei_dt=datetime(2026, 12, 17, 12, 45, tzinfo=TAIPEI_TZ),
    )
    assert rec_am["active_day"] == "2026-12-16"
    assert rec_am["started_at_taipei"] == "2026-12-16 13:00"

    rec_pm = _update_and_load_cumulative_miner_stats(
        tmp_path,
        {"batches": 7, "mined": 42, "completed": 35, "seeds_promoted": 3, "accepted": 1, "failed": 1},
        now_taipei_dt=datetime(2026, 12, 17, 13, 5, tzinfo=TAIPEI_TZ),
    )
    assert rec_pm["active_day"] == "2026-12-17"
    assert rec_pm["started_at_taipei"] == "2026-12-17 13:00"
    assert rec_pm["totals"]["mined"] == 12
    assert rec_pm["daily_history"]["2026-12-16"]["mined"] == 30


def test_p356_consultant_rules_usa_d0_fundamental_and_risk_neut() -> None:
    from worldquant_brain.consultant_rules import (
        MASTER_30_PYRAMID_BLUEPRINT,
        compute_dynamic_slot_allocation,
        sanitize_v183_regional_settings,
    )

    assert ("USA", 0, "fundamental") in MASTER_30_PYRAMID_BLUEPRINT
    assert sanitize_v183_regional_settings({"region": "GLB"})["neutralization"] == "FAST"
    assert sanitize_v183_regional_settings({"region": "EUR"})["neutralization"] == "CROWDING"
    assert sanitize_v183_regional_settings({"region": "ASI"})["neutralization"] == "CROWDING"

    alloc = compute_dynamic_slot_allocation(
        [],
        unlocked_regions=("GLB", "ASI", "EUR", "JPN", "USA"),
        total_slots=8,
    )
    exp = alloc["exploration_slots"]
    regions = [s["region"] for s in exp]
    assert len(set(regions)) >= 4
    assert any(s["region"] == "USA" and int(s["delay"]) == 0 for s in exp)
    glb_slots = [s for s in exp if s["region"] == "GLB"]
    assert glb_slots and glb_slots[0]["neutralization"] == "FAST"


def test_p356_afv2_glb_heavy_cap_and_risk_neut_order() -> None:
    from worldquant_brain.alpha_factory_v2 import REGION_CONFIGS

    assert REGION_CONFIGS["GLB"]["neuts"][0] == "FAST"
    assert REGION_CONFIGS["ASI"]["neuts"][0] == "CROWDING"
    assert REGION_CONFIGS["EUR"]["neuts"][0] == "CROWDING"
    assert REGION_CONFIGS["USA"]["neuts"][0] == "CROWDING"
