from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from notifications import line_bot_handler as lbh
from worldquant_brain import account_telemetry as at
from worldquant_brain import catalog_value_prior as cvp
from worldquant_brain import osmosis_and_superalpha_optimizer as oso
from worldquant_brain import pre_submission_gate as psg
from worldquant_brain import telemetry_contract as tc


def test_pp_and_sa_daily_quota_resolvers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BRAIN_POWER_POOL_DAILY_QUOTA", raising=False)
    monkeypatch.delenv("BRAIN_SUPERALPHA_DAILY_QUOTA", raising=False)
    assert psg.resolve_effective_power_pool_daily_quota() == 2
    assert psg.resolve_effective_superalpha_daily_quota() == 1
    monkeypatch.setenv("BRAIN_POWER_POOL_DAILY_QUOTA", "3")
    assert psg.resolve_effective_power_pool_daily_quota() == 3
    monkeypatch.setenv("BRAIN_POWER_POOL_DAILY_QUOTA", "-1")
    assert psg.resolve_effective_power_pool_daily_quota() == 0
    assert psg.resolve_effective_power_pool_daily_quota(override=2) == 2


def test_build_daily_quota_summary_label() -> None:
    s = tc.build_daily_quota_summary(regular_count=1, regular_cap=1, pp_count=1, pp_cap=2, sa_count=0, sa_cap=1)
    assert s["regular_remaining"] == 0
    assert s["pp_remaining"] == 1
    assert s["sa_remaining"] == 1
    assert s["label"] == "Regular 1/1 | PP 1/2 | SA 0/1"


def test_line_today_submissions_tracks_regular_pp_sa_independently(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BRAIN_MAX_DAILY_SUBMISSIONS", "1")
    monkeypatch.setenv("BRAIN_POWER_POOL_DAILY_QUOTA", "2")
    db_p = tmp_path / "alpha_vault.db"
    con = sqlite3.connect(str(db_p))
    con.execute("CREATE TABLE brain_daily_submissions (alpha_id TEXT, submitted_date TEXT, created_at TEXT, submission_type TEXT)")
    from zoneinfo import ZoneInfo
    qday = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
    con.executemany(
        "INSERT INTO brain_daily_submissions VALUES (?, ?, ?, ?)",
        [
            ("R1", qday, "2026-12-28T06:00:00+00:00", "REGULAR"),
            ("P1", qday, "2026-12-28T06:05:00+00:00", "POWER_POOL_PURE"),
            ("S1", qday, "2026-12-28T06:10:00+00:00", "SUPERALPHA"),
        ],
    )
    con.commit()
    con.close()
    res = lbh._load_today_brain_submissions(tmp_path, state_dir=tmp_path)
    assert res["regular_count"] == 1
    assert res["pp_count"] == 1
    assert res["sa_count"] == 1
    assert res["pp_cap"] == 2
    assert res["quota_summary_label"] == "Regular 1/1 | PP 1/2 | SA 1/1"
    line = at.format_account_progress_line(
        {"ok": True, "level": "GOLD", "pyramid_filled": 5, "pyramid_total": 31, "osmosis_regions": 2, "osmosis_score": 0.0, "next_goal": {"next_target": "Expert", "gaps": ["缺主題"]}},
        submitted_count=43,
        today_count=res["count"],
        daily_cap=res["daily_cap"],
        quota_summary_label=res["quota_summary_label"],
    )
    assert "Regular 1/1 | PP 1/2 | SA 1/1" in line


def test_submit_api_and_miner_pp2_source_wiring() -> None:
    sub_src = Path("worldquant_brain/submit_api.py").read_text(encoding="utf-8")
    assert "resolve_effective_power_pool_daily_quota" in sub_src
    assert "_run_pp_pure_backfill_p595" in sub_src
    assert "POWER_POOL_{eff_scope}_DAILY_QUOTA_REACHED ({pp_day}/{_pp_daily_cap_q})" in sub_src
    assert "/users/self/osmosis/summary" in sub_src
    assert "/users/self/osmosis-summary" not in sub_src
    ms_src = Path("worldquant_brain/miner_service.py").read_text(encoding="utf-8")
    assert "NOT IN ('POWER_POOL_PURE', 'SUPERALPHA')" in ms_src
    assert "power_pool_pure_today" in ms_src


def test_catalog_value_prior_blue_ocean_beats_crowded_pv1() -> None:
    bo = cvp.get_high_value_blue_ocean_datasets("USA", 0, min_vs=4.0, max_apf=10.0, limit=10)
    assert len(bo) >= 1
    m_pv1 = cvp.compute_catalog_value_multiplier("USA", 1, "pv1", min_mult=0.80, max_mult=1.35)
    m_bo = cvp.compute_catalog_value_multiplier("USA", 0, bo[0]["id"], min_mult=0.80, max_mult=1.35)
    assert m_pv1 < 1.0
    assert m_bo > m_pv1
    assert cvp.compute_catalog_value_multiplier("USA", 1, "univ_test", min_mult=0.80, max_mult=1.35) == 0.80


def test_osmosis_allocation_plan_exact_100k_and_ic_exclusion(tmp_path: Path) -> None:
    alphas = []
    for i in range(12):
        alphas.append({
            "alpha_id": f"U{i}",
            "region": "USA",
            "delay": 1,
            "sharpe": 2.5 - i * 0.05,
            "fitness": 1.6 - i * 0.04,
            "turnover": 0.12,
            "ic_sharpe": 2.2 - i * 0.05,
        })
    alphas.append({"alpha_id": "BAD_IC", "region": "USA", "delay": 1, "sharpe": 2.0, "fitness": 1.2, "turnover": 0.2, "ic_sharpe": 0.5})
    for i in range(7):
        alphas.append({"alpha_id": f"E{i}", "region": "EUR", "delay": 1, "sharpe": 2.0, "fitness": 1.2, "turnover": 0.1, "ic_sharpe": 1.6})

    out_p = tmp_path / "osmosis_allocation_plan.json"
    plan = oso.build_osmosis_allocation_plan(alphas, target_lock_est="2027-01-03T23:59:00-05:00", output_path=out_p)
    assert out_p.is_file()
    assert plan["eligible_scope_count"] == 1
    usa = plan["scopes"]["USA_D1"]
    assert usa["status"] == "READY"
    assert usa["sum_points"] == 100000
    assert sum(x["points"] for x in usa["allocations"]) == 100000
    assert "BAD_IC" in [e["alpha_id"] for e in usa["excluded_ic60"]]
    assert "BAD_IC" not in [x["alpha_id"] for x in usa["allocations"]]
    eur = plan["scopes"]["EUR_D1"]
    assert eur["status"] == "NEEDS_3_MORE_ALPHAS"
    assert eur["gap_raw"] == 3


def test_osmosis_sunday_reminder_dedup(tmp_path: Path) -> None:
    plan = {
        "ok": True,
        "target_lock_est": "2027-01-03T23:59:00-05:00",
        "eligible_scope_count": 2,
        "required_scopes": 3,
        "scope_budget_points": 100000,
        "scopes": {},
    }
    st_p = tmp_path / "osm_rem.json"
    now_sun = datetime(2027, 1, 3, 20, 0, 0, tzinfo=timezone.utc)
    fire1, msg1 = lbh.should_send_osmosis_sunday_reminder(plan, now_utc=now_sun, state_path=st_p)
    fire2, _ = lbh.should_send_osmosis_sunday_reminder(plan, now_utc=now_sun, state_path=st_p)
    assert fire1 is True and "2/3" in msg1
    assert fire2 is False


def test_crypto_local_market_cache_and_stale_order_guard() -> None:
    msr_src = Path("crypto_trading/multi_symbol_runner.py").read_text(encoding="utf-8")
    assert "local_cache_dir" in msr_src
    assert 'loc_n >= repo_n' in msr_src
    br_src = Path("crypto_trading/bot_runner.py").read_text(encoding="utf-8")
    assert "CANCELLED_STALE_FLAT" in br_src


def test_account_telemetry_uses_live_osmosis_summary_endpoint() -> None:
    src = Path("worldquant_brain/account_telemetry.py").read_text(encoding="utf-8")
    assert "/users/self/osmosis/summary" in src
    assert "/users/self/osmosis-summary" not in src
    assert "osmosis_allocated_scopes" in src
    assert "daily_osmosis_rank" in src
