from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from crypto_trading.maker_execution_engine import (
    MakerExecutionConfig,
    MakerFirstExecutionStateMachine,
    MakerOrderState,
)
from observability import pnl_attribution as pa
from worldquant_brain import catalog_value_prior as cvp
from worldquant_brain import miner_service as ms
from worldquant_brain.submit_api import BrainSubmitAPIMixin


class _FakeSubmitClient(BrainSubmitAPIMixin):
    def __init__(self, db_path: Path) -> None:
        self.db_path = str(db_path)
        self.offline_mode = True
        self.is_authenticated = False
        self._last_flush_debug = {}
        self.submitted_ids: list[str] = []

    def _quota_db(self) -> str:
        return self.db_path

    def _today_taipei(self) -> str:
        return "2026-12-28"

    def _is_server_quota_exhausted(self, day_str: str | None = None) -> bool:
        return False

    def _submit_order_mode(self) -> str:
        return "cluster_ladder"

    def submit_alpha(self, alpha_id: str, **kwargs):
        self.submitted_ids.append(str(alpha_id))
        return {"success": True, "status": "SUBMITTED", "alpha_id": alpha_id, "region": "EUR"}


def test_submit_api_pp_backfill_row_factory_promotes_eur_and_bypasses_slot2_buffer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "true")
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.setenv("BRAIN_MAX_DAILY_SUBMISSIONS", "1")
    monkeypatch.setenv("BRAIN_POWER_POOL_DAILY_QUOTA", "2")
    monkeypatch.setenv("BRAIN_SLOT2_MIN_BUFFER", "2")
    monkeypatch.setenv("BRAIN_MIN_SUBMIT_INTERVAL_SEC", "0")
    db_p = tmp_path / "vault.db"
    con = sqlite3.connect(str(db_p))
    con.execute(
        "CREATE TABLE brain_candidate_pool (alpha_id TEXT PRIMARY KEY, expression TEXT, sharpe REAL, fitness REAL, turnover REAL, margin REAL, score REAL, candidate_date TEXT, status TEXT, created_at TEXT, self_correlation REAL)"
    )
    con.execute(
        "CREATE TABLE qualified_alpha_archive (alpha_id TEXT PRIMARY KEY, expression TEXT, settings_json TEXT, sharpe REAL, fitness REAL, turnover REAL, margin REAL, returns REAL, drawdown REAL, sub_universe_sharpe REAL, tier TEXT, submit_status TEXT, source TEXT, archived_at TEXT, updated_at TEXT)"
    )
    con.execute(
        "CREATE TABLE brain_alpha_corr_cache (alpha_id TEXT PRIMARY KEY, prod_corr REAL, power_pool_corr REAL, local_self_corr REAL, updated_at TEXT)"
    )
    con.execute(
        "CREATE TABLE brain_daily_submissions (alpha_id TEXT PRIMARY KEY, submitted_date TEXT, created_at TEXT, submission_type TEXT, region TEXT, delay INTEGER, pyramid_category TEXT)"
    )
    con.execute(
        "INSERT INTO brain_candidate_pool VALUES ('EUR_PP1', 'winsorize(rank(ts_delta(close, 5)), std=3.0)', 1.84, 0.52, 0.43, 0.001, 5.0, '2026-12-24', 'LOW_VF_STANDBY', '2026-12-24T00:00:00Z', 0.2)"
    )
    con.execute(
        "INSERT INTO qualified_alpha_archive VALUES ('EUR_PP1', 'winsorize(rank(ts_delta(close, 5)), std=3.0)', '{\"region\":\"EUR\",\"delay\":1,\"universe\":\"TOP2500\",\"simulationMode\":\"FULL\"}', 1.84, 0.52, 0.43, 0.001, 0.1, 0.05, 1.0, 'BRONZE', 'ARCHIVED', 'MINER', '2026-12-24T00:00:00Z', '2026-12-24T00:00:00Z')"
    )
    con.execute(
        "INSERT INTO brain_alpha_corr_cache VALUES ('EUR_PP1', 0.67, 0.29, 0.25, '2026-12-24T00:00:00Z')"
    )
    con.commit()
    con.close()

    client = _FakeSubmitClient(db_p)
    client.flush_daily_candidates(day_str="2026-12-28", max_daily_submissions=1)
    assert "EUR_PP1" in client.submitted_ids


def test_maker_execution_engine_ioc_thr6_and_urgent_ttl90() -> None:
    cfg = MakerExecutionConfig(enable_urgency_ioc=True)
    assert cfg.ioc_urgency_bps_threshold == 6.0
    assert cfg.urgent_order_ttl_sec == 90.0
    sm = MakerFirstExecutionStateMachine(cfg)
    st = MakerOrderState(
        symbol="ETH/USDT",
        side="BUY",
        target_qty=1.0,
        remaining_qty=1.0,
        limit_price=1600.0,
        arrival_mid=1600.0,
        replaces_count=3,
        status="WORKING",
    )
    dec = sm.evaluate_reprice(st, 1599.9, 1600.1, 10.0, 10.0, tick_size=0.1, elapsed_sec=95.0, urgency_bps=7.0)
    assert dec["action"] == "CROSS_IOC"
    assert dec["reason"] == "TTL_EXHAUSTED_URGENCY_IOC"


def test_bot_runner_and_exporter_p596_source_guards() -> None:
    br_src = Path("crypto_trading/bot_runner.py").read_text(encoding="utf-8")
    assert "SET state = 'CANCELLED_STALE_FLAT' WHERE symbol = ? AND UPPER(state) = 'ACKNOWLEDGED'" in br_src
    assert "SOFT_UNWIND_1BAR_COOLDOWN" in br_src
    assert "_allow_donchian_exit = int(getattr(self, \"_bars_held\", 0) or 0) >= 1" in br_src
    assert "self._be_peak_fav >= (3.0 * atr_pct)" in br_src
    assert "_dw_ord = round(abs(float(amount) * float(_exec_price)) / _eq_fb, 6)" in br_src

    ex_src = Path("scripts/export_crypto_pnl_to_drive.py").read_text(encoding="utf-8")
    assert "post_p596_cohort" in ex_src
    lb_src = Path("notifications/line_bot_handler.py").read_text(encoding="utf-8")
    assert "新區間(P596+)" in lb_src


def test_miner_superalpha_gold_reason_and_wakeup_flush(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.setenv("BRAIN_SUPERALPHA_ENABLED", "false")
    res = ms.maybe_run_daily_super_alpha(object(), tmp_path / "vault.db")
    assert res["ran"] is False
    assert res["reason"] == "SUPERALPHA_DISABLED_UNTIL_EXPERT_PERMISSIONED"
    ms_src = Path("worldquant_brain/miner_service.py").read_text(encoding="utf-8")
    assert "_flush_pending_if_due()" in ms_src
    assert '"superalpha_status"' in ms_src


def test_pnl_attribution_concat_sort_false() -> None:
    src = Path("observability/pnl_attribution.py").read_text(encoding="utf-8")
    assert src.count("axis=1, sort=False") >= 2


def test_osmosis_scope_boost_eur_d1() -> None:
    assert cvp.get_osmosis_scope_boost("EUR", 1) == pytest.approx(1.45, abs=1e-4)
    assert cvp.get_osmosis_scope_boost("USA", 0) == 1.0
    assert cvp.get_osmosis_scope_boost("IND", 1) == 1.0
