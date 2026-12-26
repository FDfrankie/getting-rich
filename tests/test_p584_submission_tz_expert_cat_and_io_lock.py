from __future__ import annotations

import json
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant_core import io_utils
from worldquant_brain import account_telemetry, auth_session, miner_service, post_mortem_repair, submit_api


def test_p584_io_utils_retries_permission_and_winerror32(tmp_path: Path) -> None:
    dst = tmp_path / "state.json"
    real_replace = os.replace
    calls = {"n": 0}

    def flaky_replace(src, target):
        calls["n"] += 1
        if calls["n"] == 1:
            raise PermissionError(13, "Access is denied", None, 5)
        if calls["n"] == 2:
            err = OSError(13, "Sharing violation")
            err.winerror = 32
            raise err
        return real_replace(src, target)

    with patch("quant_core.io_utils.os.replace", side_effect=flaky_replace), patch(
        "quant_core.io_utils.time.sleep"
    ):
        io_utils.atomic_write_json(dst, {"ok": True, "patch": "P584"}, max_retries=6)

    assert calls["n"] == 3
    assert json.loads(dst.read_text(encoding="utf-8")) == {"ok": True, "patch": "P584"}
    assert list(tmp_path.glob("*.tmp")) == []

    real_open = Path.open
    r_calls = {"n": 0}

    def flaky_open(self, mode="r", *args, **kwargs):
        if self == dst and "rb" in str(mode):
            r_calls["n"] += 1
            if r_calls["n"] <= 2:
                err = OSError(13, "Lock violation")
                err.winerror = 33
                raise err
        return real_open(self, mode, *args, **kwargs)

    with patch.object(Path, "open", flaky_open), patch("quant_core.io_utils.time.sleep"):
        blob = io_utils.atomic_read_bytes(dst, max_retries=5, base_delay=0.01)

    assert r_calls["n"] == 3
    assert json.loads(blob.decode("utf-8"))["patch"] == "P584"


def test_p584_state_writers_survive_transient_winerror5(tmp_path: Path) -> None:
    real_replace = os.replace
    state = {"n": 0}

    def flaky_once(src, target):
        state["n"] += 1
        if state["n"] % 2 == 1:
            raise PermissionError(13, "Access is denied", None, 5)
        return real_replace(src, target)

    with patch("quant_core.io_utils.os.replace", side_effect=flaky_once), patch(
        "quant_core.io_utils.time.sleep"
    ):
        p1 = tmp_path / "auth.json"
        auth_session._atomic_write_json_file(p1, {"authenticated": True})
        assert json.loads(p1.read_text(encoding="utf-8"))["authenticated"] is True

        p2 = tmp_path / "telemetry.json"
        account_telemetry._write_json_atomic(p2, {"tier": "GOLD"})
        assert json.loads(p2.read_text(encoding="utf-8"))["tier"] == "GOLD"

        p3 = tmp_path / "pm.json"
        post_mortem_repair._atomic_write_json(p3, {"survivors": 5})
        assert json.loads(p3.read_text(encoding="utf-8"))["survivors"] == 5

    assert state["n"] == 6
    assert list(tmp_path.glob("*.tmp")) == []


def test_p584_infer_submission_category_for_usa_d0_expert_gap() -> None:
    assert (
        submit_api._infer_submission_category(
            {
                "dataset_id": "fundamental_core",
                "expression": "group_rank(winsorize(divide(ts_backfill(sales, 60), add(abs(ts_backfill(assets, 60)), 1)), std=3.0), industry)",
            }
        )
        == "fundamental"
    )
    assert (
        submit_api._infer_submission_category(
            {"expression": "group_rank(winsorize(ts_delta(close, 5), std=3.0), subindustry)"}
        )
        == "pv"
    )
    assert (
        submit_api._infer_submission_category(
            {"category": "analyst", "expression": "rank(close)"}
        )
        == "analyst"
    )
    assert submit_api._infer_submission_category({"dataset_id": "model207", "expression": "rank(x)"}) == "model"


def test_p584_candidate_date_tz_self_heal_exposes_blz_style_row(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_p = tmp_path / "alpha_vault.db"
    with closing(sqlite3.connect(str(db_p))) as conn:
        conn.execute(
            "CREATE TABLE brain_candidate_pool (alpha_id TEXT PRIMARY KEY, expression TEXT NOT NULL, sharpe REAL NOT NULL, fitness REAL NOT NULL, turnover REAL NOT NULL, margin REAL NOT NULL, score REAL NOT NULL, candidate_date TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'PENDING', created_at TEXT NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE qualified_alpha_archive (alpha_id TEXT PRIMARY KEY, expression TEXT, settings_json TEXT, sharpe REAL, fitness REAL, turnover REAL, margin REAL, returns REAL, drawdown REAL, sub_universe_sharpe REAL, tier TEXT, submit_status TEXT, source TEXT, archived_at TEXT, updated_at TEXT)"
        )
        conn.execute(
            "CREATE TABLE brain_daily_submissions (alpha_id TEXT PRIMARY KEY, submitted_date TEXT NOT NULL, created_at TEXT NOT NULL, submission_type TEXT, region TEXT, delay INTEGER, pyramid_category TEXT)"
        )
        conn.execute(
            "INSERT INTO brain_candidate_pool VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "blzV5OxN",
                "winsorize(group_rank(ts_rank(cashflow_op, 20), industry), std=3.0)",
                1.69,
                1.17,
                0.1276,
                0.000953,
                50.0,
                "2026-12-27",
                "PENDING",
                "2026-12-26 16:43:08",
            ),
        )
        conn.execute(
            "INSERT INTO qualified_alpha_archive VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "blzV5OxN",
                "winsorize(group_rank(ts_rank(cashflow_op, 20), industry), std=3.0)",
                json.dumps({"region": "EUR", "delay": 1, "simulationMode": "FULL"}),
                1.69,
                1.17,
                0.1276,
                0.000953,
                0.08,
                0.04,
                1.2,
                "ELITE",
                "ARCHIVED",
                "MINER",
                "2026-12-26 16:43:08",
                "2026-12-26 16:43:08",
            ),
        )
        conn.commit()

    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "true")
    monkeypatch.setenv("BRAIN_MIN_SUBMIT_GAP_SECONDS", "0")

    class _FakeSubmit(submit_api.BrainSubmitAPIMixin):
        offline_mode = False

        def _quota_db(self):
            return str(db_p)

        def _today_taipei(self):
            return "2026-12-26"

        def _submit_order_mode(self):
            return "cluster_ladder"

        def _is_consultant_reserve(self, sharpe, fitness):
            return False

        def _ensure_qualified_archive_table(self, conn):
            return None

        def _ensure_daily_submission_pool_columns(self, conn):
            return None

        def archive_qualified_alpha(self, *args, **kwargs):
            return None

        def dedup_candidates_by_metric_signature(self, rows):
            return rows

        def _record_submit_rejection_and_prune(self, *args, **kwargs):
            return None

    client = _FakeSubmit()
    submitted_ids: list[str] = []

    def fake_submit(aid, **kwargs):
        submitted_ids.append(aid)
        return {"success": True, "status": "SUBMITTED", "alpha_id": aid}

    client.submit_alpha = fake_submit
    res = client.flush_daily_candidates(day_str="2026-12-26", max_daily_submissions=1)
    assert res and submitted_ids == ["blzV5OxN"]

    with closing(sqlite3.connect(str(db_p))) as conn:
        row = conn.execute("SELECT candidate_date, status FROM brain_candidate_pool WHERE alpha_id = 'blzV5OxN'").fetchone()
    assert row == ("2026-12-26", "SUBMITTED")


def test_p584_miner_backfill_uses_est_quota_day() -> None:
    src = (ROOT / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
    assert 'ZoneInfo("America/New_York")' in src
    assert 'today_str = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d")' not in src
