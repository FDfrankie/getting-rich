from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from worldquant_brain.miner_service import (
    _parse_failed_check_names,
    _suggest_remedies_for_checks,
    build_failed_checks_feedback,
    sync_vault_snapshot_to_drive,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

ENTRYPOINT_FILES = [
    "AGENTS.md",
    "CLAUDE.md",
    "GEMINI.md",
    "README.md",
    "docs/AI_QUANT_HOT_INDEX.md",
    "ai_tuned_alphas/README.md",
]


def test_playbook_exists_lf_and_pinned_at_all_entrypoints() -> None:
    playbook = REPO_ROOT / "docs/AI_ALPHA_YIELD_AND_TUNING_PLAYBOOK.md"
    assert playbook.exists()
    raw_playbook = playbook.read_bytes()
    assert not raw_playbook.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" not in raw_playbook
    playbook_text = raw_playbook.decode("utf-8")
    for required in ("安全紅線", "單一資源總地圖", "產出率提升"):
        assert required in playbook_text

    expected_prefix = "MANDATORY FIRST READ: docs/AI_ALPHA_YIELD_AND_TUNING_PLAYBOOK.md"
    for rel_path in ENTRYPOINT_FILES:
        target = REPO_ROOT / rel_path
        assert target.exists(), f"Missing entrypoint: {rel_path}"
        raw = target.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"BOM found in {rel_path}"
        assert b"\r\n" not in raw, f"CRLF found in {rel_path}"
        first_line = raw.decode("utf-8").splitlines()[0]
        assert expected_prefix in first_line, f"{rel_path} top line missing mandatory read pointer: {first_line!r}"


def test_parse_failed_check_names_and_remedies() -> None:
    checks = _parse_failed_check_names(
        "IS checks failed: CONCENTRATED_WEIGHT=FAIL, HIGH_TURNOVER=FAIL, LOW_2Y_SHARPE=FAIL",
        prod_corr=0.88,
    )
    assert "CONCENTRATED_WEIGHT" in checks
    assert "HIGH_TURNOVER" in checks
    assert "LOW_2Y_SHARPE" in checks
    assert "PROD_CORRELATION" in checks

    remedies = _suggest_remedies_for_checks(checks, "ASI")
    joined = " | ".join(remedies)
    assert "truncation" in joined
    assert "decay" in joined
    assert "CROWDING" in joined


def _init_mock_vault_db(db_path: Path, now_utc: datetime) -> None:
    stale_ts = (now_utc - timedelta(hours=72)).strftime("%Y-%m-%dT%H:%M:%SZ")
    fresh_ts = (now_utc - timedelta(hours=4)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with sqlite3.connect(str(db_path)) as conn:
        conn.executescript(
            """
            CREATE TABLE brain_candidate_pool (
                alpha_id TEXT PRIMARY KEY,
                expression TEXT,
                sharpe REAL,
                fitness REAL,
                turnover REAL,
                margin REAL,
                score REAL,
                candidate_date TEXT,
                status TEXT,
                created_at TEXT,
                self_correlation REAL,
                is_check_status TEXT
            );
            CREATE TABLE brain_rejected_alphas (
                alpha_id TEXT PRIMARY KEY,
                status TEXT,
                reason TEXT,
                rejected_at TEXT
            );
            CREATE TABLE brain_alpha_corr_cache (
                alpha_id TEXT PRIMARY KEY,
                prod_corr REAL,
                power_pool_corr REAL,
                local_self_corr REAL,
                updated_at TEXT
            );
            CREATE TABLE qualified_alpha_archive (
                alpha_id TEXT PRIMARY KEY,
                expression TEXT,
                settings_json TEXT,
                sharpe REAL,
                fitness REAL,
                turnover REAL,
                margin REAL,
                tier TEXT,
                updated_at TEXT
            );
            CREATE TABLE funnel_reference_db (
                sim_hash TEXT PRIMARY KEY,
                expression TEXT,
                skeleton TEXT,
                settings_json TEXT,
                dataset_id TEXT,
                probe TEXT,
                stage TEXT,
                alpha_id TEXT,
                outcome TEXT,
                reason TEXT,
                sharpe REAL,
                fitness REAL,
                turnover REAL,
                margin REAL,
                updated_at TEXT
            );
            CREATE TABLE alphas (
                brain_alpha_id TEXT,
                alpha_id TEXT,
                expression TEXT,
                region TEXT,
                universe TEXT,
                decay INTEGER,
                delay INTEGER,
                sharpe REAL,
                fitness REAL,
                turnover REAL,
                margin REAL,
                is_check_status TEXT,
                self_correlation REAL,
                production_correlation REAL,
                rejection_reason TEXT,
                rejection_code TEXT
            );
            """
        )
        conn.execute(
            """
            INSERT INTO brain_candidate_pool VALUES
            ('STALE001', 'rank(close)', 2.40, 1.85, 0.25, 0.0012, 1.0, '2026-12-07', 'PENDING', ?, 0.35, 'PASS'),
            ('FRESH002', 'rank(open)', 1.90, 1.40, 0.20, 0.0010, 0.9, '2026-12-12', 'PENDING', ?, 0.25, 'PASS'),
            ('FAIL003', 'ts_delta(close, 1)', 1.65, 1.10, 0.85, 0.0005, 0.7, '2026-12-12', 'FAILED_CHECKS', ?, 0.40, 'FAIL')
            """,
            (stale_ts, fresh_ts, fresh_ts),
        )
        conn.execute(
            """
            INSERT INTO brain_rejected_alphas VALUES
            ('FAIL003', 'FAILED_CHECKS', 'CONCENTRATED_WEIGHT=FAIL, HIGH_TURNOVER=FAIL', ?)
            """,
            (fresh_ts,),
        )
        conn.execute(
            """
            INSERT INTO brain_alpha_corr_cache VALUES
            ('STALE001', 0.95, 0.30, 0.35, ?)
            """,
            (stale_ts,),
        )
        conn.execute(
            """
            INSERT INTO qualified_alpha_archive VALUES
            ('STALE001', 'rank(close)', '{"region":"USA","universe":"TOP3000","decay":4,"neutralization":"SUBINDUSTRY"}', 2.40, 1.85, 0.25, 0.0012, 'POWER_POOL', ?)
            """,
            (stale_ts,),
        )
        conn.execute(
            """
            INSERT INTO alphas VALUES
            ('FAIL003', 'FAIL003', 'ts_delta(close, 1)', 'ASI', 'MINVOL1M', 2, 1, 1.65, 1.10, 0.85, 0.0005, 'FAIL', 0.40, 0.50, 'HIGH_TURNOVER=FAIL', 'FAILED_CHECKS')
            """
        )


def test_build_and_sync_failed_checks_feedback(tmp_path: Path) -> None:
    now_utc = datetime(2026, 12, 12, 12, 0, 0, tzinfo=timezone.utc)
    db_path = tmp_path / "vault.db"
    _init_mock_vault_db(db_path, now_utc)

    report = build_failed_checks_feedback(db_path, now_utc=now_utc, stale_hours=48.0, recent_limit=20)
    assert report["summary"]["stale_pending_count"] == 1
    assert report["summary"]["stale_pending_ids"] == ["STALE001"]
    assert report["summary"]["recent_failed_count"] >= 1

    stale_row = report["stale_pending_over_48h"][0]
    assert stale_row["alpha_id"] == "STALE001"
    assert stale_row["region"] == "USA"
    assert stale_row["expression"] == "rank(close)"
    assert "PROD_CORRELATION" in stale_row["failed_checks"]
    assert stale_row["settings"]["universe"] == "TOP3000"

    failed_row = next(r for r in report["recent_failed_checks"] if r["alpha_id"] == "FAIL003")
    assert failed_row["region"] == "ASI"
    assert "CONCENTRATED_WEIGHT" in failed_row["failed_checks"]
    assert "HIGH_TURNOVER" in failed_row["failed_checks"]
    assert any("truncation" in r or "decay" in r for r in failed_row["suggested_remedies"])

    status_path = tmp_path / "out" / "brain_pending_status.json"
    mirror_dir = tmp_path / "mirror"
    result = sync_vault_snapshot_to_drive(db_path, mirror_dir=mirror_dir, status_json_path=status_path)
    assert result["failed_checks_feedback_written"] is True
    assert result["stale_pending_count"] >= 0
    assert result["recent_failed_count"] >= 1

    feedback_path = status_path.parent / "brain_failed_checks_feedback.json"
    assert feedback_path.exists()
    raw = feedback_path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" not in raw
    parsed = json.loads(raw.decode("utf-8"))
    assert "summary" in parsed
    assert "stale_pending_over_48h" in parsed
    assert "recent_failed_checks" in parsed
