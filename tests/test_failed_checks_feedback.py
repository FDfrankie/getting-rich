"""Unit tests for failed_checks_exporter."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from worldquant_brain.failed_checks_exporter import (
    export_failed_checks_feedback,
    triage_stale_pending,
)


def _make_mock_db(db_path: Path) -> None:
    now = datetime.now(timezone.utc)
    old_ts = (now - timedelta(hours=120)).isoformat()
    fresh_ts = (now - timedelta(hours=2)).isoformat()
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE brain_candidate_pool (
                alpha_id TEXT PRIMARY KEY,
                status TEXT,
                region TEXT,
                expression TEXT,
                sharpe REAL,
                fitness REAL,
                turnover REAL,
                margin REAL,
                fail_reason TEXT,
                created_at TEXT,
                updated_at TEXT
            )
            """
        )
        conn.execute(
            "INSERT INTO brain_candidate_pool VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            ("FAIL001", "FAILED_CHECKS", "ASI", "rank(close)", 1.78, 1.03, 0.20, 0.00067, "CONCENTRATED_WEIGHT; LOW_2Y_SHARPE", fresh_ts, fresh_ts),
        )
        conn.execute(
            "INSERT INTO brain_candidate_pool VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            ("FAIL002", "FAILED_CORR", "EUR", "rank(open)", 2.10, 1.25, 0.15, 0.00090, "PROD_CORRELATION=0.81", fresh_ts, fresh_ts),
        )
        conn.execute(
            "INSERT INTO brain_candidate_pool VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            ("STALE01", "PENDING", "USA", "rank(cap)", 2.82, 2.40, 0.14, 0.00144, "CONCENTRATED_WEIGHT", old_ts, old_ts),
        )
        conn.execute(
            "INSERT INTO brain_candidate_pool VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            ("FRESH01", "PENDING", "JPN", "rank(volume)", 1.52, 2.45, 0.03, 0.01899, "", fresh_ts, fresh_ts),
        )
        conn.commit()


def test_export_and_triage(tmp_path: Path) -> None:
    db_path = tmp_path / "alpha_vault.db"
    out_json = tmp_path / "failed_checks_feedback.json"
    _make_mock_db(db_path)

    rep = export_failed_checks_feedback(db_path, out_json, stale_hours=48.0)
    assert out_json.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["failure_code_counts"]["CONCENTRATED_WEIGHT"] == 1
    assert loaded["failure_code_counts"]["LOW_2Y_SHARPE"] == 1
    assert loaded["failure_code_counts"]["PROD_CORRELATION"] == 1
    assert len(loaded["stale_pending_alphas"]) == 1
    assert loaded["stale_pending_alphas"][0]["alpha_id"] == "STALE01"

    moved = triage_stale_pending(db_path, max_age_hours=48.0, dry_run=False)
    assert [m["alpha_id"] for m in moved] == ["STALE01"]

    with sqlite3.connect(str(db_path)) as conn:
        pending_ids = [r[0] for r in conn.execute("SELECT alpha_id FROM brain_candidate_pool WHERE status='PENDING'").fetchall()]
        stale_ids = [r[0] for r in conn.execute("SELECT alpha_id FROM brain_candidate_pool WHERE status='STALE_PENDING_REVIEW'").fetchall()]
    assert pending_ids == ["FRESH01"]
    assert stale_ids == ["STALE01"]


def test_export_left_joins_production_schema_tables(tmp_path: Path) -> None:
    now = datetime.now(timezone.utc).isoformat()
    db_path = tmp_path / "prod_like.db"
    out_json = tmp_path / "failed_checks_feedback.json"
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
            CREATE TABLE funnel_reference_db (
                sim_hash TEXT PRIMARY KEY,
                alpha_id TEXT,
                dataset_id TEXT,
                settings_json TEXT,
                reason TEXT,
                outcome TEXT
            );
            CREATE TABLE brain_alpha_corr_cache (
                alpha_id TEXT PRIMARY KEY,
                prod_corr REAL,
                local_self_corr REAL
            );
            """
        )
        conn.execute(
            "INSERT INTO brain_candidate_pool VALUES ('REALFAIL1', 'rank(close)', 2.05, 1.23, 0.02, 0.001, 'FAILED_CHECKS', ?, 0.0, 'FAIL')",
            (now,),
        )
        conn.execute(
            "INSERT INTO brain_rejected_alphas VALUES ('REALFAIL1', 'FAILED_CHECKS', 'Official IS-Check failed: LOW_SUB_UNIVERSE_SHARPE=FAIL, IS_LADDER_SHARPE=FAIL', ?)",
            (now,),
        )
        conn.execute(
            "INSERT INTO funnel_reference_db VALUES ('h1', 'REALFAIL1', 'fnd17', '{\"region\": \"EUR\", \"universe\": \"TOP2500\", \"decay\": 4}', 'SUBMISSION_CHECK_FAILED', 'SUBMIT_FAILED')"
        )
        conn.execute(
            "INSERT INTO brain_alpha_corr_cache VALUES ('REALFAIL1', 0.25, 0.0)"
        )
        conn.commit()

    rep = export_failed_checks_feedback(db_path, out_json, stale_hours=48.0)
    assert len(rep["recent_failures"]) == 1
    item = rep["recent_failures"][0]
    assert item["region"] == "EUR"
    assert item["settings"]["universe"] == "TOP2500"
    assert "LOW_SUB_UNIVERSE_SHARPE" in item["failed_codes"]
    assert "IS_LADDER_SHARPE" in item["failed_codes"]
    assert "UNSPECIFIED_CHECK" not in item["failed_codes"]
    assert "LOW_SUB_UNIVERSE_SHARPE" in item["raw_reason"]


def test_anti_nested_turnover_wrappers_and_short_window_dedup() -> None:
    from worldquant_brain.fastexpr_linter import (
        contains_turnover_wrapper,
        has_nested_turnover_wrapper,
        lint_fastexpr,
    )
    from worldquant_brain.miner_service import dedup_and_filter_dispatch_batch

    single_tvr = "ts_target_tvr_decay(rank(close), lambda_min=0, lambda_max=1, target_tvr=0.22)"
    single_hump = "hump(ts_decay_linear(rank(close), 8), hump=0.001)"
    double_tvr = f"ts_target_tvr_decay({single_tvr}, lambda_min=0, lambda_max=1, target_tvr=0.22)"
    double_mixed = f"hump(ts_decay_linear({single_tvr}, 8), hump=0.001)"

    assert contains_turnover_wrapper(single_tvr) is True
    assert contains_turnover_wrapper(single_hump) is True
    assert has_nested_turnover_wrapper(single_tvr) is False
    assert has_nested_turnover_wrapper(single_hump) is False
    assert has_nested_turnover_wrapper(double_tvr) is True
    assert has_nested_turnover_wrapper(double_mixed) is True
    assert "FE20" in lint_fastexpr(double_tvr, {"region": "USA"})["rules_triggered"]

    seen_exact: set = set()
    recent_canon: dict = {}
    batch1 = [
        {"expression": double_tvr, "stage": "HEALER", "settings": {"region": "EUR", "universe": "TOP2500", "delay": 1, "neutralization": "SUBINDUSTRY", "decay": 4, "simulationMode": "FULL"}},
        {"expression": double_mixed, "stage": "STAGE2_FULL_PROMOTE", "settings": {"region": "EUR", "universe": "TOP2500", "delay": 1, "neutralization": "SUBINDUSTRY", "decay": 4, "simulationMode": "FULL"}},
        {"expression": "rank(close / vwap)", "stage": "STAGE1", "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "SUBINDUSTRY", "decay": 4, "simulationMode": "QUICK"}},
    ]
    kept1, dropped1 = dedup_and_filter_dispatch_batch(
        batch1,
        seen_exact_keys=seen_exact,
        blocked_region_skeletons=set(),
        recent_canon_window=recent_canon,
    )
    assert dropped1 == 2
    assert len(kept1) == 1

    # Same normalized expression with different neutralization on non-rescue stage is blocked in short window
    batch2 = [
        {"expression": "rank( close / vwap )", "stage": "STAGE1", "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "INDUSTRY", "decay": 8, "simulationMode": "QUICK"}},
    ]
    kept2, dropped2 = dedup_and_filter_dispatch_batch(
        batch2,
        seen_exact_keys=seen_exact,
        blocked_region_skeletons=set(),
        recent_canon_window=recent_canon,
    )
    assert kept2 == []
    assert dropped2 == 1


def test_kb_enhancements_io_utils_and_doc_convergence(tmp_path: Path) -> None:
    from quant_core.io_utils import atomic_write_json, atomic_write_text
    from worldquant_brain.alpha_factory_v2 import SINGLE_FIELD_ARCHETYPES

    arch_names = {a[0] for a in SINGLE_FIELD_ARCHETYPES}
    assert "A13_liq_bucket_neut" in arch_names
    assert "A14_size_bucket_neut" in arch_names

    repo_root = Path(__file__).resolve().parents[1]
    for doc_rel in ("docs/AI_ALPHA_YIELD_AND_TUNING_PLAYBOOK.md", "ai_tuned_alphas/README.md"):
        doc_txt = (repo_root / doc_rel).read_text(encoding="utf-8")
        assert "failed_checks_feedback.json" in doc_txt
        assert "brain_failed_checks_feedback.json" not in doc_txt

    target_json = tmp_path / "sub" / "out.json"
    atomic_write_json(target_json, {"ok": True, "val": 1})
    raw = target_json.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" not in raw
    assert json.loads(raw.decode("utf-8")) == {"ok": True, "val": 1}

    target_txt = tmp_path / "sub" / "note.txt"
    atomic_write_text(target_txt, "line1\r\nline2\r\n")
    assert target_txt.read_bytes() == b"line1\nline2\n"
