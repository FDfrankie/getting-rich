from __future__ import annotations

import ast
import io
import json
import sqlite3
import tokenize
from pathlib import Path

from worldquant_brain.brain_client import BrainClient


def _make_pp_client(tmp_path: Path) -> BrainClient:
    db_path = tmp_path / "alpha_vault.db"
    c = BrainClient(email="test@example.com", password="secret")
    c.authenticated = True
    c.authenticate = lambda *a, **kw: True
    c._quota_db = lambda: str(db_path)
    c.get_daily_submission_breakdown = lambda day_str=None: {
        "regular": 0,
        "power_pool_pure": 0,
        "power_pool_combined": 0,
        "superalpha": 0,
        "total": 0,
    }
    return c


def test_p605_pp_daily_submission_error_does_not_mark_regular_exhausted(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "true")
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.setenv("BRAIN_MAX_DAILY_SUBMISSIONS", "1")
    monkeypatch.setenv("BRAIN_MAX_DAILY_POWER_POOL_SUBMISSIONS", "2")
    c = _make_pp_client(tmp_path)
    db_path = Path(c._quota_db())
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS brain_candidate_pool ("
            "alpha_id TEXT PRIMARY KEY, expression TEXT, sharpe REAL, fitness REAL, "
            "turnover REAL, margin REAL, score REAL, candidate_date TEXT, status TEXT, "
            "created_at TEXT, expression_hash TEXT, margin_bps REAL, self_correlation REAL, "
            "is_check_status TEXT, submission_utility REAL, utility_json TEXT, submitted_at TEXT)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS qualified_alpha_archive ("
            "alpha_id TEXT PRIMARY KEY, expression TEXT, settings_json TEXT, "
            "sharpe REAL, fitness REAL, turnover REAL, margin REAL, returns REAL, "
            "drawdown REAL, sub_universe_sharpe REAL, tier TEXT, submit_status TEXT, "
            "source TEXT, archived_at TEXT, updated_at TEXT)"
        )
        expr = "rank(close)"
        st = json.dumps({"region": "USA", "delay": 1, "universe": "TOP3000", "neutralization": "SUBINDUSTRY", "decay": 4})
        conn.execute(
            "INSERT INTO brain_candidate_pool (alpha_id, expression, sharpe, fitness, turnover, margin, score, candidate_date, status, created_at) "
            "VALUES ('PP_ERR_1', ?, 1.30, 0.70, 0.25, 0.0006, 40.0, '2026-12-30', 'PENDING', '2026-12-30T01:00:00+00:00')",
            (expr,),
        )
        conn.execute(
            "INSERT INTO qualified_alpha_archive (alpha_id, expression, settings_json, sharpe, fitness, turnover, margin, returns, drawdown, tier, submit_status, source, archived_at, updated_at) "
            "VALUES ('PP_ERR_1', ?, ?, 1.30, 0.70, 0.25, 0.0006, 0.05, 0.03, 'BRONZE_SUBMITTABLE', 'ARCHIVED', 'MINER', '2026-12-30T01:00:00+00:00', '2026-12-30T01:00:00+00:00')",
            (expr, st),
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS brain_daily_quota_state ("
            "quota_day TEXT PRIMARY KEY, exhausted_regular INTEGER DEFAULT 0, "
            "exhausted_power_pool INTEGER DEFAULT 0, updated_at TEXT)"
        )
        conn.commit()

    c.get_daily_submission_count = lambda *a, **kw: 0
    c.verify_alpha_for_submission = lambda *a, **kw: {
        "ok": True,
        "alpha_id": "PP_ERR_1",
        "sharpe": 1.30,
        "fitness": 0.70,
        "turnover": 0.25,
        "margin": 0.0006,
        "region": "USA",
        "delay": 1,
        "submission_track": "POWER_POOL_PURE",
        "is_power_pool_verify": True,
    }
    reg_exhausted_calls: list[str] = []
    c._record_server_quota_exhausted = lambda d: reg_exhausted_calls.append(str(d))
    c._record_server_pp_quota_exhausted = lambda d: None
    submit_called = {"n": 0}

    def _fake_submit(*a, **kw):
        submit_called["n"] += 1
        return {
            "ok": False,
            "alpha_id": "PP_ERR_1",
            "status": "FAILED",
            "error": "daily_submission limit reached for power_pool quota",
        }

    c.submit_alpha = _fake_submit
    c.flush_daily_candidates(day_str="2026-12-30", max_daily_submissions=1)

    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT exhausted_regular, exhausted_power_pool FROM brain_daily_quota_state WHERE quota_day='2026-12-30'"
        ).fetchone()
    assert submit_called["n"] == 1, f"submit_alpha not called; dbg={getattr(c, '_last_flush_debug', None)}"
    assert not reg_exhausted_calls, f"PP error falsely marked regular quota exhausted: {reg_exhausted_calls}"
    assert row is None or int(row[0] or 0) == 0


def test_p605_source_contracts_and_hygiene() -> None:
    sa_src = Path("worldquant_brain/submit_api.py").read_text(encoding="utf-8")
    assert 'elif ("regular_submission" in _err_no_metric_limit) or (' in sa_src
    assert '"power_pool" not in _err_no_metric_limit' in sa_src
    assert "and not _is_this_pure_pp" in sa_src

    cfe_src = Path("quant_core/continuous_feedback_engine.py").read_text(encoding="utf-8")
    assert '"generated_at_utc": str(_osm_plan.get("generated_at_utc") or "")' in cfe_src
    assert '"output_path": str(_osm_out_p)' in cfe_src

    lap_src = Path("worldquant_brain/local_alpha_prescreener.py").read_text(encoding="utf-8")
    assert "_auc_jump_upgrade = (" in lap_src
    assert "float(corr_auc) >= _prev_auc + 0.03" in lap_src

    exp_src = Path("scripts/export_crypto_pnl_to_drive.py").read_text(encoding="utf-8")
    assert '"alpha_pnl_basis": "realized_minus_pos_anchored_beta"' in exp_src

    for rel in (
        "worldquant_brain/submit_api.py",
        "worldquant_brain/local_alpha_prescreener.py",
        "quant_core/continuous_feedback_engine.py",
        "scripts/export_crypto_pnl_to_drive.py",
    ):
        raw = Path(rel).read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"BOM in {rel}"
        assert b"\r\n" not in raw, f"CRLF in {rel}"
        txt = raw.decode("utf-8")
        cmts = [
            tok.start[0]
            for tok in tokenize.generate_tokens(io.StringIO(txt).readline)
            if tok.type == tokenize.COMMENT and not (tok.start[0] == 1 and tok.string.startswith("#!"))
        ]
        assert not cmts, f"Comments in {rel}: {cmts[:5]}"
        bare = [n.lineno for n in ast.walk(ast.parse(txt)) if isinstance(n, ast.ExceptHandler) and n.type is None]
        assert not bare, f"Bare except in {rel}: {bare[:5]}"
