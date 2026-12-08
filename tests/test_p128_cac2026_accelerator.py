import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import cac2026_progress_tracker as tracker


def test_p128_cac2026_rules_and_ac_scorer():
    from worldquant_brain import consultant_rules as cr

    assert cr.is_cac_2026_active(datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)) is True
    assert cr.is_cac_2026_active(datetime(2027, 1, 5, 0, 0, tzinfo=timezone.utc)) is False

    low_to = cr.score_cac_2026_ac_priority(
        {"region": "CHN", "delay": 1, "sharpe": 2.1, "fitness": 1.5, "turnover": 0.12, "margin_bps": 16.0, "op_count": 4}
    )
    high_to = cr.score_cac_2026_ac_priority(
        {"region": "CHN", "delay": 1, "sharpe": 2.1, "fitness": 1.5, "turnover": 0.45, "margin_bps": 6.0, "op_count": 9}
    )
    assert low_to > high_to > 0.0
    assert cr.score_cac_2026_ac_priority({"region": "USA", "delay": 1, "sharpe": 3.0, "fitness": 2.0}) == 0.0
    assert cr.score_cac_2026_ac_priority({"region": "CHN", "delay": 0, "sharpe": 3.1, "fitness": 1.6}) == 0.0
    assert cr.score_cac_2026_ac_priority({"region": "CHN", "delay": 0, "sharpe": 3.6, "fitness": 1.6, "turnover": 0.20, "margin_bps": 12.0}) > 0.0


def test_p128_cac2026_tracker_on_sqlite(tmp_path: Path):
    db = tmp_path / "alpha_vault.db"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE brain_daily_submissions (region TEXT, delay INT, submission_type TEXT, submitted_at TEXT)")
    conn.execute("CREATE TABLE brain_candidate_pool (region TEXT, status TEXT)")
    conn.executemany(
        "INSERT INTO brain_daily_submissions VALUES (?, ?, ?, ?)",
        [("CHN", 1, "REGULAR", "2026-12-08T10:00:00Z")] * 4 + [("CHN", 0, "REGULAR", "2026-12-08T11:00:00Z")],
    )
    conn.execute("INSERT INTO brain_candidate_pool VALUES ('CHN', 'PENDING')")
    conn.commit()
    conn.close()

    st = tracker.get_cac2026_status(db)
    assert st["submitted_chn_total"] == 5
    assert st["submitted_chn_d1"] == 4
    assert st["submitted_chn_d0"] == 1
    assert st["gap_to_eligibility"] == 5
    assert st["staged_chn_candidates"] == 1
