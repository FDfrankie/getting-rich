from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from quant_core.turnover_control import trade_when_mask
from worldquant_brain.failed_checks_exporter import export_failed_checks_feedback
from worldquant_brain.iqc_scoring import _clamp, build_iqc_input_from_trusted_record


class TestP316IQCFailedChecksAndTurnoverHardening(unittest.TestCase):
    def test_iqc_clamp_non_finite_and_zero_stability_preserved(self) -> None:
        self.assertEqual(_clamp(float("nan")), 0.0)
        self.assertEqual(_clamp(float("inf"), lo=0.2, hi=1.0), 0.2)
        self.assertEqual(_clamp(True), 0.0)
        inp = build_iqc_input_from_trusted_record(
            {
                "alpha_id": "A_ZERO",
                "temporal_stability": 0.0,
                "parameter_stability": 0.0,
                "structural_novelty": 0.0,
                "dataset_gap_value": 0.0,
                "delay_universe_gap_value": 0.0,
                "sharpe": float("nan"),
            }
        )
        self.assertEqual(inp.temporal_stability, 0.0)
        self.assertEqual(inp.parameter_stability, 0.0)
        self.assertEqual(inp.structural_novelty, 0.0)
        self.assertEqual(inp.dataset_gap_value, 0.0)
        self.assertEqual(inp.delay_universe_gap_value, 0.0)
        self.assertIsNone(inp.sharpe)

    def test_failed_checks_low_turnover_and_stale_updated_at_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db_path = root / "vault.db"
            out_path = root / "feedback.json"
            stale_ts = (datetime.now(timezone.utc) - timedelta(hours=72)).isoformat()
            con = sqlite3.connect(str(db_path))
            con.execute(
                "CREATE TABLE brain_candidate_pool ("
                "alpha_id TEXT PRIMARY KEY, status TEXT, fail_reason TEXT, "
                "created_at TEXT, updated_at TEXT)"
            )
            con.execute(
                "INSERT INTO brain_candidate_pool (alpha_id, status, fail_reason, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                ("A_LOW_TO", "FAILED_CHECKS", "LOW_TURNOVER", stale_ts, stale_ts),
            )
            con.execute(
                "INSERT INTO brain_candidate_pool (alpha_id, status, fail_reason, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                ("A_STALE", "PENDING", "", None, stale_ts),
            )
            con.commit()
            con.close()

            rep = export_failed_checks_feedback(db_path, out_path, stale_hours=48.0)
            self.assertIn("LOW_TURNOVER", rep["failure_code_counts"])
            self.assertNotIn("HIGH_TURNOVER", rep["failure_code_counts"])
            self.assertEqual([x["alpha_id"] for x in rep["stale_pending_alphas"]], ["A_STALE"])
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["failure_code_counts"]["LOW_TURNOVER"], 1)

    def test_trade_when_mask_2d_dataframe_column_alignment(self) -> None:
        idx = pd.date_range("2026-01-01", periods=3, freq="D")
        sig = pd.DataFrame({"BTC": [1.0, 2.0, 3.0], "ETH": [4.0, 5.0, 6.0]}, index=idx)
        trig = pd.DataFrame({"BTC": [True, False, False]}, index=idx)
        exit_trig = pd.DataFrame({"BTC": [False, False, True]}, index=idx)
        out = trade_when_mask(trig, sig, exit_trig)
        self.assertEqual(list(out.columns), ["BTC", "ETH"])
        self.assertEqual(out["BTC"].tolist(), [1.0, 1.0, 0.0])
        self.assertEqual(out["ETH"].tolist(), [0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
