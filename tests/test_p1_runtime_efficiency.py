"""Tests for P1 Runtime & Efficiency Bundle v1 (including live funnel_dataset_stats migration fix)."""
from __future__ import annotations

import sqlite3
import tempfile
import typing
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from crypto_trading.data_quality import validate_ohlcv
from worldquant_brain.forbidden_edit_motif import MotifContext
from worldquant_brain.sqlite_resilience import managed_connection
from worldquant_brain.two_stage_funnel import TwoStageAlphaFunnel


class TestP1RuntimeEfficiency(unittest.TestCase):
    def test_two_stage_funnel_auto_migrates_missing_submit_failed_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy_funnel.db"
            conn = sqlite3.connect(str(db_path))
            # Simulate old schema without submit_failed_count
            conn.execute(
                """
                CREATE TABLE funnel_dataset_stats (
                    dataset_id TEXT PRIMARY KEY,
                    screened_count INTEGER NOT NULL DEFAULT 0,
                    seeds_found INTEGER NOT NULL DEFAULT 0,
                    passed_count INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()
            conn.close()

            # Initializing TwoStageAlphaFunnel must auto-add submit_failed_count
            TwoStageAlphaFunnel(db_path=str(db_path))
            conn2 = sqlite3.connect(str(db_path))
            cols = {r[1] for r in conn2.execute("PRAGMA table_info(funnel_dataset_stats)").fetchall()}
            conn2.close()
            self.assertIn("submit_failed_count", cols)

    def test_data_quality_rejects_nan_and_inf_ohlcv(self) -> None:
        now = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
        idx = pd.date_range(now - timedelta(hours=5), periods=5, freq="1h", tz="UTC")
        df_nan = pd.DataFrame(
            {
                "Open": [100.0, np.nan, 102.0, 103.0, 104.0],
                "High": [101.0, 102.0, 103.0, 104.0, 105.0],
                "Low": [99.0, 100.0, 101.0, 102.0, 103.0],
                "Close": [100.5, 101.5, 102.5, 103.5, 104.5],
                "Volume": [10.0, 10.0, 10.0, 10.0, 10.0],
            },
            index=idx,
        )
        ok, msg = validate_ohlcv(df_nan, timeframe="1h", now_utc=now + timedelta(hours=1))
        self.assertFalse(ok)
        self.assertIn("Non-finite", msg)

    def test_managed_connection_commits_and_closes_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "managed.db")
            with managed_connection(db_path) as conn:
                conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)")
                conn.execute("INSERT INTO t (id, v) VALUES (1, 'ok')")
            with managed_connection(db_path) as conn2:
                val = conn2.execute("SELECT v FROM t WHERE id = 1").fetchone()[0]
                self.assertEqual(val, "ok")

    def test_motif_context_resolves_objective_lane_type_hint(self) -> None:
        hints = typing.get_type_hints(MotifContext)
        self.assertIn("objective_lane", hints)

    def test_brain_client_single_simulate_alpha_and_configs_aligned(self) -> None:
        root = Path(__file__).resolve().parents[1]
        bc_src = "\n".join((root / _p).read_text(encoding="utf-8") for _p in ("worldquant_brain/brain_client.py", "worldquant_brain/auth_session.py", "worldquant_brain/sim_api.py", "worldquant_brain/submit_api.py") if (root / _p).exists())
        self.assertEqual(bc_src.count("def simulate_alpha("), 1)

        rf_src = (root / "deployment/render.future.yaml").read_text(encoding="utf-8")
        self.assertIn("scripts/headless_brain_miner.py", rf_src)
        self.assertNotIn("worldquant_brain.worker_main", rf_src)

        pp_src = (root / "pyproject.toml").read_text(encoding="utf-8")
        for pkg in ("model_governance*", "notifications*", "observability*", "portfolio*"):
            self.assertIn(pkg, pp_src)

        br_src = (root / "crypto_trading/bot_runner.py").read_text(encoding="utf-8")
        self.assertIn("allow_synthetic=_allow_syn", br_src)


if __name__ == "__main__":
    unittest.main()
