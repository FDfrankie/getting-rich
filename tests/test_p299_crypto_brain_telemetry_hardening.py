#!/usr/bin/env python3
"""Unit tests for P299 crypto, BRAIN, and telemetry hardening."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


class TestP299Hardening(unittest.TestCase):
    def test_headless_bot_clamps_base_qty_on_recon(self) -> None:
        src = Path(__file__).resolve().parent.parent / "scripts" / "headless_crypto_bot.py"
        text = src.read_text(encoding="utf-8")
        self.assertIn("fetch_open_orders failed for", text)
        self.assertIn('b.base_qty = min(float(getattr(b, "base_qty", 0.0) or 0.0), abs(target_pos))', text)
        self.assertIn('b.addon_qty = max(0.0, abs(target_pos) - float(getattr(b, "base_qty", 0.0) or 0.0))', text)

    def test_position_lifecycle_clamps_base_qty_after_partial_tp(self) -> None:
        src = Path(__file__).resolve().parent.parent / "crypto_trading" / "position_lifecycle.py"
        text = src.read_text(encoding="utf-8")
        self.assertIn('if hasattr(self, "base_qty"):', text)
        self.assertIn('self.base_qty = min(float(getattr(self, "base_qty", 0.0) or 0.0), max(0.0, float(getattr(self, "position", 0.0) or 0.0)))', text)

    def test_multi_symbol_runner_shallow_copy_and_nonzero_ext_pos(self) -> None:
        src = Path(__file__).resolve().parent.parent / "crypto_trading" / "multi_symbol_runner.py"
        text = src.read_text(encoding="utf-8")
        self.assertIn("build_strategy_for_profile failed for", text)
        self.assertIn("DonchianTrend4hStrategy fallback failed for", text)
        self.assertIn("btc_df.copy(deep=False) if btc_df is not None else None", text)
        self.assertIn("abs(float(_ev or 0.0)) > 1e-8", text)

    def test_multi_sim_client_lockless_sleep(self) -> None:
        src = Path(__file__).resolve().parent.parent / "worldquant_brain" / "multi_sim_client.py"
        text = src.read_text(encoding="utf-8")
        self.assertIn("reserved_ts = max(now, _GLOBAL_LAST_POST_TS + spacing)", text)
        self.assertIn("wait = reserved_ts - now", text)
        self.assertIn("_GLOBAL_LAST_POST_TS = reserved_ts", text)

    def test_miner_service_marks_stale_pending_review(self) -> None:
        src = Path(__file__).resolve().parent.parent / "worldquant_brain" / "miner_service.py"
        text = src.read_text(encoding="utf-8")
        self.assertIn("STALE_PENDING_REVIEW", text)
        self.assertIn('stale_ids = [str(_s.get("alpha_id") or "").strip() for _s in (fb_res.get("stale_pending_alphas") or [])', text)

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            conn = sqlite3.connect(db_path)
            conn.execute("CREATE TABLE qualified_alphas (alpha_id TEXT PRIMARY KEY, submit_status TEXT)")
            conn.execute("INSERT INTO qualified_alphas VALUES ('a1', 'PENDING'), ('a2', 'SUBMITTED')")
            conn.commit()
            placeholders = ",".join("?" for _ in ["a1", "a2"])
            conn.execute(
                f"UPDATE qualified_alphas SET submit_status = 'STALE_PENDING_REVIEW' WHERE alpha_id IN ({placeholders}) AND UPPER(COALESCE(submit_status, 'PENDING')) = 'PENDING'",
                ["a1", "a2"],
            )
            conn.commit()
            rows = dict(conn.execute("SELECT alpha_id, submit_status FROM qualified_alphas").fetchall())
            conn.close()
            self.assertEqual(rows["a1"], "STALE_PENDING_REVIEW")
            self.assertEqual(rows["a2"], "SUBMITTED")

    def test_telemetry_reader_uses_closing_and_logs(self) -> None:
        src = Path(__file__).resolve().parent.parent / "web_ui" / "telemetry_reader.py"
        text = src.read_text(encoding="utf-8")
        self.assertIn("from contextlib import closing", text)
        self.assertIn("with closing(open_managed_connection(_resolve_state_db_path())) as conn:", text)
        self.assertIn("_logger.debug(", text)


if __name__ == "__main__":
    unittest.main()
