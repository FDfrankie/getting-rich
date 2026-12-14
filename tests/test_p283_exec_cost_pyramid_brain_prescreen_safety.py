from __future__ import annotations

import json
import math
import sqlite3
import tempfile
import unittest
from pathlib import Path

from crypto_trading.execution_cost_filter import (
    CentralRateLimitBudget,
    evaluate_usdt_cost_barrier,
)
from crypto_trading.floating_profit_pyramider import (
    FloatingProfitPyramider,
    PyramidState,
    commit_tiered_stop_fill,
    evaluate_tiered_stops,
)
from crypto_trading.order_execution_service import OrderExecutionService, OrderIntent
from worldquant_brain.failed_checks_exporter import export_failed_checks_feedback
from worldquant_brain.throughput_and_prescreen import (
    DailySimBudgetPacer,
    FeedbackCircuitBreaker,
)


class P283SafetyTests(unittest.TestCase):
    def test_prescreen_reads_failed_codes_and_pacer_guards_nan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fb_path = Path(tmp) / "failed_checks_feedback.json"
            fb_path.write_text(
                json.dumps(
                    {
                        "recent_failures": [
                            {"region": "USA", "dataset_id": "mdl77", "failed_codes": ["LOW_DURATION"]},
                            {"region": "USA", "dataset_id": "mdl77", "failed_codes": ["LOW_DURATION"]},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            cb = FeedbackCircuitBreaker(fb_path, instant_block_threshold=2)
            cb.refresh(force=True)
            self.assertIn(("USA", "mdl77"), cb._blocked_reasons)

        pacer = DailySimBudgetPacer()
        res = pacer.evaluate(
            est_date="2026-12-14",
            daily_sims_done=float("nan"),
            now_mono=float("nan"),
        )
        self.assertTrue(res["allow_stage1"])
        self.assertEqual(res["daily_sims_done"], 0)
        self.assertTrue(math.isfinite(pacer._session_start_mono))

    def test_failed_checks_exporter_sanitizes_limit_and_stale_hours(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "vault.db"
            out_path = Path(tmp) / "feedback.json"
            conn = sqlite3.connect(db_path)
            conn.execute(
                "CREATE TABLE brain_candidate_pool (alpha_id TEXT, status TEXT, region TEXT, dataset_id TEXT, fail_reason TEXT, updated_at TEXT)"
            )
            conn.execute(
                "INSERT INTO brain_candidate_pool VALUES ('A1', 'PENDING', 'USA', 'ds1', '', '2020-01-01T00:00:00+00:00')"
            )
            conn.commit()
            conn.close()

            res = export_failed_checks_feedback(
                db_path,
                out_path,
                limit=-5,
                stale_hours=float("nan"),
            )
            self.assertEqual(res["stale_pending_hours_threshold"], 48.0)
            self.assertEqual(len(res["stale_pending_alphas"]), 1)
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["stale_pending_hours_threshold"], 48.0)

    def test_execution_cost_filter_rate_limit_and_usdt_barrier(self) -> None:
        budget = CentralRateLimitBudget("BINANCE", weight_limit_per_min=100)
        ok, wait = budget.can_spend(weight=5, now=float("nan"))
        self.assertTrue(ok)
        self.assertEqual(wait, 0.0)
        self.assertTrue(math.isfinite(budget._window_start or 0.0))

        decision = evaluate_usdt_cost_barrier(
            expected_return=0.01,
            spread_cost="bad_value",
        )
        self.assertFalse(decision.trade_allowed)
        self.assertEqual(decision.reason, "NO_TRADE_NON_FINITE_INPUT")

    def test_floating_profit_pyramider_nan_committed_margin_and_commit_guard(self) -> None:
        pyr = FloatingProfitPyramider()
        st = PyramidState(initial_equity=1000.0)
        ev = pyr.evaluate(
            mark_px=100.0,
            avg_entry_px=105.0,
            qty=1.0,
            realized_balance=1000.0,
            state=st,
            committed_margin_usdt=float("nan"),
        )
        self.assertEqual(ev["reason"], "NON_FINITE_INPUT")

        ts = evaluate_tiered_stops(
            mark_px=100.0,
            avg_entry_px=105.0,
            total_qty=1.0,
            realized_balance=1000.0,
            atr=2.0,
            state=st,
            committed_margin_usdt=float("inf"),
        )
        self.assertEqual(ts["action"], "HOLD")

        commit_tiered_stop_fill(
            st,
            action="STOP_ADDON_ONLY",
            filled_qty="not_a_number",
            mark_px="bad_px",
        )

    def test_order_execution_service_rejects_invalid_quantity_cleanly(self) -> None:
        svc = OrderExecutionService()
        res = svc.submit(
            OrderIntent(
                symbol="BTC/USDT:USDT",
                side="BUY",
                order_type="MARKET",
                quantity="NaN",
                caller="BOT",
            ),
            client=None,
            mark_price=50000.0,
        )
        self.assertFalse(res["success"])
        self.assertEqual(res["status"], "INVALID_QUANTITY")


if __name__ == "__main__":
    unittest.main()
