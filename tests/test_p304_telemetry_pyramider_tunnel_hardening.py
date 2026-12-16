from __future__ import annotations

import math
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crypto_trading.floating_profit_pyramider import (
    FloatingProfitPyramider,
    PyramidState,
    compute_crash_short_trailing_stop,
    evaluate_tiered_stops,
)
from scripts.line_ops_cli import _wait_local_webhook
from worldquant_brain.account_telemetry import (
    _safe_float,
    compute_telemetry_submission_bonus,
    format_account_progress_line,
    refresh_brain_account_telemetry,
)


class TestP304TelemetryPyramiderTunnelHardening(unittest.TestCase):
    def test_safe_float_rejects_nan_and_inf(self) -> None:
        self.assertEqual(_safe_float(float("nan"), 1.5), 1.5)
        self.assertEqual(_safe_float(float("inf"), 2.0), 2.0)
        self.assertEqual(_safe_float("-inf", 3.0), 3.0)
        self.assertEqual(_safe_float("1.25", 0.0), 1.25)

    def test_format_account_progress_handles_nan_and_bool_osmosis(self) -> None:
        line_nan = format_account_progress_line(
            {"level": "GOLD", "osmosis_score": float("nan"), "osmosis_regions": 2}
        )
        self.assertIn("Osmosis 2區", line_nan)
        self.assertNotIn("nan", line_nan.lower())

        line_bool = format_account_progress_line(
            {"level": "GOLD", "osmosis_score": True, "osmosis_regions": 2}
        )
        self.assertIn("Osmosis 2區", line_bool)

    def test_telemetry_bonus_ignores_nan_multiplier(self) -> None:
        res = compute_telemetry_submission_bonus(
            region="USA",
            delay=1,
            category="pv",
            live_pyr_map={("USA", 1, "pv"): float("nan")},
        )
        self.assertEqual(res["live_mult"], 1.0)
        self.assertTrue(math.isfinite(res["shortlist_bonus"]))
        self.assertTrue(math.isfinite(res["track_bonus"]))

    def test_refresh_telemetry_preserves_zero_osmosis(self) -> None:
        class _Resp:
            def __init__(self, payload: dict) -> None:
                self.status_code = 200
                self.content = b"1"
                self._payload = payload

            def json(self) -> dict:
                return self._payload

        class _Sess:
            def get(self, url: str, timeout: float = 10.0):
                if url.endswith("/osmosis-summary"):
                    return _Resp({"osmosis": 0.0, "regions": ["USA"]})
                if url.endswith("/consultant/summary"):
                    return _Resp({"geniusLevel": "GOLD", "alphaCount": 23, "osmosis": 9.9})
                return _Resp({})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = refresh_brain_account_telemetry(
                root,
                session=_Sess(),
                allow_network=True,
                ttl_sec=float("nan"),
            )
            self.assertEqual(out["osmosis_score"], 0.0)

    def test_pyramider_recovers_from_nan_state_latches(self) -> None:
        state = PyramidState(
            level=1,
            initial_equity=1000.0,
            last_trigger_px=float("nan"),
            peak_favorable_px=float("nan"),
            base_qty=1.0,
            addon_qty=0.5,
            latched_addon_sl=float("nan"),
            latched_base_sl=float("nan"),
        )
        res = evaluate_tiered_stops(
            mark_px=80.0,
            avg_entry_px=100.0,
            total_qty=1.5,
            realized_balance=1000.0,
            atr=2.0,
            state=state,
        )
        self.assertTrue(math.isfinite(res["base_sl"]) and res["base_sl"] > 0.0)
        self.assertTrue(math.isfinite(state.peak_favorable_px))
        self.assertTrue(math.isfinite(state.latched_base_sl))

        pyr = FloatingProfitPyramider()
        ev = pyr.evaluate(
            mark_px=80.0,
            avg_entry_px=100.0,
            qty=1.5,
            realized_balance=1000.0,
            state=state,
        )
        self.assertIn(ev["action"], ("HOLD", "ADD_SHORT", "DELEVERAGE"))

    def test_trailing_stop_guards_non_finite_inputs(self) -> None:
        sl = compute_crash_short_trailing_stop(
            mark_px=90.0,
            peak_low_px=80.0,
            atr=float("nan"),
            current_equity=1200.0,
            initial_equity=1000.0,
            qty=1.0,
        )
        self.assertTrue(math.isfinite(sl) and sl > 80.0)

    def test_wait_local_webhook_respects_stop_event_and_wildcard(self) -> None:
        ev = threading.Event()
        ev.set()
        ok = _wait_local_webhook("0.0.0.0", 65432, timeout_s=5.0, stop_event=ev)
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
