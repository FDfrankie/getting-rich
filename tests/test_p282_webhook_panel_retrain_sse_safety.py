"""Unit tests for P282 Webhook/Panel/Retrain/SSE Safety Hardening."""
from __future__ import annotations

import io
import json
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd


class TestP282SafetyHardening(unittest.TestCase):
    def test_line_webhook_loopback_blocks_proxy_headers_and_cors(self) -> None:
        from scripts.line_webhook_server import LineWebhookHandler, _sanitize_json_obj

        h = LineWebhookHandler.__new__(LineWebhookHandler)
        h.client_address = ("127.0.0.1", 54321)
        h.headers = {}
        self.assertTrue(h._is_loopback())

        h.headers = {"CF-Connecting-IP": "203.0.113.10"}
        self.assertFalse(h._is_loopback())

        h.headers = {"X-Forwarded-For": "198.51.100.5"}
        self.assertFalse(h._is_loopback())

        h.headers = {"Origin": "https://evil.example.com"}
        self.assertEqual(h._resolve_cors_origin(), "https://platform.worldquantbrain.com")

        h.headers = {"Origin": "http://127.0.0.1:8000"}
        self.assertEqual(h._resolve_cors_origin(), "http://127.0.0.1:8000")

        cleaned = _sanitize_json_obj({"x": float("nan"), "y": [float("inf"), 1.25]})
        self.assertEqual(cleaned, {"x": None, "y": [None, 1.25]})
        self.assertIn("null", json.dumps(cleaned, allow_nan=False))

    def test_build_regional_panel_caches_cleans_nonpositive_and_short_rows(self) -> None:
        from scripts import build_regional_panel_caches as mod

        dates = pd.date_range("2026-01-01", periods=25, freq="D")
        cols = pd.MultiIndex.from_product(
            [["Open", "High", "Low", "Close", "Volume"], ["A", "B", "C", "D", "E"]]
        )
        data = np.full((25, len(cols)), 100.0)
        df = pd.DataFrame(data, index=dates, columns=cols)
        df.loc[dates[5], ("Close", "A")] = 0.0
        df.loc[dates[6], ("Close", "B")] = -5.0
        df.loc[dates[7], ("High", "C")] = np.nan

        fake_yf = type("FakeYF", (), {"download": staticmethod(lambda *a, **kw: df)})
        with patch.dict(sys.modules, {"yfinance": fake_yf}), patch.object(
            mod, "infer_panel_groups", return_value=pd.DataFrame({"sector": ["Tech"] * 5})
        ):
            panel = mod.build_region_panel("USA", ["A", "B", "C", "D", "E"])
        self.assertIsNotNone(panel)
        assert panel is not None
        self.assertTrue(np.isfinite(panel["returns"].to_numpy()).all())
        self.assertFalse(panel["vwap"].loc[dates[7], "C"] != panel["vwap"].loc[dates[7], "C"])

        short_df = df.iloc[:10]
        fake_yf_short = type("FakeYF", (), {"download": staticmethod(lambda *a, **kw: short_df)})
        with patch.dict(sys.modules, {"yfinance": fake_yf_short}):
            self.assertIsNone(mod.build_region_panel("USA", ["A", "B", "C", "D", "E"]))

    def test_retrain_crypto_lgbm_handles_exception_as_json(self) -> None:
        from scripts import retrain_crypto_lgbm as mod

        buf = io.StringIO()
        with patch.object(mod, "retrain_crypto_lgbm_shadow", side_effect=RuntimeError("disk full")), patch(
            "sys.stdout", buf
        ):
            rc = mod.main([])
        self.assertEqual(rc, 1)
        payload = json.loads(buf.getvalue().strip())
        self.assertFalse(payload["ok"])
        self.assertIn("RuntimeError", payload["error"])

    def test_sse_hub_subscribe_overflow_and_bool(self) -> None:
        from web_ui.sse_hub import SSEHub

        hub = SSEHub(ring_size=10, max_clients=4)
        hub.publish("ping", {"v": 1})
        q1 = hub.subscribe(float("inf"))
        self.assertFalse(q1.empty())
        q2 = hub.subscribe(True)
        self.assertFalse(q2.empty())


if __name__ == "__main__":
    unittest.main()
