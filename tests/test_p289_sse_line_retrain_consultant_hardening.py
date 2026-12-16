"""Unit tests for P289 hardening fixes."""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class TestP289Hardening(unittest.TestCase):
    def test_sse_hub_circular_and_epoch_reset(self) -> None:
        from web_ui.sse_hub import SSEHub, _sanitize_for_json

        d: dict = {"a": 1.0}
        d["self"] = d
        san = _sanitize_for_json(d)
        self.assertEqual(san["self"], "<circular>")

        hub = SSEHub(ring_size=10, max_clients=4)
        hub.publish("tick", {"v": 1})
        q = hub.subscribe(last_event_id=9999)
        self.assertEqual(hub.client_count(), 1)
        self.assertFalse(q.empty())
        hub.unsubscribe(q)
        self.assertEqual(hub.client_count(), 0)

    def test_line_webhook_helpers(self) -> None:
        from scripts.line_webhook_server import LineWebhookHandler

        h = LineWebhookHandler.__new__(LineWebhookHandler)
        h.client_address = ("::ffff:127.0.0.1", 12345)
        h.headers = {}
        self.assertTrue(h._is_loopback())

        h.headers = {"Origin": "http://localhost:8080.evil.com"}
        self.assertEqual(h._resolve_cors_origin(), "https://platform.worldquantbrain.com")
        h.headers = {"Origin": "http://127.0.0.1:8080"}
        self.assertEqual(h._resolve_cors_origin(), "http://127.0.0.1:8080")

    def test_line_ops_probe_and_stop(self) -> None:
        from scripts.line_ops_cli import _probe_public_health, sync_line_webhook_endpoint

        class _Resp:
            status = 200
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self): return b'{"ok":true}'

        with mock.patch("urllib.request.urlopen", return_value=_Resp()):
            ok, err = _probe_public_health("https://demo.trycloudflare.com")
        self.assertTrue(ok)
        self.assertEqual(err, "")

        ev = threading.Event()
        ev.set()
        res = sync_line_webhook_endpoint(
            "https://demo.trycloudflare.com/line/webhook",
            "tok",
            retries=3,
            retry_delay=10.0,
            api_fn=lambda *a, **kw: {"success": False},
            stop_event=ev,
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"], "stopped")

    def test_retrain_sanitize_numpy_and_path(self) -> None:
        from scripts.retrain_crypto_lgbm import _sanitize_json

        class _FakeScalar:
            def __init__(self, v):
                self._v = v
            def item(self):
                return self._v

        payload = {"p": Path("/tmp/x"), "nan": _FakeScalar(float("nan")), "n": _FakeScalar(42), "s": {1, 2}}
        out = _sanitize_json(payload)
        self.assertEqual(out["p"], str(Path("/tmp/x")))
        self.assertIsNone(out["nan"])
        self.assertEqual(out["n"], 42)
        self.assertEqual(sorted(out["s"]), [1, 2])

    def test_consultant_plan_db_precedence(self) -> None:
        from scripts.build_consultant_action_plans import build_consultant_plans

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            master = p / "master.json"
            formula = p / "formula.json"
            master.write_text(json.dumps({
                "alphas": [
                    {"expression": "rank(close)", "status": "UNSUBMITTED", "sharpe": 1.8, "fitness": 1.3}
                ]
            }), encoding="utf-8")
            formula.write_text(json.dumps({
                "submitted": [
                    {"alpha_id": "A1", "expression": "rank(close)", "status": "SUBMITTED", "sharpe": 1.8, "fitness": 1.3}
                ]
            }), encoding="utf-8")
            res_out, pyr_out = build_consultant_plans(
                master_vault_path=master,
                formula_vault_path=formula,
                db_path=p / "missing.db",
                reserve_out_path=p / "res.json",
                pyramid_out_path=p / "pyr.json",
            )
            self.assertEqual(res_out["summary"]["submitted_active_count"], 1)
            self.assertEqual(res_out["summary"]["reserve_pool_scanned"], 0)
            self.assertIn("selected_count", pyr_out["superalpha_basket_summary"])


if __name__ == "__main__":
    unittest.main()
