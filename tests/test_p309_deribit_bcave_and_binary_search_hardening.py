from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(rel_path: str, mod_name: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


class P309HardeningTests(unittest.TestCase):
    def test_deribit_dvol_malformed_row_does_not_crash(self) -> None:
        mod = _load_module("crypto_trading/deribit_vol_loader.py", "p309_deribit")
        mod._DVOL_CACHE.clear()
        payload = {
            "result": {
                "data": [
                    [1700000000000, 50.0, 51.0, 49.0, 50.5],
                    [1700003600000, 50.5, 51.5, 50.0, None],
                    [1700007200000, 51.0, 52.0, 50.5, "bad"],
                    [1700010800000, 51.5, 53.0, 51.0, 52.0],
                    [1700014400000, 52.0, 54.0, 51.5, 53.0],
                ]
            }
        }

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self) -> bytes:
                return json.dumps(payload).encode("utf-8")

        with mock.patch("urllib.request.urlopen", return_value=_Resp()):
            snap = mod.fetch_deribit_dvol_snapshot("BTC", now="2026-12-15T04:00:00Z")
        self.assertFalse(snap["offline_fallback"])
        self.assertEqual(snap["dvol"], 53.0)

    def test_deribit_25d_skew_filters_illiquid_and_outlier_iv(self) -> None:
        mod = _load_module("crypto_trading/deribit_vol_loader.py", "p309_deribit_skew")
        mod._SKEW_CACHE.clear()
        payload = {
            "result": [
                {"instrument_name": "BTC-26DEC26-90000-P", "underlying_price": 100000.0, "mark_iv": 65.0, "open_interest": 100.0},
                {"instrument_name": "BTC-26DEC26-92000-P", "underlying_price": 100000.0, "mark_iv": 999.0, "open_interest": 0.0},
                {"instrument_name": "BTC-26DEC26-110000-C", "underlying_price": 100000.0, "mark_iv": 55.0, "open_interest": 120.0},
                {"instrument_name": "BTC-26DEC26-112000-C", "underlying_price": 100000.0, "mark_iv": 0.2, "open_interest": 0.0},
            ]
        }

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self) -> bytes:
                return json.dumps(payload).encode("utf-8")

        with mock.patch("urllib.request.urlopen", return_value=_Resp()):
            snap = mod.fetch_deribit_25d_skew_snapshot("BTC", now="2026-12-15T04:00:00Z")
        self.assertFalse(snap["offline_fallback"])
        self.assertAlmostEqual(snap["put_25d_iv"], 65.0, places=4)
        self.assertAlmostEqual(snap["call_25d_iv"], 55.0, places=4)
        self.assertAlmostEqual(snap["skew_25d"], 10.0, places=4)

    def test_bcave_flat_buffer_jitter_and_reset(self) -> None:
        mod = _load_module("quant_core/bcave_detector.py", "p309_bcave")
        det = mod.BCaveChangePointDetector(window=10, threshold_z=3.0, drift=0.5)
        for _ in range(10):
            det.update(1000.0)
        res = det.update(1000.0001)
        self.assertFalse(res["alarm"])
        self.assertLessEqual(abs(res["z"]), 10.0)
        det.reset()
        self.assertEqual(det.consecutive_alarms, 0)
        self.assertEqual(len(det._buf), 0)

    def test_param_binary_search_nested_parens_and_nan_guard(self) -> None:
        mod = _load_module("worldquant_brain/param_binary_search.py", "p309_pbs")
        expr = "group_rank(ts_zscore(rank(ts_backfill(close, 20)), 60), subindustry)"
        w = mod._extract_primary_window(expr)
        self.assertEqual(w, 60)
        cands = mod.generate_single_failure_binary_search(
            expr,
            {"decay": "4.0", "truncation": None},
            failed_checks=["LOW_2Y_SHARPE"],
            sharpe=1.18,
            max_candidates=3,
        )
        self.assertEqual(len(cands), 2)
        self.assertTrue(all("ts_backfill(close, 20)" in c["expression"] for c in cands))
        nan_cands = mod.generate_single_failure_binary_search(
            expr,
            {"decay": 4, "truncation": 0.05},
            failed_checks=["LOW_2Y_SHARPE"],
            sharpe=float("nan"),
        )
        self.assertEqual(nan_cands, [])


if __name__ == "__main__":
    unittest.main()
