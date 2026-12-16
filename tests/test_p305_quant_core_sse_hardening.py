from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant_core.regime_overlay import causal_mtf_align, vol_regime_damper
from quant_core.turnover_control import trade_when_mask
from web_ui.sse_hub import SSEHub, _sanitize_for_json


class TestP305QuantCoreSseHardening(unittest.TestCase):
    def test_vol_regime_damper_handles_inf_returns(self) -> None:
        idx = pd.date_range("2026-01-01", periods=30, freq="D")
        rets = pd.Series(0.01, index=idx)
        rets.iloc[5] = float("inf")
        rets.iloc[10] = float("-inf")
        out = vol_regime_damper(rets, vol_window=5, rank_window=15, floor=0.25)
        self.assertTrue(np.all(np.isfinite(out.to_numpy(dtype=float))))
        self.assertTrue((out >= 0.25).all() and (out <= 1.0).all())

    def test_causal_mtf_align_drops_nat_index_without_error(self) -> None:
        htf_idx = pd.DatetimeIndex(["2026-01-01", "2026-01-02", "NaT", "2026-01-03"])
        htf = pd.DataFrame({"trend": [1.0, 2.0, 99.0, 3.0]}, index=htf_idx)
        ltf_idx = pd.date_range("2026-01-01", periods=6, freq="12h")
        aligned = causal_mtf_align(ltf_idx, htf, shift_bars=1)
        self.assertEqual(len(aligned), len(ltf_idx))
        self.assertNotIn(99.0, aligned["trend"].dropna().tolist())

    def test_trade_when_mask_broadcasts_series_trigger_onto_dataframe(self) -> None:
        idx = pd.date_range("2026-01-01", periods=5, freq="D")
        sig = pd.DataFrame({"BTC": [1.0, 2.0, 3.0, 4.0, 5.0], "ETH": [-1.0, -2.0, -3.0, -4.0, -5.0]}, index=idx)
        trig = pd.Series([True, False, True, False, False], index=idx)
        exit_trig = pd.Series([False, False, False, True, False], index=idx)
        out = trade_when_mask(trig, sig, exit_trigger=exit_trig)
        self.assertEqual(list(out.columns), ["BTC", "ETH"])
        self.assertEqual(out.loc[idx[0], "BTC"], 1.0)
        self.assertEqual(out.loc[idx[1], "BTC"], 1.0)
        self.assertEqual(out.loc[idx[2], "ETH"], -3.0)
        self.assertEqual(out.loc[idx[3], "BTC"], 0.0)

    def test_sse_hub_sanitizes_numpy_float32_nan_and_invalid_init(self) -> None:
        cleaned = _sanitize_for_json({"v": np.float32("nan"), "ok": np.int64(7)})
        self.assertIsNone(cleaned["v"])
        self.assertEqual(cleaned["ok"], 7)

        hub = SSEHub(ring_size=float("nan"), max_clients=True)
        self.assertEqual(hub.ring_size, 100)
        self.assertEqual(hub.max_clients, 32)
        q = hub.subscribe()
        seq = hub.publish("tick", {"x": np.float32("inf")})
        self.assertEqual(seq, 1)
        frame = q.get_nowait()
        data_line = [ln for ln in frame.splitlines() if ln.startswith("data: ")][0]
        parsed = json.loads(data_line[len("data: "):])
        self.assertIsNone(parsed["x"])


if __name__ == "__main__":
    unittest.main()
