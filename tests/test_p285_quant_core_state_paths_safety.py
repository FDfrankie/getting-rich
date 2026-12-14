from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from data_persistence.state_paths import _replace_with_retry, resolve_sqlite_path
from quant_core.bcave_detector import BCaveChangePointDetector
from quant_core.multiple_testing import cauchy_combination_pvalue, stepwise_cauchy_fwer
from quant_core.pre_screen import regime_split_sharpe_gate, triple_barrier_outcomes
from quant_core.regime_overlay import causal_mtf_align, ts_decay_linear, vol_scaled_decay


class P285SafetyTests(unittest.TestCase):
    def test_regime_overlay_rejects_bool_and_inf(self) -> None:
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        out = ts_decay_linear(s, window=float("inf"))
        self.assertEqual(len(out), 5)

        scaled = vol_scaled_decay(s, s.pct_change().fillna(0.0), target_vol=True, max_leverage=False)
        self.assertTrue(np.isfinite(scaled.to_numpy()).all())

        idx = pd.date_range("2026-01-01", periods=3, freq="h")
        df = pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=idx)
        with self.assertRaises(ValueError):
            causal_mtf_align(idx, df, shift_bars=True)

    def test_pre_screen_guards_bool_and_inf(self) -> None:
        idx = pd.date_range("2026-01-01", periods=50, freq="D")
        close = pd.Series(np.linspace(100.0, 120.0, 50), index=idx)
        vol = pd.Series(0.02, index=idx)
        res = triple_barrier_outcomes(close, idx[:5], vol=vol, pt_mult=True, max_horizon=float("inf"))
        self.assertGreater(len(res), 0)

        rets = pd.Series([0.01] * 45 + [float("inf")] * 5, index=idx)
        mvol = pd.Series(np.linspace(0.01, 0.05, 50), index=idx)
        gate = regime_split_sharpe_gate(rets, mvol, ann_factor=True)
        self.assertIn("passed", gate)

    def test_bcave_detector_rejects_bool_and_inf_window(self) -> None:
        det = BCaveChangePointDetector(window=float("inf"), threshold_z=True)
        self.assertEqual(det.window, 20)
        self.assertEqual(det.threshold_z, 3.0)
        out = det.update(True)
        self.assertFalse(out["alarm"])
        self.assertEqual(len(det._buf), 0)

    def test_multiple_testing_rejects_bool_pvalues_and_alpha(self) -> None:
        self.assertEqual(cauchy_combination_pvalue([False, True]), 1.0)
        self.assertEqual(stepwise_cauchy_fwer([0.001, 0.002], alpha=True), [])

    def test_state_paths_retry_and_filename_sanitization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            src = tdir / "a.tmp"
            dst = tdir / "b.db"
            src.write_text("ok", encoding="utf-8")
            _replace_with_retry(src, dst, attempts=float("nan"), base_delay=-1.0)
            self.assertTrue(dst.exists())

            resolved = resolve_sqlite_path(
                "UNSET_P285_ENV_VAR",
                "../../evil.db",
                tdir / "legacy.db",
                local_state_dir=tdir / "state",
            )
            self.assertEqual(Path(resolved).parent, (tdir / "state"))
            self.assertEqual(Path(resolved).name, "evil.db")


if __name__ == "__main__":
    unittest.main()
