from __future__ import annotations

import importlib.util
import math
import sys
import types
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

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


def _ensure_consultant_rules_stub() -> None:
    if "worldquant_brain" not in sys.modules:
        pkg = types.ModuleType("worldquant_brain")
        pkg.__path__ = [str(REPO_ROOT / "worldquant_brain")]
        sys.modules["worldquant_brain"] = pkg
    if "worldquant_brain.consultant_rules" not in sys.modules:
        cr_path = REPO_ROOT / "worldquant_brain" / "consultant_rules.py"
        if cr_path.exists():
            _load_module("worldquant_brain/consultant_rules.py", "worldquant_brain.consultant_rules")
        else:
            cr = types.ModuleType("worldquant_brain.consultant_rules")

            def safe_float(val, default: float = 0.0) -> float:
                if val is None or isinstance(val, bool):
                    return default
                try:
                    return float(val)
                except (TypeError, ValueError):
                    return default

            def safe_int(val, default: int = 0) -> int:
                if val is None or isinstance(val, bool):
                    return default
                try:
                    return int(float(val))
                except (TypeError, ValueError):
                    return default

            cr.safe_float = safe_float
            cr.safe_int = safe_int
            sys.modules["worldquant_brain.consultant_rules"] = cr


class P313HardeningTests(unittest.TestCase):
    def test_regime_filter_lowercase_columns_and_nonfinite_fail_closed(self) -> None:
        mod = _load_module("crypto_trading/regime_filter.py", "p313_regime_filter")
        rf = mod.HierarchicalRegimeFilter()

        n = 40
        closes = np.linspace(100.0, 120.0, n)
        df_lower = pd.DataFrame({
            "close": closes,
            "high": closes * 1.005,
            "low": closes * 0.995,
        })
        res_bull = rf.detect_regime(df_lower)
        self.assertEqual(res_bull["regime"], "BULL_TREND")
        self.assertTrue(res_bull["allow_long"])
        self.assertFalse(res_bull["allow_short"])

        bad_closes = closes.copy()
        bad_closes[-1] = np.nan
        df_nan = pd.DataFrame({
            "Close": bad_closes,
            "High": closes * 1.005,
            "Low": closes * 0.995,
        })
        res_nan = rf.detect_regime(df_nan)
        self.assertEqual(res_nan["regime"], "HIGH_VOL_SHOCK")
        self.assertFalse(res_nan["allow_long"])
        self.assertFalse(res_nan["allow_short"])
        self.assertEqual(res_nan["sizing_multiplier"], 0.0)
        self.assertEqual(rf.filter_micro_signal(True, res_bull), 0)

    def test_multi_engine_allocator_rejects_bool_params_and_keeps_finite_stats(self) -> None:
        mod = _load_module("portfolio/multi_engine_allocator.py", "p313_allocator")
        rng = np.random.default_rng(7)
        rets = {
            "trend": pd.Series(rng.normal(0.001, 0.005, 60)),
            "statarb": pd.Series(rng.normal(0.0008, 0.004, 60)),
        }
        stats_bool = mod.optimize_multi_engine_portfolio(rets, max_gross_leverage=True)
        self.assertEqual(stats_bool.gross_leverage, 0.0)
        self.assertTrue(math.isfinite(stats_bool.sharpe))
        self.assertTrue(math.isfinite(stats_bool.calmar))

        stats_ok = mod.optimize_multi_engine_portfolio(rets, max_gross_leverage=1.5, bars_per_year=True)
        self.assertGreaterEqual(stats_ok.gross_leverage, 0.0)
        self.assertTrue(math.isfinite(stats_ok.cagr_pct))
        self.assertTrue(math.isfinite(stats_ok.calmar))

    def test_osmosis_and_superalpha_sanitizes_nan_and_negative_budget(self) -> None:
        _ensure_consultant_rules_stub()
        mod = _load_module(
            "worldquant_brain/osmosis_and_superalpha_optimizer.py",
            "p313_osmosis",
        )
        candidates = [
            {
                "alpha_id": "A_NAN",
                "region": "USA",
                "universe": "TOP3000",
                "delay": 1,
                "sharpe": float("nan"),
                "fitness": float("inf"),
                "turnover": 0.15,
                "self_correlation": 0.2,
                "ops_count": 100,
                "osmosis_cost_points": 5000,
            },
            {
                "alpha_id": "A_GOOD",
                "region": "GLB",
                "universe": "TOP3000",
                "delay": 1,
                "sharpe": 2.1,
                "fitness": 1.3,
                "turnover": 0.12,
                "self_correlation": 0.15,
                "ops_count": 120,
                "osmosis_cost_points": 5000,
            },
        ]
        basket = mod.build_superalpha_basket(candidates, min_selections=1)
        self.assertTrue(basket.ok)
        self.assertTrue(math.isfinite(basket.avg_sharpe))
        self.assertTrue(math.isfinite(basket.avg_turnover))

        alloc_neg = mod.optimize_weekly_osmosis_allocation(candidates, weekly_budget=-500)
        self.assertEqual(alloc_neg["weekly_budget"], 0)
        self.assertEqual(alloc_neg["spent_points"], 0)
        self.assertEqual(alloc_neg["remaining_points"], 0)
        self.assertTrue(math.isfinite(alloc_neg["expected_marginal_score"]))


if __name__ == "__main__":
    unittest.main()
