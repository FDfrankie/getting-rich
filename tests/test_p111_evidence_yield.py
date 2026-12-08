"""P111 behavioral tests for evidence-backed FULL-alpha yield & throughput upgrades."""
from __future__ import annotations

import inspect


def test_reserve_retest_engine_uses_elite_only_defaults():
    from worldquant_brain.reserve_retest_engine import ReserveRetestEngine

    sig_load = inspect.signature(ReserveRetestEngine.load_reserve_pool)
    assert sig_load.parameters["min_sharpe"].default >= 1.25
    assert sig_load.parameters["min_fitness"].default >= 0.85

    sig_seed = inspect.signature(ReserveRetestEngine.seed_jobs)
    assert sig_seed.parameters["max_full_retest"].default is None or sig_seed.parameters["max_full_retest"].default >= 40


def test_p111_quick_retention_and_aimd_compile_cleanly():
    import worldquant_brain.miner_service as ms
    import worldquant_brain.near_miss_rescuer as nmr

    assert hasattr(ms, "run_headless_miner")
    assert hasattr(nmr, "load_near_miss_rescue_batch")

def test_local_prescreener_matches_brain_half_booksize_returns_formula():
    import numpy as np
    import pandas as pd
    from worldquant_brain.local_alpha_prescreener import backtest_local_alpha, evaluate_fastexpr

    rng = np.random.default_rng(42)
    dates = pd.date_range("2023-01-01", periods=120, freq="B")
    cols = [f"S{i}" for i in range(20)]
    rets = pd.DataFrame(rng.normal(0.0005, 0.015, (120, 20)), index=dates, columns=cols)
    close = (1.0 + rets).cumprod() * 100.0
    panel = {"close": close, "open": close * 0.999, "high": close * 1.01, "low": close * 0.99, "volume": pd.DataFrame(1e6, index=dates, columns=cols), "returns": rets}
    alpha_df = evaluate_fastexpr("rank(-ts_delta(close, 3))", panel)
    valid_net, stats = backtest_local_alpha(alpha_df, close)
    expected_ann_ret = float(valid_net.mean() * 252.0 * 2.0)
    expected_fit = float(stats["sharpe"] * (abs(expected_ann_ret) / max(stats["turnover"], 0.125)) ** 0.5)
    assert abs(stats["fitness"] - expected_fit) < 0.02

