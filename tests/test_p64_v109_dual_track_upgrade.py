"""P64: V109 Dual-Track Upgrade tests (BRAIN Starter Pack/V109 seeds + Crypto Quarter-Hour/Post-Cascade)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from worldquant_brain.multi_sim_client import CURATED_DATASET_FIELDS, find_locked_bronze_operators
from worldquant_brain.alpha_miner import V109_STARTER_AND_3ROUND_SEEDS, validate_candidate_expression


def test_p64_starter_pack_inventory_turnover_in_curated_fundamental6():
    assert "inventory_turnover" in CURATED_DATASET_FIELDS["fundamental6"]


def test_p64_v109_brain_seeds_are_100_percent_bronze_valid():
    assert len(V109_STARTER_AND_3ROUND_SEEDS) == 8
    joined = " ".join(s["expression"] for s in V109_STARTER_AND_3ROUND_SEEDS)
    assert "inventory_turnover" in joined
    assert "trade_when(" in joined
    assert "top1000" in joined
    assert "vec_avg(" in joined
    for seed in V109_STARTER_AND_3ROUND_SEEDS:
        expr = seed["expression"]
        locked = find_locked_bronze_operators(expr)
        assert locked == [], f"Locked operator(s) {locked} in {seed['domain']}: {expr}"
        ok, reason = validate_candidate_expression(expr)
        assert ok, f"Invalid V109 seed {seed['domain']}: {reason}"


def test_p64_crypto_post_cascade_throttle_and_quarter_hour_ofi():
    import numpy as np
    import pandas as pd
    from crypto_trading.strategies.fib_condprob_kline_strategy import FibCondProbKLineStrategy

    n = 160
    idx = pd.date_range("2026-11-28 00:00:00", periods=n, freq="3min")
    rng = np.random.default_rng(42)
    close = 100.0 + np.cumsum(rng.normal(0.05, 0.12, n))
    # Inject a synthetic liquidation shock bar at index 100 (-6% crash + 8x volume)
    close[100:] -= 6.0
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) + 0.15
    low = np.minimum(open_, close) - 0.15
    low[100] = close[100] - 0.8
    vol = np.full(n, 1000.0)
    vol[100] = 9000.0

    df = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}, index=idx)
    strat = FibCondProbKLineStrategy()
    assert strat.hold_until_sl_tp is True
    assert strat.post_cascade_cooldown_bars == 20
    assert strat.post_cascade_size_mult == 0.50

    out = strat.generate_signals(df)
    assert "post_cascade_regime" in out.columns
    assert "qh_ofi_bias" in out.columns
    # Shock bar at 100 must trigger post-cascade regime for cooldown window
    assert int(out["post_cascade_regime"].iloc[100]) == 1
    assert int(out["post_cascade_regime"].iloc[110]) == 1
    assert int(out["post_cascade_regime"].iloc[130]) == 0
