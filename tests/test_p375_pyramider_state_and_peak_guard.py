from __future__ import annotations

import math

from crypto_trading.floating_profit_pyramider import (
    PyramiderConfig,
    PyramidState,
    commit_tiered_stop_fill,
    compute_crash_short_trailing_stop,
    evaluate_tiered_stops,
)


def test_trailing_stop_zero_peak_falls_back_to_mark() -> None:
    sl = compute_crash_short_trailing_stop(
        mark_px=50000.0,
        peak_low_px=0.0,
        atr=500.0,
        current_equity=1000.0,
        initial_equity=1000.0,
        qty=0.1,
        cfg=PyramiderConfig(),
    )
    assert math.isfinite(sl)
    assert sl > 50000.0


def test_evaluate_tiered_stops_sanitizes_nan_state_on_bad_input() -> None:
    state = PyramidState(
        latched_addon_sl=float("nan"),
        latched_base_sl=float("inf"),
    )
    res = evaluate_tiered_stops(
        mark_px=float("nan"),
        avg_entry_px=50000.0,
        total_qty=0.1,
        realized_balance=1000.0,
        atr=500.0,
        state=state,
    )
    assert res["action"] == "HOLD"
    assert res["addon_sl"] == 0.0
    assert res["base_sl"] == 0.0


def test_commit_tiered_stop_fill_sanitizes_nan_peak() -> None:
    state = PyramidState(
        level=1,
        peak_favorable_px=float("nan"),
        addon_qty=0.05,
        latched_addon_sl=48000.0,
        last_trigger_px=49000.0,
    )
    commit_tiered_stop_fill(
        state,
        action="STOP_ADDON_ONLY",
        filled_qty=0.05,
        mark_px=48000.0,
    )
    assert math.isfinite(state.last_trigger_px)
    assert state.last_trigger_px == 48000.0
    assert state.addon_qty == 0.0
    assert state.level == 0
