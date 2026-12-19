from __future__ import annotations

from pathlib import Path

from notifications import line_bot_handler as lbh
from worldquant_brain import ai_tuned_pool_loader as loader


def test_smoothing_ops_excludes_high_turnover_differencing_ops() -> None:
    for non_smoothing in ("ts_zscore", "ts_av_diff", "ts_sum", "ts_std_dev"):
        assert non_smoothing not in loader._SMOOTHING_OPS
    for true_smoothing in ("ts_decay_linear", "ts_target_tvr_decay", "ts_target_tvr_hump", "hump", "ts_mean"):
        assert true_smoothing in loader._SMOOTHING_OPS


def test_apply_turnover_floor_catches_raw_pv_with_zscore_av_diff_sum_std() -> None:
    cases = [
        ("rank(ts_zscore(close, 5))", {"close"}),
        ("rank(ts_av_diff(vwap, 10))", {"vwap"}),
        ("rank(ts_sum(returns, 3))", {"returns"}),
        ("rank(ts_std_dev(returns, 5))", {"returns"}),
    ]
    for expr, toks in cases:
        sett = {"delay": 1, "decay": 0, "region": "USA"}
        loader._apply_turnover_floor_if_raw_pv(expr, sett, toks)
        assert sett["decay"] == 4, f"Expected decay=4 for {expr}"

    smoothed = {"delay": 1, "decay": 0, "region": "USA"}
    loader._apply_turnover_floor_if_raw_pv("ts_mean(rank(ts_zscore(close, 5)), 5)", smoothed, {"close"})
    assert smoothed["decay"] == 0


def test_line_bot_handler_logs_core_telemetry_and_ledger_exceptions() -> None:
    assert hasattr(lbh, "_logger")
    src = Path(lbh.__file__).read_text(encoding="utf-8")
    assert "bg account telemetry refresh failed" in src
    assert "cumulative miner stats init write failed" in src
    assert "cumulative miner stats update write failed" in src
    assert "today submissions dotenv load failed" in src
    assert "today submissions vault query failed" in src
    assert "today submissions vault close failed" in src
