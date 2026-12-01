"""P70 tests: fast psutil/heartbeat PID detection & zero RuntimeWarning on all-NaN columns."""

from __future__ import annotations

import builtins
import json
import os
import pathlib
import warnings
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np

from crypto_trading.lgbm_validation_gate import ICStabilityLinearWrapper
from scripts.export_crypto_pnl_to_drive import detect_crypto_bot_processes
from scripts.headless_crypto_bot import build_pnl_snapshot


def test_build_pnl_snapshot_includes_pid():
    mgr = SimpleNamespace(
        bots={},
        status_summary=lambda: [
            {
                "symbol": "BTC/USDT",
                "position_side": "FLAT",
                "position": 0.0,
                "entry_price": 0.0,
                "balance_usdt": 10000.0,
                "equity_usdt": 10000.0,
            }
        ],
    )
    snap = build_pnl_snapshot(mgr, initial_total_equity=10000.0, cycle=1, trading_mode="TradingMode.LOCAL_PAPER")
    assert snap["pid"] == os.getpid()


def test_detect_crypto_bot_processes_uses_fresh_heartbeat_fallback(tmp_path: pathlib.Path, monkeypatch):
    hb = tmp_path / "hb.json"
    hb.write_text(
        json.dumps(
            {
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                "pid": 23288,
            }
        ),
        encoding="utf-8",
    )

    real_import = builtins.__import__

    def _no_psutil(name, *args, **kwargs):
        if name == "psutil":
            raise ImportError("mocked missing psutil")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_psutil)
    running, pids = detect_crypto_bot_processes(heartbeat_path=hb)
    assert running is True
    assert pids == [23288]


def test_ic_stability_wrapper_emits_zero_runtime_warnings_on_all_nan_cols():
    X = np.array([[np.nan, 1.0], [np.nan, 2.0], [np.nan, 3.0], [np.nan, 4.0]])
    y = np.array([0.01, -0.02, 0.03, 0.04])
    wrapper = ICStabilityLinearWrapper()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        wrapper.fit(X, y)
    assert not any(issubclass(w.category, RuntimeWarning) for w in caught)
    assert np.all(np.isfinite(wrapper.mean_))
    assert np.all(wrapper.std_ > 0.0)
