from __future__ import annotations

import json
import pickle
import sqlite3
from pathlib import Path

import numpy as np

from crypto_trading.multi_symbol_runner import MultiSymbolBotManager
from quant_core.continuous_feedback_engine import (
    DEFAULT_HISTORY_FILENAME,
    DEFAULT_STATE_FILENAME,
    load_symbol_feedback_multiplier,
    run_continuous_feedback_cycle,
    run_crypto_feedback_cycle,
)
from worldquant_brain.local_alpha_prescreener import (
    _calibrate_corr_threshold,
    extract_alpha_surrogate_features,
    resolve_effective_corr_threshold,
    score_alpha_with_surrogate,
)


class _DummyProbModel:
    def __init__(self, prob: float) -> None:
        self.prob = prob

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.asarray([[1.0 - self.prob, self.prob] for _ in range(len(X))], dtype=np.float64)


def test_p484_calibrated_threshold_and_backward_compat(tmp_path: Path) -> None:
    y_pass = np.array([1] * 20 + [0] * 80, dtype=np.int32)
    y_corr = np.array([0] * 90 + [1] * 10, dtype=np.int32)
    probs = np.concatenate([
        np.linspace(0.01, 0.14, 19),
        np.array([0.28]),
        np.linspace(0.02, 0.19, 70),
        np.linspace(0.22, 0.45, 10),
    ])
    cal = _calibrate_corr_threshold(y_pass, y_corr, probs, max_pass_fp_rate=0.05)
    assert 0.15 <= cal["recommended_corr_threshold"] <= 0.30
    assert cal["val_pass_fp_rate"] <= 0.05
    assert cal["val_corr_recall"] >= 0.90

    assert resolve_effective_corr_threshold(0.85, {"recommended_corr_threshold": 0.22}) == 0.22
    assert resolve_effective_corr_threshold(0.85, {"recommended_corr_threshold": None}) == 0.85
    assert resolve_effective_corr_threshold(0.85, {}) == 0.85
    assert resolve_effective_corr_threshold(0.0, {"recommended_corr_threshold": 0.22}) == 0.0

    cols = list(extract_alpha_surrogate_features("rank(close)", "USA", "pv1", 1).keys())
    mdir = tmp_path / "models"
    mdir.mkdir(parents=True, exist_ok=True)
    with (mdir / "brain_surrogate_prescreener.pkl").open("wb") as fh:
        pickle.dump(
            {
                "feature_columns": cols,
                "pass_model": _DummyProbModel(0.30),
                "corr_model": _DummyProbModel(0.31),
                "recommended_corr_threshold": 0.24,
            },
            fh,
        )
    sc = score_alpha_with_surrogate("rank(close)", region="USA", dataset_id="pv1", delay=1, model_dir=mdir)
    assert sc["surrogate_active"] is True
    assert sc["recommended_corr_threshold"] == 0.24
    assert resolve_effective_corr_threshold(0.88, sc) == 0.24


def test_p484_crypto_feedback_cycle_and_clamping(tmp_path: Path) -> None:
    dp = tmp_path / "data_persistence"
    st = tmp_path / "state"
    dp.mkdir(parents=True, exist_ok=True)
    st.mkdir(parents=True, exist_ok=True)

    (dp / "approved_crypto_profiles.json").write_text(
        json.dumps(
            {
                "live_order_entry_approved": False,
                "profiles": [
                    {"symbol": "SOLUSDT", "strategy": "fib_condprob_15m", "timeframe": "15m", "verdict": "PROMOTE", "full_trades": 60},
                    {"symbol": "XRPUSDT", "strategy": "vol_squeeze_funding_4h", "timeframe": "4h", "verdict": "PROMOTE"},
                ],
            }
        ),
        encoding="utf-8",
    )
    (dp / "crypto_portfolio_risk_parity.json").write_text(
        json.dumps(
            {
                "weights": {
                    "SOLUSDT_15m_fib_condprob_15m": 0.8085,
                    "XRPUSDT_4h_vol_squeeze_funding_4h": 0.1915,
                },
                "portfolio_sharpe": 0.766,
                "portfolio_max_dd_pct": 1.543,
                "correlation_matrix": {
                    "SOLUSDT_15m_fib_condprob_15m": {"SOLUSDT_15m_fib_condprob_15m": 1.0, "XRPUSDT_4h_vol_squeeze_funding_4h": -0.007},
                    "XRPUSDT_4h_vol_squeeze_funding_4h": {"SOLUSDT_15m_fib_condprob_15m": -0.007, "XRPUSDT_4h_vol_squeeze_funding_4h": 1.0},
                },
            }
        ),
        encoding="utf-8",
    )
    conn = sqlite3.connect(str(st / "system_state.db"))
    conn.execute("CREATE TABLE trade_logs (symbol TEXT, action TEXT, pnl REAL)")
    conn.executemany(
        "INSERT INTO trade_logs VALUES (?, ?, ?)",
        [
            ("XRP/USDT", "CLOSE", -10.0),
            ("XRP/USDT", "CLOSE", -8.0),
            ("XRP/USDT", "CLOSE", -5.0),
            ("BTC/USDT", "CLOSE", 12.0),
            ("BTC/USDT", "CLOSE", 8.0),
            ("BTC/USDT", "CLOSE", 6.0),
        ],
    )
    conn.commit()
    conn.close()

    res = run_crypto_feedback_cycle(tmp_path, st)
    assert res["live_order_entry_approved"] is False
    assert res["daily_corr"] == -0.007
    mults = res["symbol_risk_multipliers"]
    assert 1.05 <= mults["SOL/USDT"] <= 1.25
    assert 0.50 <= mults["XRP/USDT"] <= 0.75
    assert 1.05 <= mults["BTC/USDT"] <= 1.25

    fb_path = dp / DEFAULT_STATE_FILENAME
    fb_path.write_text(json.dumps({"crypto": {"symbol_risk_multipliers": {"SOL/USDT": 9.9, "XRP/USDT": 0.05}}}), encoding="utf-8")
    assert load_symbol_feedback_multiplier("SOLUSDT", state_path=fb_path) == 1.25
    assert load_symbol_feedback_multiplier("XRP/USDT", state_path=fb_path) == 0.50
    assert load_symbol_feedback_multiplier("ETH/USDT", state_path=fb_path) == 1.0


def test_p484_runner_gate_applies_multiplier_only_on_entry(monkeypatch) -> None:
    captured: list[float] = []

    class _FakeAlloc:
        def update_equity(self, eq: float) -> None:
            return None

        def evaluate_allocation(self, **kwargs):
            captured.append(float(kwargs["requested_notional_usdt"]))
            return {"approved": True, "notional": kwargs["requested_notional_usdt"]}

    class _FakeBot:
        symbol = "SOL/USDT"
        position = 0.0
        balance_usdt = 1000.0
        last_price = 100.0
        entry_price = 0.0

        def get_equity(self, px: float) -> float:
            return 1000.0

    runner = object.__new__(MultiSymbolBotManager)
    runner.bots = {"SOL/USDT": _FakeBot()}
    runner.exchange_adapter = None
    runner.portfolio_allocator = _FakeAlloc()
    runner.external_positions_notional = {}
    runner.statarb_symbols = set()

    monkeypatch.setattr("quant_core.continuous_feedback_engine.load_symbol_feedback_multiplier", lambda sym: 0.70)
    runner.evaluate_portfolio_gate("SOL/USDT", 100.0, is_reduce_only=False)
    runner.evaluate_portfolio_gate("SOL/USDT", 100.0, is_reduce_only=True)
    assert abs(captured[0] - 70.0) < 1e-6
    assert abs(captured[1] - 100.0) < 1e-6


def test_p484_continuous_cycle_writes_state_and_history(tmp_path: Path) -> None:
    dp = tmp_path / "data_persistence"
    st = tmp_path / "state"
    dp.mkdir(parents=True, exist_ok=True)
    st.mkdir(parents=True, exist_ok=True)

    out_dry = run_continuous_feedback_cycle(tmp_path, st, scope="crypto", dry_run=True)
    assert out_dry["dry_run"] is True
    assert not (dp / DEFAULT_STATE_FILENAME).exists()

    out_live = run_continuous_feedback_cycle(tmp_path, st, scope="crypto", dry_run=False)
    assert out_live["crypto"]["ok"] is True
    assert (dp / DEFAULT_STATE_FILENAME).is_file()
    hist_lines = (st / DEFAULT_HISTORY_FILENAME).read_text(encoding="utf-8").strip().splitlines()
    assert len(hist_lines) == 1
    parsed = json.loads(hist_lines[0])
    assert parsed["scope"] == "crypto"
