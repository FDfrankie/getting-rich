"""P153 Regression Tests: BRAIN Fast-Reject & KB Rescue + Crypto Partial-TP Latch, Trader Patterns & Walk-Forward Parity."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pandas as pd


def test_p153_campaign_dataset_aliases_and_investability_constrained_extraction() -> None:
    from worldquant_brain.consultant_rules import P120_CAMPAIGN_DATASETS_BY_REGION
    from worldquant_brain.multi_sim_client import _extract_alpha_metrics
    from worldquant_brain.two_stage_funnel import TwoStageAlphaFunnel

    assert "model109" in P120_CAMPAIGN_DATASETS_BY_REGION["ASI"]
    assert "analyst14" in P120_CAMPAIGN_DATASETS_BY_REGION["ASI"]
    assert "other423" in P120_CAMPAIGN_DATASETS_BY_REGION["TWN"]
    assert "model26" in P120_CAMPAIGN_DATASETS_BY_REGION["KOR"]
    assert "other176" in P120_CAMPAIGN_DATASETS_BY_REGION["KOR"]

    metrics = _extract_alpha_metrics(
        {
            "is": {
                "sharpe": 2.35,
                "fitness": 3.21,
                "turnover": 0.043,
                "margin": 0.0025,
                "checks": [{"name": "LOW_SUB_UNIVERSE_SHARPE", "result": "FAIL"}],
                "investabilityConstrained": {
                    "sharpe": 1.92,
                    "fitness": 1.48,
                    "turnover": 0.055,
                    "margin": 0.0021,
                },
            }
        }
    )
    assert metrics["ic_sharpe"] == 1.92
    assert metrics["ic_fitness"] == 1.48


def test_p153_verify_alpha_skips_slow_check_endpoint_when_static_is_check_already_failed() -> None:
    from worldquant_brain.sim_api import BrainSimAPIMixin
    from worldquant_brain.submit_api import BrainSubmitAPIMixin

    calls: list[str] = []

    class _FakeResp:
        def __init__(self, payload: dict[str, Any]):
            self.status_code = 200
            self._payload = payload
            self.content = b"{}"
            self.headers: dict[str, str] = {}

        def json(self) -> dict[str, Any]:
            return self._payload

    class _DummyClient(BrainSimAPIMixin, BrainSubmitAPIMixin):
        BASE_URL = "https://api.worldquantbrain.com"
        timeout = 10.0
        offline_mode = False
        is_authenticated = True

        def __init__(self) -> None:
            def _get(url: str, **kwargs: Any) -> _FakeResp:
                calls.append(url)
                return _FakeResp(
                    {
                        "id": "CHN_FAIL_STATIC",
                        "settings": {"region": "CHN", "universe": "TOP2000U", "delay": 1, "neutralization": "SECTOR"},
                        "regular": {"code": "rank(-ts_delta(close, 5))"},
                        "is": {
                            "sharpe": 5.67,
                            "fitness": 8.64,
                            "turnover": 0.369,
                            "margin": 0.0046,
                            "checks": [
                                {"name": "CONCENTRATED_WEIGHT", "result": "FAIL", "value": 0.256, "limit": 0.10},
                            ],
                        },
                    }
                )

            self.session = SimpleNamespace(get=_get)

    res = _DummyClient().verify_alpha_for_submission("CHN_FAIL_STATIC")
    assert res["passed"] is False
    assert any("CONCENTRATED_WEIGHT" in r for r in res["reasons"])
    # Fast-reject: must NOT call /alphas/CHN_FAIL_STATIC/check when /alphas/{id} already has a static FAIL
    assert calls == ["https://api.worldquantbrain.com/alphas/CHN_FAIL_STATIC"]


def test_p153_partial_tp_resting_gtx_order_never_rehalves_and_occupation_stop_exits() -> None:
    from crypto_trading.position_lifecycle import PositionLifecycleMixin

    class _FakeBot(PositionLifecycleMixin):
        def __init__(self) -> None:
            self.symbol = "XRP/USDT"
            self.exec_timeframe = "15m"
            self.position = 1000.0
            self.position_side = "SHORT"
            self.entry_price = 0.8000
            self.entry_fee_usdt = 0.0
            self.active_stop_loss = 0.8200
            self.active_take_profit = 0.7500
            self.partial_tp_taken = False
            self.pyramided = False
            self.pyramid_managed_stop = False
            self._bars_held = 5
            self._entry_bar_ts = None
            self._peak_favorable_px = 0.7800
            self._post_exit_cooldown = 0
            self._locked_dir_until_reset = 0
            self.max_stop_loss_pct = 0.05
            self.exchange_adapter = object()
            self.pending_limit_order: dict[str, Any] | None = None
            self.strategy = SimpleNamespace(
                sl_atr_mult=2.0,
                tp_atr_mult=4.0,
                trail_atr_mult=0.0,
                max_stop_loss_pct=0.05,
                max_hold_bars=30,
                enable_crash_short_pyramider=False,
            )
            self.risk_manager = MagicMock()
            self.risk_manager.calculate_position_size.return_value = {
                "stop_loss_short": 0.8200,
                "take_profit_short": 0.7500,
                "stop_loss_long": 0.7800,
                "take_profit_long": 0.8500,
            }
            self.order_calls: list[tuple[str, float, float, str]] = []

        def execute_order(self, side: str, amount: float, current_price: float, reason: str = "", **kw: Any) -> bool:
            self.order_calls.append((side, amount, current_price, reason))
            if "分批止盈" in reason:
                # Simulate live ACKNOWLEDGED resting GTX Maker order returning False while resting on book
                self.pending_limit_order = {"side": side, "amount": amount, "reason": reason, "state": "ACKNOWLEDGED"}
                return False
            return True

    bot = _FakeBot()
    # First cycle hits partial TP (entry 0.80 - 2.0*0.01 = 0.78) -> places ONE 500.0 resting order and latches partial_tp_taken
    bot._manage_open_position(
        side="SHORT",
        current_price=0.7790,
        bar_high=0.7820,
        bar_low=0.7780,
        atr=0.0100,
        min_qty=1.0,
        partial_tp_mult=2.0,
        use_intrabar=True,
    )
    assert len(bot.order_calls) == 1
    assert bot.order_calls[0][1] == 500.0
    assert bot.partial_tp_taken is True

    # Second cycle while order is resting/filled must NOT place another 250 / 125 / 62.5 halving ladder
    bot._manage_open_position(
        side="SHORT",
        current_price=0.7785,
        bar_high=0.7810,
        bar_low=0.7780,
        atr=0.0100,
        min_qty=1.0,
        partial_tp_mult=2.0,
        use_intrabar=True,
    )
    assert len(bot.order_calls) == 1

    # Markov occupation-time stop: fresh position (never reached BE) stuck > 1.5*ATR underwater past 55% of max_hold_bars exits before 2.5*ATR hard SL
    bot2 = _FakeBot()
    bot2.active_stop_loss = 0.8250
    bot2._peak_favorable_px = 0.8000
    bot2._bars_held = 20
    exited = bot2._manage_open_position(
        side="SHORT",
        current_price=0.8160,
        bar_high=0.8170,
        bar_low=0.8150,
        atr=0.0100,
        min_qty=1.0,
        partial_tp_mult=2.0,
        use_intrabar=False,
    )
    assert exited is True
    assert "水下滯留時間止損" in bot2.order_calls[-1][3]


def test_p153_trader_chart_patterns_wedge_double_bottom_and_psych_levels_strict_causality() -> None:
    from crypto_trading.chart_patterns import compute_trader_chart_features

    rng = np.random.default_rng(153)
    n = 160
    base = 100.0 + np.cumsum(rng.normal(0.0, 0.4, size=n))
    df = pd.DataFrame(
        {
            "Open": np.roll(base, 1),
            "High": base + 0.6,
            "Low": base - 0.6,
            "Close": base,
            "Volume": rng.uniform(800.0, 2200.0, size=n),
        }
    )
    f1 = compute_trader_chart_features(df)
    for col in (
        "wedge_break_long",
        "wedge_break_short",
        "double_bottom_long",
        "double_top_short",
        "psych_round_support",
        "psych_round_resist",
    ):
        assert col in f1.columns

    # Strict causality check: mutating bars > 110 must never alter bars <= 110
    df2 = df.copy()
    df2.loc[111:, "Close"] *= 1.8
    df2.loc[111:, "High"] *= 1.9
    df2.loc[111:, "Low"] *= 0.5
    f2 = compute_trader_chart_features(df2)
    pd.testing.assert_frame_equal(f1.iloc[:111], f2.iloc[:111])
