from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from crypto_trading.bot_runner import CryptoTradingBot
from crypto_trading.maker_execution_engine import MakerExecutionConfig, MakerFirstExecutionStateMachine, MakerOrderState
from portfolio.regime_risk_allocator import REGIME_PRIOR_BUDGETS
from worldquant_brain.consultant_rules import classify_alpha_submission_track
from worldquant_brain.local_alpha_prescreener import (
    _predict_corr_estimator_proba,
    apply_causal_prior_shift,
    compute_weighted_within_region_metrics,
)
from worldquant_brain.marginal_usd_allocator import MarginalUSDContextualBandit
from worldquant_brain.submit_api import BrainSubmitAPIMixin
from worldquant_brain.telemetry_contract import filter_submit_ready_elites
from worldquant_brain.throughput_and_prescreen import PreFlightAlphaScreener


def test_p593_submission_breakdown_and_source_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "true")

    class _DummySubmit(BrainSubmitAPIMixin):
        def __init__(self, db_p: Path) -> None:
            self._db_p = str(db_p)

        def _quota_db(self) -> str:
            return self._db_p

        def archive_qualified_alpha(self, *args: Any, **kwargs: Any) -> str:
            return "ARCHIVED"

        def ensure_novelty_survey_tables(self, conn: Any) -> None:
            conn.execute("CREATE TABLE IF NOT EXISTS public_expression_denylist (exact_hash TEXT, normalized_hash TEXT)")

    db_p = tmp_path / "vault.db"
    d = _DummySubmit(db_p)
    conn = sqlite3.connect(str(db_p))
    conn.execute("CREATE TABLE brain_daily_submissions (alpha_id TEXT PRIMARY KEY, submitted_date TEXT NOT NULL, created_at TEXT NOT NULL, submission_type TEXT, region TEXT, delay INTEGER, pyramid_category TEXT)")
    conn.execute("INSERT INTO brain_daily_submissions VALUES ('zqG5AKaX', '2026-12-27', '2026-12-27T17:47:37Z', 'POWER_POOL_PURE', 'USA', 0, 'fundamental')")
    conn.execute("INSERT INTO brain_daily_submissions VALUES ('REG_01', '2026-12-27', '2026-12-27T18:00:00Z', 'REGULAR', 'USA', 1, 'pv')")
    conn.commit()
    conn.close()

    bd = d.get_daily_submission_breakdown("2026-12-27")
    assert bd == {"regular_combined": 1, "power_pool_pure": 1, "superalpha": 0, "total": 2}
    assert d.get_daily_submission_count("2026-12-27") == 1

    st = d.stage_candidate_for_daily_selection(
        "rKGbRl5J",
        "group_neutralize(rank(ts_delta(close, 10)) + rank(ts_delta(open, 5)) + rank(ts_delta(high, 5)) + rank(ts_delta(low, 5)), industry)",
        1.60,
        2.45,
        0.0729,
        day_str="2026-12-27",
        settings={"region": "CHN", "delay": 1, "simulationMode": "FULL"},
    )
    assert st == "LOW_VF_STANDBY"
    conn = sqlite3.connect(str(db_p))
    row_st = conn.execute("SELECT status FROM brain_candidate_pool WHERE alpha_id = 'rKGbRl5J'").fetchone()
    conn.close()
    assert row_st is not None and row_st[0] == "LOW_VF_STANDBY"

    elites = filter_submit_ready_elites([
        {"alpha_id": "chn_low", "region": "CHN", "delay": 1, "sharpe": 1.80, "fitness": 1.50},
        {"alpha_id": "d0_low", "region": "USA", "delay": 0, "sharpe": 2.10, "fitness": 1.60},
        {"alpha_id": "d0_ok", "region": "USA", "delay": 0, "sharpe": 2.85, "fitness": 1.60},
    ])
    assert [e["alpha_id"] for e in elites] == ["d0_ok"]


def test_p593_power_pool_pure_track_aware_quick_gate_and_d0_fit() -> None:
    assert PreFlightAlphaScreener.has_fatal_quick_check(["LOW_2Y_SHARPE"], track="REGULAR") is True
    assert PreFlightAlphaScreener.has_fatal_quick_check(["LOW_2Y_SHARPE"], track="POWER_POOL_PURE") is False
    assert PreFlightAlphaScreener.has_fatal_quick_check(["IS_LADDER_SHARPE", "CONCENTRATED_WEIGHT"], track="POWER_POOL_PURE") is False
    assert PreFlightAlphaScreener.has_fatal_quick_check(["LOW_SUB_UNIVERSE_SHARPE"], track="POWER_POOL_PURE") is True

    d0_res = classify_alpha_submission_track(
        "group_neutralize(-rank(ts_av_diff(vwap, 10)), industry)",
        sharpe=1.42,
        fitness=0.49,
        turnover=0.634,
        margin=0.0005,
        region="USA",
        delay=0,
    )
    assert d0_res["track"] == "POWER_POOL_PURE"
    assert d0_res["eligible"] is True

    d1_res = classify_alpha_submission_track(
        "group_neutralize(-rank(ts_av_diff(vwap, 10)), industry)",
        sharpe=1.25,
        fitness=0.33,
        turnover=0.20,
        margin=0.0008,
        region="USA",
        delay=1,
    )
    assert d1_res["track"] == "INELIGIBLE"


def test_p593_marginal_usd_dual_track_and_dead_arm_decay() -> None:
    bandit = MarginalUSDContextualBandit()
    for _ in range(120):
        bandit.update("DEU", 1, "fundamental", accepted=False, pp_accepted=False)
    for _ in range(30):
        bandit.update("ASI", 1, "other", accepted=True, pp_accepted=True)
    scored = {(x["region"], x["delay"], x["category"]): x for x in bandit.score_arms(mode="ucb")}
    assert scored[("DEU", 1, "fundamental")]["dead_arm_decay"] == 0.15
    assert scored[("ASI", 1, "other")]["dead_arm_decay"] == 1.0
    assert scored[("ASI", 1, "other")]["expected_marginal_usd_score"] > scored[("DEU", 1, "fundamental")]["expected_marginal_usd_score"]


def test_p593_corrmodel_smooth_eb_and_blend() -> None:
    p_smooth = apply_causal_prior_shift(
        0.80,
        0.10,
        [0] * 15,
        region_labels=[1, 1],
        damp=0.75,
        window=35,
        alpha_struct=0.60,
        m_glob=6.0,
        m_reg=10.0,
        smooth_eb=True,
    )
    assert 0.05 < p_smooth < 0.70

    class _DummyModel:
        def __init__(self, p: float) -> None:
            self.p = p

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            return np.column_stack([np.full(len(X), 1.0 - self.p), np.full(len(X), self.p)])

    blend_p = _predict_corr_estimator_proba({"xgb": _DummyModel(0.8), "lr": _DummyModel(0.4), "w_xgb": 0.5}, np.zeros((3, 2)))
    assert np.allclose(blend_p, 0.6)

    wm = compute_weighted_within_region_metrics({
        "USA|D1": {"n": 60, "auc": 0.70, "ece": 0.08},
        "IND|D1": {"n": 60, "auc": 0.80, "ece": 0.10},
    })
    assert wm["within_region_corr_auc"] == pytest.approx(0.75, abs=1e-4)


def test_p593_crypto_regime_budgets_and_ttl_urgency_reachability() -> None:
    assert REGIME_PRIOR_BUDGETS["STRONG_TREND"] == {"sleeve_a_trend": 0.85, "sleeve_b_squeeze": 0.15, "sleeve_c_neutral": 0.00}
    assert REGIME_PRIOR_BUDGETS["TRANSITION"] == {"sleeve_a_trend": 0.70, "sleeve_b_squeeze": 0.10, "sleeve_c_neutral": 0.20}
    assert REGIME_PRIOR_BUDGETS["CHOP_RANGE"] == {"sleeve_a_trend": 0.45, "sleeve_b_squeeze": 0.05, "sleeve_c_neutral": 0.50}
    assert REGIME_PRIOR_BUDGETS["HIGH_VOL_STRESS"] == {"sleeve_a_trend": 0.75, "sleeve_b_squeeze": 0.10, "sleeve_c_neutral": 0.15}

    sm = MakerFirstExecutionStateMachine(MakerExecutionConfig(enable_urgency_ioc=True, max_replaces=3, order_ttl_sec=120.0, ioc_urgency_bps_threshold=8.0))
    st = MakerOrderState(
        symbol="LINK/USDT",
        side="BUY",
        target_qty=10.0,
        filled_qty=0.0,
        remaining_qty=10.0,
        limit_price=7.934,
        arrival_mid=7.9355,
        replaces_count=3,
        cancels_count=3,
        status="WORKING",
    )
    dec = sm.evaluate_reprice(st, 7.938, 7.939, 10.0, 10.0, tick_size=0.001, elapsed_sec=130.0, urgency_bps=15.5)
    assert dec["action"] == "CROSS_IOC"
    assert dec["reason"] == "TTL_EXHAUSTED_URGENCY_IOC"
    assert hasattr(CryptoTradingBot, "execute_order")
