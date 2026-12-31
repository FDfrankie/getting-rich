from __future__ import annotations

import math
import pathlib
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from crypto_trading.continuous_rebalance_engine import compute_rebalance_order
from crypto_trading.execution_core import (
    BoundedEventLog,
    CancelResult,
    InstrumentSpec,
    OrderIntent as CoreOrderIntent,
    OrderState as CoreOrderState,
    RebalanceDecision,
)
from crypto_trading.leg3_shadow_observer import compute_deflated_sharpe_ratio, simulate_shadow_nav
from crypto_trading.maker_execution_engine import MakerFirstExecutionStateMachine
from crypto_trading.market_data_store import (
    load_ohlcv_cached,
    normalize_ohlcv_df,
    save_ohlcv,
    validate_cache_dir,
)
from crypto_trading.order_execution_service import OrderIntent
from crypto_trading.risk_manager import (
    compute_cvar_position_cap,
    compute_ewma_garch_vol_scale,
    compute_funding_oi_crowding_scale,
)
from notifications.line_remote_ops import _is_patch_already_applied
from notifications.line_v2 import classify_command, resolve_regular_count
from worldquant_brain.ai_tuned_pool_loader import (
    compute_candidate_ev_score,
    compute_eiv_priority_score,
    compute_freshness_decay,
)
from worldquant_brain.consultant_rules import (
    compute_expected_alpha_value,
    score_cac_2026_ac_priority,
)
from worldquant_brain.dispatch_scheduler import compute_scope_dispatch_weights, extract_osmosis_gaps
from worldquant_brain.local_alpha_prescreener import (
    _compute_brier_and_ece,
    _predict_corr_estimator_proba,
    apply_region_delay_reliability_shrinkage,
    extract_alpha_surrogate_features,
    resolve_effective_corr_threshold,
)
from worldquant_brain.multi_sim_client import _safe_finite_float
from worldquant_brain.submission_ledger import read_quota_snapshot, summarize_submission_breakdown
from worldquant_brain.surrogate import verify_estimator_kind


def test_v2_pillars_wired_across_production_modules() -> None:
    root = pathlib.Path(__file__).resolve().parents[1]
    expectations = {
        "expr_kernel": (r"worldquant_brain\.expr_kernel", 10),
        "surrogate": (r"worldquant_brain\.surrogate", 1),
        "execution_core": (r"crypto_trading\.execution_core", 4),
        "market_data_store": (r"crypto_trading\.market_data_store", 4),
        "line_v2": (r"notifications\.line_v2", 1),
    }
    for name, (pat, min_files) in expectations.items():
        rx = re.compile(pat)
        hits = []
        for sub in ("worldquant_brain", "crypto_trading", "notifications", "quant_core", "scripts"):
            for p in (root / sub).rglob("*.py"):
                if name in p.parts or p.stem == name:
                    continue
                if rx.search(p.read_text(encoding="utf-8", errors="ignore")):
                    hits.append(str(p))
        assert len(hits) >= min_files, f"{name} expected >={min_files} call sites, got {len(hits)}: {hits}"


def test_p623_to_p626_absorbed_defenses(tmp_path: Path) -> None:
    assert _safe_finite_float(float("nan")) is None
    assert _safe_finite_float(float("inf")) is None
    assert _safe_finite_float(True) is None
    assert _safe_finite_float("1.5") == 1.5

    reg_p = tmp_path / "PATCH_REGISTRY.json"
    reg_p.write_text('{"head_applied_patch":"P620","host_applied_patches_reconciled":["P619","P620"]}', encoding="utf-8")
    assert _is_patch_already_applied(tmp_path, 619, 620) is True
    assert _is_patch_already_applied(tmp_path, 620, 620) is False

    assert compute_expected_alpha_value(fitness=float("nan"), prod_correlation=float("nan")) == 0.0
    sc = score_cac_2026_ac_priority({
        "settings": {"region": "CHN", "delay": 1},
        "sharpe": 2.0,
        "fitness": 1.3,
        "turnover": 18.0,
        "margin": 0.0012,
    })
    assert sc > 0.0
    assert score_cac_2026_ac_priority({"region": "CHN", "delay": 1, "sharpe": float("nan"), "fitness": 1.5}) == 0.0

    assert compute_cvar_position_cap(None) == 1.0
    assert 0.0 <= compute_cvar_position_cap([-0.05] * 20, max_cvar_pct=float("nan")) <= 1.0
    vol_res = compute_ewma_garch_vol_scale([0.01, -0.01, float("nan")] * 10, min_scale=0.8, max_scale=0.2)
    assert math.isfinite(vol_res["vol_scale"])
    ok_f, sc_f, _ = compute_funding_oi_crowding_scale(1, float("nan"), float("inf"))
    assert isinstance(ok_f, bool) and math.isfinite(sc_f)

    assert compute_deflated_sharpe_ratio([0.01, float("nan"), float("inf")] * 20) >= 0.0
    idx = pd.date_range("2026-01-01", periods=5, freq="1D", tz="UTC")
    wdf = pd.DataFrame({"BTC": [0.1] * 5}, index=idx)
    cdf = pd.DataFrame({"BTC": [100.0, 102.0, 101.0, 105.0, 108.0]}, index=idx)
    nav = simulate_shadow_nav(wdf, cdf, fee_bps_per_side=float("nan"))
    assert math.isfinite(nav["sharpe"]) and nav["days"] == 5

    assert math.isfinite(compute_eiv_priority_score(float("nan"), 0.5, float("inf")))
    assert math.isfinite(compute_candidate_ev_score(0.5, float("nan"), float("inf"), 1.0))
    fd = compute_freshness_decay("20261220", now_utc=datetime(2026, 12, 31, tzinfo=timezone.utc))
    assert 0.0 < fd < 1.0

    brier, ece = _compute_brier_and_ece(np.array([0, 1, 1]), np.array([0.1, float("nan"), 0.9]))
    assert math.isfinite(brier) and math.isfinite(ece)
    shrunk, rw = apply_region_delay_reliability_shrinkage(float("nan"), {"n": 20, "auc": 0.60, "pos_rate": 0.3})
    assert math.isfinite(shrunk) and 0.0 <= rw <= 1.0
    assert resolve_effective_corr_threshold(float("nan"), None) == 0.0

    raw = pd.DataFrame({
        "OpenTime": [1700000000000, float("inf"), 1700000000000, 1700014400000],
        "Open": [1, 1, 1, 2], "High": [2, 2, 2, 3], "Low": [1, 1, 1, 1], "Close": [1.5, 1.5, 1.5, 2.5],
        "Volume": [10, 10, 10, 20], "CloseTime": [1700014399999] * 4,
        "QuoteVol": [15] * 4, "Trades": [5] * 4, "TakerBuyBaseVol": [5] * 4, "TakerBuyQuoteVol": [7] * 4,
        "Ignore": [0] * 4, "Timestamp": [None, None, None, None],
    })
    norm = normalize_ohlcv_df(raw)
    assert len(norm) == 2
    assert norm["Timestamp"].isna().sum() == 0
    cp = tmp_path / "BTCUSDT_4h_7500.csv"
    save_ohlcv(cp, norm)
    assert validate_cache_dir(tmp_path)["ok"] is True
    d1 = load_ohlcv_cached(cp, ttl_sec=30.0)
    d2 = load_ohlcv_cached(cp, ttl_sec=30.0)
    assert d1 is not d2
    pd.testing.assert_frame_equal(d1, d2)


def test_execution_core_ledger_scheduler_and_surrogate_v6(tmp_path: Path) -> None:
    oi = OrderIntent(symbol="ETHUSDT", side="BUY", order_type="LIMIT", quantity=0.1, price=2000.0)
    coi = oi.to_core_intent()
    assert isinstance(coi, CoreOrderIntent) and coi.side == "BUY"

    sm = MakerFirstExecutionStateMachine()
    assert isinstance(sm.event_log, BoundedEventLog)

    dec = compute_rebalance_order(
        current_weight=0.25,
        target_weight=0.25,
        equity_usdt=1000.0,
        mark_price=100.0,
        unrealized_loss_pct=0.065,
    )
    assert dec["action"] == "SOFT_UNWIND"

    db_p = tmp_path / "vault.db"
    with sqlite3.connect(db_p) as con:
        con.execute("CREATE TABLE brain_daily_quota_state (day_est TEXT, exhausted_regular INTEGER, exhausted_power_pool INTEGER)")
        con.execute("INSERT INTO brain_daily_quota_state VALUES ('2026-12-31', 0, 0)")
        con.execute("CREATE TABLE brain_daily_submissions (day_str TEXT, submission_type TEXT)")
        con.executemany("INSERT INTO brain_daily_submissions VALUES (?, ?)", [("2026-12-31", "REGULAR"), ("2026-12-31", "POWER_POOL_PURE")])
        con.commit()
    snap = read_quota_snapshot(db_p, day_est="2026-12-31")
    assert snap.regular_submitted == 1 and snap.regular_remaining == 0
    assert snap.power_pool_submitted == 1 and snap.power_pool_remaining == 1
    assert summarize_submission_breakdown({"regular_count": 0, "count": 2, "pp_count": 2}) == {"regular": 0, "power_pool": 2, "super_alpha": 0}

    gaps = extract_osmosis_gaps({"scopes": {"EUR_D1": {"gap_ic_clean": 2}, "USA_D1": {"gap_ic_clean": 0}}})
    assert gaps == {"EUR_D1": 2}
    prios = compute_scope_dispatch_weights(
        osmosis_gaps=gaps,
        pyramid_deficits={"GLB_D1": 15},
        now_utc=datetime(2027, 1, 2, tzinfo=timezone.utc),
    )
    assert prios[0].scope == "EUR_D1"

    f_map = extract_alpha_surrogate_features("winsorize(zscore(vector_neut(anl4_eps, returns)), std=3.0)", region="EUR", dataset_id="analyst4", delay=1)
    assert f_map["ek_ast_has_vector_neut"] == 1.0
    assert f_map["ek_ast_has_winsorize"] == 1.0

    m_x = MagicMock(); m_x.predict_proba.return_value = np.array([[0.2, 0.8]])
    m_g = MagicMock(); m_g.predict_proba.return_value = np.array([[0.4, 0.6]])
    m_l = MagicMock(); m_l.predict_proba.return_value = np.array([[0.6, 0.4]])
    tri = {"xgb": m_x, "lgb": m_g, "lr": m_l, "w_xgb": 0.35, "w_lgb": 0.35}
    ok_tri, note_tri = verify_estimator_kind(tri, "xgb_lgb_lr_blend_raw")
    assert ok_tri is True and note_tri == "ok"
    p_tri = _predict_corr_estimator_proba(tri, np.zeros((1, 4)))
    assert abs(float(p_tri[0]) - (0.35 * 0.8 + 0.35 * 0.6 + 0.30 * 0.4)) < 1e-9

    assert resolve_regular_count({"regular_count": 0, "count": 3}) == 0
    assert classify_command("quota") == "quota_status"
