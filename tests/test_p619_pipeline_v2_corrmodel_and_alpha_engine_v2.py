from __future__ import annotations

import math
import numpy as np
import pytest

from crypto_trading.alpha_engine_v2 import (
    ACTION_CANCEL,
    ACTION_HOLD,
    ACTION_IOC_LIMIT,
    ACTION_POST_ONLY_BBO,
    ACTION_REPEG,
    AdaptiveMakerConfig,
    AdaptiveMakerExecutor,
    OrthogonalPortfolioV2,
    compute_cscv_pbo,
    simulate_adaptive_vs_deadhang,
)
from worldquant_brain.pipeline_v2 import (
    AIPoolSlotScheduler,
    CrossDatasetOrthogonizer,
    classify_and_gate_submission,
    count_ai_tuned_completions,
    expression_token_set,
    load_failed_corr_fingerprints,
    max_ast_jaccard_similarity,
    normalize_dataset_family,
)
from worldquant_brain.surrogate.calibration import (
    EmpiricalBayesSliceCalibrator,
    MonotonicTemperatureCalibrator,
    compute_brier_and_ece,
    extract_fold_safe_crowding_features,
)


def test_submission_gate_blocks_old_sim_low_sharpe_and_crowded_ast() -> None:
    d_old = classify_and_gate_submission(
        {
            "expression": "rank(close)",
            "sharpe": 2.4,
            "fitness": 1.5,
            "turnover": 0.25,
            "region": "EUR",
            "delay": 1,
            "is_check_status": "OLD_SIMULATION",
        }
    )
    assert not d_old.allowed
    assert d_old.reroute_to_pmr
    assert d_old.reason == "OLD_SIMULATION_BLOCKED"

    d_pp = classify_and_gate_submission(
        {
            "expression": "rank(close)",
            "sharpe": 1.35,
            "fitness": 0.70,
            "turnover": 0.20,
            "region": "USA",
            "delay": 1,
        }
    )
    assert d_pp.allowed
    assert d_pp.track == "POWER_POOL_PURE"

    d_low = classify_and_gate_submission(
        {
            "expression": "group_neutralize(ts_decay_linear(winsorize(rank(ts_zscore(ts_delta(close, 5), 20)), std=2.5), 4), sector)",
            "sharpe": 0.85,
            "fitness": 0.40,
            "turnover": 0.20,
            "region": "USA",
            "delay": 1,
        }
    )
    assert not d_low.allowed
    assert "BELOW_THRESHOLD" in d_low.reason

    fp = expression_token_set("group_neutralize(zscore(cashflow_op / cap), sector)")
    d_crowd = classify_and_gate_submission(
        {
            "expression": "group_neutralize(rank(cashflow_op / cap), industry)",
            "sharpe": 2.1,
            "fitness": 1.3,
            "turnover": 0.20,
            "region": "USA",
            "delay": 1,
        },
        failed_corr_fingerprints=(fp,),
    )
    assert not d_crowd.allowed
    assert d_crowd.reroute_to_pmr
    assert d_crowd.reason == "PRE_SUBMIT_CORR_AST_CROWDED"

    d_ok = classify_and_gate_submission(
        {
            "expression": "group_neutralize(ts_decay_linear(anl4_eps_mean, 8), sector)",
            "sharpe": 2.1,
            "fitness": 1.3,
            "turnover": 0.20,
            "region": "EUR",
            "delay": 1,
        },
        failed_corr_fingerprints=(fp,),
    )
    assert d_ok.allowed
    assert d_ok.track == "REGULAR"


def test_submission_gate_power_pool_pure_and_nan_guards() -> None:
    d_nan = classify_and_gate_submission(
        {"expression": "rank(close)", "sharpe": float("nan"), "fitness": 1.0, "turnover": 0.2}
    )
    assert not d_nan.allowed
    assert d_nan.reason == "NON_FINITE_METRICS"
    assert load_failed_corr_fingerprints(r"C:\nonexistent\no_such_db.sqlite") == ()
    assert max_ast_jaccard_similarity("", (expression_token_set("close"),)) == 0.0


def test_ai_pool_scheduler_reserves_40pct_and_counts_turbo_stage() -> None:
    sched = AIPoolSlotScheduler()
    hits = [
        t
        for t in range(10)
        if sched.resolve_ai_pool_turn(t, ai_sims_today=40, total_sims_today=100).allocate_ai
    ]
    assert len(hits) == 4
    d_def = sched.resolve_ai_pool_turn(1, ai_sims_today=5, total_sims_today=100)
    assert d_def.allocate_ai and d_def.bypass_global_cold
    assert d_def.reason == "DEFICIT_CATCHUP_RESERVE"
    assert count_ai_tuned_completions(
        [
            {"stage": "AI_TUNED_RESCUE"},
            {"stage": "AI_TUNED_TRIAGE_TURBO_P599"},
            {"source": "AI_POOL_EXTRA"},
            {"stage": "AFV2_EXPLORE"},
        ]
    ) == 3
    packed = sched.pack_ai_batches(
        [
            {"expression": "rank(close)", "region": "USA", "delay": 1},
            {"expression": "rank(vwap)", "region": "EUR", "delay": 1},
        ],
        target_batch_size=10,
        max_batches=2,
    )
    assert len(packed) == 2
    assert packed[0][0]["region"] == "EUR"


def test_cross_dataset_orthogonizer_swaps_dataset_and_respects_capability_gate() -> None:
    ortho = CrossDatasetOrthogonizer()
    assert normalize_dataset_family("fnd6_bal") == "fundamental"
    assert normalize_dataset_family("anl4_est") == "analyst"
    muts_no_reg = ortho.generate_orthogonal_variants(
        "rank(ts_zscore(close, 20))",
        {"region": "USA", "delay": 0, "dataset_id": "pv1"},
        unlocked_ops=(),
        max_variants=5,
    )
    assert len(muts_no_reg) >= 3
    for tag, ex, st in muts_no_reg:
        assert tag.startswith("FIX_CORR_XDS_")
        assert st["dataset_id"] != "pv1"
        assert "regression_neut(" not in ex
        assert "fnd110_" not in ex.lower()
    muts_reg = ortho.generate_orthogonal_variants(
        "rank(ts_zscore(close, 20))",
        {"region": "EUR", "delay": 1, "dataset_id": "pv1"},
        unlocked_ops=("regression_neut",),
        max_variants=4,
    )
    assert any("regression_neut(" in ex for _, ex, _ in muts_reg)


def test_monotonic_temperature_calibrator_strictly_preserves_order() -> None:
    rng = np.random.default_rng(7)
    raw = rng.uniform(0.02, 0.98, size=300)
    y = (raw + rng.normal(0, 0.12, size=300) > 0.65).astype(np.float64)
    cal = MonotonicTemperatureCalibrator().fit(raw, y)
    assert cal.fitted and cal.temperature > 0.0
    out = cal.transform(raw)
    order_raw = np.argsort(raw)
    order_cal = np.argsort(out)
    assert np.array_equal(order_raw, order_cal)
    br, ec = compute_brier_and_ece(y, out)
    assert 0.0 <= br <= 1.0 and 0.0 <= ec <= 1.0

    eb = EmpiricalBayesSliceCalibrator(prior_strength=10.0).fit(["EUR|D1"] * 50 + ["USA|D1"] * 50, y[:100])
    shifted = eb.apply(np.full(2, 0.5), ["EUR|D1", "USA|D1"])
    assert shifted.shape == (2,) and np.all(np.isfinite(shifted))

    tr_rows = [{"expression": "rank(close)", "dataset_id": "pv1", "region": "USA", "delay": 1, "y": 1.0}] * 10
    va_rows = [{"expression": "rank(close)", "dataset_id": "pv1", "region": "USA", "delay": 1, "y": 0.0}]
    cf = extract_fold_safe_crowding_features(tr_rows, va_rows)
    assert cf.shape == (1, 3) and np.all(np.isfinite(cf))


def test_adaptive_maker_executor_three_stages_and_guards() -> None:
    exe = AdaptiveMakerExecutor(AdaptiveMakerConfig(max_repegs=2, ioc_max_slippage_bps=6.0))
    d1 = exe.evaluate_order_stage({"side": "BUY", "status": "INIT"}, bid=100.0, ask=100.02)
    assert d1.stage == 1 and d1.action == ACTION_POST_ONLY_BBO and d1.post_only

    d2 = exe.evaluate_order_stage(
        {"side": "BUY", "status": "WORKING", "limit_price": 100.0, "arrival_mid": 100.01, "replaces_count": 0},
        bid=100.05,
        ask=100.07,
        signal_strength=0.75,
    )
    assert d2.stage == 2 and d2.action == ACTION_REPEG and d2.post_only

    d3_ok = exe.evaluate_order_stage(
        {"side": "BUY", "status": "WORKING", "limit_price": 100.0, "arrival_mid": 100.01, "replaces_count": 2},
        bid=100.04,
        ask=100.05,
        signal_strength=0.80,
        live_order_entry_approved=False,
        venue="BINANCE_TESTNET",
    )
    assert d3_ok.stage == 3 and d3_ok.action == ACTION_IOC_LIMIT and d3_ok.time_in_force == "IOC"

    d3_slip = exe.evaluate_order_stage(
        {"side": "BUY", "status": "WORKING", "limit_price": 100.0, "arrival_mid": 100.0, "replaces_count": 2},
        bid=100.12,
        ask=100.14,
        signal_strength=0.80,
        live_order_entry_approved=False,
        venue="BINANCE_TESTNET",
    )
    assert d3_slip.action == ACTION_CANCEL and d3_slip.reason == "STAGE3_IOC_SLIPPAGE_CAP_EXCEEDED"

    d3_live = exe.evaluate_order_stage(
        {"side": "BUY", "status": "WORKING", "limit_price": 100.0, "arrival_mid": 100.01, "replaces_count": 2},
        bid=100.04,
        ask=100.05,
        signal_strength=0.80,
        live_order_entry_approved=True,
        venue="BINANCE_TESTNET",
    )
    assert d3_live.action != ACTION_IOC_LIMIT

    d3_bx = exe.evaluate_order_stage(
        {"side": "BUY", "status": "WORKING", "limit_price": 100.0, "arrival_mid": 100.01, "replaces_count": 2},
        bid=100.04,
        ask=100.05,
        signal_strength=0.80,
        live_order_entry_approved=False,
        venue="BITUNIX_LIVE",
    )
    assert d3_bx.action != ACTION_IOC_LIMIT

    d_hold = exe.evaluate_order_stage(
        {"side": "BUY", "status": "WORKING", "limit_price": 100.0, "arrival_mid": 100.01, "replaces_count": 0},
        bid=100.01,
        ask=100.02,
        elapsed_sec=10.0,
    )
    assert d_hold.action == ACTION_HOLD

    sim = simulate_adaptive_vs_deadhang([[1.0, 4.0, 5.0, 6.0], [-2.0, -3.0]])
    assert sim["ok"] and sim["adaptive_3stage"]["fill_rate_pct"] >= sim["deadhang_post_only"]["fill_rate_pct"]


def test_orthogonal_portfolio_v2_chop_beta_neutral_and_cscv_pbo() -> None:
    op = OrthogonalPortfolioV2()
    sa = {"BTCUSDT": -0.30, "ETHUSDT": -0.30}
    sc = {"BTCUSDT": 0.25, "ETHUSDT": -0.25, "SOLUSDT": 0.25, "XRPUSDT": -0.25}
    w_chop, m_chop = op.synthesize_weights(sa, sc, "CHOP_RANGE")
    assert m_chop["beta_neutral_enforced"]
    assert abs(m_chop["net_beta_exposure"]) <= 0.1001
    assert m_chop["gross_exposure"] >= 0.34
    assert all(math.isfinite(v) for v in w_chop.values())

    rng = np.random.default_rng(1)
    r_mat = rng.normal(0.0005, 0.01, size=(160, 4))
    pbo = compute_cscv_pbo(r_mat, n_splits=8)
    assert 0.0 <= pbo <= 1.0
