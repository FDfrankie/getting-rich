from __future__ import annotations

import json
import math
from collections import deque
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from crypto_trading.continuous_rebalance_engine import (
    ContinuousRebalanceConfig,
    compute_rebalance_order,
)
from crypto_trading.leg3_shadow_observer import _refresh_closed_market_cache
from crypto_trading.maker_execution_engine import (
    MakerFirstExecutionStateMachine,
    MakerOrderState,
    compute_ex_ante_urgency_bps,
)
from portfolio.regime_risk_allocator import compute_ledoit_wolf_shrinkage_cov
from worldquant_brain.ai_tuned_pool_loader import _is_gold_safe_expression
from worldquant_brain.alpha_lifecycle import submission_eligibility
from worldquant_brain.alpha_novelty import evaluate_correlation_buffer
from worldquant_brain.canonical_ast import parse_fastexpr
from worldquant_brain.corr_immune import extract_data_fields, has_outer_orthogonalization_ast
from worldquant_brain.crowded_factor_bank import CrowdedFactorBank, _extract_fields
from worldquant_brain.d0_and_ast_engine import _extract_ops_and_fields
from worldquant_brain.fastexpr_linter import lint_fastexpr
from worldquant_brain.forbidden_edit_motif import motif_repair_succeeded
from worldquant_brain.gp_alpha_synthesizer import _split_top_level_semicolon, _swap_group_token
from worldquant_brain.near_miss_rescuer import build_rescue_mutations
from worldquant_brain.throughput_and_prescreen import (
    _infer_datasets_from_expression,
    _is_synthetic_dataset_label,
)
from worldquant_brain.underutilized_free_track import _is_free_ds_circuit_broken


def test_refresh_closed_market_cache_writes_12_cols_and_backfills_nan_timestamp(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    cols = [
        "OpenTime", "Open", "High", "Low", "Close", "Volume",
        "CloseTime", "QuoteVol", "Trades", "TakerBuyBaseVol", "TakerBuyQuoteVol", "Ignore", "Timestamp",
    ]
    df_init = pd.DataFrame([
        [1700000000000, 100.0, 101.0, 99.0, 100.5, 10.0, 1700014399999, 1000.0, 50.0, 5.0, 500.0, 0.0, ""],
    ], columns=cols)
    csv_p = tmp_path / "BTCUSDT_4h_7500.csv"
    df_init.to_csv(csv_p, index=False, lineterminator="\n")

    new_kline = [
        1700014400000, "100.5", "102.0", "100.0", "101.5", "12.0",
        1700028799999, "1210.0", 60, "6.0", "605.0", "0",
    ]

    def _fake_urlopen(url: str, timeout: int = 8):
        cm = MagicMock()
        if "/time" in url:
            body = json.dumps({"serverTime": 1700100000000}).encode("utf-8")
        else:
            body = json.dumps([new_kline]).encode("utf-8")
        cm.__enter__.return_value.read.return_value = body
        cm.__exit__.return_value = False
        return cm

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        res = _refresh_closed_market_cache(tmp_path, ("BTCUSDT",))
    assert res["appended"] == 1
    out = pd.read_csv(csv_p)
    assert len(out) == 2
    assert out["Timestamp"].isna().sum() == 0
    assert out["QuoteVol"].isna().sum() == 0
    assert out["Trades"].isna().sum() == 0
    assert out["Timestamp"].iloc[1].endswith("+00:00")
    assert out["OpenTime"].is_monotonic_increasing


def test_fe10_quotes_and_semicolon_in_parens_blocked() -> None:
    sett = {"region": "USA", "delay": 1, "universe": "TOP3000", "decay": 4, "neutralization": "SUBINDUSTRY", "truncation": 0.04}
    r_quote = lint_fastexpr('rank(close, "bad)', sett, consultant_mode=True)
    assert not r_quote["ok"]
    assert "FE10" in r_quote["rules_triggered"]

    r_semi = lint_fastexpr("rank(a = close; a)", sett, consultant_mode=True)
    assert not r_semi["ok"]
    assert "FE10" in r_semi["rules_triggered"]

    assert _is_gold_safe_expression('rank(close, "bad)') is False
    assert _is_gold_safe_expression("rank(a = close; a)") is False
    assert _is_gold_safe_expression("x = rank(close); group_neutralize(x, industry)") is True


def test_synthetic_ds_attribution_and_free_track_circuit_breaker() -> None:
    assert _is_synthetic_dataset_label("corr_rescue") is True
    assert _is_synthetic_dataset_label("post_mortem_repair") is True
    assert _is_synthetic_dataset_label("analyst8") is False
    assert "dl_riskfree_returns" in _infer_datasets_from_expression("probability_label1_5quantile_foo")
    assert "techindi_model" in _infer_datasets_from_expression("predicted_first_quantile_ten_day_return_14")

    mock_cb = MagicMock()
    mock_cb.is_blocked.return_value = (True, "PROD_CORR")
    with patch("worldquant_brain.throughput_and_prescreen.get_feedback_circuit_breaker", return_value=mock_cb):
        assert _is_free_ds_circuit_broken("EUR", "techindi_model") is True


def test_multi_statement_semicolon_wrapping_and_lhs_exclusion() -> None:
    expr = "sig = rank(fnd28_pe); winsorize(sig, std=3.0)"
    muts = build_rescue_mutations(
        expr,
        fail_reason="PROD_CORRELATION=0.80 HIGH_TURNOVER",
        turnover=0.35,
        sharpe=1.65,
        region="USA",
        current_neutralization="SUBINDUSTRY",
    )
    assert len(muts) > 0
    for m in muts:
        me = str(m["expression"])
        assert lint_fastexpr(me, {"region": "USA", "delay": 1, "neutralization": "CROWDING", "decay": 4, "truncation": 0.04}, consultant_mode=True)["ok"] or ";" not in me or me.startswith("sig = ")

    assert "sig" not in extract_data_fields(expr)
    assert "fnd28_pe" in extract_data_fields(expr)
    assert has_outer_orthogonalization_ast("sig = rank(close); quantile(vector_neut(sig, returns), driver=gaussian)") is True
    _, d0_fields = _extract_ops_and_fields(expr)
    assert "sig" not in d0_fields
    assert "sig" not in _extract_fields(expr)

    bank = CrowdedFactorBank(crowding_threshold=0.5)
    orth = bank.auto_orthogonalize("sig = rank(close); rank(sig)")
    assert orth.startswith("sig = rank(close); ")
    assert "vector_neut(rank(sig)" in orth


def test_alpha_novelty_lifecycle_ast_motif_and_gp_hygiene() -> None:
    d_nan = evaluate_correlation_buffer(float("nan"), shares_raw_fields=False)
    d_inf = evaluate_correlation_buffer(float("inf"), shares_raw_fields=True)
    assert d_nan.decision == "QUARANTINE" and not d_nan.allowed_for_brain
    assert d_inf.decision == "QUARANTINE" and not d_inf.allowed_for_brain

    elig_nan = submission_eligibility({
        "status": "SUBMISSION_CANDIDATE",
        "sharpe": float("nan"),
        "fitness": 1.2,
        "turnover": 0.2,
        "margin_bps": 10.0,
        "drawdown": 0.05,
        "is_check_status": "PASS",
        "self_correlation": 0.3,
        "brain_simulation_id": "sim1",
    })
    assert not elig_nan.ready
    assert "SHARPE_GATE_FAILED" in elig_nan.reasons

    elig_neg_corr = submission_eligibility({
        "status": "SUBMISSION_CANDIDATE",
        "sharpe": 1.8,
        "fitness": 1.2,
        "turnover": 0.2,
        "margin_bps": 10.0,
        "drawdown": 0.05,
        "is_check_status": "PASS",
        "self_correlation": -0.80,
        "brain_simulation_id": "sim1",
    })
    assert not elig_neg_corr.ready
    assert "CORRELATION_GATE_FAILED" in elig_neg_corr.reasons

    s1 = parse_fastexpr("x = rank(close); ts_decay_linear(x, 10)").structural_expression
    s2 = parse_fastexpr("x = rank(close); x").structural_expression
    assert s1 == s2

    _base_motif = dict(
        before_fitness=0.9,
        before_turnover=0.25,
        after_turnover=0.22,
        before_sub_universe_sharpe=0.8,
        after_sub_universe_sharpe=0.9,
        after_sub_universe_passed=True,
        before_margin=0.001,
        after_margin=0.0012,
        before_correlation=0.80,
        after_correlation=0.55,
    )
    assert motif_repair_succeeded(
        failure_gate="PROD_CORRELATION",
        before_sharpe=1.8,
        after_sharpe=1.75,
        after_fitness=1.2,
        **_base_motif,
    ) is True
    assert motif_repair_succeeded(
        failure_gate="LOW_FITNESS",
        before_sharpe=1.5,
        after_sharpe=1.45,
        after_fitness=1.1,
        **_base_motif,
    ) is True
    assert _swap_group_token("group_rank(close, subindustry)", "industry") == "group_rank(close, industry)"
    pre, tail = _split_top_level_semicolon("a = close; rank(a)")
    assert pre == "a = close;" and tail == "rank(a)"


def test_ledoit_wolf_empty_nan_and_p608_preservation() -> None:
    cov_e, a_e = compute_ledoit_wolf_shrinkage_cov(pd.DataFrame())
    assert cov_e.shape == (1, 1) and a_e == 1.0 and np.all(np.isfinite(cov_e))

    df_nan = pd.DataFrame({"A": [float("nan")] * 15, "B": [float("inf")] * 15})
    cov_n, a_n = compute_ledoit_wolf_shrinkage_cov(df_nan)
    assert cov_n.shape == (2, 2) and a_n == 1.0 and np.all(np.isfinite(cov_n))

    dec = compute_rebalance_order(
        current_weight=0.30,
        target_weight=0.0,
        equity_usdt=10000.0,
        mark_price=3000.0,
        atr_pct=0.01,
        unrealized_loss_pct=0.025,
        config=ContinuousRebalanceConfig(emergency_atr_mult=4.0, soft_unwind_atr_mult=2.0, soft_unwind_cut_fraction=0.5, min_rebalance_notional_usdt=10.0),
    )
    assert dec["action"] != "SOFT_UNWIND"

    st = MakerOrderState.from_dict({"symbol": "ETH/USDT", "side": "BUY", "target_qty": 1.0, "filled_qty": 1.0, "remaining_qty": 0.0, "amount": 1.0, "limit_price": 3000.0})
    assert st.remaining_qty == 0.0
    sm = MakerFirstExecutionStateMachine()
    assert isinstance(sm.is_bps_samples, deque) and sm.is_bps_samples.maxlen == 1000
    assert math.isfinite(compute_ex_ante_urgency_bps(float("nan"), 0.5, 2.0, 0.1))
