from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from crypto_trading.execution_core import (
    BoundedEventLog,
    CancelResult,
    InstrumentSpec,
    OrderIntent,
    OrderState,
    RebalanceDecision,
)
from crypto_trading.market_data_store import (
    OHLCV_CANONICAL_COLS,
    backfill_timestamps,
    merge_and_save_ohlcv,
    validate_cache_dir,
)
from notifications.line_v2 import (
    classify_command,
    format_quota_summary,
    format_today_submissions_lines,
    resolve_regular_count,
)
from worldquant_brain.crowded_factor_bank import CrowdedFactorBank
from worldquant_brain.expr_kernel import (
    ast_depth,
    canonical_expression,
    extract_data_fields,
    extract_local_vars,
    extract_non_backfill_max_window,
    extract_operator_counts,
    orthogonalize_expr,
    parse_ast,
    sign_flip_expr,
    split_last_semicolon_stmt,
    strip_outer_parens,
    structural_skeleton,
    swap_group_token,
    validate_syntax,
    winsorize_expr,
    zscore_expr,
)
from worldquant_brain.surrogate import (
    AST_CORR_FEATURE_NAMES,
    NumericGuard,
    SurrogateArtifact,
    build_ast_feature_matrix,
    check_slice_collapse,
    evaluate_corr_promotion,
    extract_ast_corr_features,
    normalize_regional_metrics,
    verify_estimator_kind,
)


def test_expr_kernel_parser_and_brace_guard() -> None:
    expr = "sig = ts_backfill(anl4_eps, 120); winsorize(zscore(ts_delta(sig, 20)), std=3.0)"
    node = parse_ast(expr)
    assert node is not None
    assert validate_syntax(expr).ok is True
    assert validate_syntax("rank({p['grp']})").ok is False
    assert "FE10" in validate_syntax("rank({x})").rules_triggered
    assert extract_local_vars(expr) == frozenset({"sig"})
    assert extract_data_fields(expr) == ["anl4_eps"]
    assert extract_non_backfill_max_window(expr) == 20
    assert ast_depth(expr) >= 4
    ops = extract_operator_counts(expr)
    assert ops["winsorize"] == 1
    assert ops["ts_delta"] == 1


def test_expr_kernel_transforms_and_crowded_bank_delegate() -> None:
    expr = "a = rank(close); winsorize(zscore(a), std=3.0)"
    prefix, tail = split_last_semicolon_stmt(expr)
    assert prefix == "a = rank(close)"
    assert tail == "winsorize(zscore(a), std=3.0)"
    assert strip_outer_parens("((rank(close)))") == "rank(close)"
    assert winsorize_expr("winsorize(rank(close), std=3.0)") == "winsorize(rank(close), std=3.0)"
    assert zscore_expr("zscore(rank(close))") == "zscore(rank(close))"
    assert sign_flip_expr("a = rank(close); -(a)") == "a = rank(close); a"
    assert swap_group_token("group_rank(close, subindustry)", "country") == "group_rank(close, country)"
    ortho = orthogonalize_expr(expr, "ts_zscore(returns, 20)")
    assert ortho.startswith("a = rank(close);")
    assert "vector_neut(" in ortho
    bank = CrowdedFactorBank()
    assert bank.auto_orthogonalize(expr, "ts_zscore(returns, 20)") == ortho
    assert canonical_expression("TS_Delta(close, 5)") == "ts_delta(close,5)"
    assert structural_skeleton("ts_decay_linear(ts_delta(close, 5), 10)") == "ts_delta(close,#)"


def test_surrogate_contracts_features_and_gates() -> None:
    assert NumericGuard.finite_float("nan", 1.25) == 1.25
    assert NumericGuard.finite_prob(1.7) == 1.0
    assert NumericGuard.finite_prob(-0.3) == 0.0

    ok_blend, _ = verify_estimator_kind({"xgb": object(), "lr": object(), "w_xgb": 0.7}, "xgb_lr_blend_raw")
    assert ok_blend is True
    bad_blend, note = verify_estimator_kind(object(), "xgb_lr_blend_raw")
    assert bad_blend is False
    assert "Mapping" in note

    meta = {
        "estimator_kind": "xgb_lr_blend_raw",
        "corr_auc": 0.86,
        "corr_brier": 0.10,
        "corr_ece": 0.06,
        "within_region_corr_auc": 0.66,
        "regional_delay_metrics": {"EUR|D1": {"n": 25, "auc": 0.62, "brier": 0.11, "ece": 0.08}},
    }
    art = SurrogateArtifact.from_payload(meta, {"xgb": 1, "lr": 1, "w_xgb": 0.5})
    assert art.model_verified is True
    assert "EUR|D1" in normalize_regional_metrics(meta)

    collapsed, names = check_slice_collapse(
        {"EUR|D1": {"n": 20, "auc": 0.62}},
        {"EUR|D1": {"n": 20, "auc": 0.40}},
    )
    assert collapsed is True
    assert names == ["EUR|D1"]

    dec_nan = evaluate_corr_promotion(
        corr_auc=float("nan"),
        corr_brier=0.10,
        corr_ece=0.05,
        corr_within_auc=0.70,
        corr_train_n=1200,
        corr_estimator_kind="xgb_lr_blend_raw",
        corr_rd_metrics={},
        prev_meta=meta,
    )
    assert dec_nan.accepted is False

    feats = extract_ast_corr_features("sig = vector_neut(ts_delta(anl4_eps, 20), returns); winsorize(zscore(sig), std=3.0)")
    assert set(feats.keys()) == set(AST_CORR_FEATURE_NAMES)
    assert feats["ast_has_vector_neut"] == 1.0
    assert feats["ast_has_semicolon"] == 1.0
    mat, cols = build_ast_feature_matrix(["rank(close)", "ts_delta(close, 5)"])
    assert mat.shape == (2, len(AST_CORR_FEATURE_NAMES))
    assert cols == list(AST_CORR_FEATURE_NAMES)


def test_market_data_store_and_execution_core(tmp_path: Path) -> None:
    df_old = pd.DataFrame(
        [
            {
                "OpenTime": 1700000000000,
                "Open": 100.0,
                "High": 101.0,
                "Low": 99.0,
                "Close": 100.5,
                "Volume": 10.0,
                "CloseTime": 1700014399999,
                "QuoteVol": 1005.0,
                "Trades": 50.0,
                "TakerBuyBaseVol": 5.0,
                "TakerBuyQuoteVol": 502.5,
                "Ignore": 0.0,
                "Timestamp": None,
            }
        ]
    )
    fixed = backfill_timestamps(df_old)
    assert isinstance(fixed.loc[0, "Timestamp"], str) and fixed.loc[0, "Timestamp"].endswith("+00:00")

    csv_p = tmp_path / "BTCUSDT_4h_7500.csv"
    df_old.to_csv(csv_p, index=False)
    appended = merge_and_save_ohlcv(
        csv_p,
        df_old,
        [
            {
                "OpenTime": 1700014400000,
                "Open": 100.5,
                "High": 102.0,
                "Low": 100.0,
                "Close": 101.5,
                "Volume": 12.0,
                "CloseTime": 1700028799999,
                "QuoteVol": 1218.0,
                "Trades": 60.0,
                "TakerBuyBaseVol": 6.0,
                "TakerBuyQuoteVol": 609.0,
                "Ignore": 0.0,
                "Timestamp": None,
            }
        ],
    )
    assert appended == 1
    rep = validate_cache_dir(tmp_path)
    assert rep["ok"] is True
    assert rep["checked"] == 1
    assert tuple(pd.read_csv(csv_p).columns) == OHLCV_CANONICAL_COLS

    spec = InstrumentSpec("BTCUSDT", tick_size=0.1, step_size=0.001, min_quantity=0.002)
    assert spec.min_qty == spec.min_quantity
    assert math.isclose(spec.round_qty(0.0129), 0.012, rel_tol=1e-9)
    intent = OrderIntent(symbol="BTCUSDT", side="buy", qty=0.01, price=50000.0)
    assert intent.side == "BUY"
    state = OrderState(order_id="1", symbol="BTCUSDT", side="BUY", target_qty=1.0, filled_qty=0.4, remaining_qty=0.0, status="CANCELLED")
    assert state.remaining_qty == 0.0
    dec = RebalanceDecision("SOFT_UNWIND", "SELL", 0.5, "drift", 0.0, 100.0)
    assert dec.action == "SOFT_UNWIND"
    with pytest.raises(ValueError):
        RebalanceDecision("SOFT_UNWIND", "BUY", 0.5, "bad_side", 0.0, 100.0)
    cr = CancelResult(success=True, order_id="1", status="CANCELLED")
    assert cr.success is True
    log = BoundedEventLog[int](maxlen=3)
    for i in range(5):
        log.append(i)
    assert log.snapshot() == [2, 3, 4]


def test_line_v2_formatters_and_router() -> None:
    sub = {"regular_count": 0, "count": 2, "power_pool_count": 2, "super_alpha_count": 0}
    assert resolve_regular_count(sub) == 0
    assert format_quota_summary(sub) == "Regular 0/1 | PP 2/2 | SA 0/1"
    lines = format_today_submissions_lines(sub)
    assert lines == ["• 今日已交：0"]
    assert classify_command("狀態") == "status_report"
    assert classify_command("profit today") == "profit_report"
    assert classify_command("unknown_xyz") is None
