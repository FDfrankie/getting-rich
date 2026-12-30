from __future__ import annotations

from typing import Sequence

import numpy as np

from worldquant_brain.expr_kernel import (
    BASE_PV_FIELDS,
    ast_depth,
    canonical_expression,
    extract_data_fields,
    extract_local_vars,
    extract_non_backfill_max_window,
    extract_operator_counts,
    structural_skeleton,
)

AST_CORR_FEATURE_NAMES: tuple[str, ...] = (
    "ast_depth",
    "ast_op_total",
    "ast_op_unique",
    "ast_field_count",
    "ast_non_pv_field_count",
    "ast_local_var_count",
    "ast_has_semicolon",
    "ast_has_vector_neut",
    "ast_has_regression_neut",
    "ast_has_group_neut",
    "ast_has_group_rank",
    "ast_has_group_zscore",
    "ast_has_trade_when",
    "ast_has_ts_decay",
    "ast_has_ts_corr",
    "ast_has_ts_regression",
    "ast_has_ts_backfill",
    "ast_has_winsorize",
    "ast_has_zscore",
    "ast_has_quantile",
    "ast_has_signed_power",
    "ast_has_bucket_or_densify",
    "ast_max_window_log",
    "ast_non_pv_ratio",
    "ast_ts_op_ratio",
    "ast_group_op_ratio",
    "ast_skeleton_len_log",
    "ast_canonical_len_log",
    "ast_uses_returns",
    "ast_uses_close_only",
)


def extract_ast_corr_features(expr: str) -> dict[str, float]:
    s = str(expr or "").strip()
    if not s:
        return {k: 0.0 for k in AST_CORR_FEATURE_NAMES}
    ops = extract_operator_counts(s)
    fields = extract_data_fields(s)
    local_vars = extract_local_vars(s)
    op_total = sum(ops.values())
    op_unique = len(ops)
    f_count = len(fields)
    non_pv = [f for f in fields if f not in BASE_PV_FIELDS]
    non_pv_count = len(non_pv)
    ts_ops = sum(v for k, v in ops.items() if k.startswith("ts_"))
    grp_ops = sum(v for k, v in ops.items() if k.startswith("group_"))
    max_win = extract_non_backfill_max_window(s)
    skel_len = len(structural_skeleton(s))
    canon_len = len(canonical_expression(s))
    f_set = set(fields)
    denom_op = float(max(1, op_total))
    denom_f = float(max(1, f_count))
    return {
        "ast_depth": float(ast_depth(s)),
        "ast_op_total": float(op_total),
        "ast_op_unique": float(op_unique),
        "ast_field_count": float(f_count),
        "ast_non_pv_field_count": float(non_pv_count),
        "ast_local_var_count": float(len(local_vars)),
        "ast_has_semicolon": 1.0 if ";" in s else 0.0,
        "ast_has_vector_neut": 1.0 if ops.get("vector_neut", 0) > 0 else 0.0,
        "ast_has_regression_neut": 1.0 if ops.get("regression_neut", 0) > 0 else 0.0,
        "ast_has_group_neut": 1.0 if ops.get("group_neutralize", 0) > 0 else 0.0,
        "ast_has_group_rank": 1.0 if ops.get("group_rank", 0) > 0 else 0.0,
        "ast_has_group_zscore": 1.0 if ops.get("group_zscore", 0) > 0 else 0.0,
        "ast_has_trade_when": 1.0 if ops.get("trade_when", 0) > 0 else 0.0,
        "ast_has_ts_decay": 1.0 if (ops.get("ts_decay_linear", 0) + ops.get("decay_linear", 0) + ops.get("ts_target_tvr_decay", 0)) > 0 else 0.0,
        "ast_has_ts_corr": 1.0 if ops.get("ts_corr", 0) > 0 else 0.0,
        "ast_has_ts_regression": 1.0 if ops.get("ts_regression", 0) > 0 else 0.0,
        "ast_has_ts_backfill": 1.0 if ops.get("ts_backfill", 0) > 0 else 0.0,
        "ast_has_winsorize": 1.0 if ops.get("winsorize", 0) > 0 else 0.0,
        "ast_has_zscore": 1.0 if ops.get("zscore", 0) > 0 else 0.0,
        "ast_has_quantile": 1.0 if ops.get("quantile", 0) > 0 else 0.0,
        "ast_has_signed_power": 1.0 if ops.get("signed_power", 0) > 0 else 0.0,
        "ast_has_bucket_or_densify": 1.0 if (ops.get("bucket", 0) + ops.get("densify", 0)) > 0 else 0.0,
        "ast_max_window_log": float(np.log1p(max(0, max_win))),
        "ast_non_pv_ratio": float(non_pv_count) / denom_f,
        "ast_ts_op_ratio": float(ts_ops) / denom_op,
        "ast_group_op_ratio": float(grp_ops) / denom_op,
        "ast_skeleton_len_log": float(np.log1p(skel_len)),
        "ast_canonical_len_log": float(np.log1p(canon_len)),
        "ast_uses_returns": 1.0 if "returns" in f_set else 0.0,
        "ast_uses_close_only": 1.0 if f_set == {"close"} else 0.0,
    }


def build_ast_feature_matrix(exprs: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    cache: dict[str, tuple[float, ...]] = {}
    n = len(exprs)
    cols = list(AST_CORR_FEATURE_NAMES)
    mat = np.zeros((n, len(cols)), dtype=np.float32)
    for i, e in enumerate(exprs):
        key = str(e or "").strip()
        row = cache.get(key)
        if row is None:
            feats = extract_ast_corr_features(key)
            row = tuple(feats[c] for c in cols)
            cache[key] = row
        mat[i, :] = row
    return mat, cols
