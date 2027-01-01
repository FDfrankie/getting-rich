from __future__ import annotations

from functools import lru_cache
import math
from typing import Any, Iterable, Sequence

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


_P666_SURROGATE_FEATURES_HARDENING = True


def _safe_nonneg_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        fv = float(val)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(fv):
        return default
    return max(0, int(fv))


def _safe_log1p(val: Any) -> float:
    n = _safe_nonneg_int(val, 0)
    out = float(math.log1p(n))
    return out if math.isfinite(out) else 0.0


@lru_cache(maxsize=32768)
def _extract_ast_corr_features_cached(s: str) -> tuple[float, ...]:
    raw_ops = extract_operator_counts(s)
    ops = {str(k): _safe_nonneg_int(v, 0) for k, v in raw_ops.items()} if isinstance(raw_ops, dict) else {}
    raw_fields = extract_data_fields(s)
    fields = [str(f) for f in raw_fields if f] if raw_fields else []
    raw_local_vars = extract_local_vars(s)
    local_vars = list(raw_local_vars) if raw_local_vars else []
    op_total = sum(ops.values())
    op_unique = len(ops)
    f_count = len(fields)
    non_pv = [f for f in fields if f not in BASE_PV_FIELDS]
    non_pv_count = len(non_pv)
    ts_ops = sum(v for k, v in ops.items() if k.startswith("ts_"))
    grp_ops = sum(v for k, v in ops.items() if k.startswith("group_"))
    max_win = _safe_nonneg_int(extract_non_backfill_max_window(s), 0)
    skel_len = len(str(structural_skeleton(s) or ""))
    canon_len = len(str(canonical_expression(s) or ""))
    depth_val = _safe_nonneg_int(ast_depth(s), 0)
    f_set = set(fields)
    denom_op = float(max(1, op_total))
    denom_f = float(max(1, f_count))
    raw_tuple = (
        float(depth_val),
        float(op_total),
        float(op_unique),
        float(f_count),
        float(non_pv_count),
        float(len(local_vars)),
        1.0 if ";" in s else 0.0,
        1.0 if ops.get("vector_neut", 0) > 0 else 0.0,
        1.0 if ops.get("regression_neut", 0) > 0 else 0.0,
        1.0 if ops.get("group_neutralize", 0) > 0 else 0.0,
        1.0 if ops.get("group_rank", 0) > 0 else 0.0,
        1.0 if ops.get("group_zscore", 0) > 0 else 0.0,
        1.0 if ops.get("trade_when", 0) > 0 else 0.0,
        1.0 if (ops.get("ts_decay_linear", 0) + ops.get("decay_linear", 0) + ops.get("ts_target_tvr_decay", 0)) > 0 else 0.0,
        1.0 if ops.get("ts_corr", 0) > 0 else 0.0,
        1.0 if ops.get("ts_regression", 0) > 0 else 0.0,
        1.0 if ops.get("ts_backfill", 0) > 0 else 0.0,
        1.0 if ops.get("winsorize", 0) > 0 else 0.0,
        1.0 if ops.get("zscore", 0) > 0 else 0.0,
        1.0 if ops.get("quantile", 0) > 0 else 0.0,
        1.0 if ops.get("signed_power", 0) > 0 else 0.0,
        1.0 if (ops.get("bucket", 0) + ops.get("densify", 0)) > 0 else 0.0,
        _safe_log1p(max_win),
        float(non_pv_count) / denom_f,
        float(ts_ops) / denom_op,
        float(grp_ops) / denom_op,
        _safe_log1p(skel_len),
        _safe_log1p(canon_len),
        1.0 if "returns" in f_set else 0.0,
        1.0 if f_set == {"close"} else 0.0,
    )
    return tuple(v if math.isfinite(v) else 0.0 for v in raw_tuple)


def extract_ast_corr_features(expr: str) -> dict[str, float]:
    s = str(expr or "").strip()
    if not s:
        return {k: 0.0 for k in AST_CORR_FEATURE_NAMES}
    vals = _extract_ast_corr_features_cached(s)
    return dict(zip(AST_CORR_FEATURE_NAMES, vals))


def build_ast_feature_matrix(exprs: Iterable[str] | Sequence[str] | None) -> tuple[np.ndarray, list[str]]:
    expr_list = list(exprs) if exprs is not None else []
    cache: dict[str, tuple[float, ...]] = {}
    n = len(expr_list)
    cols = list(AST_CORR_FEATURE_NAMES)
    mat = np.zeros((n, len(cols)), dtype=np.float32)
    for i, e in enumerate(expr_list):
        key = str(e or "").strip()
        row = cache.get(key)
        if row is None:
            feats = extract_ast_corr_features(key)
            row = tuple(feats[c] for c in cols)
            cache[key] = row
        mat[i, :] = row
    np.nan_to_num(mat, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return mat, cols
