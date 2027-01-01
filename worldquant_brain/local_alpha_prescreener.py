"""100% Offline Local WorldQuant BRAIN Alpha Pre-Screener (P89 / P99 Overhauled).

Runs zero-API-call local FastExpr AST evaluation, strict delay=1 dollar-neutral OOS scoring,
and pairwise self-correlation (< 0.50) screening against cached consultant_reserve Alphas so
the system continuously mines high-hit-rate Alphas even during BRAIN 429 standby lockouts.

P99 Fixes:
  (a) Strict AST whitelist `is_pure_pv_fastexpr()` so non-PV expressions are bypassed to BRAIN without rejection.
  (b) `ts_arg_max`/`ts_arg_min` return `len(a) - 1 - idx` (BRAIN days-ago convention, NaN-safe).
  (c) True within-group `group_rank` / `group_zscore`.
  (d) 3-iteration `_neutralize_and_truncate` capping weights at `0.08` with zero net exposure.
  (e) Default `cost_bps=0.0` (Gross PnL matching BRAIN) + `local_margin`.
  (f) Vectorized NumPy `ts_decay_linear`.
  (g) Uses `quant_core.db.managed_connection` for queue SQLite.
"""
from __future__ import annotations

import ast
import hashlib
import logging
import math
import os
import random
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from quant_core.shared_factors import benchmark_beta_residual, rolling_skewness_and_vov, signed_amihud

ALLOWED_FUNCS: frozenset[str] = frozenset({
    "rank", "zscore", "scale", "winsorize", "normalize", "reverse", "quantile", "bucket", "densify",
    "group_neutralize", "group_rank", "group_zscore", "group_mean", "group_scale", "group_backfill",
    "ts_rank", "ts_mean", "ts_std_dev", "ts_sum", "ts_delta", "ts_delay", "ts_decay_linear",
    "ts_corr", "ts_covariance", "ts_arg_max", "ts_arg_min", "ts_quantile",
    "ts_zscore", "ts_av_diff", "ts_skewness", "ts_scale", "ts_entropy", "ts_backfill", "ts_regression",
    "hump", "ts_target_tvr_decay", "vector_neut", "vector_proj", "regression_proj", "trade_when", "if_else",
    "greater", "less", "is_nan", "sigmoid", "tanh",
    "add", "multiply", "subtract", "divide", "power",
    "log", "abs", "sign", "signed_power", "sqrt", "max", "min",
})

PURE_PV_FIELDS: frozenset[str] = frozenset({
    "open", "high", "low", "close", "volume", "vwap", "returns", "adv20",
    "sector", "industry", "subindustry", "market", "country", "exchange", "currency",
    "true", "false", "nan",
})


LOW_CALIBRATION_PV_REGIONS: frozenset[str] = frozenset({"ASI", "CHN", "GBR", "KOR", "TWN", "HKG"})


@dataclass
class LocalPreScreenResult:
    expression: str
    expr_hash: str
    valid: bool
    local_sharpe: float
    local_fitness: float
    local_turnover: float
    local_max_dd: float
    half1_sharpe: float
    half2_sharpe: float
    max_vault_corr: float
    passed: bool
    reason: str
    local_margin: float = 0.0
    bypassed_non_pv: bool = False


def _as_df(x: Any, template: pd.DataFrame) -> pd.DataFrame:
    if isinstance(x, pd.DataFrame):
        return x.reindex_like(template).astype(float)
    if isinstance(x, str) and x.lower() == "market":
        mkt = template.pct_change().fillna(0.0).mean(axis=1)
        return pd.DataFrame(np.repeat(mkt.to_numpy()[:, None], template.shape[1], axis=1), index=template.index, columns=template.columns, dtype=float)
    return pd.DataFrame(float(x), index=template.index, columns=template.columns, dtype=float)


def _op_rank(x: pd.DataFrame) -> pd.DataFrame:
    return x.rank(axis=1, pct=True)


def _op_zscore(x: pd.DataFrame) -> pd.DataFrame:
    mu = x.mean(axis=1)
    sd = x.std(axis=1).replace(0.0, np.nan)
    return x.sub(mu, axis=0).div(sd, axis=0)


def _op_scale(x: pd.DataFrame) -> pd.DataFrame:
    denom = x.abs().sum(axis=1).replace(0.0, np.nan)
    return x.div(denom, axis=0)


def _op_winsorize(x: pd.DataFrame, std: float = 4.0) -> pd.DataFrame:
    mu = x.mean(axis=1)
    sd = x.std(axis=1).fillna(0.0)
    lo = mu - float(std) * sd
    hi = mu + float(std) * sd
    return x.clip(lower=lo, upper=hi, axis=0)


def _op_normalize(x: pd.DataFrame, *, use_std: bool = True, limit: float = 0.0) -> pd.DataFrame:
    mu = x.mean(axis=1)
    out = x.sub(mu, axis=0)
    if use_std:
        sd = x.std(axis=1).replace(0.0, np.nan)
        out = out.div(sd, axis=0)
    if limit and float(limit) > 0.0:
        out = out.clip(lower=-float(limit), upper=float(limit))
    return out


def _op_group_mean(x: pd.DataFrame, groups: pd.Series | None) -> pd.DataFrame:
    if groups is None:
        m = x.mean(axis=1)
        return pd.DataFrame(np.repeat(m.to_numpy()[:, None], x.shape[1], axis=1), index=x.index, columns=x.columns)
    out = pd.DataFrame(np.nan, index=x.index, columns=x.columns, dtype=float)
    for g in groups.dropna().unique():
        cols = groups[groups == g].index.intersection(x.columns)
        if len(cols) > 0:
            m = x[cols].mean(axis=1)
            out[cols] = np.repeat(m.to_numpy()[:, None], len(cols), axis=1)
    return out


def _op_group_std(x: pd.DataFrame, groups: pd.Series | None) -> pd.DataFrame:
    if groups is None:
        s = x.std(axis=1)
        return pd.DataFrame(np.repeat(s.to_numpy()[:, None], x.shape[1], axis=1), index=x.index, columns=x.columns)
    out = pd.DataFrame(np.nan, index=x.index, columns=x.columns, dtype=float)
    for g in groups.dropna().unique():
        cols = groups[groups == g].index.intersection(x.columns)
        if len(cols) > 0:
            s = x[cols].std(axis=1)
            out[cols] = np.repeat(s.to_numpy()[:, None], len(cols), axis=1)
    return out


def _op_ts_regression(y: pd.DataFrame, x: pd.DataFrame, d: int, lag: int = 0, rettype: int = 0) -> pd.DataFrame:
    d = max(3, int(d))
    min_p = max(3, d // 2)
    x_lag = x.shift(max(0, int(lag))) if int(lag) > 0 else x
    mx = x_lag.rolling(d, min_periods=min_p).mean()
    my = y.rolling(d, min_periods=min_p).mean()
    cov = (y * x_lag).rolling(d, min_periods=min_p).mean() - my * mx
    vx = (x_lag * x_lag).rolling(d, min_periods=min_p).mean() - mx * mx
    beta = cov / vx.replace(0.0, np.nan)
    intercept = my - beta * mx
    rt = int(rettype)
    if rt == 2:
        return beta
    if rt == 1:
        return intercept
    if rt in (3, 6):
        corr = y.rolling(d, min_periods=min_p).corr(x_lag)
        return corr * corr
    return y - (intercept + beta * x_lag)


def _op_cs_vector_ols(x: pd.DataFrame, y: pd.DataFrame, *, project: bool = False) -> pd.DataFrame:
    xa = x.to_numpy(dtype=float, copy=False)
    ya = y.to_numpy(dtype=float, copy=False)
    valid = np.isfinite(xa) & np.isfinite(ya)
    xc = np.where(valid, xa, 0.0)
    yc = np.where(valid, ya, 0.0)
    denom = np.sum(yc * yc, axis=1, keepdims=True)
    num = np.sum(xc * yc, axis=1, keepdims=True)
    beta = np.divide(num, denom, out=np.zeros_like(num), where=denom > 1e-12)
    res = beta * yc if project else (xc - beta * yc)
    return pd.DataFrame(np.where(valid, res, np.nan), index=x.index, columns=x.columns)


def _op_hump(x: pd.DataFrame, hump_frac: float = 0.01) -> pd.DataFrame:
    arr = x.to_numpy(dtype=float, copy=True)
    if arr.shape[0] < 2:
        return x.astype(float)
    row_sums = np.nansum(np.abs(arr), axis=1, keepdims=True)
    thresh = np.maximum(1e-9, row_sums * max(0.0, float(hump_frac)))
    for t in range(1, arr.shape[0]):
        prev = arr[t - 1]
        cur = arr[t]
        mask = np.isfinite(prev) & np.isfinite(cur) & (np.abs(cur - prev) < thresh[t])
        arr[t, mask] = prev[mask]
    return pd.DataFrame(arr, index=x.index, columns=x.columns)


def _op_ts_decay_linear(x: pd.DataFrame, d: int) -> pd.DataFrame:
    """Vectorized NumPy linear decay matching BRAIN ts_decay_linear (8x faster than rolling.apply)."""
    d = max(1, int(d))
    if d == 1:
        return x.astype(float)
    arr = x.to_numpy(dtype=float, copy=False)
    n_rows, n_cols = arr.shape
    weights = np.arange(1, d + 1, dtype=float)
    out = np.full((n_rows, n_cols), np.nan, dtype=float)
    min_p = max(1, d // 2)
    valid_mask = np.isfinite(arr)
    filled = np.where(valid_mask, arr, 0.0)
    for lag in range(d):
        w = weights[d - 1 - lag]
        if lag == 0:
            num = filled * w
            den = valid_mask.astype(float) * w
            cnt = valid_mask.astype(int)
        else:
            num[lag:] += filled[:-lag] * w
            den[lag:] += valid_mask[:-lag].astype(float) * w
            cnt[lag:] += valid_mask[:-lag].astype(int)
    ok = (cnt >= min_p) & (den > 0.0)
    out[ok] = num[ok] / den[ok]
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _op_ts_corr(x: pd.DataFrame, y: pd.DataFrame, d: int) -> pd.DataFrame:
    d = max(2, int(d))
    return x.rolling(d, min_periods=max(2, d // 2)).corr(y)


def _op_group_neutralize(x: pd.DataFrame, groups: pd.Series | None) -> pd.DataFrame:
    global_mean = x.mean(axis=1)
    if groups is None:
        return x.sub(global_mean, axis=0)
    out = x.sub(global_mean, axis=0)
    for g in groups.dropna().unique():
        cols = groups[groups == g].index.intersection(x.columns)
        if len(cols) >= 2:
            out[cols] = x[cols].sub(x[cols].mean(axis=1), axis=0)
    return out


def _op_group_rank(x: pd.DataFrame, groups: pd.Series | None) -> pd.DataFrame:
    """True within-group cross-sectional rank (singletons fall back to global rank cleanly)."""
    if groups is None:
        return _op_rank(x)
    out = _op_rank(x)
    for g in groups.dropna().unique():
        cols = groups[groups == g].index.intersection(x.columns)
        if len(cols) >= 2:
            out[cols] = x[cols].rank(axis=1, pct=True)
    return out


def _op_group_zscore(x: pd.DataFrame, groups: pd.Series | None) -> pd.DataFrame:
    """True within-group cross-sectional z-score (singletons fall back to global z-score cleanly)."""
    if groups is None:
        return _op_zscore(x)
    out = _op_zscore(x)
    for g in groups.dropna().unique():
        cols = groups[groups == g].index.intersection(x.columns)
        if len(cols) >= 2:
            sub = x[cols]
            mu = sub.mean(axis=1)
            sd = sub.std(axis=1).replace(0.0, np.nan)
            out[cols] = sub.sub(mu, axis=0).div(sd, axis=0)
    return out


def _nan_safe_days_ago_argmax(a: np.ndarray) -> float:
    if not np.any(np.isfinite(a)):
        return float("nan")
    return float(int(np.nanargmax(a[::-1])))


def _nan_safe_days_ago_argmin(a: np.ndarray) -> float:
    if not np.any(np.isfinite(a)):
        return float("nan")
    return float(int(np.nanargmin(a[::-1])))


def _waterfill_side(v: np.ndarray, target: float, cap: float) -> np.ndarray:
    """Water-fill non-negative vector `v` to exact `target` sum subject to per-name upper bound `cap`."""
    res = np.zeros_like(v, dtype=float)
    if target <= 0.0 or cap <= 0.0:
        return res
    active = np.isfinite(v) & (v > 0.0)
    rem = float(target)
    for _ in range(v.size):
        if not np.any(active) or rem <= 1e-15:
            break
        s = float(v[active].sum())
        if s <= 1e-15:
            break
        scaled = v[active] * (rem / s)
        over = scaled >= (cap - 1e-15)
        if not np.any(over):
            res[active] = scaled
            rem = 0.0
            break
        act_idx = np.flatnonzero(active)
        sat_idx = act_idx[over]
        res[sat_idx] = cap
        rem -= float(sat_idx.size) * cap
        active[sat_idx] = False
    return res


def _neutralize_and_truncate(w: pd.DataFrame, truncation: float = 0.08, iterations: int = 3) -> pd.DataFrame:
    """Dollar-neutral water-filling normalization achieving L1=1.000000, net=0.0, and |w|<=truncation."""
    arr = w.to_numpy(dtype=float, copy=True)
    trunc = max(1e-4, float(truncation))
    out = np.zeros_like(arr, dtype=float)
    n_rows = arr.shape[0]
    for i in range(n_rows):
        row = arr[i]
        finite = np.isfinite(row)
        if not np.any(finite):
            continue
        r = np.where(finite, row, np.nan)
        mu = float(np.nanmean(r))
        centered = np.where(finite, r - mu, 0.0)
        pos = np.where(centered > 0.0, centered, 0.0)
        neg = np.where(centered < 0.0, -centered, 0.0)
        n_pos = int(np.count_nonzero(pos > 0.0))
        n_neg = int(np.count_nonzero(neg > 0.0))
        if n_pos == 0 or n_neg == 0:
            continue
        side_target = min(0.5, n_pos * trunc, n_neg * trunc)
        w_pos = _waterfill_side(pos, side_target, trunc)
        w_neg = _waterfill_side(neg, side_target, trunc)
        out[i] = np.clip(w_pos - w_neg, -trunc, trunc)
    return pd.DataFrame(out, index=w.index, columns=w.columns)


def enrich_panel_with_shared_factors(panel: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Enrich a cross-sectional panel with strictly causal shared factors from quant_core.shared_factors."""
    out = dict(panel)
    close = out.get("close")
    if not isinstance(close, pd.DataFrame) or close.empty:
        return out
    returns = out.get("returns")
    if not isinstance(returns, pd.DataFrame):
        returns = close.astype(float).pct_change().fillna(0.0)
        out["returns"] = returns
    volume = out.get("volume")
    if "signed_amihud" not in out and isinstance(volume, pd.DataFrame):
        out["signed_amihud"] = signed_amihud(close.astype(float), volume.astype(float), window=20)
    if "return_skew" not in out or "return_vov" not in out:
        skew_df, vov_df = rolling_skewness_and_vov(returns.astype(float), window=20)
        out.setdefault("return_skew", skew_df)
        out.setdefault("return_vov", vov_df)
    if "bench_residual_returns" not in out:
        bench_ser = returns.astype(float).mean(axis=1)
        out["bench_residual_returns"] = benchmark_beta_residual(returns.astype(float), bench_ser, window=24)
    return out


def assert_not_d1_dominated(
    daily_pnl: pd.Series,
    *,
    max_single_day_share: float = 0.50,
) -> float:
    """Assert daily PnL is not dominated by a single outlier day (top-1 abs PnL share <= max_single_day_share)."""
    clean = daily_pnl.dropna().astype(float)
    if len(clean) < 10:
        return 0.0
    abs_pnl = clean.abs()
    total_abs = float(abs_pnl.sum())
    if total_abs <= 1e-12:
        return 0.0
    top1_share = float(abs_pnl.max() / total_abs)
    if top1_share > float(max_single_day_share):
        raise AssertionError(f"D1_DOMINATED: top-1 day PnL share {top1_share:.3f} > {max_single_day_share:.2f}")
    return round(top1_share, 6)


def _normalize_fastexpr_syntax(expression: str) -> str:
    txt = str(expression or "").strip()
    txt = txt.replace("&&", " and ").replace("||", " or ")
    txt = re.sub(r"\btrue\b", "True", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\bfalse\b", "False", txt, flags=re.IGNORECASE)
    return txt


def validate_fastexpr_ast(expression: str) -> ast.Expression:
    """Strictly parse and whitelist-validate a FastExpr string without ever calling eval()."""
    if not expression or len(expression) > 1200:
        raise ValueError("Expression empty or too long")
    tree = ast.parse(_normalize_fastexpr_syntax(expression), mode="eval")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Lambda, ast.Attribute, ast.Subscript, ast.ListComp, ast.DictComp)):
            raise ValueError(f"Disallowed AST node: {type(node).__name__}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id.lower() not in ALLOWED_FUNCS:
                fn_name = node.func.id if isinstance(node.func, ast.Name) else type(node.func).__name__
                raise ValueError(f"Disallowed function: {fn_name}")
    return tree


def is_pure_pv_fastexpr(expression: str, available_fields: set[str] | frozenset[str] | None = None) -> bool:
    """Strict AST whitelist check: True iff all functions and identifiers are supported pure-PV primitives."""
    allowed_ids = set(PURE_PV_FIELDS) | (set(available_fields) if available_fields else set())
    try:
        tree = validate_fastexpr_ast(expression)
    except Exception:
        return False
    call_func_node_ids = {
        id(node.func) for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if id(node) in call_func_node_ids:
                continue
            if node.id.lower() not in allowed_ids:
                return False
    return True


def evaluate_fastexpr(
    expression: str,
    panel: Mapping[str, pd.DataFrame],
    *,
    groups: pd.Series | Mapping[str, pd.Series] | None = None,
) -> pd.DataFrame:
    """Safely evaluate a BRAIN FastExpr on a (dates x symbols) local panel using AST walking."""
    tree = validate_fastexpr_ast(expression)
    template = panel["close"]
    if groups is None and isinstance(panel.get("_groups"), (pd.Series, Mapping)):
        groups = panel.get("_groups")
    panel = dict(panel)
    if "adv20" not in panel and "volume" in panel and "close" in panel:
        panel["adv20"] = panel["volume"].astype(float).rolling(20, min_periods=5).mean()
    if "returns" not in panel and "close" in panel:
        panel["returns"] = panel["close"].astype(float).pct_change().fillna(0.0)
    if "vwap" not in panel and all(k in panel for k in ("high", "low", "close")):
        panel["vwap"] = (panel["high"].astype(float) + panel["low"].astype(float) + panel["close"].astype(float)) / 3.0

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return bool(node.value)
            if isinstance(node.value, (int, float)):
                return float(node.value)
            if isinstance(node.value, str):
                return node.value
            raise ValueError(f"Unsupported constant: {node.value!r}")
        if isinstance(node, ast.Name):
            key = node.id.lower()
            if key in panel and isinstance(panel[key], pd.DataFrame):
                return panel[key].astype(float)
            if key in ("sector", "industry", "subindustry", "market", "country", "exchange", "currency", "densify", "gaussian", "uniform"):
                return key
            if key == "nan":
                return float("nan")
            raise ValueError(f"Unknown field: {node.id}")
        if isinstance(node, ast.UnaryOp):
            val = _eval(node.operand)
            if isinstance(node.op, ast.USub):
                return -val
            if isinstance(node.op, ast.UAdd):
                return +val
            if isinstance(node.op, ast.Invert) and isinstance(val, pd.DataFrame):
                return ~val.astype(bool)
            raise ValueError(f"Unsupported unary op: {type(node.op).__name__}")
        if isinstance(node, ast.Compare):
            cur = _eval(node.left)
            acc: pd.DataFrame | bool = True
            for op, comp in zip(node.ops, node.comparators):
                nxt = _eval(comp)
                if isinstance(op, ast.Gt):
                    step = cur > nxt
                elif isinstance(op, ast.GtE):
                    step = cur >= nxt
                elif isinstance(op, ast.Lt):
                    step = cur < nxt
                elif isinstance(op, ast.LtE):
                    step = cur <= nxt
                elif isinstance(op, ast.Eq):
                    step = cur == nxt
                elif isinstance(op, ast.NotEq):
                    step = cur != nxt
                else:
                    raise ValueError(f"Unsupported compare op: {type(op).__name__}")
                acc = step if acc is True else (acc & step)
                cur = nxt
            return acc
        if isinstance(node, ast.BoolOp):
            vals = [_eval(v) for v in node.values]
            acc = vals[0]
            for nxt in vals[1:]:
                acc = (acc & nxt) if isinstance(node.op, ast.And) else (acc | nxt)
            return acc
        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                r_df = _as_df(right, template).replace(0.0, np.nan)
                return _as_df(left, template) / r_df
            if isinstance(node.op, (ast.Pow, ast.BitXor)):
                return _as_df(left, template) ** right
            raise ValueError(f"Unsupported binary op: {type(node.op).__name__}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = node.func.id.lower()
            args = [_eval(a) for a in node.args]
            kwargs = {kw.arg: _eval(kw.value) for kw in node.keywords if kw.arg}
            if fn == "rank":
                return _op_rank(_as_df(args[0], template))
            if fn == "zscore":
                return _op_zscore(_as_df(args[0], template))
            if fn == "scale":
                return _op_scale(_as_df(args[0], template))
            if fn == "winsorize":
                std = float(kwargs.get("std", args[1] if len(args) > 1 else 4.0))
                return _op_winsorize(_as_df(args[0], template), std=std)
            if fn == "normalize":
                use_std = bool(kwargs.get("useStd", args[1] if len(args) > 1 else True))
                lim = float(kwargs.get("limit", args[2] if len(args) > 2 else 0.0))
                return _op_normalize(_as_df(args[0], template), use_std=use_std, limit=lim)
            if fn == "reverse":
                return -_as_df(args[0], template)
            if fn in ("clip", "clamp"):
                lo = float(kwargs.get("lower", args[1] if len(args) > 1 else -3.0))
                hi = float(kwargs.get("upper", args[2] if len(args) > 2 else 3.0))
                return _as_df(args[0], template).clip(lower=lo, upper=hi)
            if fn in ("group_neutralize", "group_rank", "group_zscore", "group_mean", "group_std_dev"):
                _g_arg = args[2] if (fn == "group_mean" and len(args) > 2) else (args[1] if len(args) > 1 else "subindustry")
                _g_key = str(_g_arg).lower() if isinstance(_g_arg, str) else "subindustry"
                if _g_key == "market":
                    _g_ser = None
                elif isinstance(groups, Mapping):
                    _tier_order = (
                        ("subindustry", "industry", "sector")
                        if _g_key == "subindustry"
                        else (("industry", "sector") if _g_key == "industry" else (_g_key, "sector"))
                    )
                    _g_ser = None
                    for _tk in _tier_order:
                        _cand = groups.get(_tk)
                        if isinstance(_cand, pd.Series) and (_cand.value_counts() >= 2).sum() >= 1:
                            if (_cand.value_counts() >= 2).mean() >= 0.50 or _tk == "sector":
                                _g_ser = _cand
                                break
                else:
                    _g_ser = groups
                if fn == "group_neutralize":
                    return _op_group_neutralize(_as_df(args[0], template), _g_ser)
                if fn == "group_rank":
                    return _op_group_rank(_as_df(args[0], template), _g_ser)
                if fn == "group_mean":
                    return _op_group_mean(_as_df(args[0], template), _g_ser)
                if fn == "group_std_dev":
                    return _op_group_std(_as_df(args[0], template), _g_ser)
                return _op_group_zscore(_as_df(args[0], template), _g_ser)
            if fn == "ts_mean":
                d = max(1, int(args[1]))
                return _as_df(args[0], template).rolling(d, min_periods=max(1, d // 2)).mean()
            if fn == "ts_std_dev":
                d = max(2, int(args[1]))
                return _as_df(args[0], template).rolling(d, min_periods=max(2, d // 2)).std()
            if fn == "ts_sum":
                d = max(1, int(args[1]))
                return _as_df(args[0], template).rolling(d, min_periods=max(1, d // 2)).sum()
            if fn == "ts_delta":
                return _as_df(args[0], template).diff(max(1, int(args[1])))
            if fn == "ts_delay":
                return _as_df(args[0], template).shift(max(1, int(args[1])))
            if fn == "ts_backfill":
                d = max(1, int(args[1])) if len(args) > 1 else 5
                return _as_df(args[0], template).ffill(limit=d)
            if fn == "ts_zscore":
                d = max(2, int(args[1]))
                df0 = _as_df(args[0], template)
                mu = df0.rolling(d, min_periods=max(2, d // 2)).mean()
                sd = df0.rolling(d, min_periods=max(2, d // 2)).std().replace(0.0, np.nan)
                return (df0 - mu) / sd
            if fn == "ts_av_diff":
                d = max(1, int(args[1]))
                df0 = _as_df(args[0], template)
                return df0 - df0.rolling(d, min_periods=max(1, d // 2)).mean()
            if fn == "ts_ir":
                d = max(2, int(args[1]))
                df0 = _as_df(args[0], template)
                mu = df0.rolling(d, min_periods=max(2, d // 2)).mean()
                sd = df0.rolling(d, min_periods=max(2, d // 2)).std().replace(0.0, np.nan)
                return mu / sd
            if fn == "ts_skewness":
                d = max(3, int(args[1]))
                return _as_df(args[0], template).rolling(d, min_periods=max(3, d // 2)).skew()
            if fn == "ts_scale":
                d = max(2, int(args[1]))
                df0 = _as_df(args[0], template)
                lo_df = df0.rolling(d, min_periods=max(2, d // 2)).min()
                hi_df = df0.rolling(d, min_periods=max(2, d // 2)).max()
                return (df0 - lo_df) / (hi_df - lo_df).replace(0.0, np.nan)
            if fn == "ts_entropy":
                d = max(3, int(args[1]))
                df0 = _as_df(args[0], template)
                sd = df0.rolling(d, min_periods=max(3, d // 2)).std().clip(lower=1e-9)
                return 0.5 * np.log(2.0 * np.pi * np.e * (sd * sd))
            if fn == "ts_covariance":
                d = max(2, int(args[2]))
                return _as_df(args[0], template).rolling(d, min_periods=max(2, d // 2)).cov(_as_df(args[1], template))
            if fn == "ts_min":
                d = max(1, int(args[1]))
                return _as_df(args[0], template).rolling(d, min_periods=max(1, d // 2)).min()
            if fn == "ts_max":
                d = max(1, int(args[1]))
                return _as_df(args[0], template).rolling(d, min_periods=max(1, d // 2)).max()
            if fn == "ts_rank":
                d = max(2, int(args[1]))
                return _as_df(args[0], template).rolling(d, min_periods=max(2, d // 2)).rank(pct=True)
            if fn == "ts_decay_linear":
                return _op_ts_decay_linear(_as_df(args[0], template), int(args[1]))
            if fn == "ts_decay_exp_window":
                alpha_ewm = 1.0 - float(kwargs.get("factor", args[2] if len(args) > 2 else 0.5))
                return _as_df(args[0], template).ewm(alpha=max(0.05, min(0.95, alpha_ewm)), min_periods=1).mean()
            if fn == "ts_regression":
                d = int(args[2]) if len(args) > 2 else 20
                lag = int(kwargs.get("lag", args[3] if len(args) > 3 else 0))
                rt = int(kwargs.get("rettype", args[4] if len(args) > 4 else 0))
                return _op_ts_regression(_as_df(args[0], template), _as_df(args[1], template), d, lag=lag, rettype=rt)
            if fn == "ts_corr":
                return _op_ts_corr(_as_df(args[0], template), _as_df(args[1], template), int(args[2]))
            if fn == "ts_arg_max":
                d = max(2, int(args[1]))
                return _as_df(args[0], template).rolling(d, min_periods=d).apply(_nan_safe_days_ago_argmax, raw=True)
            if fn == "ts_arg_min":
                d = max(2, int(args[1]))
                return _as_df(args[0], template).rolling(d, min_periods=d).apply(_nan_safe_days_ago_argmin, raw=True)
            if fn == "hump":
                hf = float(kwargs.get("hump", args[1] if len(args) > 1 else 0.01))
                return _op_hump(_as_df(args[0], template), hump_frac=hf)
            if fn == "ts_target_tvr_decay":
                ttv = float(kwargs.get("target_tvr", 0.15))
                d_est = max(2, min(15, int(round(1.0 / max(0.06, ttv)))))
                return _op_ts_decay_linear(_as_df(args[0], template), d_est)
            if fn == "vector_neut":
                return _op_cs_vector_ols(_as_df(args[0], template), _as_df(args[1], template), project=False)
            if fn in ("regression_proj", "vector_proj"):
                return _op_cs_vector_ols(_as_df(args[0], template), _as_df(args[1], template), project=True)
            if fn == "trade_when":
                cond = args[0]
                sig = _as_df(args[1], template)
                mask = cond if isinstance(cond, pd.DataFrame) else (_as_df(cond, template) > 0)
                out_df = sig.where(mask.astype(bool))
                if len(args) > 2:
                    exit_c = args[2]
                    em = exit_c if isinstance(exit_c, pd.DataFrame) else (_as_df(exit_c, template) > 0)
                    out_df = out_df.ffill().where(~em.astype(bool))
                    return out_df
                return out_df.ffill()
            if fn == "if_else":
                cond = args[0]
                cm = cond if isinstance(cond, pd.DataFrame) else (_as_df(cond, template) > 0)
                a_df = _as_df(args[1], template)
                b_df = _as_df(args[2], template)
                return a_df.where(cm.astype(bool), b_df)
            if fn == "add":
                acc = _as_df(args[0], template)
                for a_item in args[1:]:
                    acc = acc + _as_df(a_item, template)
                return acc
            if fn == "multiply":
                acc = _as_df(args[0], template)
                for a_item in args[1:]:
                    acc = acc * _as_df(a_item, template)
                return acc
            if fn == "subtract":
                return _as_df(args[0], template) - _as_df(args[1], template)
            if fn == "divide":
                return _as_df(args[0], template) / _as_df(args[1], template).replace(0.0, np.nan)
            if fn == "power":
                return _as_df(args[0], template) ** _as_df(args[1], template)
            if fn == "log":
                df0 = _as_df(args[0], template)
                return np.log(df0.where(df0 > 0))
            if fn == "abs":
                return _as_df(args[0], template).abs()
            if fn == "sign":
                return np.sign(_as_df(args[0], template))
            if fn == "sqrt":
                df0 = _as_df(args[0], template)
                return np.sqrt(df0.clip(lower=0.0))
            if fn == "signed_power":
                df0 = _as_df(args[0], template)
                p_exp = float(args[1])
                return np.sign(df0) * (df0.abs() ** p_exp)
            if fn == "max":
                return np.maximum(_as_df(args[0], template), _as_df(args[1], template))
            if fn == "min":
                return np.minimum(_as_df(args[0], template), _as_df(args[1], template))
            if fn == "greater":
                return (_as_df(args[0], template) > _as_df(args[1], template)).astype(float)
            if fn == "less":
                return (_as_df(args[0], template) < _as_df(args[1], template)).astype(float)
            if fn == "is_nan":
                return _as_df(args[0], template).isna().astype(float)
            if fn == "sigmoid":
                df0 = _as_df(args[0], template).clip(lower=-40.0, upper=40.0)
                return 1.0 / (1.0 + np.exp(-df0))
            if fn == "tanh":
                return np.tanh(_as_df(args[0], template))
            if fn == "group_scale":
                df0 = _as_df(args[0], template)
                _g_arg = args[1] if len(args) > 1 else "subindustry"
                _g_key = str(_g_arg).lower() if isinstance(_g_arg, str) else "subindustry"
                _g_ser = None if _g_key == "market" else (groups.get(_g_key, groups.get("sector")) if isinstance(groups, Mapping) else groups)
                if _g_ser is None:
                    lo_s = df0.min(axis=1)
                    hi_s = df0.max(axis=1)
                    return df0.sub(lo_s, axis=0).div((hi_s - lo_s).replace(0.0, np.nan), axis=0)
                out_gs = pd.DataFrame(np.nan, index=df0.index, columns=df0.columns, dtype=float)
                for _gv in _g_ser.dropna().unique():
                    _cols = _g_ser[_g_ser == _gv].index.intersection(df0.columns)
                    if len(_cols) >= 2:
                        _sub = df0[_cols]
                        _lo = _sub.min(axis=1)
                        _hi = _sub.max(axis=1)
                        out_gs[_cols] = _sub.sub(_lo, axis=0).div((_hi - _lo).replace(0.0, np.nan), axis=0)
                return out_gs
            if fn == "group_backfill":
                df0 = _as_df(args[0], template)
                _g_arg = args[1] if len(args) > 1 else "subindustry"
                _g_key = str(_g_arg).lower() if isinstance(_g_arg, str) else "subindustry"
                _g_ser = None if _g_key == "market" else (groups.get(_g_key, groups.get("sector")) if isinstance(groups, Mapping) else groups)
                _gm = _op_group_mean(df0, _g_ser)
                return df0.fillna(_gm)
        raise ValueError(f"Unsupported AST node: {type(node).__name__}")

    res = _eval(tree)
    return _as_df(res, template).replace([np.inf, -np.inf], np.nan)


def backtest_local_alpha(
    alpha_df: pd.DataFrame,
    close_df: pd.DataFrame,
    *,
    decay: int = 4,
    truncation: float = 0.08,
    cost_bps: float = 0.0,
    neutralization: str = "MARKET",
    groups: pd.Series | Mapping[str, pd.Series] | None = None,
) -> tuple[pd.Series, dict[str, float]]:
    """Strict delay=1 dollar/group-neutral daily backtest matching BRAIN Consultant PnL & Margin."""
    w = alpha_df.copy()
    if decay > 1:
        w = _op_ts_decay_linear(w, decay)
    neut_u = str(neutralization or "MARKET").strip().upper()
    if neut_u in ("SUBINDUSTRY", "INDUSTRY", "SECTOR", "COUNTRY") and groups is not None:
        g_key = neut_u.lower()
        g_ser = (
            (groups.get(g_key) if groups.get(g_key) is not None else groups.get("sector"))
            if isinstance(groups, Mapping)
            else groups
        )
        if g_ser is not None:
            w = _op_group_neutralize(w, g_ser)
    w = _neutralize_and_truncate(w, truncation=truncation, iterations=3)

    w_lag = w.shift(1).fillna(0.0)
    rets = close_df.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    limit_mask = rets.abs() >= 0.095
    if bool(limit_mask.any().any()):
        can_rebalance = ~(limit_mask.shift(1, fill_value=False).astype(bool))
        w_lag = w_lag.where(can_rebalance, w_lag.shift(1).fillna(0.0))
    gross = (w_lag * rets).sum(axis=1)
    turnover = w_lag.diff().abs().sum(axis=1).fillna(0.0)
    net = gross - turnover * (float(cost_bps) / 10000.0)

    valid_net = net.iloc[20:]
    if len(valid_net) < 30 or float(valid_net.std()) < 1e-12:
        return valid_net, {
            "sharpe": 0.0, "fitness": 0.0, "turnover": 0.0,
            "max_dd": 0.0, "h1_sharpe": 0.0, "h2_sharpe": 0.0, "margin": 0.0,
        }

    sharpe = float((valid_net.mean() / (valid_net.std() + 1e-12)) * math.sqrt(252.0))
    ann_ret = float(valid_net.mean() * 252.0 * 2.0)
    avg_tv = float(turnover.iloc[20:].mean())
    margin = float(valid_net.mean() / max(avg_tv, 1e-9))
    fitness = float(sharpe * math.sqrt(abs(ann_ret) / max(avg_tv, 0.125)))
    eq = (1.0 + valid_net).cumprod()
    max_dd = float(abs((eq / eq.cummax() - 1.0).min()))

    mid = len(valid_net) // 2
    h1, h2 = valid_net.iloc[:mid], valid_net.iloc[mid:]
    h1_sh = float((h1.mean() / (h1.std() + 1e-12)) * math.sqrt(252.0)) if len(h1) > 10 else 0.0
    h2_sh = float((h2.mean() / (h2.std() + 1e-12)) * math.sqrt(252.0)) if len(h2) > 10 else 0.0
    return valid_net, {
        "sharpe": round(sharpe, 4),
        "fitness": round(fitness, 4),
        "turnover": round(avg_tv, 4),
        "max_dd": round(max_dd, 4),
        "h1_sharpe": round(h1_sh, 4),
        "h2_sharpe": round(h2_sh, 4),
        "margin": round(margin, 6),
    }


def has_unnegated_chn_momentum_trap(expression: str) -> bool:
    """Detect pure-PV positive short/med-term momentum in CHN while respecting inner negation (e.g. rank(-ts_delta(...)))."""
    low = " ".join(str(expression or "").lower().split())
    if not low or low.startswith("-") or low.startswith("reverse("):
        return False
    if "if_else(" in low or "abs(returns)" in low or "ts_corr(" in low or "ts_regression(" in low:
        return False
    if re.search(r"(-\s*|reverse\s*\(\s*)(ts_sum\(\s*returns|ts_delta\(\s*close|log\(\s*close\s*/\s*ts_mean)", low):
        return False
    return bool(
        re.search(r"ts_sum\(\s*returns\s*,", low)
        or re.search(r"ts_delta\(\s*close\s*,", low)
        or re.search(r"log\(\s*close\s*/\s*ts_mean\(\s*close\s*,", low)
    )


def _region_expr_hash(region: str, norm_expr: str) -> str:
    return hashlib.sha256(f"{region}|{norm_expr}".encode("utf-8")).hexdigest()[:16]


def _toggle_fastexpr_sign(norm_expr: str) -> str:
    txt = str(norm_expr or "").strip()
    if not txt:
        return txt
    try:
        parsed = ast.parse(_normalize_fastexpr_syntax(txt), mode="eval")
        if isinstance(parsed.body, ast.UnaryOp) and isinstance(parsed.body.op, ast.USub):
            if txt.startswith("-(") and txt.endswith(")"):
                depth = 0
                matched_outer = True
                for idx_c, ch in enumerate(txt[1:], start=1):
                    if ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                        if depth == 0 and idx_c != len(txt) - 1:
                            matched_outer = False
                            break
                if matched_outer and depth == 0:
                    return txt[2:-1].strip()
            if txt.startswith("-"):
                return txt[1:].strip()
    except (SyntaxError, TypeError, ValueError):
        return f"-({txt})"
    return f"-({txt})" 


def prescreen_candidates(
    expressions: list[str],
    panel: Mapping[str, pd.DataFrame],
    *,
    vault_returns: Mapping[str, pd.Series] | None = None,
    groups: pd.Series | None = None,
    min_sharpe: float = 1.65,
    min_fitness: float = 1.00,
    min_turnover: float = 0.02,
    max_turnover: float = 0.45,
    max_self_corr: float = 0.50,
    bypass_non_pv: bool = True,
    max_bypass_ratio: float = 0.65,
    require_half_split_consistency: bool = False,
    cost_bps: float = 1.5,
    region: str = "USA",
    neutralization: str = "SUBINDUSTRY",
    auto_flip_strong_negative: bool = True,
    max_workers: int = 0,
    dataset_id: str = "unknown",
    delay: int = 1,
    max_surrogate_corr_risk: float = 0.85,
    surrogate_model_dir: str | Path | None = None,
    use_surrogate_gate: bool = True,
) -> list[LocalPreScreenResult]:
    """Screen pure-PV FastExpr candidates locally with group neutralization, slippage calibration, and strong-negative sign-flip rescue."""
    results: list[LocalPreScreenResult] = []
    accepted_rets: dict[str, pd.Series] = dict(vault_returns or {})
    seen_hashes: set[str] = set()
    reg_u = str(region or "USA").strip().upper() or "USA"
    if int(delay if delay is not None else 1) == 0:
        from worldquant_brain.consultant_rules import get_delay_submission_thresholds as _get_dly_thr
        _d0_sh, _d0_fit = _get_dly_thr(reg_u, 0)
        if float(min_sharpe) <= 1.65:
            min_sharpe = max(float(min_sharpe), float(_d0_sh))
        if float(min_fitness) <= 1.00:
            min_fitness = max(float(min_fitness), float(_d0_fit))
    if groups is None and isinstance(panel.get("_groups"), (pd.Series, Mapping)):
        groups = panel.get("_groups")
    enriched_panel = enrich_panel_with_shared_factors(panel)
    panel_fields = {str(k).lower() for k in enriched_panel.keys() if not str(k).startswith("_")}
    max_bypass_count = max(1, int(len(expressions) * max(0.0, min(1.0, float(max_bypass_ratio)))))
    bypass_count = 0

    _reg_decay = 8 if reg_u == "CHN" else (6 if reg_u in ("ASI", "GLB") else 4)

    def _eval_and_score(expr_txt: str) -> tuple[pd.Series, dict[str, float]]:
        alpha_df = evaluate_fastexpr(expr_txt, enriched_panel, groups=groups)
        return backtest_local_alpha(
            alpha_df,
            enriched_panel["close"],
            decay=_reg_decay,
            cost_bps=float(cost_bps),
            neutralization=neutralization,
            groups=groups,
        )

    precomputed: dict[str, tuple[pd.Series | None, dict[str, float] | None, Exception | None]] = {}
    eval_queue: list[str] = []
    _pre_seen: set[str] = set()
    _pre_bypass = 0
    for expr in expressions:
        norm = " ".join(expr.strip().split())
        eh = _region_expr_hash(reg_u, norm)
        if eh in _pre_seen:
            continue
        _pre_seen.add(eh)
        if bypass_non_pv and not is_pure_pv_fastexpr(norm, available_fields=panel_fields):
            if _pre_bypass < max_bypass_count:
                _pre_bypass += 1
            continue
        if reg_u == "CHN" and has_unnegated_chn_momentum_trap(norm):
            eval_queue.append(f"-({norm})")
        else:
            eval_queue.append(norm)

    import os
    eff_workers = int(max_workers) if int(max_workers or 0) > 0 else min(8, (os.cpu_count() or 4), len(eval_queue))
    if len(eval_queue) >= 3 and eff_workers > 1:
        from concurrent.futures import ThreadPoolExecutor

        def _worker_eval(ex_txt: str) -> tuple[str, pd.Series | None, dict[str, float] | None, Exception | None]:
            try:
                nr, st = _eval_and_score(ex_txt)
                return ex_txt, nr, st, None
            except Exception as _ew_exc:
                return ex_txt, None, None, _ew_exc

        with ThreadPoolExecutor(max_workers=eff_workers, thread_name_prefix="local-multisim") as _pool:
            for ex_txt, nr, st, err_obj in _pool.map(_worker_eval, eval_queue):
                precomputed[ex_txt] = (nr, st, err_obj)

    def _get_eval(expr_txt: str) -> tuple[pd.Series, dict[str, float]]:
        cached = precomputed.get(expr_txt)
        if cached is not None:
            nr, st, err_obj = cached
            if err_obj is not None:
                raise err_obj
            if nr is not None and st is not None:
                return nr, st
        return _eval_and_score(expr_txt)

    def _surrogate_corr_block(expr_txt: str) -> tuple[bool, float, float]:
        if (not use_surrogate_gate) or float(max_surrogate_corr_risk or 0.0) <= 0.0:
            return False, 0.0, float(max_surrogate_corr_risk or 0.0)
        sc = score_alpha_with_surrogate(
            expr_txt,
            region=reg_u,
            dataset_id=str(dataset_id or "unknown"),
            delay=int(delay if delay is not None else 1),
            model_dir=surrogate_model_dir,
        )
        if (not sc.get("surrogate_active")) or ((sc.get("corr_gate_trusted") is False) and (not sc.get("corr_fallback_applied"))):
            return False, 0.0, float(max_surrogate_corr_risk)
        cp = float(sc.get("corr_risk_prob") or 0.0)
        eff_thr = resolve_effective_corr_threshold(float(max_surrogate_corr_risk), sc)
        return (cp >= eff_thr), cp, eff_thr

    def _check_gates(net_ret: pd.Series, stats: dict[str, float], expr_txt: str = "") -> tuple[float, list[str]]:
        max_c = 0.0
        for _vid, vret in accepted_rets.items():
            aligned = pd.concat([net_ret, vret], axis=1).dropna()
            if len(aligned) >= 20 and float(aligned.iloc[:, 0].std()) > 1e-12 and float(aligned.iloc[:, 1].std()) > 1e-12:
                c = abs(float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1])))
                if np.isfinite(c) and c > max_c:
                    max_c = c
        reasons: list[str] = []
        try:
            assert_not_d1_dominated(net_ret)
        except AssertionError as _d1_exc:
            reasons.append(str(_d1_exc))
        if stats["sharpe"] < min_sharpe:
            reasons.append(f"sharpe {stats['sharpe']:.2f}<{min_sharpe}")
        if stats["fitness"] < min_fitness:
            reasons.append(f"fitness {stats['fitness']:.2f}<{min_fitness}")
        if not (min_turnover <= stats["turnover"] <= max_turnover):
            reasons.append(f"turnover {stats['turnover']:.2f} out of range")
        if max_c >= max_self_corr:
            reasons.append(f"self_corr {max_c:.2f}>={max_self_corr}")
        if require_half_split_consistency and len(enriched_panel["close"]) >= 120:
            h1_s = float(stats.get("h1_sharpe") or 0.0)
            h2_s = float(stats.get("h2_sharpe") or 0.0)
            if min(h1_s, h2_s) < 0.15 and not (stats["sharpe"] >= 1.45 and min(h1_s, h2_s) >= 0.0):
                reasons.append(f"half_split_unstable({h1_s:.2f}/{h2_s:.2f})")
        if expr_txt and not reasons:
            _s_blk, _s_cp, _s_thr = _surrogate_corr_block(expr_txt)
            if _s_blk:
                reasons.append(f"SURROGATE_CORR_RISK({_s_cp:.2f}>={_s_thr:.2f})")
        return max_c, reasons

    for expr in expressions:
        norm = " ".join(expr.strip().split())
        eh = _region_expr_hash(reg_u, norm)
        if eh in seen_hashes:
            continue
        seen_hashes.add(eh)
        if bypass_non_pv and not is_pure_pv_fastexpr(norm, available_fields=panel_fields):
            _s_blk, _s_cp, _s_thr = _surrogate_corr_block(norm)
            if _s_blk:
                results.append(LocalPreScreenResult(
                    expression=norm, expr_hash=eh, valid=True,
                    local_sharpe=0.0, local_fitness=0.0, local_turnover=0.0, local_max_dd=0.0,
                    half1_sharpe=0.0, half2_sharpe=0.0, max_vault_corr=round(_s_cp, 4),
                    passed=False, reason=f"SURROGATE_CORR_RISK({_s_cp:.2f}>={_s_thr:.2f})", local_margin=0.0, bypassed_non_pv=True,
                ))
                continue
            if bypass_count >= max_bypass_count:
                results.append(LocalPreScreenResult(
                    expression=norm, expr_hash=eh, valid=True,
                    local_sharpe=0.0, local_fitness=0.0, local_turnover=0.0, local_max_dd=0.0,
                    half1_sharpe=0.0, half2_sharpe=0.0, max_vault_corr=0.0,
                    passed=False, reason="BYPASS_QUOTA_CAPPED", local_margin=0.0, bypassed_non_pv=True,
                ))
                continue
            bypass_count += 1
            results.append(LocalPreScreenResult(
                expression=norm, expr_hash=eh, valid=True,
                local_sharpe=0.0, local_fitness=0.0, local_turnover=0.0, local_max_dd=0.0,
                half1_sharpe=0.0, half2_sharpe=0.0, max_vault_corr=0.0,
                passed=True, reason="BYPASS_NON_PV_TO_BRAIN", local_margin=0.0, bypassed_non_pv=True,
            ))
            continue
        try:
            if reg_u == "CHN" and has_unnegated_chn_momentum_trap(norm):
                flipped_chn = f"-({norm})"
                eh_chn = _region_expr_hash(reg_u, flipped_chn)
                if eh_chn not in seen_hashes:
                    net_f, stats_f = _get_eval(flipped_chn)
                    max_cf, reasons_f = _check_gates(net_f, stats_f, flipped_chn)
                    if not reasons_f:
                        seen_hashes.add(eh_chn)
                        accepted_rets[eh_chn] = net_f
                        results.append(LocalPreScreenResult(
                            expression=flipped_chn, expr_hash=eh_chn, valid=True,
                            local_sharpe=stats_f["sharpe"], local_fitness=stats_f["fitness"],
                            local_turnover=stats_f["turnover"], local_max_dd=stats_f["max_dd"],
                            half1_sharpe=stats_f["h1_sharpe"], half2_sharpe=stats_f["h2_sharpe"],
                            max_vault_corr=round(max_cf, 4), passed=True,
                            reason="PASS_CHN_CONTRARIAN_FLIP",
                            local_margin=stats_f["margin"], bypassed_non_pv=False,
                        ))
                        continue
                results.append(LocalPreScreenResult(
                    expression=norm, expr_hash=eh, valid=True,
                    local_sharpe=0.0, local_fitness=0.0, local_turnover=0.0, local_max_dd=0.0,
                    half1_sharpe=0.0, half2_sharpe=0.0, max_vault_corr=0.0,
                    passed=False, reason="CHN_MOMENTUM_REGIME_TRAP", local_margin=0.0, bypassed_non_pv=False,
                ))
                continue

            net_ret, stats = _get_eval(norm)
            max_c, reasons = _check_gates(net_ret, stats, norm)
            passed = len(reasons) == 0

            if (
                not passed
                and auto_flip_strong_negative
                and reg_u not in LOW_CALIBRATION_PV_REGIONS
                and stats["sharpe"] <= (-max(1.85, float(min_sharpe) * 1.40) if float(min_sharpe) >= 1.0 else -max(0.95, float(min_sharpe)))
                and abs(stats["fitness"]) >= max(0.55, float(min_fitness))
            ):
                flipped = _toggle_fastexpr_sign(norm)
                eh_flip = _region_expr_hash(reg_u, flipped)
                if eh_flip not in seen_hashes:
                    net_f, stats_f = _get_eval(flipped)
                    max_cf, reasons_f = _check_gates(net_f, stats_f, flipped)
                    if not reasons_f:
                        seen_hashes.add(eh_flip)
                        accepted_rets[eh_flip] = net_f
                        results.append(LocalPreScreenResult(
                            expression=flipped, expr_hash=eh_flip, valid=True,
                            local_sharpe=stats_f["sharpe"], local_fitness=stats_f["fitness"],
                            local_turnover=stats_f["turnover"], local_max_dd=stats_f["max_dd"],
                            half1_sharpe=stats_f["h1_sharpe"], half2_sharpe=stats_f["h2_sharpe"],
                            max_vault_corr=round(max_cf, 4), passed=True,
                            reason="PASS_AUTO_SIGN_FLIP",
                            local_margin=stats_f["margin"], bypassed_non_pv=False,
                        ))
                        continue

            if passed:
                accepted_rets[eh] = net_ret
            results.append(LocalPreScreenResult(
                expression=norm, expr_hash=eh, valid=True,
                local_sharpe=stats["sharpe"], local_fitness=stats["fitness"],
                local_turnover=stats["turnover"], local_max_dd=stats["max_dd"],
                half1_sharpe=stats["h1_sharpe"], half2_sharpe=stats["h2_sharpe"],
                max_vault_corr=round(max_c, 4), passed=passed,
                reason="PASS" if passed else "; ".join(reasons),
                local_margin=stats["margin"], bypassed_non_pv=False,
            ))
        except Exception as exc:
            results.append(LocalPreScreenResult(
                expression=norm, expr_hash=eh, valid=False,
                local_sharpe=0.0, local_fitness=0.0, local_turnover=0.0, local_max_dd=0.0,
                half1_sharpe=0.0, half2_sharpe=0.0, max_vault_corr=0.0,
                passed=False, reason=f"ERROR: {type(exc).__name__}: {exc}",
            ))
    results.sort(key=lambda r: (r.passed, not r.bypassed_non_pv, r.local_fitness, r.local_sharpe), reverse=True)
    return results


def _ensure_prescreen_queue_schema(conn: Any) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS local_prescreened_alphas (
            expr_hash TEXT PRIMARY KEY,
            expression TEXT NOT NULL,
            local_sharpe REAL NOT NULL,
            local_fitness REAL NOT NULL,
            local_turnover REAL NOT NULL,
            max_vault_corr REAL NOT NULL,
            priority TEXT NOT NULL DEFAULT 'HIGH_LOCAL_PRESCREENED',
            status TEXT NOT NULL DEFAULT 'PENDING_API_UNLOCK',
            created_at TEXT NOT NULL,
            dispatched_at TEXT,
            leased_until TEXT
        )
    """)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(local_prescreened_alphas)").fetchall()}
    if "dispatched_at" not in cols:
        conn.execute("ALTER TABLE local_prescreened_alphas ADD COLUMN dispatched_at TEXT")
    if "leased_until" not in cols:
        conn.execute("ALTER TABLE local_prescreened_alphas ADD COLUMN leased_until TEXT")
    if "region" not in cols:
        conn.execute("ALTER TABLE local_prescreened_alphas ADD COLUMN region TEXT NOT NULL DEFAULT 'USA'")
    if "delay" not in cols:
        conn.execute("ALTER TABLE local_prescreened_alphas ADD COLUMN delay INTEGER NOT NULL DEFAULT 1")


def enqueue_prescreened_candidates(
    db_path: str | Path,
    results: list[LocalPreScreenResult],
    *,
    region: str = "USA",
    delay: int = 1,
) -> int:
    """P118_PERSIST_REGION_DELAY: Persist passing offline pre-screened candidates with explicit region & delay."""
    passing = [r for r in results if r.passed and not r.bypassed_non_pv]
    if not passing:
        return 0
    from quant_core.db import managed_connection

    reg_u = str(region or "USA").strip().upper() or "USA"
    delay_i = int(delay if delay is not None else 1)
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()
    inserted = 0
    with managed_connection(str(db_path), immediate_write=True) as conn:
        _ensure_prescreen_queue_schema(conn)
        for r in passing:
            r_reg = str(getattr(r, "region", None) or reg_u).strip().upper() or reg_u
            r_del = int(getattr(r, "delay", None) if getattr(r, "delay", None) is not None else delay_i)
            cur = conn.execute(
                """INSERT OR IGNORE INTO local_prescreened_alphas
                   (expr_hash, expression, local_sharpe, local_fitness, local_turnover, max_vault_corr, priority, status, created_at, region, delay)
                   VALUES (?, ?, ?, ?, ?, ?, 'HIGH_LOCAL_PRESCREENED', 'PENDING_API_UNLOCK', ?, ?, ?)""",
                (r.expr_hash, r.expression, r.local_sharpe, r.local_fitness, r.local_turnover, r.max_vault_corr, now, r_reg, r_del),
            )
            inserted += cur.rowcount
    return inserted


def pop_prescreened_batch(
    db_path: str | Path,
    batch_size: int = 5,
    *,
    lease_seconds: int = 900,
    min_sharpe: float = 1.15,
    min_fitness: float = 0.70,
    exclude_regions: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Claim top PENDING_API_UNLOCK offline pre-screened pure-PV alphas with 900s lease recovery."""
    from quant_core.db import managed_connection

    if not Path(db_path).exists():
        return []
    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.isoformat()
    lease_iso = (now_dt + timedelta(seconds=max(1, int(lease_seconds)))).isoformat()
    claimed: list[dict[str, Any]] = []
    with managed_connection(str(db_path), immediate_write=True) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "local_prescreened_alphas" not in tables:
            return []
        _ensure_prescreen_queue_schema(conn)
        conn.execute(
            """
            UPDATE local_prescreened_alphas
            SET status = 'PENDING_API_UNLOCK', dispatched_at = NULL, leased_until = NULL
            WHERE status = 'DISPATCHED' AND (leased_until IS NULL OR leased_until <= ?)
            """,
            (now_iso,),
        )
        from worldquant_brain.consultant_rules import get_region_profile, sanitize_regional_sim_settings

        cols = {r[1] for r in conn.execute("PRAGMA table_info(local_prescreened_alphas)").fetchall()}
        has_reg = "region" in cols
        has_dly = "delay" in cols
        sel_reg = "COALESCE(UPPER(region), 'USA')" if has_reg else "'USA'"
        sel_dly = "COALESCE(delay, 1)" if has_dly else "1"
        excl_set = {str(x or "").strip().upper() for x in (exclude_regions or ()) if str(x or "").strip()}
        excl_sorted = sorted(excl_set)
        excl_placeholders = ",".join("?" for _ in excl_sorted)
        raw_rows = conn.execute(
            f"""
            SELECT expr_hash, expression, local_sharpe, local_fitness, {sel_reg} AS reg, {sel_dly} AS dly
            FROM local_prescreened_alphas
            WHERE status = 'PENDING_API_UNLOCK'
              AND local_sharpe >= ?
              AND local_fitness >= ?
              AND UPPER(COALESCE({sel_reg}, 'USA')) NOT IN ({excl_placeholders})
              AND (UPPER(COALESCE({sel_reg}, 'USA')) != 'CHN' OR (local_sharpe >= 1.40 AND local_fitness >= 0.75))
            ORDER BY local_fitness DESC, local_sharpe DESC
            LIMIT ?
            """,
            (float(min_sharpe), float(min_fitness), *excl_sorted, max(100, int(batch_size) * 30)),
        ).fetchall()
        by_reg: dict[str, list[tuple]] = {}
        for r in raw_rows:
            r_reg_u = str(r[4] or "USA").upper()
            if r_reg_u in excl_set:
                continue
            by_reg.setdefault(r_reg_u, []).append(r)
        _calibrated_first = [r for r in ("EUR", "USA", "IND", "JPN", "DEU", "GLB") if r in by_reg]
        _remaining = [r for r in by_reg.keys() if r not in _calibrated_first]
        reg_order = _calibrated_first + _remaining
        rows = []
        if reg_order:
            target_bsize = max(1, int(batch_size))
            _full_cands = [rkey for rkey in reg_order if len(by_reg[rkey]) >= min(target_bsize, 4)]
            if _full_cands:
                _rr_idx = int(globals().get("_PRESCREEN_RR_IDX", 0) or 0)
                _chosen_reg = _full_cands[_rr_idx % len(_full_cands)]
                globals()["_PRESCREEN_RR_IDX"] = _rr_idx + 1
                rows = list(by_reg[_chosen_reg][:target_bsize])
            else:
                for rkey in reg_order:
                    for item in by_reg[rkey]:
                        rows.append(item)
                        if len(rows) >= target_bsize:
                            break
                    if len(rows) >= target_bsize:
                        break
        for eh, expr, lsh, lfit, reg_code, dly_val in rows:
            reg_u = str(reg_code or "USA").upper()
            prof = get_region_profile(reg_u)
            univ = str(prof.default_universe)
            neut = str(prof.preferred_neutralizations[0] if prof.preferred_neutralizations else "SUBINDUSTRY")
            eff_sett = sanitize_regional_sim_settings(
                {
                    "region": reg_u,
                    "delay": int(dly_val or 1),
                    "universe": univ,
                    "neutralization": neut,
                    "maxTrade": "ON" if prof.require_max_trade_on else "OFF",
                    "simulationMode": "QUICK",
                },
                consultant_mode=True,
                quick_mode=True,
            )
            conn.execute(
                "UPDATE local_prescreened_alphas SET status = 'DISPATCHED', dispatched_at = ?, leased_until = ? WHERE expr_hash = ?",
                (now_iso, lease_iso, eh),
            )
            claimed.append(
                {
                    "expr_hash": str(eh),
                    "expression": str(expr),
                    "settings": eff_sett,
                    "stage": "STAGE1",
                    "dataset_id": f"local_prescreened_pv_{reg_u.lower()}",
                    "probe": f"local_pre_{reg_u}_sh{float(lsh):.2f}",
                }
            )
        conn.commit()
    return claimed


_SURROGATE_OPS: tuple[str, ...] = (
    "rank", "group_rank", "group_neutralize", "group_zscore", "ts_decay_linear",
    "ts_zscore", "ts_rank", "ts_delta", "ts_mean", "ts_std_dev", "ts_regression",
    "vector_neut", "regression_neut", "winsorize", "hump", "ts_target_tvr_decay",
    "trade_when", "quantile", "signed_power", "ts_backfill", "vec_avg", "vec_sum",
)
_SURROGATE_REGIONS: tuple[str, ...] = ("USA", "EUR", "ASI", "GLB", "JPN", "IND", "GBR", "CHN", "DEU", "AMR")
_SURROGATE_CACHE_LOCK = threading.Lock()
_SURROGATE_CACHE: dict[str, Any] = {"path": "", "mtime": 0.0, "artifact": None}


def apply_causal_prior_shift(
    p_raw: float,
    train_prior: float,
    recent_labels: list[int] | tuple[int, ...],
    *,
    damp: float = 0.75,
    min_obs: int = 12,
    window: int = 35,
    pseudo_count: float = 4.0,
    region_labels: list[int] | tuple[int, ...] | None = None,
    alpha_struct: float = 0.60,
    m_glob: float = 6.0,
    m_reg: float = 10.0,
    smooth_eb: bool = False,
) -> float:
    p_c = min(1.0 - 1e-5, max(1e-5, float(p_raw)))
    pi_tr = min(0.95, max(0.02, float(train_prior)))
    lo_tr = math.log(pi_tr / (1.0 - pi_tr))
    if not smooth_eb:
        if len(recent_labels) < max(1, int(min_obs)):
            return p_c
        tail_obs = recent_labels[-max(1, int(window)):]
        pi_est = (float(sum(1 for y in tail_obs if y)) + float(pseudo_count) * pi_tr) / (float(len(tail_obs)) + float(pseudo_count))
        pi_est = min(0.95, max(0.02, pi_est))
        delta_lo = float(damp) * (math.log(pi_est / (1.0 - pi_est)) - lo_tr)
        z = min(20.0, max(-20.0, math.log(p_c / (1.0 - p_c)) + delta_lo))
        return float(1.0 / (1.0 + math.exp(-z)))
    w_n = max(1, int(window))
    h_g = list(recent_labels)[-w_n:]
    if not h_g and not region_labels:
        return p_c
    mg = max(1.0, float(m_glob))
    pi_g = (float(sum(1 for y in h_g if y)) + mg * pi_tr) / (float(len(h_g)) + mg)
    if region_labels is not None:
        h_r = list(region_labels)[-w_n:]
        pos_r = float(sum(1 for y in h_r if y))
        mr = max(1.0, float(m_reg)) * (1.0 + 3.0 / (pos_r + 1.0))
        if len(h_r) < 10:
            mr = max(mr * 2.0, 20.0)
        pi_est = (pos_r + mr * pi_g) / (float(len(h_r)) + mr)
    else:
        pi_est = pi_g
    pi_est = min(0.95, max(0.02, pi_est))
    lo_est = math.log(pi_est / (1.0 - pi_est))
    lo_raw = math.log(p_c / (1.0 - p_c))
    z = lo_tr + float(damp) * (lo_est - lo_tr) + float(alpha_struct) * (lo_raw - lo_tr)
    z = min(20.0, max(-20.0, z))
    return float(1.0 / (1.0 + math.exp(-z)))


def _predict_corr_estimator_proba(model_obj: Any, X: np.ndarray) -> np.ndarray:
    if isinstance(model_obj, dict) and model_obj.get("xgb") is not None and model_obj.get("lgb") is not None and model_obj.get("lr") is not None:
        w_xgb = float(model_obj.get("w_xgb", 0.35))
        w_lgb = float(model_obj.get("w_lgb", 0.35))
        w_lr = max(0.0, 1.0 - w_xgb - w_lgb)
        p_x = np.asarray(model_obj["xgb"].predict_proba(X)[:, 1], dtype=np.float64)
        p_g = np.asarray(model_obj["lgb"].predict_proba(X)[:, 1], dtype=np.float64)
        p_l = np.asarray(model_obj["lr"].predict_proba(X)[:, 1], dtype=np.float64)
        return w_xgb * p_x + w_lgb * p_g + w_lr * p_l
    if isinstance(model_obj, dict) and model_obj.get("xgb") is not None and model_obj.get("lr") is not None:
        w_xgb = float(model_obj.get("w_xgb", 0.5))
        p_x = np.asarray(model_obj["xgb"].predict_proba(X)[:, 1], dtype=np.float64)
        p_l = np.asarray(model_obj["lr"].predict_proba(X)[:, 1], dtype=np.float64)
        return w_xgb * p_x + (1.0 - w_xgb) * p_l
    return np.asarray(model_obj.predict_proba(X)[:, 1], dtype=np.float64)


def _make_corr_lgb_estimator() -> Any | None:
    try:
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            n_estimators=140,
            num_leaves=15,
            max_depth=4,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            reg_alpha=1.0,
            min_child_samples=15,
            random_state=42,
            n_jobs=2,
            verbose=-1,
        )
    except Exception as _lgb_exc:
        _logger.debug("LGBMClassifier unavailable for CorrModel v6: %s", _lgb_exc)
        return None


def _make_corr_xgb_estimator() -> Any | None:
    try:
        from xgboost import XGBClassifier
        return XGBClassifier(
            n_estimators=120,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            reg_alpha=1.0,
            min_child_weight=8,
            random_state=42,
            n_jobs=2,
            eval_metric="logloss",
        )
    except Exception as _xgb_exc:
        _logger.debug("XGBClassifier unavailable for CorrModel v5: %s", _xgb_exc)
        return None


def _apply_causal_prior_shift_series(
    raw_probs: np.ndarray,
    y_true: np.ndarray,
    regions: Sequence[str],
    *,
    train_prior: float,
    damp: float = 0.75,
    min_obs: int = 12,
    window: int = 35,
    pseudo_count: float = 4.0,
    seed_global: Sequence[int] = (),
    seed_by_region: Mapping[str, Sequence[int]] | None = None,
    alpha_struct: float = 0.60,
    m_glob: float = 6.0,
    m_reg: float = 10.0,
    smooth_eb: bool = False,
) -> np.ndarray:
    hist_global = [int(v) for v in seed_global][-max(1, int(window)):]
    hist_by_reg: dict[str, list[int]] = {}
    if isinstance(seed_by_region, Mapping):
        for rk, rv in seed_by_region.items():
            hist_by_reg[str(rk).strip().upper()] = [int(v) for v in rv][-max(1, int(window)):]
    out = np.empty(len(raw_probs), dtype=np.float64)
    for idx in range(len(raw_probs)):
        rk = str(regions[idx] if idx < len(regions) else "USA").strip().upper() or "USA"
        h_reg = hist_by_reg.get(rk, [])
        if smooth_eb:
            out[idx] = apply_causal_prior_shift(
                float(raw_probs[idx]),
                train_prior,
                hist_global,
                damp=damp,
                min_obs=min_obs,
                window=window,
                pseudo_count=pseudo_count,
                region_labels=h_reg,
                alpha_struct=alpha_struct,
                m_glob=m_glob,
                m_reg=m_reg,
                smooth_eb=True,
            )
        else:
            hist = h_reg if len(h_reg) >= max(1, int(min_obs)) else hist_global
            out[idx] = apply_causal_prior_shift(
                float(raw_probs[idx]),
                train_prior,
                hist,
                damp=damp,
                min_obs=min_obs,
                window=window,
                pseudo_count=pseudo_count,
                smooth_eb=False,
            )
        yi = int(y_true[idx])
        hist_global.append(yi)
        if len(hist_global) > window:
            hist_global = hist_global[-window:]
        hr_list = hist_by_reg.setdefault(rk, [])
        hr_list.append(yi)
        if len(hr_list) > window:
            hist_by_reg[rk] = hr_list[-window:]
    return out


def _build_prior_shift_state(
    y_seq: Sequence[int],
    regions_seq: Sequence[str],
    *,
    enabled: bool,
    estimator_kind: str,
    damp: float = 0.75,
    min_obs: int = 12,
    window: int = 30,
    pseudo_count: float = 4.0,
    sample_weights: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    by_reg: dict[str, list[int]] = {}
    win = max(1, int(window))
    for yv, rv in zip(y_seq, regions_seq):
        rk = str(rv or "USA").strip().upper() or "USA"
        lst = by_reg.setdefault(rk, [])
        lst.append(int(yv))
        if len(lst) > win:
            by_reg[rk] = lst[-win:]
    tr_prior = 0.25
    if len(y_seq):
        y_arr = np.asarray(y_seq, dtype=np.float64)
        if sample_weights is not None and len(sample_weights) == len(y_seq):
            w_arr = np.asarray(sample_weights, dtype=np.float64)
            w_sum = float(np.sum(w_arr))
            if w_sum > 0.0:
                tr_prior = float(np.average(y_arr, weights=w_arr))
            else:
                tr_prior = float(np.mean(y_arr))
        else:
            tr_prior = float(np.mean(y_arr))
    return {
        "enabled": bool(enabled),
        "estimator_kind": str(estimator_kind),
        "train_prior": round(tr_prior, 6),
        "damp": float(damp),
        "min_obs": int(min_obs),
        "window": win,
        "pseudo_count": float(pseudo_count),
        "recent_labels_global": [int(v) for v in y_seq[-win:]],
        "recent_labels_by_region": by_reg,
    }


def _is_transient_win_lock_error(exc: BaseException) -> bool:
    if isinstance(exc, PermissionError):
        return True
    if isinstance(exc, OSError) and getattr(exc, "winerror", None) in (5, 32, 33):
        return True
    return False


def _atomic_replace_with_retry(
    src: Path,
    dst: Path,
    *,
    max_retries: int = 8,
    base_delay: float = 0.05,
) -> None:
    retries = max(1, int(max_retries))
    for attempt in range(retries):
        try:
            os.replace(src, dst)
            return
        except Exception as exc:
            if (not _is_transient_win_lock_error(exc)) or attempt >= (retries - 1):
                try:
                    if src.exists():
                        src.unlink()
                except OSError as rm_exc:
                    _logger.debug("temp cleanup skipped for %s: %s", src, rm_exc)
                raise
            delay_s = min(1.5, float(base_delay) * (1.7 ** attempt) + random.uniform(0.0, 0.03))
            time.sleep(delay_s)


def _atomic_write_bytes(
    dst: Path,
    payload: bytes,
    *,
    max_retries: int = 8,
    base_delay: float = 0.05,
) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = dst.with_name(f"{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with tmp_p.open("wb") as fh:
            fh.write(payload)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError as sync_exc:
                _logger.debug("fsync skipped for %s: %s", tmp_p, sync_exc)
        _atomic_replace_with_retry(tmp_p, dst, max_retries=max_retries, base_delay=base_delay)
    except Exception:
        try:
            if tmp_p.exists():
                tmp_p.unlink()
        except OSError as rm_exc:
            _logger.debug("temp cleanup skipped for %s: %s", tmp_p, rm_exc)
        raise


def _read_bytes_with_retry(
    src: Path,
    *,
    max_retries: int = 5,
    base_delay: float = 0.03,
) -> bytes:
    retries = max(1, int(max_retries))
    for attempt in range(retries):
        try:
            with src.open("rb") as fh:
                return fh.read()
        except Exception as exc:
            if (not _is_transient_win_lock_error(exc)) or attempt >= (retries - 1):
                raise
            delay_s = min(0.8, float(base_delay) * (1.7 ** attempt) + random.uniform(0.0, 0.02))
            time.sleep(delay_s)
    raise RuntimeError(f"Unreachable retry loop for {src}")


def _expr_ast_depth(expr: str) -> int:
    depth = 0
    max_d = 0
    for ch in str(expr or ""):
        if ch == "(":
            depth += 1
            if depth > max_d:
                max_d = depth
        elif ch == ")":
            depth = max(0, depth - 1)
    return max_d


_SURROGATE_RAW_PV: frozenset[str] = frozenset({
    "open", "high", "low", "close", "vwap", "volume", "returns", "adv20", "cap", "sharesout",
})
_SURROGATE_STOP_TOKS: frozenset[str] = frozenset({
    "industry", "subindustry", "sector", "market", "country", "exchange", "std", "driver",
    "gaussian", "uniform", "cauchy", "true", "false", "nan", "hump", "target_tvr", "lag",
    "rettype", "filter", "scale", "range", "buckets", "sigma", "k",
})
_logger = logging.getLogger(__name__)
_SURROGATE_OP_CALL_RE = re.compile(r"\b([a-z_][a-z0-9_]*)\s*\(")
_SURROGATE_TOKEN_RE = re.compile(r"\b([a-z_][a-z0-9_]*)\b(?!\s*\()")
_SURROGATE_NUM_RE = re.compile(r"\b(\d+)\b")


def _surrogate_non_pv_tokens(expression: str) -> list[str]:
    return [
        t for t in _SURROGATE_TOKEN_RE.findall(str(expression or "").lower())
        if t not in _SURROGATE_STOP_TOKS and t not in _SURROGATE_RAW_PV and len(t) >= 3
    ]


def _surrogate_prefix(expression: str) -> str:
    t_list = _surrogate_non_pv_tokens(expression)
    if not t_list:
        return "none"
    t0 = t_list[0]
    return t0.split("_")[0] if "_" in t0 else t0[:6]


def _surrogate_core_signature(expression: str) -> str:
    uniq = sorted(set(_surrogate_non_pv_tokens(expression)))
    return "|".join(uniq) if uniq else "pv_only"


def _compute_corr_sample_weights(
    regions: list[str],
    core_sigs: list[str],
    *,
    sw_hl: float = 400.0,
    reg_alpha: float = 0.15,
    core_pow: float = 0.50,
    min_reg_count: float = 15.0,
) -> np.ndarray:
    from collections import Counter as _WCounter

    n = len(regions)
    if n <= 0:
        return np.ones(0, dtype=np.float64)
    if sw_hl > 0.0 and sw_hl < 1e9:
        w = np.exp(-np.log(2.0) * (float(n - 1) - np.arange(n, dtype=np.float64)) / float(sw_hl))
    else:
        w = np.ones(n, dtype=np.float64)
    if reg_alpha > 0.0:
        rc = _WCounter(regions)
        rw = np.array([max(float(rc[regions[i]]), float(min_reg_count)) ** (-float(reg_alpha)) for i in range(n)], dtype=np.float64)
        w = w * rw
    if core_pow > 0.0:
        cc = _WCounter((regions[i], core_sigs[i]) for i in range(n))
        cw = np.array([float(max(1, cc[(regions[i], core_sigs[i])])) ** (-float(core_pow)) for i in range(n)], dtype=np.float64)
        w = w * cw
    mean_w = float(np.mean(w))
    if mean_w > 1e-12:
        w = w / mean_w
    w = np.maximum(w, 0.05)
    min_ess = max(120.0, 0.15 * float(n)) if n >= 200 else 0.0
    if min_ess > 0.0 and sw_hl > 0.0 and sw_hl < 1e9:
        cur_hl = float(sw_hl)
        for _ in range(4):
            sw_sum = float(np.sum(w))
            sw_sq = float(np.sum(w * w))
            ess = (sw_sum * sw_sum) / max(1e-12, sw_sq)
            if ess >= min_ess:
                break
            cur_hl *= 2.0
            w_soft = np.exp(-np.log(2.0) * (float(n - 1) - np.arange(n, dtype=np.float64)) / cur_hl)
            if reg_alpha > 0.0:
                w_soft = w_soft * rw
            if core_pow > 0.0:
                w_soft = w_soft * cw
            mw_s = float(np.mean(w_soft))
            w = np.maximum(w_soft / mw_s if mw_s > 1e-12 else w_soft, 0.05)
    mean_w_final = float(np.mean(w))
    if mean_w_final > 1e-12:
        w = w / mean_w_final
    return w


def extract_alpha_surrogate_features(
    expression: str,
    region: str = "USA",
    dataset_id: str = "unknown",
    delay: int = 1,
    *,
    include_ek_ast: bool = True,
) -> dict[str, float]:
    import hashlib as _hlib
    low = str(expression or "").lower()
    reg_u = str(region or "USA").strip().upper() or "USA"
    ds_l = str(dataset_id or "unknown").strip().lower() or "unknown"
    op_calls = _SURROGATE_OP_CALL_RE.findall(low)
    op_counts: dict[str, int] = {}
    for _oc in op_calls:
        op_counts[_oc] = op_counts.get(_oc, 0) + 1
    tot_ops = sum(op_counts.values())
    op_entropy = 0.0
    if tot_ops > 0:
        for _cnt in op_counts.values():
            _p = float(_cnt) / float(tot_ops)
            if _p > 0.0:
                op_entropy -= _p * float(np.log2(_p))
    toks = [t for t in _SURROGATE_TOKEN_RE.findall(low) if t not in ("industry", "subindustry", "sector", "market", "country", "exchange", "std", "driver", "gaussian", "uniform", "cauchy", "true", "false", "nan", "hump", "target_tvr", "lag", "rettype", "filter", "scale", "range", "buckets", "sigma", "k")]
    uniq_toks = set(toks)
    pv_toks = uniq_toks & _SURROGATE_RAW_PV
    field_count = len(uniq_toks)
    field_crowding_ratio = (float(len(pv_toks)) / float(field_count)) if field_count > 0 else 0.0
    nums = [int(n) for n in _SURROGATE_NUM_RE.findall(low) if 0 < int(n) <= 2000]
    window_max = float(max(nums)) if nums else 0.0
    stripped = low.strip()
    has_outer_wr = 1.0 if (stripped.startswith("winsorize(") or stripped.startswith("rank(") or stripped.startswith("group_rank(")) else 0.0
    feats: dict[str, float] = {
        "expr_len": float(len(low)),
        "ast_depth": float(_expr_ast_depth(low)),
        "delay": float(int(delay)),
        "op_count_total": float(tot_ops),
        "op_entropy": round(float(op_entropy), 4),
        "field_count": float(field_count),
        "field_crowding_ratio": round(float(field_crowding_ratio), 4),
        "has_outer_winsor_or_rank": has_outer_wr,
        "window_max": window_max,
        "has_neut": float(1.0 if ("vector_neut(" in low or "regression_neut(" in low or "group_neutralize(" in low) else 0.0),
        "has_tvr_wrap": float(1.0 if ("ts_decay_linear(" in low or "hump(" in low or "ts_target_tvr_decay(" in low) else 0.0),
        "has_winsor": float(1.0 if ("winsorize(" in low or "quantile(" in low) else 0.0),
        "has_gate": float(1.0 if "trade_when(" in low else 0.0),
        "ds_is_ai_pool": float(1.0 if "ai_tuned" in ds_l else 0.0),
        "ds_is_fnd": float(1.0 if ("fnd" in ds_l or "fundamental" in ds_l) else 0.0),
        "ds_is_anl": float(1.0 if ("anl" in ds_l or "analyst" in ds_l) else 0.0),
        "ds_is_mdl": float(1.0 if ("mdl" in ds_l or "model" in ds_l) else 0.0),
        "ds_is_pv": float(1.0 if ("pv" in ds_l or ds_l == "unknown") else 0.0),
        "ds_hash": float(int(_hlib.md5(ds_l.encode("utf-8")).hexdigest()[:6], 16) % 997) / 997.0,
    }
    is_usa = 1.0 if reg_u == "USA" else 0.0
    is_d0 = 1.0 if int(delay) == 0 else 0.0
    feats["has_ortho_and_norm"] = float(feats["has_neut"] * has_outer_wr)
    feats["is_usa"] = is_usa
    feats["is_d0"] = is_d0
    feats["usa_d0"] = is_usa * is_d0
    feats["op_per_field"] = round(float(tot_ops) / float(max(1, field_count)), 4)
    feats["depth_per_op"] = round(float(feats["ast_depth"]) / float(max(1, tot_ops)), 4)
    for op in _SURROGATE_OPS:
        feats[f"op_{op}"] = float(op_counts.get(op, 0))
    for r_code in _SURROGATE_REGIONS:
        feats[f"reg_{r_code}"] = float(1.0 if reg_u == r_code else 0.0)
    if include_ek_ast:
        from worldquant_brain.surrogate.features import extract_ast_corr_features as _ek_ast_feats
        _ek_fm = _ek_ast_feats(expression)
        for _ek_k, _ek_v in _ek_fm.items():
            feats[f"ek_{_ek_k}"] = float(_ek_v)
    return feats


def _compute_brier_and_ece(y_true: np.ndarray, probs: np.ndarray | None, n_bins: int = 10) -> tuple[float, float]:
    if probs is None or len(y_true) == 0 or len(probs) != len(y_true):
        return 0.0, 0.0
    yt = np.asarray(y_true, dtype=np.float64)
    pr = np.asarray(probs, dtype=np.float64)
    finite_m = np.isfinite(yt) & np.isfinite(pr)
    if not np.any(finite_m):
        return 0.0, 0.0
    yt = yt[finite_m]
    pr = np.clip(pr[finite_m], 0.0, 1.0)
    brier = float(np.mean((pr - yt) ** 2))
    edges = np.linspace(0.0, 1.0, max(2, int(n_bins)) + 1)
    ece = 0.0
    n_tot = float(len(yt))
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        if i == len(edges) - 2:
            mask = (pr >= lo) & (pr <= hi)
        else:
            mask = (pr >= lo) & (pr < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (float(cnt) / n_tot) * abs(float(np.mean(pr[mask])) - float(np.mean(yt[mask])))
    return round(brier, 4), round(float(ece), 4)


def _regional_metrics(y_true: np.ndarray, probs: np.ndarray | None, regions: list[str]) -> dict[str, dict[str, Any]]:
    if probs is None or len(y_true) == 0 or len(regions) != len(y_true):
        return {}
    from sklearn.metrics import roc_auc_score
    yt = np.asarray(y_true, dtype=np.int32)
    pr = np.asarray(probs, dtype=np.float64)
    reg_arr = np.asarray([str(r or "UNK").upper() for r in regions])
    out: dict[str, dict[str, Any]] = {}
    for reg in sorted(set(reg_arr.tolist())):
        m = reg_arr == reg
        yr = yt[m]
        sr = pr[m]
        if len(yr) < 10:
            continue
        auc_v: float | None = None
        if len(np.unique(yr)) >= 2:
            auc_v = round(float(roc_auc_score(yr, sr)), 4)
        out[reg] = {
            "n": int(len(yr)),
            "pos_rate": round(float(np.mean(yr)), 4),
            "auc": auc_v,
            "p_at_20": _precision_at_k(yr, sr, 20),
            "p_at_50": _precision_at_k(yr, sr, 50),
        }
    return out


def apply_region_delay_reliability_shrinkage(
    raw_prob: float,
    rd_metric: Mapping[str, Any] | None,
    *,
    default_prior: float = 0.25,
) -> tuple[float, float]:
    def _finite_prob(val: Any, fallback: float) -> float:
        if val is None or isinstance(val, bool):
            return fallback
        try:
            fv = float(val)
        except (TypeError, ValueError):
            return fallback
        return fv if math.isfinite(fv) else fallback

    prior_f = max(0.01, min(0.99, _finite_prob(default_prior, 0.25)))
    rp = max(0.0, min(1.0, _finite_prob(raw_prob, prior_f)))
    if not isinstance(rd_metric, Mapping):
        return (rp, 1.0)
    base_rate = max(0.01, min(0.99, _finite_prob(rd_metric.get("pos_rate"), prior_f)))
    try:
        n_val = max(0, int(rd_metric.get("n") or 0))
    except (TypeError, ValueError):
        n_val = 0
    auc_raw = rd_metric.get("auc")
    if auc_raw is None or isinstance(auc_raw, bool):
        return (base_rate, 0.0)
    try:
        auc_v = float(auc_raw)
    except (TypeError, ValueError):
        return (base_rate, 0.0)
    if not math.isfinite(auc_v):
        return (base_rate, 0.0)
    n_w = min(1.0, max(0.0, float(n_val) / 40.0))
    auc_w = 0.0 if auc_v <= 0.50 else min(1.0, (auc_v - 0.50) / 0.08)
    rel_w = round(n_w * auc_w, 4)
    if auc_v < 0.40 and n_val >= 10:
        eb_prior = max(0.01, min(0.99, (float(n_val) * base_rate + 20.0 * prior_f) / (float(n_val) + 20.0)))
        return (eb_prior, 0.0)
    shrunk = (rel_w * rp) + ((1.0 - rel_w) * base_rate)
    return (max(0.0, min(1.0, shrunk)), rel_w)


def compute_weighted_within_region_metrics(
    rd_metrics: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, float | None]:
    if not isinstance(rd_metrics, Mapping) or not rd_metrics:
        return {"within_region_corr_auc": None, "within_region_corr_ece": None}
    auc_num = 0.0
    auc_den = 0.0
    ece_num = 0.0
    ece_den = 0.0
    for m in rd_metrics.values():
        if not isinstance(m, Mapping):
            continue
        n = int(m.get("n") or 0)
        if n <= 0:
            continue
        auc_v = m.get("auc")
        if auc_v is not None and not isinstance(auc_v, bool):
            try:
                af = float(auc_v)
                if math.isfinite(af):
                    auc_num += af * n
                    auc_den += n
            except (TypeError, ValueError):
                auc_den += 0.0
        ece_v = m.get("ece")
        if ece_v is not None and not isinstance(ece_v, bool):
            try:
                ef = float(ece_v)
                if math.isfinite(ef):
                    ece_num += ef * n
                    ece_den += n
            except (TypeError, ValueError):
                ece_den += 0.0
    return {
        "within_region_corr_auc": round(auc_num / auc_den, 4) if auc_den > 0.0 else None,
        "within_region_corr_ece": round(ece_num / ece_den, 4) if ece_den > 0.0 else None,
    }


def _regional_delay_metrics(
    y_true: np.ndarray,
    probs: np.ndarray | None,
    regions: list[str],
    delays: list[int],
) -> dict[str, dict[str, Any]]:
    if probs is None or len(y_true) == 0 or len(regions) != len(y_true) or len(delays) != len(y_true):
        return {}
    from sklearn.metrics import roc_auc_score
    yt = np.asarray(y_true, dtype=np.int32)
    pr = np.asarray(probs, dtype=np.float64)
    keys = [f"{str(r or 'UNK').upper()}|D{int(d if d is not None else 1)}" for r, d in zip(regions, delays)]
    key_arr = np.asarray(keys)
    out: dict[str, dict[str, Any]] = {}
    for k in sorted(set(keys)):
        m = key_arr == k
        yk = yt[m]
        sk = pr[m]
        if len(yk) < 5:
            continue
        auc_v: float | None = None
        if len(np.unique(yk)) >= 2:
            auc_v = round(float(roc_auc_score(yk, sk)), 4)
        brier_v, ece_v = _compute_brier_and_ece(yk, sk)
        out[k] = {
            "n": int(len(yk)),
            "pos_rate": round(float(np.mean(yk)), 4),
            "auc": auc_v,
            "brier": brier_v,
            "ece": ece_v,
        }
    return out


def _precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    if len(y_true) == 0 or k <= 0:
        return 0.0
    eff_k = min(int(k), len(y_true))
    top_idx = np.argsort(-scores)[:eff_k]
    return round(float(np.mean(y_true[top_idx])), 4)


def _calibrate_corr_threshold(
    y_pass_val: np.ndarray,
    y_corr_val: np.ndarray,
    corr_probs_val: np.ndarray | None,
    *,
    max_pass_fp_rate: float = 0.05,
    min_thr: float = 0.15,
    max_thr: float = 0.85,
) -> dict[str, float]:
    fallback_thr = min(0.65, float(max_thr))
    if corr_probs_val is None or len(corr_probs_val) == 0:
        return {
            "recommended_corr_threshold": round(fallback_thr, 4),
            "val_corr_recall": 0.0,
            "val_pass_fp_rate": 0.0,
        }
    probs_all = np.asarray(corr_probs_val, dtype=np.float64)
    y_p_all = np.asarray(y_pass_val, dtype=np.int32)
    y_c_all = np.asarray(y_corr_val, dtype=np.int32)
    finite_mask = np.isfinite(probs_all)
    if not np.any(finite_mask):
        return {
            "recommended_corr_threshold": round(fallback_thr, 4),
            "val_corr_recall": 0.0,
            "val_pass_fp_rate": 0.0,
        }
    probs = probs_all[finite_mask]
    y_p = y_p_all[finite_mask]
    y_c = y_c_all[finite_mask]
    q_grid = [float(np.quantile(probs, q)) for q in (0.35, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99)]
    emp_grid = [float(v) for v in np.unique(np.round(probs[np.isfinite(probs)], 6))]
    if len(emp_grid) > 512:
        step = max(1, len(emp_grid) // 512)
        emp_grid = emp_grid[::step] + [emp_grid[-1]]
    raw_cands = [float(min_thr), 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.65, 0.80, float(max_thr)] + q_grid + emp_grid
    cands = sorted({round(max(float(min_thr), min(float(max_thr), c)), 6) for c in raw_cands if np.isfinite(c)})
    pass_mask = y_p == 1
    corr_mask = y_c == 1
    n_pass = int(np.sum(pass_mask))
    n_corr = int(np.sum(corr_mask))
    chosen = fallback_thr
    chosen_fp = float(np.mean(probs[pass_mask] >= chosen)) if n_pass > 0 else 0.0
    chosen_rec = float(np.mean(probs[corr_mask] >= chosen)) if n_corr > 0 else 0.0
    best_rec = -1.0
    best_fp = 1.0
    for thr in cands:
        fp_rate = float(np.mean(probs[pass_mask] >= thr)) if n_pass > 0 else 0.0
        rec = float(np.mean(probs[corr_mask] >= thr)) if n_corr > 0 else 0.0
        if fp_rate <= float(max_pass_fp_rate):
            if rec > best_rec + 1e-9 or (abs(rec - best_rec) <= 1e-9 and fp_rate < best_fp):
                best_rec = rec
                best_fp = fp_rate
                chosen = float(thr)
                chosen_fp = fp_rate
                chosen_rec = rec
    return {
        "recommended_corr_threshold": round(chosen, 4),
        "val_corr_recall": round(chosen_rec, 4),
        "val_pass_fp_rate": round(chosen_fp, 4),
    }


def resolve_effective_corr_threshold(
    configured_max: float,
    surrogate_result: Mapping[str, Any] | None,
) -> float:
    if configured_max is None or isinstance(configured_max, bool):
        return 0.0
    try:
        cfg = float(configured_max)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(cfg) or cfg <= 0.0:
        return 0.0
    if isinstance(surrogate_result, Mapping):
        if surrogate_result.get("corr_gate_trusted") is False:
            return cfg
        rec = surrogate_result.get("recommended_corr_threshold")
        if rec is not None and not isinstance(rec, bool):
            try:
                rec_f = float(rec)
                if np.isfinite(rec_f) and 0.05 < rec_f < 0.95:
                    return min(cfg, rec_f)
            except (TypeError, ValueError) as _exc_l1530:
                _logger.debug("Suppressed %s at local_alpha_prescreener.py:1530: %s", type(_exc_l1530).__name__, _exc_l1530)
    return cfg


def train_brain_surrogate_models(
    db_path: str | Path,
    model_dir: str | Path | None = None,
    *,
    train_frac: float = 0.75,
    min_auc_to_save: float = 0.55,
) -> dict[str, Any]:
    import json as _json
    import os as _os
    import pickle as _pkl
    import sqlite3 as _sq3
    from sklearn.metrics import roc_auc_score
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    db_p = Path(db_path)
    out_dir = Path(model_dir) if model_dir else (Path(_os.getenv("QUANT_LOCAL_STATE_DIR") or r"C:\quant_envs\state") / "models")
    if not db_p.is_file():
        return {"ok": False, "error": f"DB not found: {db_p}"}

    conn = _sq3.connect(str(db_p), timeout=10.0)
    try:
        rows = conn.execute(
            """
            SELECT COALESCE(expression, ''),
                   COALESCE(json_extract(settings_json, '$.region'), 'USA'),
                   COALESCE(dataset_id, 'unknown'),
                   COALESCE(CAST(json_extract(settings_json, '$.delay') AS INTEGER), 1),
                   COALESCE(UPPER(outcome), ''),
                   COALESCE(UPPER(reason), ''),
                   COALESCE(updated_at, '')
            FROM funnel_reference_db
            WHERE expression IS NOT NULL AND expression != ''
            ORDER BY updated_at ASC
            """
        ).fetchall()
    finally:
        conn.close()

    if len(rows) < 100:
        return {"ok": False, "error": "INSUFFICIENT_ROWS", "count": len(rows)}

    feat_rows: list[dict[str, float]] = []
    reg_list: list[str] = []
    y_pass_list: list[int] = []
    y_corr_list: list[int] = []
    corr_checked_mask: list[bool] = []
    for expr, reg, ds, dly, outc, rsn, _ts in rows:
        reg_u = str(reg or "USA").strip().upper() or "USA"
        _dly_clean = int(dly) if dly is not None else 1
        feat_rows.append(extract_alpha_surrogate_features(expr, reg_u, str(ds), _dly_clean, include_ek_ast=False))
        reg_list.append(reg_u)
        y_pass_list.append(1 if outc in ("PASSED", "SUBMITTED", "ACCEPTED", "NEAR_MISS") else 0)
        rsn_u = str(rsn or "").upper()
        _explicit_corr = any(k in rsn_u for k in ("PROD_CORR", "SELF_CORR", "PP_CORR", "CLUSTER_TEST")) and ("CLUSTER_TEST=ERROR" not in rsn_u)
        _non_corr_artifact = any(k in rsn_u for k in ("OLD_SIMULATION", "CLUSTER_TEST=ERROR", "REGULAR_SUBMISSION=FAIL"))
        is_corr_fail = _explicit_corr
        is_corr_checked = is_corr_fail or ((not _non_corr_artifact) and (outc in ("PASSED", "SUBMITTED", "ACCEPTED")))
        y_corr_list.append(1 if is_corr_fail else 0)
        corr_checked_mask.append(bool(is_corr_checked))

    from collections import Counter as _Counter
    _stop_toks = _SURROGATE_STOP_TOKS
    tok_sets: list[set[str]] = [set(_surrogate_non_pv_tokens(expr)) for expr, *_ in rows]

    X_df = pd.DataFrame(feat_rows).fillna(0.0)
    cols = list(X_df.columns)
    base_corr_drop = {"has_ortho_and_norm", "is_usa", "is_d0", "usa_d0", "op_per_field", "depth_per_op"}
    corr_cols = [c for c in cols if c not in base_corr_drop]
    X_arr = X_df.to_numpy(dtype=np.float64)
    X_corr_arr = X_df[corr_cols].to_numpy(dtype=np.float64)
    y_pass = np.asarray(y_pass_list, dtype=np.int32)
    y_corr_all = np.asarray(y_corr_list, dtype=np.int32)
    checked_arr = np.asarray(corr_checked_mask, dtype=bool)

    cut = max(40, min(len(X_arr) - 20, int(len(X_arr) * float(train_frac))))
    yp_tr, yp_va = y_pass[:cut], y_pass[cut:]
    reg_va = reg_list[cut:]

    prior_w = 10.0
    reg_prior_w = 20.0
    p_fail_c: _Counter[tuple[str, str]] = _Counter()
    p_all_c: _Counter[tuple[str, str]] = _Counter()
    p_reg_f: _Counter[str] = _Counter()
    p_reg_a: _Counter[str] = _Counter()
    g_f = 0.0
    g_a = 0.0
    tr_rate_rows = np.zeros((cut, 3), dtype=np.float64)
    for i in range(cut):
        g_prior = (g_f + 2.0) / (g_a + 10.0)
        r_i = reg_list[i]
        r_prior = (p_reg_f[r_i] + reg_prior_w * g_prior) / (p_reg_a[r_i] + reg_prior_w)
        ts_i = tok_sets[i]
        if ts_i:
            rates = [(p_fail_c[(r_i, t)] + prior_w * r_prior) / (p_all_c[(r_i, t)] + prior_w) for t in ts_i]
            tr_rate_rows[i, 0] = max(rates)
            tr_rate_rows[i, 1] = float(np.mean(rates))
        else:
            tr_rate_rows[i, 0] = r_prior
            tr_rate_rows[i, 1] = r_prior
        tr_rate_rows[i, 2] = r_prior
        yv = float(y_pass[i])
        g_f += yv
        g_a += 1.0
        p_reg_f[r_i] += yv
        p_reg_a[r_i] += 1.0
        for t in ts_i:
            p_all_c[(r_i, t)] += 1.0
            p_fail_c[(r_i, t)] += yv

    g_prior_end = (g_f + 2.0) / (g_a + 10.0)
    va_rate_rows = np.zeros((len(X_arr) - cut, 3), dtype=np.float64)
    for off, i in enumerate(range(cut, len(X_arr))):
        r_i = reg_list[i]
        r_prior = (p_reg_f[r_i] + reg_prior_w * g_prior_end) / (p_reg_a[r_i] + reg_prior_w)
        ts_i = tok_sets[i]
        if ts_i:
            rates = [(p_fail_c[(r_i, t)] + prior_w * r_prior) / (p_all_c[(r_i, t)] + prior_w) for t in ts_i]
            va_rate_rows[off, 0] = max(rates)
            va_rate_rows[off, 1] = float(np.mean(rates))
        else:
            va_rate_rows[off, 0] = r_prior
            va_rate_rows[off, 1] = r_prior
        va_rate_rows[off, 2] = r_prior

    pass_cols = list(cols) + ["tok_max_rate_tr", "tok_mean_rate_tr", "reg_rate_tr"]
    X_tr = np.column_stack([X_arr[:cut], tr_rate_rows])
    X_va = np.column_stack([X_arr[cut:], va_rate_rows])

    def _fit_one(xtr, ytr, xva, yva, col_names):
        if len(xtr) < 20 or len(xva) < 10 or len(np.unique(ytr)) < 2 or len(np.unique(yva)) < 2:
            return None, 0.5, 0.0, 0.0, [], None
        try:
            from lightgbm import LGBMClassifier
            clf = LGBMClassifier(
                n_estimators=120,
                max_depth=4,
                num_leaves=15,
                learning_rate=0.05,
                min_child_samples=max(5, min(20, len(xtr) // 25)),
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                verbose=-1,
            )
            clf.fit(xtr, ytr)
            probs = np.asarray(clf.predict_proba(xva)[:, 1], dtype=np.float64)
            imp = sorted(zip(col_names, [float(v) for v in clf.feature_importances_]), key=lambda kv: -kv[1])[:12]
        except Exception:
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=0.5, random_state=42))
            clf.fit(xtr, ytr)
            probs = np.asarray(clf.predict_proba(xva)[:, 1], dtype=np.float64)
            imp = []
        auc = float(roc_auc_score(yva, probs))
        return clf, round(auc, 4), _precision_at_k(yva, probs, 20), _precision_at_k(yva, probs, 50), imp, probs

    pass_clf, pass_auc, pass_p20, pass_p50, pass_imp, pass_probs_va = _fit_one(X_tr, yp_tr, X_va, yp_va, pass_cols)
    pass_brier, pass_ece = _compute_brier_and_ece(yp_va, pass_probs_va)
    pass_reg_metrics = _regional_metrics(yp_va, pass_probs_va, reg_va)

    X_chk_raw = [rows[i] for i, m in enumerate(checked_arr) if m]
    yc_chk = y_corr_all[checked_arr]
    reg_chk = [reg_list[i] for i, m in enumerate(checked_arr) if m]
    corr_conditional_used = len(X_chk_raw) >= 80 and len(np.unique(yc_chk)) >= 2
    corr_rate_stats: dict[str, Any] | None = None
    corr_lowdim_cols = [
        "reg_corr_rate_tr", "reg_ds_corr_rate_tr", "reg_pfx_corr_rate_tr", "op_entropy", "ast_depth",
        "has_outer_winsor_or_rank", "has_neut", "window_max_norm", "reg_USA",
        "is_d0", "reg_USA_d0",
        "tok_7d_corr_mean", "tok_7d_corr_max", "ast_depth_x_neut",
        "tok_all_corr_mean", "tok_all_corr_max", "tok_max_cnt_log1p",
        "rdd_corr_rate_tr", "rdd_7d_corr_rate_tr", "rdd_30d_corr_rate_tr",
        "skel_corr_rate_tr", "skel_cnt_log1p", "non_pv_density",
        "core_sig_corr_rate_tr", "core_sig_cnt_log1p", "rd_7d_corr_rate_tr", "has_outer_ortho_ast",
        "ek_ast_uses_returns", "ek_ast_ts_op_ratio", "ek_ast_has_zscore",
        "ek_ast_skeleton_len_log", "ek_ast_has_group_zscore",
    ]
    corr_rd_metrics: dict[str, dict[str, Any]] = {}
    corr_estimator_kind = "logistic_calibrated"
    corr_prior_shift_state: dict[str, Any] | None = None
    corr_candidates_report: dict[str, dict[str, Any]] = {}
    oof_corr_auc = 0.0
    oof_corr_fold_auc = 0.0
    oof_corr_brier: float | None = None
    oof_corr_ece: float | None = None
    oof_corr_fold_ece: float | None = None
    oof_fold_metrics: list[dict[str, Any]] = []
    if corr_conditional_used:
        from datetime import datetime as _dt, timezone as _tz
        from worldquant_brain.corr_immune import has_outer_orthogonalization_ast as _has_outer_ortho_fn
        from worldquant_brain.d0_and_ast_engine import skeleton_hash as _sk_hash

        def _pfx_of(expr_s: str) -> str:
            return _surrogate_prefix(expr_s)

        def _parse_corr_ts(raw_ts: Any) -> float:
            s_ts = str(raw_ts or "").strip()
            if not s_ts:
                return 0.0
            try:
                if s_ts.endswith("Z"):
                    s_ts = s_ts[:-1] + "+00:00"
                dt_o = _dt.fromisoformat(s_ts)
                if dt_o.tzinfo is None:
                    dt_o = dt_o.replace(tzinfo=_tz.utc)
                return float(dt_o.timestamp())
            except Exception:
                return 0.0

        c_prior_w = 15.0
        c_reg_prior_w = 10.0
        c_tok7_prior_w = 10.0
        n_chk = len(X_chk_raw)
        c_cut = max(40, min(n_chk - 20, int(n_chk * float(train_frac))))
        chk_ts_vals = [_parse_corr_ts(r[6]) for r in X_chk_raw]
        purge_gap = max(0, min(10, n_chk // 150)) if n_chk >= 200 else 0
        c_tr_end = max(40, c_cut - purge_gap)
        if c_cut < n_chk and chk_ts_vals[c_cut] > 0.0:
            _t_va0 = chk_ts_vals[c_cut]
            _t_end = c_cut
            while _t_end > 40 and chk_ts_vals[_t_end - 1] > 0.0 and (_t_va0 - chk_ts_vals[_t_end - 1]) < 86400.0:
                _t_end -= 1
            if _t_end < c_tr_end:
                c_tr_end = _t_end
                purge_gap = c_cut - c_tr_end

        chk_feat_dicts = [feat_rows[i] for i, m in enumerate(checked_arr) if m]
        from worldquant_brain.surrogate.features import extract_ast_corr_features as _ek_ast_feats_chk
        for _cf_d, _cx_r in zip(chk_feat_dicts, X_chk_raw):
            for _ek_k, _ek_v in _ek_ast_feats_chk(str(_cx_r[0] or "")).items():
                _cf_d[f"ek_{_ek_k}"] = float(_ek_v)
        chk_tok_sets = [tok_sets[i] for i, m in enumerate(checked_arr) if m]
        chk_skels = [_sk_hash(r[0]) for r in X_chk_raw]
        chk_core_sigs = [_surrogate_core_signature(r[0]) for r in X_chk_raw]
        chk_outer_ortho = [1.0 if _has_outer_ortho_fn(r[0]) else 0.0 for r in X_chk_raw]
        chk_dly_list = [int(r[3] if r[3] is not None else 1) for r in X_chk_raw]
        chk_npv_dens = [
            float(len(chk_tok_sets[j])) / max(1.0, float(len({t for t in _SURROGATE_TOKEN_RE.findall(str(X_chk_raw[j][0] or "").lower()) if t not in _stop_toks and len(t) >= 3})))
            for j in range(n_chk)
        ]

        def _build_corr_split_matrices(tr_stop: int, va_start: int, va_stop: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
            c_reg_f: _Counter[str] = _Counter()
            c_reg_a: _Counter[str] = _Counter()
            rds_f: _Counter[tuple[str, str]] = _Counter()
            rds_a: _Counter[tuple[str, str]] = _Counter()
            rdd_f: _Counter[tuple[str, int, str]] = _Counter()
            rdd_a: _Counter[tuple[str, int, str]] = _Counter()
            rd_f: _Counter[tuple[str, int]] = _Counter()
            rd_a: _Counter[tuple[str, int]] = _Counter()
            rpf_f: _Counter[tuple[str, str]] = _Counter()
            rpf_a: _Counter[tuple[str, str]] = _Counter()
            sk_f: _Counter[tuple[str, str]] = _Counter()
            sk_a: _Counter[tuple[str, str]] = _Counter()
            cs_f: _Counter[tuple[str, str]] = _Counter()
            cs_a: _Counter[tuple[str, str]] = _Counter()
            tok_all_f: _Counter[tuple[str, str]] = _Counter()
            tok_all_a: _Counter[tuple[str, str]] = _Counter()
            cg_f = 0.0
            cg_a = 0.0
            c_recent_events: list[tuple[float, str, set[str], float]] = []
            c_rdd_events: list[tuple[float, str, int, str, float]] = []
            c_rd_events: list[tuple[float, str, int, float]] = []

            def _row_vec(idx_c: int, gp_val: float, frozen_max_ts: float | None) -> list[float]:
                expr_c, reg_c, ds_c, _dly_c, _o_c, _r_c, _t_c = X_chk_raw[idx_c]
                reg_cu = str(reg_c or "USA").strip().upper() or "USA"
                ds_cl = str(ds_c or "unknown").strip().lower() or "unknown"
                pfx_c = _pfx_of(expr_c)
                ts_c = chk_ts_vals[idx_c]
                toks_c = chk_tok_sets[idx_c]
                rr_c = (c_reg_f[reg_cu] + c_reg_prior_w * gp_val) / (c_reg_a[reg_cu] + c_reg_prior_w)
                ds_r = (rds_f[(reg_cu, ds_cl)] + c_prior_w * rr_c) / (rds_a[(reg_cu, ds_cl)] + c_prior_w)
                pf_r = (rpf_f[(reg_cu, pfx_c)] + c_prior_w * rr_c) / (rpf_a[(reg_cu, pfx_c)] + c_prior_w)
                if toks_c:
                    ta_rates = [(tok_all_f[(reg_cu, tk_e)] + c_tok7_prior_w * rr_c) / (tok_all_a[(reg_cu, tk_e)] + c_tok7_prior_w) for tk_e in toks_c]
                    ta_mean = float(np.mean(ta_rates))
                    ta_max = float(max(ta_rates))
                    ta_max_cnt = float(max(tok_all_a[(reg_cu, tk_e)] for tk_e in toks_c))
                    ref_ts = min(ts_c, frozen_max_ts) if (frozen_max_ts is not None and frozen_max_ts > 0.0 and ts_c > 0.0) else ts_c
                    t7_f_loc: _Counter[str] = _Counter()
                    t7_a_loc: _Counter[str] = _Counter()
                    if ref_ts > 0.0:
                        cut_7d = ref_ts - 7.0 * 86400.0
                        for ev_ts, ev_reg, ev_toks, ev_y in c_recent_events:
                            if ev_reg == reg_cu and ev_ts >= cut_7d:
                                for tk_e in ev_toks:
                                    t7_a_loc[tk_e] += 1.0
                                    t7_f_loc[tk_e] += ev_y
                    t7_rates = [(t7_f_loc[tk_e] + c_tok7_prior_w * rr_c) / (t7_a_loc[tk_e] + c_tok7_prior_w) for tk_e in toks_c]
                    t7_mean = float(np.mean(t7_rates))
                    t7_max = float(max(t7_rates))
                else:
                    t7_mean = rr_c
                    t7_max = rr_c
                    ta_mean = rr_c
                    ta_max = rr_c
                    ta_max_cnt = 0.0
                fm_c = chk_feat_dicts[idx_c]
                _di_v = chk_dly_list[idx_c]
                _is_d0_v = 1.0 if _di_v == 0 else 0.0
                _usa_d0_v = 1.0 if (reg_cu == "USA" and _di_v == 0) else 0.0
                ast_x_neut = float(fm_c["ast_depth"]) * float(fm_c["has_neut"])
                _sk_c = chk_skels[idx_c]
                _cs_c = chk_core_sigs[idx_c]
                _rdd_r = (rdd_f[(reg_cu, _di_v, ds_cl)] + 12.0 * rr_c) / (rdd_a[(reg_cu, _di_v, ds_cl)] + 12.0)
                _rd_base = (rd_f[(reg_cu, _di_v)] + 10.0 * rr_c) / (rd_a[(reg_cu, _di_v)] + 10.0)
                _r7_f = 0.0
                _r7_a = 0.0
                _r30_f = 0.0
                _r30_a = 0.0
                _rd7_f = 0.0
                _rd7_a = 0.0
                _ref_ts_r = min(ts_c, frozen_max_ts) if (frozen_max_ts is not None and frozen_max_ts > 0.0 and ts_c > 0.0) else ts_c
                if _ref_ts_r > 0.0:
                    _c7 = _ref_ts_r - 7.0 * 86400.0
                    _c30 = _ref_ts_r - 30.0 * 86400.0
                    for _ets, _ereg, _edly, _eds, _ey in c_rdd_events:
                        if _ereg == reg_cu and _edly == _di_v and _eds == ds_cl and _ets >= _c30:
                            _r30_a += 1.0
                            _r30_f += _ey
                            if _ets >= _c7:
                                _r7_a += 1.0
                                _r7_f += _ey
                    for _ets, _ereg, _edly, _ey in c_rd_events:
                        if _ereg == reg_cu and _edly == _di_v and _ets >= _c7:
                            _rd7_a += 1.0
                            _rd7_f += _ey
                    _rdd_7 = (_r7_f + 10.0 * _rdd_r) / (_r7_a + 10.0)
                    _rdd_30 = (_r30_f + 10.0 * _rdd_r) / (_r30_a + 10.0)
                    _rd_7 = (_rd7_f + 8.0 * _rd_base) / (_rd7_a + 8.0)
                else:
                    _rdd_7 = _rdd_r
                    _rdd_30 = _rdd_r
                    _rd_7 = _rd_base
                _sk_r = (sk_f[(reg_cu, _sk_c)] + 8.0 * rr_c) / (sk_a[(reg_cu, _sk_c)] + 8.0)
                _sk_cnt = float(math.log1p(float(sk_a[(reg_cu, _sk_c)])))
                _cs_r = (cs_f[(reg_cu, _cs_c)] + 5.0 * rr_c) / (cs_a[(reg_cu, _cs_c)] + 5.0)
                _cs_cnt = float(math.log1p(float(cs_a[(reg_cu, _cs_c)])))
                return [
                    rr_c, ds_r, pf_r, float(fm_c["op_entropy"]), float(fm_c["ast_depth"]),
                    float(fm_c["has_outer_winsor_or_rank"]), float(fm_c["has_neut"]),
                    float(fm_c["window_max"]) / 100.0, float(fm_c.get("reg_USA", 0.0)),
                    _is_d0_v, _usa_d0_v,
                    t7_mean, t7_max, ast_x_neut,
                    ta_mean, ta_max, float(math.log1p(ta_max_cnt)),
                    _rdd_r, _rdd_7, _rdd_30, _sk_r, _sk_cnt, chk_npv_dens[idx_c],
                    _cs_r, _cs_cnt, _rd_7, chk_outer_ortho[idx_c],
                    float(fm_c.get("ek_ast_uses_returns", 0.0)),
                    float(fm_c.get("ek_ast_ts_op_ratio", 0.0)),
                    float(fm_c.get("ek_ast_has_zscore", 0.0)),
                    float(fm_c.get("ek_ast_skeleton_len_log", 0.0)),
                    float(fm_c.get("ek_ast_has_group_zscore", 0.0)),
                ]

            x_tr_rows: list[list[float]] = []
            for idx_c in range(tr_stop):
                gp_cur = (cg_f + 2.0) / (cg_a + 10.0)
                x_tr_rows.append(_row_vec(idx_c, gp_cur, None))
                expr_c, reg_c, ds_c, _dly_c, _o_c, _r_c, _t_c = X_chk_raw[idx_c]
                reg_cu = str(reg_c or "USA").strip().upper() or "USA"
                ds_cl = str(ds_c or "unknown").strip().lower() or "unknown"
                pfx_c = _pfx_of(expr_c)
                ts_c = chk_ts_vals[idx_c]
                toks_c = chk_tok_sets[idx_c]
                _di_v = chk_dly_list[idx_c]
                _sk_c = chk_skels[idx_c]
                _cs_c = chk_core_sigs[idx_c]
                yv_c = float(yc_chk[idx_c])
                cg_f += yv_c
                cg_a += 1.0
                c_reg_f[reg_cu] += yv_c
                c_reg_a[reg_cu] += 1.0
                rds_f[(reg_cu, ds_cl)] += yv_c
                rds_a[(reg_cu, ds_cl)] += 1.0
                rdd_f[(reg_cu, _di_v, ds_cl)] += yv_c
                rdd_a[(reg_cu, _di_v, ds_cl)] += 1.0
                rd_f[(reg_cu, _di_v)] += yv_c
                rd_a[(reg_cu, _di_v)] += 1.0
                rpf_f[(reg_cu, pfx_c)] += yv_c
                rpf_a[(reg_cu, pfx_c)] += 1.0
                sk_f[(reg_cu, _sk_c)] += yv_c
                sk_a[(reg_cu, _sk_c)] += 1.0
                cs_f[(reg_cu, _cs_c)] += yv_c
                cs_a[(reg_cu, _cs_c)] += 1.0
                if ts_c > 0.0:
                    c_rdd_events.append((ts_c, reg_cu, _di_v, ds_cl, yv_c))
                    c_rd_events.append((ts_c, reg_cu, _di_v, yv_c))
                if toks_c:
                    for tk_e in toks_c:
                        tok_all_f[(reg_cu, tk_e)] += yv_c
                        tok_all_a[(reg_cu, tk_e)] += 1.0
                    c_recent_events.append((ts_c, reg_cu, toks_c, yv_c))

            gp_end = (cg_f + 2.0) / (cg_a + 10.0)
            tr_max_ts = max(chk_ts_vals[:tr_stop]) if tr_stop > 0 else 0.0
            tok7_f_end: _Counter[tuple[str, str]] = _Counter()
            tok7_a_end: _Counter[tuple[str, str]] = _Counter()
            rdd7_f_end: _Counter[tuple[str, int, str]] = _Counter()
            rdd7_a_end: _Counter[tuple[str, int, str]] = _Counter()
            rdd30_f_end: _Counter[tuple[str, int, str]] = _Counter()
            rdd30_a_end: _Counter[tuple[str, int, str]] = _Counter()
            rd7_f_end: _Counter[tuple[str, int]] = _Counter()
            rd7_a_end: _Counter[tuple[str, int]] = _Counter()
            if tr_max_ts > 0.0:
                end_cut_7d = tr_max_ts - 7.0 * 86400.0
                end_cut_30d = tr_max_ts - 30.0 * 86400.0
                for ev_ts, ev_reg, ev_toks, ev_y in c_recent_events:
                    if ev_ts >= end_cut_7d:
                        for tk_e in ev_toks:
                            tok7_a_end[(ev_reg, tk_e)] += 1.0
                            tok7_f_end[(ev_reg, tk_e)] += ev_y
                for _ets, _ereg, _edly, _eds, _ey in c_rdd_events:
                    if _ets >= end_cut_30d:
                        rdd30_a_end[(_ereg, _edly, _eds)] += 1.0
                        rdd30_f_end[(_ereg, _edly, _eds)] += _ey
                        if _ets >= end_cut_7d:
                            rdd7_a_end[(_ereg, _edly, _eds)] += 1.0
                            rdd7_f_end[(_ereg, _edly, _eds)] += _ey
                for _ets, _ereg, _edly, _ey in c_rd_events:
                    if _ets >= end_cut_7d:
                        rd7_a_end[(_ereg, _edly)] += 1.0
                        rd7_f_end[(_ereg, _edly)] += _ey
            x_va_rows = [_row_vec(idx_c, gp_end, tr_max_ts) for idx_c in range(va_start, va_stop)]
            stats_snap = {
                "prior_w": c_prior_w,
                "reg_prior_w": c_reg_prior_w,
                "tok7_prior_w": c_tok7_prior_w,
                "g_f": float(cg_f),
                "g_a": float(cg_a),
                "reg_f": {str(k): float(v) for k, v in c_reg_f.items()},
                "reg_a": {str(k): float(v) for k, v in c_reg_a.items()},
                "rds_f": {f"{k[0]}|{k[1]}": float(v) for k, v in rds_f.items()},
                "rds_a": {f"{k[0]}|{k[1]}": float(v) for k, v in rds_a.items()},
                "rpf_f": {f"{k[0]}|{k[1]}": float(v) for k, v in rpf_f.items()},
                "rpf_a": {f"{k[0]}|{k[1]}": float(v) for k, v in rpf_a.items()},
                "tok7_f": {f"{k[0]}|{k[1]}": float(v) for k, v in tok7_f_end.items()},
                "tok7_a": {f"{k[0]}|{k[1]}": float(v) for k, v in tok7_a_end.items()},
                "tok_all_f": {f"{k[0]}|{k[1]}": float(v) for k, v in tok_all_f.items()},
                "tok_all_a": {f"{k[0]}|{k[1]}": float(v) for k, v in tok_all_a.items()},
                "rdd_f": {f"{k[0]}|{k[1]}|{k[2]}": float(v) for k, v in rdd_f.items()},
                "rdd_a": {f"{k[0]}|{k[1]}|{k[2]}": float(v) for k, v in rdd_a.items()},
                "rdd7_f": {f"{k[0]}|{k[1]}|{k[2]}": float(v) for k, v in rdd7_f_end.items()},
                "rdd7_a": {f"{k[0]}|{k[1]}|{k[2]}": float(v) for k, v in rdd7_a_end.items()},
                "rdd30_f": {f"{k[0]}|{k[1]}|{k[2]}": float(v) for k, v in rdd30_f_end.items()},
                "rdd30_a": {f"{k[0]}|{k[1]}|{k[2]}": float(v) for k, v in rdd30_a_end.items()},
                "rd_f": {f"{k[0]}|{k[1]}": float(v) for k, v in rd_f.items()},
                "rd_a": {f"{k[0]}|{k[1]}": float(v) for k, v in rd_a.items()},
                "rd7_f": {f"{k[0]}|{k[1]}": float(v) for k, v in rd7_f_end.items()},
                "rd7_a": {f"{k[0]}|{k[1]}": float(v) for k, v in rd7_a_end.items()},
                "sk_f": {f"{k[0]}|{k[1]}": float(v) for k, v in sk_f.items()},
                "sk_a": {f"{k[0]}|{k[1]}": float(v) for k, v in sk_a.items()},
                "cs_f": {f"{k[0]}|{k[1]}": float(v) for k, v in cs_f.items()},
                "cs_a": {f"{k[0]}|{k[1]}": float(v) for k, v in cs_a.items()},
            }
            return np.asarray(x_tr_rows, dtype=np.float64), np.asarray(x_va_rows, dtype=np.float64), stats_snap

        Xc_tr, Xc_va, _tr_rate_stats = _build_corr_split_matrices(c_tr_end, c_cut, n_chk)
        yc_tr, yc_va = yc_chk[:c_tr_end], yc_chk[c_cut:]
        reg_c_va = reg_chk[c_cut:]
        dly_c_va = chk_dly_list[c_cut:]
        sw_hl = max(400.0, 0.25 * float(len(yc_tr)))
        corr_reg_alpha = 0.15
        corr_core_pow = 0.50
        corr_lr_c = 0.02
        sw_c = _compute_corr_sample_weights(
            reg_chk[:c_tr_end],
            chk_core_sigs[:c_tr_end],
            sw_hl=sw_hl,
            reg_alpha=corr_reg_alpha,
            core_pow=corr_core_pow,
        )
        eps_c = 1e-6

        def _fit_beta_params(p_vec: np.ndarray, y_vec: np.ndarray) -> tuple[float, float, float]:
            from scipy.optimize import minimize as _sp_min
            pc = np.clip(np.asarray(p_vec, dtype=np.float64), eps_c, 1.0 - eps_c)
            lp = np.log(pc)
            lq = -np.log(1.0 - pc)
            yv_f = np.asarray(y_vec, dtype=np.float64)

            def _beta_loss(params: np.ndarray) -> float:
                a_p, b_p, c_p = float(params[0]), float(params[1]), float(params[2])
                z_p = np.clip(a_p * lp + b_p * lq + c_p, -30.0, 30.0)
                q_p = 1.0 / (1.0 + np.exp(-z_p))
                nll_p = float(-np.mean(yv_f * np.log(np.clip(q_p, eps_c, 1.0 - eps_c)) + (1.0 - yv_f) * np.log(np.clip(1.0 - q_p, eps_c, 1.0 - eps_c))))
                reg_p = 0.003 * ((a_p - 1.0) ** 2 + (b_p - 1.0) ** 2)
                return nll_p + reg_p

            res_b = _sp_min(
                _beta_loss,
                x0=np.array([1.0, 1.0, 0.0], dtype=np.float64),
                bounds=[(0.05, 6.0), (0.05, 6.0), (-8.0, 8.0)],
                method="L-BFGS-B",
            )
            return float(res_b.x[0]), float(res_b.x[1]), float(res_b.x[2])

        def _apply_calibrator(raw_p_arr: np.ndarray, cal_obj: dict[str, Any] | None) -> np.ndarray:
            p_arr = np.clip(np.asarray(raw_p_arr, dtype=np.float64), eps_c, 1.0 - eps_c)
            if not isinstance(cal_obj, dict):
                return p_arr
            _ck = str(cal_obj.get("kind") or "")
            if _ck == "beta":
                _a = max(0.05, float(cal_obj.get("a", 1.0)))
                _b = max(0.05, float(cal_obj.get("b", 1.0)))
                _c = float(cal_obj.get("c", 0.0))
                _z = np.clip(_a * np.log(p_arr) - _b * np.log(1.0 - p_arr) + _c, -30.0, 30.0)
                return 1.0 / (1.0 + np.exp(-_z))
            if _ck == "isotonic_beta" and cal_obj.get("iso_model") is not None:
                _p_iso = np.clip(np.asarray(cal_obj["iso_model"].predict(p_arr), dtype=np.float64), eps_c, 1.0 - eps_c)
                _a = max(0.05, float(cal_obj.get("a", 1.0)))
                _b = max(0.05, float(cal_obj.get("b", 1.0)))
                _c = float(cal_obj.get("c", 0.0))
                _z = np.clip(_a * np.log(p_arr) - _b * np.log(1.0 - p_arr) + _c, -30.0, 30.0)
                _p_b = 1.0 / (1.0 + np.exp(-_z))
                return np.clip(0.80 * _p_iso + 0.20 * _p_b, 0.0, 1.0)
            if _ck == "isotonic" and cal_obj.get("model") is not None:
                return np.clip(np.asarray(cal_obj["model"].predict(p_arr), dtype=np.float64), 0.0, 1.0)
            l_arr = np.log(p_arr / (1.0 - p_arr))
            if _ck == "platt" and cal_obj.get("model") is not None:
                return np.clip(np.asarray(cal_obj["model"].predict_proba(l_arr.reshape(-1, 1))[:, 1], dtype=np.float64), 0.0, 1.0)
            if _ck == "temperature":
                _temp = max(0.25, float(cal_obj.get("temperature") or 1.0))
                return 1.0 / (1.0 + np.exp(-l_arr / _temp))
            if _ck == "monotonic_temperature":
                _mt = max(0.15, float(cal_obj.get("temperature") or 1.0))
                _mb = float(cal_obj.get("bias") or 0.0)
                return 1.0 / (1.0 + np.exp(-np.clip(l_arr / _mt + _mb, -35.0, 35.0)))
            return p_arr

        def _fit_and_select_calibrator(raw_p_arr: np.ndarray, y_arr: np.ndarray) -> tuple[dict[str, Any], float]:
            from sklearn.isotonic import IsotonicRegression
            p_clip = np.clip(np.asarray(raw_p_arr, dtype=np.float64), eps_c, 1.0 - eps_c)
            y_vec = np.asarray(y_arr, dtype=np.float64)
            if len(y_vec) < 30 or len(np.unique(y_vec)) < 2:
                return {"kind": "temperature", "temperature": 1.0}, 1.0
            l_all = np.log(p_clip / (1.0 - p_clip))
            _cf_cut = max(12, int(len(y_vec) * 0.60))
            _use_ho = (
                _cf_cut < len(y_vec) - 8
                and len(np.unique(y_vec[:_cf_cut])) >= 2
                and len(np.unique(y_vec[_cf_cut:])) >= 2
            )
            p_fit = p_clip[:_cf_cut] if _use_ho else p_clip
            l_fit = l_all[:_cf_cut] if _use_ho else l_all
            y_fit = y_vec[:_cf_cut] if _use_ho else y_vec
            p_ev = p_clip[_cf_cut:] if _use_ho else p_clip
            l_ev = l_all[_cf_cut:] if _use_ho else l_all
            y_ev = y_vec[_cf_cut:] if _use_ho else y_vec

            best_t_loc = 1.0
            best_t_nll = 1e18
            for cand_t in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0):
                q_cal = 1.0 / (1.0 + np.exp(-l_fit / cand_t))
                nll = float(-np.mean(y_fit * np.log(np.clip(q_cal, eps_c, 1.0 - eps_c)) + (1.0 - y_fit) * np.log(np.clip(1.0 - q_cal, eps_c, 1.0 - eps_c))))
                if nll < best_t_nll:
                    best_t_nll = nll
                    best_t_loc = float(cand_t)
            q_temp_ev = 1.0 / (1.0 + np.exp(-l_ev / best_t_loc))
            t_brier, t_ece = _compute_brier_and_ece(y_ev, q_temp_ev)
            t_nll = float(-np.mean(y_ev * np.log(np.clip(q_temp_ev, eps_c, 1.0 - eps_c)) + (1.0 - y_ev) * np.log(np.clip(1.0 - q_temp_ev, eps_c, 1.0 - eps_c))))
            best_score = t_brier + 1.5 * t_ece + 0.1 * t_nll
            chosen: dict[str, Any] = {"kind": "temperature", "temperature": float(best_t_loc)}

            try:
                _platt_clf = LogisticRegression(C=1.0, max_iter=500, random_state=42)
                _platt_clf.fit(l_fit.reshape(-1, 1), y_fit)
                if float(_platt_clf.coef_[0][0]) > 0.0:
                    _p_pl_ev = np.asarray(_platt_clf.predict_proba(l_ev.reshape(-1, 1))[:, 1], dtype=np.float64)
                    pl_brier, pl_ece = _compute_brier_and_ece(y_ev, _p_pl_ev)
                    pl_nll = float(-np.mean(y_ev * np.log(np.clip(_p_pl_ev, eps_c, 1.0 - eps_c)) + (1.0 - y_ev) * np.log(np.clip(1.0 - _p_pl_ev, eps_c, 1.0 - eps_c))))
                    pl_score = pl_brier + 1.5 * pl_ece + 0.1 * pl_nll
                    if math.isfinite(pl_score) and pl_score + 1e-4 < best_score:
                        _platt_full = LogisticRegression(C=1.0, max_iter=500, random_state=42)
                        _platt_full.fit(l_all.reshape(-1, 1), y_vec)
                        if float(_platt_full.coef_[0][0]) > 0.0:
                            best_score = pl_score
                            chosen = {"kind": "platt", "model": _platt_full}
            except Exception as _platt_exc:
                _logger.debug("CorrModel Platt calibration skipped: %s", _platt_exc)

            _beta_fit_ok = False
            _ba_f, _bb_f, _bc_f = 1.0, 1.0, 0.0
            try:
                _ba_f, _bb_f, _bc_f = _fit_beta_params(p_fit, y_fit)
                _beta_fit_ok = True
                _p_b_ev = _apply_calibrator(p_ev, {"kind": "beta", "a": _ba_f, "b": _bb_f, "c": _bc_f})
                b_brier, b_ece = _compute_brier_and_ece(y_ev, _p_b_ev)
                b_nll = float(-np.mean(y_ev * np.log(np.clip(_p_b_ev, eps_c, 1.0 - eps_c)) + (1.0 - y_ev) * np.log(np.clip(1.0 - _p_b_ev, eps_c, 1.0 - eps_c))))
                b_score = b_brier + 1.5 * b_ece + 0.1 * b_nll
                if math.isfinite(b_score) and b_score + 1e-4 < best_score:
                    _ba_full, _bb_full, _bc_full = _fit_beta_params(p_clip, y_vec)
                    best_score = b_score
                    chosen = {"kind": "beta", "a": round(_ba_full, 6), "b": round(_bb_full, 6), "c": round(_bc_full, 6)}
            except Exception as _beta_exc:
                _logger.debug("CorrModel Beta calibration skipped: %s", _beta_exc)

            return chosen, best_t_loc

        oof_corr_auc = 0.0
        oof_corr_fold_auc = 0.0
        oof_corr_brier: float | None = None
        oof_corr_ece: float | None = None
        oof_corr_fold_ece: float | None = None
        oof_fold_metrics: list[dict[str, Any]] = []
        corr_calibrator: dict[str, Any] | None = None
        best_t = 1.0
        _oof_p_parts: list[np.ndarray] = []
        _oof_y_parts: list[np.ndarray] = []
        if c_tr_end >= 480:
            _oof_folds: tuple[tuple[float, float], ...] = ((0.50, 0.63), (0.63, 0.76), (0.76, 0.88), (0.88, 1.00))
        elif c_tr_end >= 270:
            _s0 = max(0.50, 240.0 / float(c_tr_end))
            if _s0 < 0.85:
                _step = (1.0 - _s0) / 3.0
                _oof_folds = (
                    (_s0, _s0 + _step),
                    (_s0 + _step, _s0 + 2.0 * _step),
                    (_s0 + 2.0 * _step, 1.00),
                )
            else:
                _oof_folds = ((0.35, 0.55), (0.55, 0.72), (0.72, 0.86), (0.86, 1.00))
        else:
            _oof_folds = ((0.35, 0.55), (0.55, 0.72), (0.72, 0.86), (0.86, 1.00))
        if len(yc_tr) >= 160 and len(np.unique(yc_tr)) >= 2:
            try:
                for _f0, _f1 in _oof_folds:
                    _i0 = int(c_tr_end * _f0)
                    _i1 = int(c_tr_end * _f1)
                    _f_tr_end = max(30, _i0 - purge_gap)
                    if (_i1 - _i0) < 15 or len(np.unique(yc_chk[:_f_tr_end])) < 2:
                        continue
                    _fx_tr, _fx_va, _ = _build_corr_split_matrices(_f_tr_end, _i0, _i1)
                    _f_sw = _compute_corr_sample_weights(
                        reg_chk[:_f_tr_end],
                        chk_core_sigs[:_f_tr_end],
                        sw_hl=sw_hl,
                        reg_alpha=corr_reg_alpha,
                        core_pow=corr_core_pow,
                    )
                    _f_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=corr_lr_c, random_state=42))
                    _f_clf.fit(_fx_tr, yc_chk[:_f_tr_end], logisticregression__sample_weight=_f_sw)
                    _oof_p_parts.append(np.asarray(_f_clf.predict_proba(_fx_va)[:, 1], dtype=np.float64))
                    _oof_y_parts.append(yc_chk[_i0:_i1])
                if _oof_p_parts:
                    _oof_p_all = np.concatenate(_oof_p_parts)
                    _oof_y_all = np.concatenate(_oof_y_parts)
                    _ev_cut = max(30, int(len(_oof_y_all) * 0.65))
                    if (
                        _ev_cut < len(_oof_y_all) - 15
                        and len(np.unique(_oof_y_all[:_ev_cut])) >= 2
                        and len(np.unique(_oof_y_all[_ev_cut:])) >= 2
                    ):
                        _tmp_cal, _ = _fit_and_select_calibrator(_oof_p_all[:_ev_cut], _oof_y_all[:_ev_cut])
                        _oof_p_ev_cal = _apply_calibrator(_oof_p_all[_ev_cut:], _tmp_cal)
                        oof_corr_auc = round(float(roc_auc_score(_oof_y_all[_ev_cut:], _oof_p_ev_cal)), 4)
                        oof_corr_brier, oof_corr_ece = _compute_brier_and_ece(_oof_y_all[_ev_cut:], _oof_p_ev_cal)
                    corr_calibrator, best_t = _fit_and_select_calibrator(_oof_p_all, _oof_y_all)
                    if _ev_cut >= len(_oof_y_all) - 15 or len(np.unique(_oof_y_all[_ev_cut:])) < 2:
                        _oof_p_cal = _apply_calibrator(_oof_p_all, corr_calibrator)
                        if len(np.unique(_oof_y_all)) >= 2:
                            oof_corr_auc = round(float(roc_auc_score(_oof_y_all, _oof_p_cal)), 4)
                        oof_corr_brier, oof_corr_ece = _compute_brier_and_ece(_oof_y_all, _oof_p_cal)
                    oof_corr_fold_auc = oof_corr_auc
                    oof_corr_fold_ece = oof_corr_ece
                else:
                    corr_calibrator = {"kind": "temperature", "temperature": 1.0}
            except Exception as _cal_exc:
                _logger.debug("CorrModel purged OOF calibration skipped: %s", _cal_exc)
                corr_calibrator = {"kind": "temperature", "temperature": 1.0}
        elif len(yc_tr) >= 80 and len(np.unique(yc_tr)) >= 2:
            try:
                cal_cut = max(40, int(len(yc_tr) * 0.75))
                if cal_cut < len(yc_tr) - 10 and len(np.unique(yc_tr[cal_cut:])) >= 2 and len(np.unique(yc_tr[:cal_cut])) >= 2:
                    _base_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=corr_lr_c, random_state=42))
                    _base_clf.fit(Xc_tr[:cal_cut], yc_tr[:cal_cut], logisticregression__sample_weight=sw_c[:cal_cut])
                    cal_p_tr = np.asarray(_base_clf.predict_proba(Xc_tr[cal_cut:])[:, 1], dtype=np.float64)
                    corr_calibrator, best_t = _fit_and_select_calibrator(cal_p_tr, yc_tr[cal_cut:])
                else:
                    corr_calibrator = {"kind": "temperature", "temperature": 1.0}
            except Exception as _cal_exc:
                _logger.debug("CorrModel calibration skipped: %s", _cal_exc)
                corr_calibrator = {"kind": "temperature", "temperature": 1.0}

        def _safe_roc_auc(y_t: np.ndarray, y_p: np.ndarray) -> float:
            try:
                if len(np.unique(y_t)) < 2:
                    return 0.5
                return float(roc_auc_score(y_t, y_p))
            except Exception:
                return 0.5

        corr_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=corr_lr_c, random_state=42))
        corr_clf.fit(Xc_tr, yc_tr, logisticregression__sample_weight=sw_c)
        corr_probs_raw_va = np.asarray(corr_clf.predict_proba(Xc_va)[:, 1], dtype=np.float64)
        lr_probs_va = _apply_calibrator(corr_probs_raw_va, corr_calibrator)
        lr_auc = round(_safe_roc_auc(yc_va, lr_probs_va), 4)
        lr_brier, lr_ece = _compute_brier_and_ece(yc_va, lr_probs_va)
        corr_candidates_report["logistic_calibrated"] = {
            "auc": lr_auc,
            "brier": round(float(lr_brier), 4),
            "ece": round(float(lr_ece), 4),
        }
        selected_kind = "logistic_calibrated"
        corr_probs_va = lr_probs_va
        selected_model_obj: Any = corr_clf
        selected_cal_obj: dict[str, Any] | None = corr_calibrator
        xgb_va_clf = _make_corr_xgb_estimator()
        if xgb_va_clf is not None and len(yc_tr) >= 120 and len(np.unique(yc_tr)) >= 2:
            try:
                xgb_va_clf.fit(Xc_tr, yc_tr, sample_weight=sw_c)
                xgb_raw_va = np.asarray(xgb_va_clf.predict_proba(Xc_va)[:, 1], dtype=np.float64)
                xgb_raw_auc = round(_safe_roc_auc(yc_va, xgb_raw_va), 4)
                xgb_raw_brier, xgb_raw_ece = _compute_brier_and_ece(yc_va, xgb_raw_va)
                corr_candidates_report["xgb_raw"] = {
                    "auc": xgb_raw_auc,
                    "brier": round(float(xgb_raw_brier), 4),
                    "ece": round(float(xgb_raw_ece), 4),
                }
                lr_blend_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=corr_lr_c, random_state=42))
                lr_blend_clf.fit(Xc_tr, yc_tr, logisticregression__sample_weight=sw_c)
                blend_obj = {"xgb": xgb_va_clf, "lr": lr_blend_clf, "w_xgb": 0.5}
                blend_raw_va = _predict_corr_estimator_proba(blend_obj, Xc_va)
                blend_raw_auc = round(_safe_roc_auc(yc_va, blend_raw_va), 4)
                blend_raw_brier, blend_raw_ece = _compute_brier_and_ece(yc_va, blend_raw_va)
                corr_candidates_report["xgb_lr_blend_raw"] = {
                    "auc": blend_raw_auc,
                    "brier": round(float(blend_raw_brier), 4),
                    "ece": round(float(blend_raw_ece), 4),
                }
                def _cand_obj(brier_v: float, ece_v: float, auc_v: float) -> float:
                    return float(brier_v) + 0.75 * float(ece_v) - 0.55 * float(auc_v)
                best_obj = _cand_obj(lr_brier, lr_ece, lr_auc)
                selected_raw_probs_va = corr_probs_raw_va
                if _cand_obj(xgb_raw_brier, xgb_raw_ece, xgb_raw_auc) < best_obj - 1e-4:
                    best_obj = _cand_obj(xgb_raw_brier, xgb_raw_ece, xgb_raw_auc)
                    selected_kind = "xgb_raw"
                    corr_probs_va = xgb_raw_va
                    selected_raw_probs_va = xgb_raw_va
                    selected_model_obj = xgb_va_clf
                    selected_cal_obj = None
                if _cand_obj(blend_raw_brier, blend_raw_ece, blend_raw_auc) < best_obj - 1e-4:
                    best_obj = _cand_obj(blend_raw_brier, blend_raw_ece, blend_raw_auc)
                    selected_kind = "xgb_lr_blend_raw"
                    corr_probs_va = blend_raw_va
                    selected_raw_probs_va = blend_raw_va
                    selected_model_obj = blend_obj
                    selected_cal_obj = None
                lgb_va_clf = _make_corr_lgb_estimator()
                if lgb_va_clf is not None:
                    lgb_va_clf.fit(Xc_tr, yc_tr, sample_weight=sw_c)
                    tri_obj = {"xgb": xgb_va_clf, "lgb": lgb_va_clf, "lr": lr_blend_clf, "w_xgb": 0.35, "w_lgb": 0.35}
                    tri_raw_va = _predict_corr_estimator_proba(tri_obj, Xc_va)
                    tri_raw_auc = round(_safe_roc_auc(yc_va, tri_raw_va), 4)
                    tri_raw_brier, tri_raw_ece = _compute_brier_and_ece(yc_va, tri_raw_va)
                    corr_candidates_report["xgb_lgb_lr_blend_raw"] = {
                        "auc": tri_raw_auc,
                        "brier": round(float(tri_raw_brier), 4),
                        "ece": round(float(tri_raw_ece), 4),
                    }
                    if _cand_obj(tri_raw_brier, tri_raw_ece, tri_raw_auc) < best_obj - 1e-4:
                        best_obj = _cand_obj(tri_raw_brier, tri_raw_ece, tri_raw_auc)
                        selected_kind = "xgb_lgb_lr_blend_raw"
                        corr_probs_va = tri_raw_va
                        selected_raw_probs_va = tri_raw_va
                        selected_model_obj = tri_obj
                        selected_cal_obj = None
            except Exception as _xgb_fit_exc:
                _logger.debug("XGB corr training skipped: %s", _xgb_fit_exc)
        else:
            selected_raw_probs_va = corr_probs_raw_va
        corr_estimator_kind = selected_kind
        corr_clf = selected_model_obj
        corr_calibrator = selected_cal_obj
        corr_auc = round(_safe_roc_auc(yc_va, corr_probs_va), 4)
        corr_p20 = _precision_at_k(yc_va, corr_probs_va, 20)
        corr_p50 = _precision_at_k(yc_va, corr_probs_va, 50)
        if isinstance(corr_clf, dict) and corr_clf.get("xgb") is not None and hasattr(corr_clf["xgb"], "feature_importances_"):
            _fi_vals = np.asarray(corr_clf["xgb"].feature_importances_, dtype=np.float64)
            corr_imp = sorted(zip(corr_lowdim_cols, [round(float(v), 4) for v in _fi_vals]), key=lambda kv: -kv[1])
        elif hasattr(corr_clf, "feature_importances_"):
            _fi_vals = np.asarray(corr_clf.feature_importances_, dtype=np.float64)
            corr_imp = sorted(zip(corr_lowdim_cols, [round(float(v), 4) for v in _fi_vals]), key=lambda kv: -kv[1])
        else:
            lr_coefs = corr_clf.named_steps["logisticregression"].coef_[0]
            corr_imp = sorted(zip(corr_lowdim_cols, [round(float(abs(v)), 4) for v in lr_coefs]), key=lambda kv: -kv[1])
        corr_cal = _calibrate_corr_threshold(
            (yc_va == 0).astype(np.int32),
            yc_va,
            corr_probs_va,
            max_pass_fp_rate=0.08,
            min_thr=0.20,
            max_thr=0.90,
        )
        corr_cal["estimator_kind"] = corr_estimator_kind
        if corr_estimator_kind in ("xgb_prior_shift", "xgb_lr_smooth_eb"):
            corr_cal["calibrator_kind"] = "smooth_eb_prior_shift" if corr_estimator_kind == "xgb_lr_smooth_eb" else "causal_prior_shift"
        elif corr_estimator_kind in ("xgb_raw", "xgb_lr_blend_raw", "xgb_lgb_lr_blend_raw"):
            corr_cal["calibrator_kind"] = "none"
        elif corr_calibrator is not None:
            corr_cal["calibrator_kind"] = str(corr_calibrator.get("kind"))
            if corr_calibrator.get("kind") == "temperature":
                corr_cal["temperature"] = float(corr_calibrator.get("temperature") or 1.0)
            elif corr_calibrator.get("kind") == "platt" and corr_calibrator.get("model") is not None:
                corr_cal["platt_slope"] = round(float(corr_calibrator["model"].coef_[0][0]), 4)
                corr_cal["platt_intercept"] = round(float(corr_calibrator["model"].intercept_[0]), 4)
            elif corr_calibrator.get("kind") in ("beta", "isotonic_beta"):
                corr_cal["beta_a"] = round(float(corr_calibrator.get("a", 1.0)), 4)
                corr_cal["beta_b"] = round(float(corr_calibrator.get("b", 1.0)), 4)
                corr_cal["beta_c"] = round(float(corr_calibrator.get("c", 0.0)), 4)
        corr_cal["sw_hl"] = float(sw_hl)
        corr_cal["reg_alpha"] = float(corr_reg_alpha)
        corr_cal["core_pow"] = float(corr_core_pow)
        corr_cal["lr_c"] = float(corr_lr_c)
        corr_cal["purge_gap"] = int(purge_gap)
        corr_brier, corr_ece = _compute_brier_and_ece(yc_va, corr_probs_va)
        corr_reg_metrics = _regional_metrics(yc_va, corr_probs_va, reg_c_va)
        _corr_reg_raw_metrics = _regional_metrics(yc_va, selected_raw_probs_va, reg_c_va)
        for _rg_k, _rg_v in corr_reg_metrics.items():
            if _rg_k in _corr_reg_raw_metrics and _corr_reg_raw_metrics[_rg_k].get("auc") is not None:
                _rg_v["raw_auc"] = _corr_reg_raw_metrics[_rg_k]["auc"]
                _rg_v["post_ps_auc"] = _rg_v.get("auc")
        corr_rd_metrics = _regional_delay_metrics(yc_va, corr_probs_va, reg_c_va, dly_c_va)
        _corr_rd_raw_metrics = _regional_delay_metrics(yc_va, selected_raw_probs_va, reg_c_va, dly_c_va)
        for _rd_k, _rd_v in corr_rd_metrics.items():
            if _rd_k in _corr_rd_raw_metrics and _corr_rd_raw_metrics[_rd_k].get("auc") is not None:
                _rd_v["raw_auc"] = _corr_rd_raw_metrics[_rd_k]["auc"]
                _rd_v["post_ps_auc"] = _rd_v.get("auc")
        _wr_metrics = compute_weighted_within_region_metrics(corr_rd_metrics)
        corr_within_auc = _wr_metrics["within_region_corr_auc"]
        corr_within_ece = _wr_metrics["within_region_corr_ece"]
        raw_within_region_corr_auc = compute_weighted_within_region_metrics(_corr_rd_raw_metrics)["within_region_corr_auc"]
        corr_train_n, corr_val_n = int(c_tr_end), int(n_chk - c_cut)
        corr_pos_val = round(float(np.mean(yc_va)), 4)
        corr_cols = list(corr_lowdim_cols)
        _deploy_corr_clf = corr_clf
        _deploy_corr_calibrator = corr_calibrator
        _deploy_corr_sw: np.ndarray | None = sw_c if corr_estimator_kind in ("xgb_prior_shift", "xgb_lr_smooth_eb", "xgb_raw", "xgb_lr_blend_raw", "xgb_lgb_lr_blend_raw") else None
        corr_rate_stats = dict(_tr_rate_stats)
        if len(Xc_va) >= 20 and len(np.unique(yc_tr)) >= 2 and len(np.unique(yc_va)) >= 2:
            try:
                _Xc_full, _, _full_rate_stats = _build_corr_split_matrices(n_chk, n_chk, n_chk)
                _sw_full = _compute_corr_sample_weights(
                    reg_chk,
                    chk_core_sigs,
                    sw_hl=sw_hl,
                    reg_alpha=corr_reg_alpha,
                    core_pow=corr_core_pow,
                )
                if corr_estimator_kind == "xgb_lgb_lr_blend_raw":
                    _full_xgb = _make_corr_xgb_estimator()
                    _full_lgb = _make_corr_lgb_estimator()
                    _full_lr_b = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=corr_lr_c, random_state=42))
                    if _full_xgb is not None and _full_lgb is not None:
                        _full_xgb.fit(_Xc_full, yc_chk, sample_weight=_sw_full)
                        _full_lgb.fit(_Xc_full, yc_chk, sample_weight=_sw_full)
                        _full_lr_b.fit(_Xc_full, yc_chk, logisticregression__sample_weight=_sw_full)
                        _deploy_corr_clf = {"xgb": _full_xgb, "lgb": _full_lgb, "lr": _full_lr_b, "w_xgb": 0.35, "w_lgb": 0.35}
                        _deploy_corr_calibrator = None
                        _deploy_corr_sw = _sw_full
                        corr_rate_stats = dict(_full_rate_stats)
                        corr_cal["full_data_refit"] = True
                elif corr_estimator_kind in ("xgb_lr_smooth_eb", "xgb_lr_blend_raw"):
                    _full_xgb = _make_corr_xgb_estimator()
                    _full_lr_b = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=corr_lr_c, random_state=42))
                    if _full_xgb is not None:
                        _full_xgb.fit(_Xc_full, yc_chk, sample_weight=_sw_full)
                        _full_lr_b.fit(_Xc_full, yc_chk, logisticregression__sample_weight=_sw_full)
                        _deploy_corr_clf = {"xgb": _full_xgb, "lr": _full_lr_b, "w_xgb": 0.5}
                        _deploy_corr_calibrator = None
                        _deploy_corr_sw = _sw_full
                        corr_rate_stats = dict(_full_rate_stats)
                        corr_cal["full_data_refit"] = True
                elif corr_estimator_kind in ("xgb_prior_shift", "xgb_raw"):
                    _full_xgb = _make_corr_xgb_estimator()
                    if _full_xgb is not None:
                        _full_xgb.fit(_Xc_full, yc_chk, sample_weight=_sw_full)
                        _deploy_corr_clf = _full_xgb
                        _deploy_corr_calibrator = None
                        _deploy_corr_sw = _sw_full
                        corr_rate_stats = dict(_full_rate_stats)
                        corr_cal["full_data_refit"] = True
                else:
                    _full_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=corr_lr_c, random_state=42))
                    _full_clf.fit(_Xc_full, yc_chk, logisticregression__sample_weight=_sw_full)
                    _deploy_corr_clf = _full_clf
                    corr_rate_stats = dict(_full_rate_stats)
                    if _oof_p_parts:
                        _comb_p = np.concatenate(_oof_p_parts + [corr_probs_raw_va])
                        _comb_y = np.concatenate(_oof_y_parts + [yc_va])
                        _deploy_corr_calibrator, _ = _fit_and_select_calibrator(_comb_p, _comb_y)
                        _dck = str(_deploy_corr_calibrator.get("kind") or "")
                        corr_cal["calibrator_kind"] = _dck
                        corr_cal.pop("temperature", None)
                        corr_cal.pop("platt_slope", None)
                        corr_cal.pop("platt_intercept", None)
                        corr_cal.pop("beta_a", None)
                        corr_cal.pop("beta_b", None)
                        corr_cal.pop("beta_c", None)
                        if _dck == "temperature":
                            corr_cal["temperature"] = float(_deploy_corr_calibrator.get("temperature") or 1.0)
                        elif _dck == "platt" and _deploy_corr_calibrator.get("model") is not None:
                            corr_cal["platt_slope"] = round(float(_deploy_corr_calibrator["model"].coef_[0][0]), 4)
                            corr_cal["platt_intercept"] = round(float(_deploy_corr_calibrator["model"].intercept_[0]), 4)
                        elif _dck in ("beta", "isotonic_beta"):
                            corr_cal["beta_a"] = round(float(_deploy_corr_calibrator.get("a", 1.0)), 4)
                            corr_cal["beta_b"] = round(float(_deploy_corr_calibrator.get("b", 1.0)), 4)
                            corr_cal["beta_c"] = round(float(_deploy_corr_calibrator.get("c", 0.0)), 4)
                        corr_cal["full_data_refit"] = True
            except Exception as _full_exc:
                _logger.debug("CorrModel full-data refit fallback to Xc_tr: %s", _full_exc)
                _deploy_corr_clf = corr_clf
                _deploy_corr_calibrator = corr_calibrator
        corr_clf = _deploy_corr_clf
        corr_calibrator = _deploy_corr_calibrator
        if corr_estimator_kind in ("xgb_prior_shift", "xgb_lr_smooth_eb"):
            corr_prior_shift_state = _build_prior_shift_state(
                [int(v) for v in yc_chk],
                reg_chk,
                enabled=True,
                estimator_kind=corr_estimator_kind,
                sample_weights=_deploy_corr_sw if bool(corr_cal.get("full_data_refit")) else None,
            )
            if corr_estimator_kind == "xgb_lr_smooth_eb":
                corr_prior_shift_state["smooth_eb"] = True
                corr_prior_shift_state["alpha_struct"] = 0.60
                corr_prior_shift_state["damp"] = 0.75
                corr_prior_shift_state["window"] = 35
                corr_prior_shift_state["m_glob"] = 6.0
                corr_prior_shift_state["m_reg"] = 10.0
            if not bool(corr_cal.get("full_data_refit")) and _deploy_corr_sw is not None and len(_deploy_corr_sw) == len(yc_tr) and float(np.sum(_deploy_corr_sw)) > 0.0:
                corr_prior_shift_state["train_prior"] = round(float(np.average(yc_tr, weights=_deploy_corr_sw)), 6)
            _oof_ps_parts: list[np.ndarray] = []
            _oof_dummy_parts: list[np.ndarray] = []
            _oof_ps_y: list[np.ndarray] = []
            oof_fold_metrics = []
            _fold_auc_num = 0.0
            _fold_auc_den = 0.0
            _fold_ece_num = 0.0
            _fold_ece_den = 0.0
            for _f_idx, (_f0, _f1) in enumerate(_oof_folds):
                _i0 = int(c_tr_end * _f0)
                _i1 = int(c_tr_end * _f1)
                _f_tr_end = max(30, _i0 - purge_gap)
                if (_i1 - _i0) < 15 or len(np.unique(yc_chk[:_f_tr_end])) < 2:
                    continue
                _fx_tr, _fx_va, _ = _build_corr_split_matrices(_f_tr_end, _i0, _i1)
                _f_sw = _compute_corr_sample_weights(
                    reg_chk[:_f_tr_end],
                    chk_core_sigs[:_f_tr_end],
                    sw_hl=sw_hl,
                    reg_alpha=corr_reg_alpha,
                    core_pow=corr_core_pow,
                )
                _f_xgb = _make_corr_xgb_estimator()
                if _f_xgb is None:
                    break
                _f_xgb.fit(_fx_tr, yc_chk[:_f_tr_end], sample_weight=_f_sw)
                if corr_estimator_kind == "xgb_lr_smooth_eb":
                    _f_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=corr_lr_c, random_state=42))
                    _f_lr.fit(_fx_tr, yc_chk[:_f_tr_end], logisticregression__sample_weight=_f_sw)
                    _f_raw_va = _predict_corr_estimator_proba({"xgb": _f_xgb, "lr": _f_lr, "w_xgb": 0.5}, _fx_va)
                else:
                    _f_raw_va = np.asarray(_f_xgb.predict_proba(_fx_va)[:, 1], dtype=np.float64)
                _f_tr_prior = float(np.average(yc_chk[:_f_tr_end], weights=_f_sw)) if float(np.sum(_f_sw)) > 0.0 else float(np.mean(yc_chk[:_f_tr_end]))
                _f_seed = _build_prior_shift_state(
                    [int(v) for v in yc_chk[:_f_tr_end]],
                    reg_chk[:_f_tr_end],
                    enabled=True,
                    estimator_kind=corr_estimator_kind,
                    sample_weights=_f_sw,
                )
                _f_use_eb = corr_estimator_kind == "xgb_lr_smooth_eb"
                _f_ps_va = _apply_causal_prior_shift_series(
                    _f_raw_va,
                    yc_chk[_i0:_i1],
                    reg_chk[_i0:_i1],
                    train_prior=_f_tr_prior,
                    seed_global=_f_seed["recent_labels_global"],
                    seed_by_region=_f_seed["recent_labels_by_region"],
                    alpha_struct=0.60,
                    damp=0.75,
                    window=(35 if _f_use_eb else 30),
                    m_glob=6.0,
                    m_reg=10.0,
                    smooth_eb=_f_use_eb,
                )
                _f_dum_va = _apply_causal_prior_shift_series(
                    np.full(len(_f_raw_va), _f_tr_prior, dtype=np.float64),
                    yc_chk[_i0:_i1],
                    reg_chk[_i0:_i1],
                    train_prior=_f_tr_prior,
                    seed_global=_f_seed["recent_labels_global"],
                    seed_by_region=_f_seed["recent_labels_by_region"],
                    alpha_struct=0.60,
                    damp=0.75,
                    window=(35 if _f_use_eb else 30),
                    m_glob=6.0,
                    m_reg=10.0,
                    smooth_eb=_f_use_eb,
                )
                _f_y_va = yc_chk[_i0:_i1]
                _f_brier, _f_ece = _compute_brier_and_ece(_f_y_va, _f_ps_va)
                _f_auc: float | None = None
                if len(np.unique(_f_y_va)) >= 2:
                    _f_auc = round(float(roc_auc_score(_f_y_va, _f_ps_va)), 4)
                    _fold_auc_num += _f_auc * float(len(_f_y_va))
                    _fold_auc_den += float(len(_f_y_va))
                _fold_ece_num += float(_f_ece) * float(len(_f_y_va))
                _fold_ece_den += float(len(_f_y_va))
                oof_fold_metrics.append({
                    "fold": _f_idx,
                    "train_end": int(_f_tr_end),
                    "val_start": int(_i0),
                    "val_end": int(_i1),
                    "n_val": int(len(_f_y_va)),
                    "pos_rate": round(float(np.mean(_f_y_va)), 4),
                    "auc": _f_auc,
                    "brier": round(float(_f_brier), 4),
                    "ece": round(float(_f_ece), 4),
                })
                _oof_ps_parts.append(_f_ps_va)
                _oof_dummy_parts.append(_f_dum_va)
                _oof_ps_y.append(_f_y_va)
            if _oof_ps_parts:
                _ops_p = np.concatenate(_oof_ps_parts)
                _ops_d = np.concatenate(_oof_dummy_parts)
                _ops_y = np.concatenate(_oof_ps_y)
                if len(np.unique(_ops_y)) >= 2:
                    oof_corr_auc = round(float(roc_auc_score(_ops_y, _ops_p)), 4)
                    dummy_prior_shift_oof_auc = round(float(roc_auc_score(_ops_y, _ops_d)), 4)
                oof_corr_brier, oof_corr_ece = _compute_brier_and_ece(_ops_y, _ops_p)
                if _fold_auc_den > 0.0:
                    oof_corr_fold_auc = round(_fold_auc_num / _fold_auc_den, 4)
                if _fold_ece_den > 0.0:
                    oof_corr_fold_ece = round(_fold_ece_num / _fold_ece_den, 4)
        elif corr_estimator_kind in ("xgb_raw", "xgb_lr_blend_raw", "xgb_lgb_lr_blend_raw"):
            _oof_raw_parts: list[np.ndarray] = []
            _oof_raw_y: list[np.ndarray] = []
            oof_fold_metrics = []
            _fold_auc_num = 0.0
            _fold_auc_den = 0.0
            _fold_ece_num = 0.0
            _fold_ece_den = 0.0
            for _f_idx, (_f0, _f1) in enumerate(_oof_folds):
                _i0 = int(c_tr_end * _f0)
                _i1 = int(c_tr_end * _f1)
                _f_tr_end = max(30, _i0 - purge_gap)
                if (_i1 - _i0) < 15 or len(np.unique(yc_chk[:_f_tr_end])) < 2:
                    continue
                _fx_tr, _fx_va, _ = _build_corr_split_matrices(_f_tr_end, _i0, _i1)
                _f_sw = _compute_corr_sample_weights(
                    reg_chk[:_f_tr_end],
                    chk_core_sigs[:_f_tr_end],
                    sw_hl=sw_hl,
                    reg_alpha=corr_reg_alpha,
                    core_pow=corr_core_pow,
                )
                _f_xgb = _make_corr_xgb_estimator()
                if _f_xgb is None:
                    break
                _f_xgb.fit(_fx_tr, yc_chk[:_f_tr_end], sample_weight=_f_sw)
                if corr_estimator_kind == "xgb_raw":
                    _f_p_va = np.asarray(_f_xgb.predict_proba(_fx_va)[:, 1], dtype=np.float64)
                elif corr_estimator_kind == "xgb_lr_blend_raw":
                    _f_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=corr_lr_c, random_state=42))
                    _f_lr.fit(_fx_tr, yc_chk[:_f_tr_end], logisticregression__sample_weight=_f_sw)
                    _f_p_va = _predict_corr_estimator_proba({"xgb": _f_xgb, "lr": _f_lr, "w_xgb": 0.5}, _fx_va)
                else:
                    _f_lgb = _make_corr_lgb_estimator()
                    _f_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=corr_lr_c, random_state=42))
                    _f_lr.fit(_fx_tr, yc_chk[:_f_tr_end], logisticregression__sample_weight=_f_sw)
                    if _f_lgb is not None:
                        _f_lgb.fit(_fx_tr, yc_chk[:_f_tr_end], sample_weight=_f_sw)
                        _f_p_va = _predict_corr_estimator_proba({"xgb": _f_xgb, "lgb": _f_lgb, "lr": _f_lr, "w_xgb": 0.35, "w_lgb": 0.35}, _fx_va)
                    else:
                        _f_p_va = _predict_corr_estimator_proba({"xgb": _f_xgb, "lr": _f_lr, "w_xgb": 0.5}, _fx_va)
                _f_y_va = yc_chk[_i0:_i1]
                _f_brier, _f_ece = _compute_brier_and_ece(_f_y_va, _f_p_va)
                _f_auc = None
                if len(np.unique(_f_y_va)) >= 2:
                    _f_auc = round(float(roc_auc_score(_f_y_va, _f_p_va)), 4)
                    _fold_auc_num += _f_auc * float(len(_f_y_va))
                    _fold_auc_den += float(len(_f_y_va))
                _fold_ece_num += float(_f_ece) * float(len(_f_y_va))
                _fold_ece_den += float(len(_f_y_va))
                oof_fold_metrics.append({
                    "fold": _f_idx,
                    "train_end": int(_f_tr_end),
                    "val_start": int(_i0),
                    "val_end": int(_i1),
                    "n_val": int(len(_f_y_va)),
                    "pos_rate": round(float(np.mean(_f_y_va)), 4),
                    "auc": _f_auc,
                    "brier": round(float(_f_brier), 4),
                    "ece": round(float(_f_ece), 4),
                })
                _oof_raw_parts.append(_f_p_va)
                _oof_raw_y.append(_f_y_va)
            if _oof_raw_parts:
                _or_p = np.concatenate(_oof_raw_parts)
                _or_y = np.concatenate(_oof_raw_y)
                if len(np.unique(_or_y)) >= 2:
                    oof_corr_auc = round(float(roc_auc_score(_or_y, _or_p)), 4)
                oof_corr_brier, oof_corr_ece = _compute_brier_and_ece(_or_y, _or_p)
                if _fold_auc_den > 0.0:
                    oof_corr_fold_auc = round(_fold_auc_num / _fold_auc_den, 4)
                if _fold_ece_den > 0.0:
                    oof_corr_fold_ece = round(_fold_ece_num / _fold_ece_den, 4)
        corr_rate_stats["sw_hl"] = float(sw_hl)
        corr_rate_stats["reg_alpha"] = float(corr_reg_alpha)
        corr_rate_stats["core_pow"] = float(corr_core_pow)
        corr_rate_stats["lr_c"] = float(corr_lr_c)
    else:
        oof_corr_auc = 0.0
        oof_corr_fold_auc = 0.0
        oof_corr_brier = None
        oof_corr_ece = None
        oof_corr_fold_ece = None
        oof_fold_metrics = []
        corr_calibrator = None
        yc_tr_f, yc_va_f = y_corr_all[:cut], y_corr_all[cut:]
        corr_clf, corr_auc, corr_p20, corr_p50, corr_imp, corr_probs_va = _fit_one(X_corr_arr[:cut], yc_tr_f, X_corr_arr[cut:], yc_va_f, corr_cols)
        corr_cal = _calibrate_corr_threshold(yp_va, yc_va_f, corr_probs_va)
        corr_brier, corr_ece = _compute_brier_and_ece(yc_va_f, corr_probs_va)
        corr_reg_metrics = _regional_metrics(yc_va_f, corr_probs_va, reg_va)
        dly_va = [int(r[3] if r[3] is not None else 1) for r in rows[cut:]]
        corr_rd_metrics = _regional_delay_metrics(yc_va_f, corr_probs_va, reg_va, dly_va)
        _wr_m_f = compute_weighted_within_region_metrics(corr_rd_metrics)
        corr_within_auc = _wr_m_f["within_region_corr_auc"]
        corr_within_ece = _wr_m_f["within_region_corr_ece"]
        corr_train_n, corr_val_n = int(cut), int(len(X_arr) - cut)
        corr_pos_val = round(float(np.mean(yc_va_f)), 4)

    pass_rate_stats = {
        "prior_w": prior_w,
        "reg_prior_w": reg_prior_w,
        "g_f": float(g_f),
        "g_a": float(g_a),
        "reg_f": {str(k): float(v) for k, v in p_reg_f.items()},
        "reg_a": {str(k): float(v) for k, v in p_reg_a.items()},
        "tok_f": {f"{k[0]}|{k[1]}": float(v) for k, v in p_fail_c.items() if p_all_c[k] >= 2.0},
        "tok_a": {f"{k[0]}|{k[1]}": float(v) for k, v in p_all_c.items() if v >= 2.0},
    }

    saved = False
    model_path = out_dir / "brain_surrogate_prescreener.pkl"
    _meta_prev_p = model_path.with_suffix(".json")
    _prev_art: dict[str, Any] = {}
    _prev_m: dict[str, Any] = {}
    if model_path.is_file():
        try:
            _loaded_art = _pkl.loads(_read_bytes_with_retry(model_path))
            if isinstance(_loaded_art, dict):
                _prev_art = _loaded_art
        except Exception as _pa_exc:
            _logger.debug("prev surrogate artifact load skipped: %s", _pa_exc)
    if _meta_prev_p.is_file():
        try:
            _loaded_meta = _json.loads(_meta_prev_p.read_text(encoding="utf-8"))
            if isinstance(_loaded_meta, dict):
                _prev_m = _loaded_meta
        except Exception as _pm_exc:
            _logger.debug("prev surrogate meta load skipped: %s", _pm_exc)

    pass_accept = bool(pass_clf is not None and pass_auc > float(min_auc_to_save))
    corr_accept = True
    if corr_conditional_used:
        from worldquant_brain.surrogate import evaluate_corr_promotion as _eval_corr_promo
        _gate_dec = _eval_corr_promo(
            corr_auc=float(corr_auc),
            corr_brier=float(corr_brier),
            corr_ece=float(corr_ece),
            corr_within_auc=float(corr_within_auc) if corr_within_auc is not None else None,
            corr_train_n=int(corr_train_n),
            corr_estimator_kind=str(corr_estimator_kind),
            corr_rd_metrics=corr_rd_metrics if isinstance(corr_rd_metrics, dict) else {},
            prev_meta=_prev_m if isinstance(_prev_m, dict) else {},
        )
        corr_accept = bool(_gate_dec.accepted)

    _use_pass_new = pass_accept or (not _prev_art.get("pass_model"))
    _use_corr_new = corr_accept
    _save_any = bool(pass_accept or corr_accept)
    if _save_any and (_use_pass_new or _use_corr_new):
        out_dir.mkdir(parents=True, exist_ok=True)
        _eff_pass_model = pass_clf if _use_pass_new else _prev_art.get("pass_model")
        _eff_pass_cols = pass_cols if _use_pass_new else (_prev_art.get("pass_feature_columns") or cols)
        _eff_pass_rs = pass_rate_stats if _use_pass_new else _prev_art.get("pass_rate_stats")
        _eff_pass_auc = pass_auc if _use_pass_new else float(_prev_art.get("pass_auc") or _prev_m.get("pass_auc") or 0.0)
        _eff_pass_brier = pass_brier if _use_pass_new else _prev_art.get("pass_brier", _prev_m.get("pass_brier"))
        _eff_pass_ece = pass_ece if _use_pass_new else _prev_art.get("pass_ece", _prev_m.get("pass_ece"))
        _eff_pass_p20 = pass_p20 if _use_pass_new else _prev_m.get("pass_p_at_20", 0.0)
        _eff_pass_p50 = pass_p50 if _use_pass_new else _prev_m.get("pass_p_at_50", 0.0)

        _eff_corr_model = corr_clf if _use_corr_new else _prev_art.get("corr_model")
        _eff_corr_cols = corr_cols if _use_corr_new else (_prev_art.get("corr_feature_columns") or cols)
        _eff_corr_rs = corr_rate_stats if _use_corr_new else _prev_art.get("corr_rate_stats")
        _eff_corr_cal_obj = corr_calibrator if _use_corr_new else _prev_art.get("corr_calibrator")
        _eff_corr_ps_obj = corr_prior_shift_state if _use_corr_new else _prev_art.get("corr_prior_shift")
        _eff_corr_est_kind = corr_estimator_kind if _use_corr_new else str(_prev_art.get("estimator_kind") or _prev_m.get("estimator_kind") or "logistic_calibrated")
        _eff_corr_auc = corr_auc if _use_corr_new else float(_prev_art.get("corr_auc") or _prev_m.get("corr_auc") or 0.0)
        _eff_corr_brier = corr_brier if _use_corr_new else _prev_art.get("corr_brier", _prev_m.get("corr_brier"))
        _eff_corr_ece = corr_ece if _use_corr_new else _prev_art.get("corr_ece", _prev_m.get("corr_ece"))
        _eff_corr_cal = corr_cal if _use_corr_new else (_prev_art.get("corr_calibration") or _prev_m.get("corr_calibration") or corr_cal)
        _eff_corr_thr = corr_cal["recommended_corr_threshold"] if _use_corr_new else (_prev_art.get("recommended_corr_threshold") or _prev_m.get("recommended_corr_threshold"))
        _eff_corr_reg_m = corr_reg_metrics if _use_corr_new else (_prev_art.get("corr_regional_metrics") or (_prev_m.get("regional_metrics") or {}).get("corr") or corr_reg_metrics)
        _eff_corr_rd_m = corr_rd_metrics if _use_corr_new else (_prev_art.get("corr_region_delay_metrics") or _prev_m.get("regional_delay_metrics") or corr_rd_metrics)
        _eff_oof_c_auc = oof_corr_auc if _use_corr_new else float(_prev_art.get("oof_corr_auc") or _prev_m.get("oof_corr_auc") or 0.0)
        _eff_oof_c_fold_auc = oof_corr_fold_auc if _use_corr_new else float(_prev_art.get("oof_corr_fold_auc") or _prev_m.get("oof_corr_fold_auc") or _eff_oof_c_auc)
        _eff_oof_c_brier = oof_corr_brier if _use_corr_new else _prev_art.get("oof_corr_brier", _prev_m.get("oof_corr_brier"))
        _eff_oof_c_ece = oof_corr_ece if _use_corr_new else _prev_art.get("oof_corr_ece", _prev_m.get("oof_corr_ece"))
        _eff_oof_c_fold_ece = oof_corr_fold_ece if _use_corr_new else _prev_art.get("oof_corr_fold_ece", _prev_m.get("oof_corr_fold_ece"))
        _eff_oof_fold_metrics = oof_fold_metrics if _use_corr_new else (_prev_art.get("oof_fold_metrics") or _prev_m.get("oof_fold_metrics") or [])
        _eff_corr_p20 = corr_p20 if _use_corr_new else _prev_m.get("corr_p_at_20", 0.0)
        _eff_corr_p50 = corr_p50 if _use_corr_new else _prev_m.get("corr_p_at_50", 0.0)
        _eff_corr_cond = bool(corr_conditional_used) if _use_corr_new else bool(_prev_art.get("corr_model_conditional", _prev_m.get("corr_model_conditional", False)))
        _eff_corr_split = {"train": corr_train_n, "val": corr_val_n} if _use_corr_new else (_prev_art.get("corr_chronological_split") or {"train": int(_prev_m.get("corr_train_rows") or 0), "val": int(_prev_m.get("corr_val_rows") or 0)})

        art = {
            "feature_columns": cols,
            "pass_feature_columns": _eff_pass_cols,
            "corr_feature_columns": _eff_corr_cols,
            "pass_rate_stats": _eff_pass_rs,
            "corr_rate_stats": _eff_corr_rs,
            "pass_model": _eff_pass_model,
            "corr_model": _eff_corr_model,
            "corr_calibrator": _eff_corr_cal_obj,
            "corr_prior_shift": _eff_corr_ps_obj,
            "estimator_kind": _eff_corr_est_kind,
            "pass_auc": _eff_pass_auc,
            "corr_auc": _eff_corr_auc,
            "corr_model_conditional": _eff_corr_cond,
            "recommended_corr_threshold": _eff_corr_thr,
            "corr_calibration": _eff_corr_cal,
            "pass_brier": _eff_pass_brier,
            "pass_ece": _eff_pass_ece,
            "corr_brier": _eff_corr_brier,
            "corr_ece": _eff_corr_ece,
            "oof_corr_auc": _eff_oof_c_auc,
            "oof_corr_fold_auc": _eff_oof_c_fold_auc,
            "oof_corr_brier": _eff_oof_c_brier,
            "oof_corr_ece": _eff_oof_c_ece,
            "oof_corr_fold_ece": _eff_oof_c_fold_ece,
            "oof_fold_metrics": _eff_oof_fold_metrics,
            "corr_regional_metrics": _eff_corr_reg_m,
            "corr_region_delay_metrics": _eff_corr_rd_m,
            "within_region_corr_auc": compute_weighted_within_region_metrics(_eff_corr_rd_m)["within_region_corr_auc"],
            "within_region_corr_ece": compute_weighted_within_region_metrics(_eff_corr_rd_m)["within_region_corr_ece"],
            "chronological_split": {"train": int(cut), "val": int(len(X_arr) - cut)} if _use_pass_new else (_prev_art.get("chronological_split") or {"train": int(_prev_m.get("train_rows") or 0), "val": int(_prev_m.get("val_rows") or 0)}),
            "corr_chronological_split": _eff_corr_split,
        }
        from worldquant_brain.surrogate import verify_estimator_kind as _verify_est_kind
        if _use_corr_new and _eff_corr_model is not None:
            _ek_ok, _ek_note = _verify_est_kind(_eff_corr_model, _eff_corr_est_kind)
            if not _ek_ok:
                raise ValueError(f"Surrogate artifact estimator_kind mismatch: {_ek_note}")
        _atomic_write_bytes(model_path, _pkl.dumps(art, protocol=_pkl.HIGHEST_PROTOCOL))
        meta = {
            "train_rows": int(art["chronological_split"]["train"]),
            "val_rows": int(art["chronological_split"]["val"]),
            "corr_model_conditional": _eff_corr_cond,
            "corr_train_rows": int(_eff_corr_split["train"]),
            "corr_val_rows": int(_eff_corr_split["val"]),
            "pass_pos_rate_val": round(float(np.mean(yp_va)), 4) if _use_pass_new else _prev_m.get("pass_pos_rate_val", 0.0),
            "corr_pos_rate_val": corr_pos_val if _use_corr_new else _prev_m.get("corr_pos_rate_val", 0.0),
            "pass_auc": _eff_pass_auc,
            "pass_p_at_20": _eff_pass_p20,
            "pass_p_at_50": _eff_pass_p50,
            "pass_brier": _eff_pass_brier,
            "pass_ece": _eff_pass_ece,
            "corr_auc": _eff_corr_auc,
            "corr_p_at_20": _eff_corr_p20,
            "corr_p_at_50": _eff_corr_p50,
            "corr_brier": _eff_corr_brier,
            "corr_ece": _eff_corr_ece,
            "oof_corr_auc": _eff_oof_c_auc,
            "oof_corr_fold_auc": _eff_oof_c_fold_auc,
            "oof_corr_brier": _eff_oof_c_brier,
            "oof_corr_ece": _eff_oof_c_ece,
            "oof_corr_fold_ece": _eff_oof_c_fold_ece,
            "oof_fold_metrics": _eff_oof_fold_metrics,
            "recommended_corr_threshold": _eff_corr_thr,
            "corr_calibration": _eff_corr_cal,
            "estimator_kind": _eff_corr_est_kind,
            "corr_candidates": corr_candidates_report if _use_corr_new else (_prev_m.get("corr_candidates") or {}),
            "last_run_corr_candidates": corr_candidates_report,
            "calibrator_kind": str((_eff_corr_cal or {}).get("calibrator_kind") or (corr_calibrator.get("kind") if isinstance(corr_calibrator, dict) else "")),
            "pass_saved": bool(pass_accept),
            "corr_saved": bool(corr_accept),
            "regional_metrics": {
                "pass": pass_reg_metrics if _use_pass_new else (_prev_m.get("regional_metrics") or {}).get("pass", {}),
                "corr": _eff_corr_reg_m,
            },
            "regional_delay_metrics": _eff_corr_rd_m,
            "within_region_corr_auc": compute_weighted_within_region_metrics(_eff_corr_rd_m)["within_region_corr_auc"],
            "within_region_corr_ece": compute_weighted_within_region_metrics(_eff_corr_rd_m)["within_region_corr_ece"],
            "raw_within_region_corr_auc": float(locals().get("raw_within_region_corr_auc") or 0.0),
            "dummy_prior_shift_oof_auc": float(locals().get("dummy_prior_shift_oof_auc") or 0.0),
            "top_features_pass": pass_imp if _use_pass_new else _prev_m.get("top_features_pass", []),
            "top_features_corr": corr_imp if _use_corr_new else _prev_m.get("top_features_corr", []),
        }
        _atomic_write_bytes(model_path.with_suffix(".json"), (_json.dumps(meta, indent=2) + "\n").encode("utf-8"))
        saved = True

    return {
        "ok": True,
        "saved": saved,
        "pass_saved": bool(pass_accept),
        "corr_saved": bool(corr_accept),
        "estimator_kind": corr_estimator_kind,
        "corr_candidates": corr_candidates_report,
        "calibrator_kind": str((corr_cal or {}).get("calibrator_kind") or (corr_calibrator.get("kind") if isinstance(corr_calibrator, dict) else "")),
        "model_path": str(model_path) if saved else "",
        "total_rows": int(len(X_arr)),
        "train_rows": int(cut),
        "val_rows": int(len(X_arr) - cut),
        "corr_model_conditional": bool(corr_conditional_used),
        "corr_train_rows": corr_train_n,
        "corr_val_rows": corr_val_n,
        "pass_auc": pass_auc,
        "pass_p_at_20": pass_p20,
        "pass_p_at_50": pass_p50,
        "pass_brier": pass_brier,
        "pass_ece": pass_ece,
        "pass_pos_rate_val": round(float(np.mean(yp_va)), 4),
        "corr_auc": corr_auc,
        "corr_p_at_20": corr_p20,
        "corr_p_at_50": corr_p50,
        "corr_brier": corr_brier,
        "corr_ece": corr_ece,
        "oof_corr_auc": oof_corr_auc,
        "oof_corr_fold_auc": oof_corr_fold_auc,
        "oof_corr_brier": oof_corr_brier,
        "oof_corr_ece": oof_corr_ece,
        "oof_corr_fold_ece": oof_corr_fold_ece,
        "oof_fold_metrics": oof_fold_metrics,
        "corr_pos_rate_val": corr_pos_val,
        "recommended_corr_threshold": corr_cal["recommended_corr_threshold"],
        "val_corr_recall": corr_cal["val_corr_recall"],
        "val_pass_fp_rate": corr_cal["val_pass_fp_rate"],
        "corr_calibration": corr_cal,
        "regional_metrics": {
            "pass": pass_reg_metrics,
            "corr": corr_reg_metrics,
        },
        "regional_delay_metrics": corr_rd_metrics,
        "within_region_corr_auc": corr_within_auc,
        "within_region_corr_ece": corr_within_ece,
        "top_features_pass": pass_imp,
        "top_features_corr": corr_imp,
    }


def refresh_corr_prior_shift_buffer(
    db_path: str | Path,
    model_dir: str | Path | None = None,
) -> dict[str, Any]:
    import json as _json
    import os as _os
    import pickle as _pkl
    import sqlite3 as _sq3

    db_p = Path(db_path)
    out_dir = Path(model_dir) if model_dir else (Path(_os.getenv("QUANT_LOCAL_STATE_DIR") or r"C:\quant_envs\state") / "models")
    mp = out_dir / "brain_surrogate_prescreener.pkl"
    if not db_p.is_file() or not mp.is_file():
        return {"ok": False, "refreshed": False, "reason": "MISSING_DB_OR_MODEL"}
    try:
        art = _pkl.loads(_read_bytes_with_retry(mp))
    except Exception as _load_exc:
        return {"ok": False, "refreshed": False, "reason": f"LOAD_ERROR:{_load_exc}"}
    if not isinstance(art, dict) or str(art.get("estimator_kind") or "") not in ("xgb_prior_shift", "xgb_lr_smooth_eb"):
        return {
            "ok": True,
            "refreshed": False,
            "reason": f"ESTIMATOR_NOT_XGB_PRIOR_SHIFT:{art.get('estimator_kind') if isinstance(art, dict) else 'INVALID'}",
        }
    cps_prev = art.get("corr_prior_shift")
    if not isinstance(cps_prev, dict):
        return {"ok": True, "refreshed": False, "reason": "NO_PRIOR_SHIFT_STATE"}

    conn = _sq3.connect(f"file:{db_p.as_posix()}?mode=ro", uri=True, timeout=10.0)
    try:
        rows = conn.execute(
            """
            SELECT COALESCE(json_extract(settings_json, '$.region'), 'USA'),
                   COALESCE(UPPER(outcome), ''),
                   COALESCE(UPPER(reason), '')
            FROM funnel_reference_db
            WHERE expression IS NOT NULL AND expression != ''
            ORDER BY updated_at ASC
            """
        ).fetchall()
    finally:
        conn.close()

    y_seq: list[int] = []
    reg_seq: list[str] = []
    for reg, outc, rsn in rows:
        reg_u = str(reg or "USA").strip().upper() or "USA"
        rsn_u = str(rsn or "").upper()
        explicit_corr = any(k in rsn_u for k in ("PROD_CORR", "SELF_CORR", "PP_CORR", "CLUSTER_TEST")) and ("CLUSTER_TEST=ERROR" not in rsn_u)
        non_corr_artifact = any(k in rsn_u for k in ("OLD_SIMULATION", "CLUSTER_TEST=ERROR", "REGULAR_SUBMISSION=FAIL"))
        if explicit_corr or ((not non_corr_artifact) and (outc in ("PASSED", "SUBMITTED", "ACCEPTED"))):
            y_seq.append(1 if explicit_corr else 0)
            reg_seq.append(reg_u)

    if not y_seq:
        return {"ok": True, "refreshed": False, "reason": "NO_CORR_CHECKED_ROWS"}

    preserved_train_prior = float(cps_prev.get("train_prior") or 0.25)
    _prev_est_ps = str(cps_prev.get("estimator_kind") or art.get("estimator_kind") or "xgb_prior_shift")
    if _prev_est_ps not in ("xgb_prior_shift", "xgb_lr_smooth_eb"):
        return {"ok": True, "refreshed": False, "reason": f"UNSUPPORTED_ESTIMATOR:{_prev_est_ps}"}
    win = max(1, int(cps_prev.get("window") or (35 if cps_prev.get("smooth_eb") else 30)))
    new_ps = _build_prior_shift_state(
        y_seq,
        reg_seq,
        enabled=bool(cps_prev.get("enabled", True)),
        estimator_kind=_prev_est_ps,
        damp=float(cps_prev.get("damp") or 0.75),
        min_obs=max(1, int(cps_prev.get("min_obs") or 12)),
        window=win,
        pseudo_count=float(cps_prev.get("pseudo_count") or 4.0),
    )
    if cps_prev.get("smooth_eb"):
        new_ps["smooth_eb"] = True
        for _pk in ("alpha_struct", "m_glob", "m_reg"):
            if _pk in cps_prev:
                new_ps[_pk] = cps_prev[_pk]
    new_ps["train_prior"] = preserved_train_prior
    art["corr_prior_shift"] = new_ps
    _atomic_write_bytes(mp, _pkl.dumps(art, protocol=_pkl.HIGHEST_PROTOCOL))

    meta_p = mp.with_suffix(".json")
    now_iso = datetime.now(timezone.utc).isoformat()
    meta_obj: dict[str, Any] = {}
    if meta_p.is_file():
        try:
            loaded_m = _json.loads(meta_p.read_text(encoding="utf-8-sig"))
            if isinstance(loaded_m, dict):
                meta_obj = loaded_m
        except Exception:
            meta_obj = {}
    meta_obj["corr_prior_shift_refreshed_at_utc"] = now_iso
    meta_obj["corr_prior_shift_rows"] = len(y_seq)
    meta_obj["corr_prior_shift_global_pos_rate"] = round(float(np.mean(new_ps["recent_labels_global"])), 4)
    _atomic_write_bytes(meta_p, (_json.dumps(meta_obj, indent=2) + "\n").encode("utf-8"))

    with _SURROGATE_CACHE_LOCK:
        _SURROGATE_CACHE["path"] = ""
        _SURROGATE_CACHE["mtime"] = 0.0
        _SURROGATE_CACHE["artifact"] = None

    return {
        "ok": True,
        "refreshed": True,
        "corr_checked_rows": len(y_seq),
        "global_recent_n": len(new_ps["recent_labels_global"]),
        "regions_count": len(new_ps["recent_labels_by_region"]),
        "train_prior_preserved": preserved_train_prior,
    }


def score_alpha_with_surrogate(
    expression: str,
    region: str = "USA",
    dataset_id: str = "unknown",
    delay: int = 1,
    *,
    model_dir: str | Path | None = None,
) -> dict[str, Any]:
    import os as _os
    import pickle as _pkl

    base_d = Path(model_dir) if model_dir else (Path(_os.getenv("QUANT_LOCAL_STATE_DIR") or r"C:\quant_envs\state") / "models")
    mp = base_d / "brain_surrogate_prescreener.pkl"
    if not mp.is_file():
        return {"ok": False, "pass_prob": 0.5, "corr_risk_prob": 0.0, "surrogate_active": False}
    try:
        mt = mp.stat().st_mtime
        with _SURROGATE_CACHE_LOCK:
            if _SURROGATE_CACHE.get("path") != str(mp) or _SURROGATE_CACHE.get("mtime") != mt:
                _SURROGATE_CACHE["artifact"] = _pkl.loads(_read_bytes_with_retry(mp))
                _SURROGATE_CACHE["path"] = str(mp)
                _SURROGATE_CACHE["mtime"] = mt
            art = _SURROGATE_CACHE["artifact"]
        cols = art["feature_columns"]
        pass_cols = art.get("pass_feature_columns") or cols
        corr_cols = art.get("corr_feature_columns") or cols
        f_map = extract_alpha_surrogate_features(expression, region, dataset_id, delay)
        prs = art.get("pass_rate_stats")
        if isinstance(prs, dict) and "tok_max_rate_tr" in pass_cols:
            reg_u = str(region or "USA").strip().upper() or "USA"
            pw = float(prs.get("prior_w", 10.0))
            rpw = float(prs.get("reg_prior_w", 20.0))
            gf = float(prs.get("g_f", 0.0))
            ga = float(prs.get("g_a", 0.0))
            g_prior = (gf + 2.0) / (ga + 10.0)
            rf = float((prs.get("reg_f") or {}).get(reg_u, 0.0))
            ra = float((prs.get("reg_a") or {}).get(reg_u, 0.0))
            r_prior = (rf + rpw * g_prior) / (ra + rpw)
            stop_toks = _SURROGATE_STOP_TOKS
            tok_set = set(_surrogate_non_pv_tokens(expression))
            tok_f = prs.get("tok_f") or {}
            tok_a = prs.get("tok_a") or {}
            if tok_set:
                rates = [(float(tok_f.get(f"{reg_u}|{t}", 0.0)) + pw * r_prior) / (float(tok_a.get(f"{reg_u}|{t}", 0.0)) + pw) for t in tok_set]
                f_map["tok_max_rate_tr"] = max(rates)
                f_map["tok_mean_rate_tr"] = float(np.mean(rates))
            else:
                f_map["tok_max_rate_tr"] = r_prior
                f_map["tok_mean_rate_tr"] = r_prior
            f_map["reg_rate_tr"] = r_prior
        crs = art.get("corr_rate_stats")
        if isinstance(crs, dict) and "reg_ds_corr_rate_tr" in corr_cols:
            reg_u = str(region or "USA").strip().upper() or "USA"
            ds_l = str(dataset_id or "unknown").strip().lower() or "unknown"
            stop_toks = _SURROGATE_STOP_TOKS
            t_list = _surrogate_non_pv_tokens(expression)
            pfx = _surrogate_prefix(expression)
            pw_c = float(crs.get("prior_w", 15.0))
            rpw_c = float(crs.get("reg_prior_w", 10.0))
            gp_c = (float(crs.get("g_f", 0.0)) + 2.0) / (float(crs.get("g_a", 0.0)) + 10.0)
            rr_c = (float((crs.get("reg_f") or {}).get(reg_u, 0.0)) + rpw_c * gp_c) / (float((crs.get("reg_a") or {}).get(reg_u, 0.0)) + rpw_c)
            ds_k = f"{reg_u}|{ds_l}"
            pf_k = f"{reg_u}|{pfx}"
            f_map["reg_corr_rate_tr"] = rr_c
            f_map["reg_ds_corr_rate_tr"] = (float((crs.get("rds_f") or {}).get(ds_k, 0.0)) + pw_c * rr_c) / (float((crs.get("rds_a") or {}).get(ds_k, 0.0)) + pw_c)
            f_map["reg_pfx_corr_rate_tr"] = (float((crs.get("rpf_f") or {}).get(pf_k, 0.0)) + pw_c * rr_c) / (float((crs.get("rpf_a") or {}).get(pf_k, 0.0)) + pw_c)
            f_map["window_max_norm"] = float(f_map.get("window_max", 0.0)) / 100.0
            if "tok_7d_corr_mean" in corr_cols or "tok_7d_corr_max" in corr_cols:
                t7_pw = float(crs.get("tok7_prior_w", 3.0))
                t7_f_map = crs.get("tok7_f") or {}
                t7_a_map = crs.get("tok7_a") or {}
                if t_list:
                    t7_r = [(float(t7_f_map.get(f"{reg_u}|{tk}", 0.0)) + t7_pw * rr_c) / (float(t7_a_map.get(f"{reg_u}|{tk}", 0.0)) + t7_pw) for tk in set(t_list)]
                    f_map["tok_7d_corr_mean"] = float(np.mean(t7_r))
                    f_map["tok_7d_corr_max"] = float(max(t7_r))
                else:
                    f_map["tok_7d_corr_mean"] = rr_c
                    f_map["tok_7d_corr_max"] = rr_c
            if "tok_all_corr_mean" in corr_cols or "tok_all_corr_max" in corr_cols or "tok_max_cnt_log1p" in corr_cols:
                t7_pw = float(crs.get("tok7_prior_w", 3.0))
                ta_f_map = crs.get("tok_all_f") or {}
                ta_a_map = crs.get("tok_all_a") or {}
                if t_list:
                    _tk_u = set(t_list)
                    ta_r = [(float(ta_f_map.get(f"{reg_u}|{tk}", 0.0)) + t7_pw * rr_c) / (float(ta_a_map.get(f"{reg_u}|{tk}", 0.0)) + t7_pw) for tk in _tk_u]
                    ta_mc = float(max(float(ta_a_map.get(f"{reg_u}|{tk}", 0.0)) for tk in _tk_u))
                    f_map["tok_all_corr_mean"] = float(np.mean(ta_r))
                    f_map["tok_all_corr_max"] = float(max(ta_r))
                    f_map["tok_max_cnt_log1p"] = float(math.log1p(ta_mc))
                else:
                    f_map["tok_all_corr_mean"] = rr_c
                    f_map["tok_all_corr_max"] = rr_c
                    f_map["tok_max_cnt_log1p"] = 0.0
            if "is_d0" in corr_cols:
                f_map["is_d0"] = 1.0 if int(delay if delay is not None else 1) == 0 else 0.0
            if "reg_USA_d0" in corr_cols:
                f_map["reg_USA_d0"] = 1.0 if (reg_u == "USA" and int(delay if delay is not None else 1) == 0) else 0.0
            if "ast_depth_x_neut" in corr_cols:
                f_map["ast_depth_x_neut"] = float(f_map.get("ast_depth", 0.0)) * float(f_map.get("has_neut", 0.0))
            if "rdd_corr_rate_tr" in corr_cols or "skel_corr_rate_tr" in corr_cols or "non_pv_density" in corr_cols:
                _di_s = int(delay if delay is not None else 1)
                _rdd_k = f"{reg_u}|{_di_s}|{ds_l}"
                _rdd_r = (float((crs.get("rdd_f") or {}).get(_rdd_k, 0.0)) + 12.0 * rr_c) / (float((crs.get("rdd_a") or {}).get(_rdd_k, 0.0)) + 12.0)
                f_map["rdd_corr_rate_tr"] = _rdd_r
                _r7_fm = crs.get("rdd7_f")
                _r7_am = crs.get("rdd7_a")
                _r30_fm = crs.get("rdd30_f")
                _r30_am = crs.get("rdd30_a")
                if isinstance(_r7_fm, dict) and isinstance(_r7_am, dict):
                    f_map["rdd_7d_corr_rate_tr"] = (float(_r7_fm.get(_rdd_k, 0.0)) + 10.0 * _rdd_r) / (float(_r7_am.get(_rdd_k, 0.0)) + 10.0)
                else:
                    f_map["rdd_7d_corr_rate_tr"] = _rdd_r
                if isinstance(_r30_fm, dict) and isinstance(_r30_am, dict):
                    f_map["rdd_30d_corr_rate_tr"] = (float(_r30_fm.get(_rdd_k, 0.0)) + 10.0 * _rdd_r) / (float(_r30_am.get(_rdd_k, 0.0)) + 10.0)
                else:
                    f_map["rdd_30d_corr_rate_tr"] = _rdd_r
                try:
                    from worldquant_brain.d0_and_ast_engine import skeleton_hash as _sk_h_s
                    _sk_s = _sk_h_s(str(expression or ""))
                except Exception:
                    _sk_s = ""
                _sk_k = f"{reg_u}|{_sk_s}"
                _sk_cnt_v = float((crs.get("sk_a") or {}).get(_sk_k, 0.0))
                f_map["skel_corr_rate_tr"] = (float((crs.get("sk_f") or {}).get(_sk_k, 0.0)) + 8.0 * rr_c) / (_sk_cnt_v + 8.0)
                f_map["skel_cnt_log1p"] = float(math.log1p(_sk_cnt_v))
                _all_t_s = {t for t in _SURROGATE_TOKEN_RE.findall(str(expression or "").lower()) if t not in stop_toks and len(t) >= 3}
                _npv_s = _all_t_s - _SURROGATE_RAW_PV
                f_map["non_pv_density"] = float(len(_npv_s)) / max(1.0, float(len(_all_t_s)))
            if "core_sig_corr_rate_tr" in corr_cols or "core_sig_cnt_log1p" in corr_cols:
                _cs_s = _surrogate_core_signature(expression)
                _cs_k = f"{reg_u}|{_cs_s}"
                _cs_cnt_v = float((crs.get("cs_a") or {}).get(_cs_k, 0.0))
                f_map["core_sig_corr_rate_tr"] = (float((crs.get("cs_f") or {}).get(_cs_k, 0.0)) + 5.0 * rr_c) / (_cs_cnt_v + 5.0)
                f_map["core_sig_cnt_log1p"] = float(math.log1p(_cs_cnt_v))
            if "rd_7d_corr_rate_tr" in corr_cols:
                _di_rd = int(delay if delay is not None else 1)
                _rd_k = f"{reg_u}|{_di_rd}"
                _rd_base_s = (float((crs.get("rd_f") or {}).get(_rd_k, 0.0)) + 10.0 * rr_c) / (float((crs.get("rd_a") or {}).get(_rd_k, 0.0)) + 10.0)
                _rd7_fm = crs.get("rd7_f")
                _rd7_am = crs.get("rd7_a")
                if isinstance(_rd7_fm, dict) and isinstance(_rd7_am, dict):
                    f_map["rd_7d_corr_rate_tr"] = (float(_rd7_fm.get(_rd_k, 0.0)) + 8.0 * _rd_base_s) / (float(_rd7_am.get(_rd_k, 0.0)) + 8.0)
                else:
                    f_map["rd_7d_corr_rate_tr"] = _rd_base_s
            if "has_outer_ortho_ast" in corr_cols:
                try:
                    from worldquant_brain.corr_immune import has_outer_orthogonalization_ast as _ho_inf
                    f_map["has_outer_ortho_ast"] = 1.0 if _ho_inf(expression) else 0.0
                except Exception:
                    f_map["has_outer_ortho_ast"] = 0.0
        vec_pass = np.array([[float(f_map.get(c, 0.0)) for c in pass_cols]], dtype=np.float64)
        vec_corr = np.array([[float(f_map.get(c, 0.0)) for c in corr_cols]], dtype=np.float64)
        p_pass = float(art["pass_model"].predict_proba(vec_pass)[0, 1]) if art.get("pass_model") is not None else 0.5
        p_corr = float(_predict_corr_estimator_proba(art["corr_model"], vec_corr)[0]) if art.get("corr_model") is not None else 0.0
        _cps = art.get("corr_prior_shift")
        _est_kind = str(art.get("estimator_kind") or "logistic_calibrated")
        if isinstance(_cps, dict) and _cps.get("enabled"):
            _reg_key_ps = str(region or "USA").strip().upper() or "USA"
            _by_reg_ps = _cps.get("recent_labels_by_region") or {}
            _reg_hist = _by_reg_ps.get(_reg_key_ps) if isinstance(_by_reg_ps, dict) else None
            _min_obs_ps = max(1, int(_cps.get("min_obs") or 12))
            _use_eb_ps = bool(_cps.get("smooth_eb"))
            if _use_eb_ps:
                p_corr = apply_causal_prior_shift(
                    p_corr,
                    float(_cps.get("train_prior") or 0.25),
                    list(_cps.get("recent_labels_global") or []),
                    damp=float(_cps.get("damp") or 0.75),
                    min_obs=_min_obs_ps,
                    window=int(_cps.get("window") or 35),
                    pseudo_count=float(_cps.get("pseudo_count") or 4.0),
                    region_labels=list(_reg_hist) if isinstance(_reg_hist, list) else [],
                    alpha_struct=float(_cps.get("alpha_struct") or 0.60),
                    m_glob=float(_cps.get("m_glob") or 6.0),
                    m_reg=float(_cps.get("m_reg") or 10.0),
                    smooth_eb=True,
                )
            else:
                _use_hist = _reg_hist if (isinstance(_reg_hist, list) and len(_reg_hist) >= _min_obs_ps) else list(_cps.get("recent_labels_global") or [])
                p_corr = apply_causal_prior_shift(
                    p_corr,
                    float(_cps.get("train_prior") or 0.25),
                    _use_hist,
                    damp=float(_cps.get("damp") or 0.75),
                    min_obs=_min_obs_ps,
                    window=int(_cps.get("window") or 30),
                    pseudo_count=float(_cps.get("pseudo_count") or 4.0),
                    smooth_eb=False,
                )
            _cal_obj = None
        else:
            _cal_obj = art.get("corr_calibrator")
        if isinstance(_cal_obj, dict):
            _kind = str(_cal_obj.get("kind") or "")
            if _kind == "temperature":
                _ep = min(max(p_corr, 1e-6), 1.0 - 1e-6)
                _temp = max(0.25, float(_cal_obj.get("temperature") or 1.0))
                _lv = float(np.log(_ep / (1.0 - _ep)))
                p_corr = float(1.0 / (1.0 + np.exp(-_lv / _temp)))
            elif _kind == "beta":
                _ep = min(max(p_corr, 1e-6), 1.0 - 1e-6)
                _ba = max(0.05, float(_cal_obj.get("a", 1.0)))
                _bb = max(0.05, float(_cal_obj.get("b", 1.0)))
                _bc = float(_cal_obj.get("c", 0.0))
                _zv = max(-30.0, min(30.0, _ba * math.log(_ep) - _bb * math.log(1.0 - _ep) + _bc))
                p_corr = float(1.0 / (1.0 + math.exp(-_zv)))
            elif _kind == "isotonic_beta" and _cal_obj.get("iso_model") is not None:
                _ep = min(max(p_corr, 1e-6), 1.0 - 1e-6)
                _p_iso_i = float(_cal_obj["iso_model"].predict([_ep])[0])
                _ba = max(0.05, float(_cal_obj.get("a", 1.0)))
                _bb = max(0.05, float(_cal_obj.get("b", 1.0)))
                _bc = float(_cal_obj.get("c", 0.0))
                _zv = max(-30.0, min(30.0, _ba * math.log(_ep) - _bb * math.log(1.0 - _ep) + _bc))
                _p_b_i = float(1.0 / (1.0 + math.exp(-_zv)))
                p_corr = 0.80 * _p_iso_i + 0.20 * _p_b_i
            elif _kind == "isotonic" and _cal_obj.get("model") is not None:
                p_corr = float(_cal_obj["model"].predict([p_corr])[0])
            elif _kind == "platt" and _cal_obj.get("model") is not None:
                _ep = min(max(p_corr, 1e-6), 1.0 - 1e-6)
                _lv = np.array([[float(np.log(_ep / (1.0 - _ep)))]], dtype=np.float64)
                p_corr = float(_cal_obj["model"].predict_proba(_lv)[0, 1])
        raw_rec_thr = art.get("recommended_corr_threshold")
        rec_thr_val: float | None = None
        if raw_rec_thr is not None and not isinstance(raw_rec_thr, bool):
            try:
                _rf = float(raw_rec_thr)
                if np.isfinite(_rf):
                    rec_thr_val = round(_rf, 4)
            except (TypeError, ValueError):
                rec_thr_val = None
        _reg_norm = str(region or "USA").strip().upper() or "USA"
        _reg_m = (art.get("corr_regional_metrics") or {}).get(_reg_norm)
        _rd_key = f"{_reg_norm}|D{int(delay if delay is not None else 1)}"
        _rd_m = (art.get("corr_region_delay_metrics") or {}).get(_rd_key)
        _corr_gate_trusted = True
        _glob_ece = art.get("corr_ece")
        if _glob_ece is not None and not isinstance(_glob_ece, bool):
            try:
                if float(_glob_ece) > 0.15:
                    _corr_gate_trusted = False
            except (TypeError, ValueError) as _exc_l2679:
                _logger.debug("Suppressed %s at local_alpha_prescreener.py:2679: %s", type(_exc_l2679).__name__, _exc_l2679)
        if isinstance(_reg_m, dict):
            _rn = int(_reg_m.get("n") or 0)
            _r_pos = int(round(_rn * float(_reg_m.get("pos_rate") or 0.0)))
            _rauc = _reg_m.get("auc")
            if _rn >= 25 and _r_pos >= 5 and (_rauc is None or float(_rauc) < 0.55):
                _corr_gate_trusted = False
        if isinstance(_rd_m, dict):
            _rd_n = int(_rd_m.get("n") or 0)
            _rd_pos = int(round(_rd_n * float(_rd_m.get("pos_rate") or 0.0)))
            _rd_auc = _rd_m.get("auc")
            _rd_ece = _rd_m.get("ece")
            _rd_inverted = _rd_n >= 10 and _rd_pos >= 2 and (_rd_auc is not None and float(_rd_auc) < 0.40)
            _rd_weak_rank = _rd_n >= 25 and _rd_pos >= 5 and (_rd_auc is None or float(_rd_auc) < 0.55)
            _rd_severe_ece = _rd_n >= 25 and (_rd_ece is not None and float(_rd_ece) > 0.25) and (_rd_auc is None or float(_rd_auc) < 0.70)
            if _rd_inverted or _rd_weak_rank or _rd_severe_ece:
                _corr_gate_trusted = False
        _raw_p_corr = float(p_corr)
        _eff_p_corr, _rel_w = apply_region_delay_reliability_shrinkage(_raw_p_corr, _rd_m)
        _corr_fallback_applied = False
        if not _corr_gate_trusted:
            _glob_prior = float(((art.get("corr_prior_shift") or {}).get("train_prior")) or 0.28)
            _glob_prior = max(0.25, min(0.65, _glob_prior))
            _eff_p_corr = max(0.25, 0.50 * _eff_p_corr + 0.50 * _glob_prior)
            _corr_fallback_applied = True
        return {
            "ok": True,
            "surrogate_active": True,
            "pass_prob": round(max(0.0, min(1.0, p_pass)), 4),
            "corr_risk_prob": round(max(0.0, min(1.0, _eff_p_corr)), 4),
            "raw_corr_risk_prob": round(max(0.0, min(1.0, _raw_p_corr)), 4),
            "reliability_weight": _rel_w,
            "recommended_corr_threshold": rec_thr_val,
            "corr_gate_trusted": _corr_gate_trusted,
            "corr_fallback_applied": _corr_fallback_applied,
            "estimator_kind": _est_kind,
        }
    except Exception:
        return {"ok": False, "pass_prob": 0.5, "corr_risk_prob": 0.0, "surrogate_active": False}
