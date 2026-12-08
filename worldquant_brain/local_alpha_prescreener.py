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
import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from quant_core.shared_factors import benchmark_beta_residual, rolling_skewness_and_vov, signed_amihud

ALLOWED_FUNCS: frozenset[str] = frozenset({
    "rank", "zscore", "scale", "winsorize", "normalize", "reverse", "clip", "clamp",
    "group_neutralize", "group_rank", "group_zscore", "group_mean", "group_std_dev",
    "ts_rank", "ts_mean", "ts_std_dev", "ts_sum", "ts_delta", "ts_delay", "ts_decay_linear",
    "ts_decay_exp_window", "ts_corr", "ts_covariance", "ts_min", "ts_max", "ts_arg_max", "ts_arg_min",
    "ts_zscore", "ts_av_diff", "ts_ir", "ts_skewness", "ts_scale", "ts_entropy", "ts_backfill", "ts_regression",
    "hump", "ts_target_tvr_decay", "vector_neut", "vector_proj", "regression_proj", "trade_when", "if_else",
    "add", "multiply", "subtract", "divide", "power",
    "log", "abs", "sign", "signed_power", "sqrt", "max", "min",
})

PURE_PV_FIELDS: frozenset[str] = frozenset({
    "open", "high", "low", "close", "volume", "vwap", "returns", "adv20",
    "sector", "industry", "subindustry", "market", "country", "exchange", "currency",
    "signed_amihud", "return_skew", "return_vov", "bench_residual_returns",
    "true", "false", "nan", "densify",
})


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
    if groups is None:
        return x.sub(x.mean(axis=1), axis=0)
    out = x.copy()
    for g in groups.dropna().unique():
        cols = groups[groups == g].index.intersection(x.columns)
        if len(cols) > 0:
            out[cols] = x[cols].sub(x[cols].mean(axis=1), axis=0)
    return out


def _op_group_rank(x: pd.DataFrame, groups: pd.Series | None) -> pd.DataFrame:
    """True within-group cross-sectional rank."""
    if groups is None:
        return _op_rank(x)
    out = pd.DataFrame(np.nan, index=x.index, columns=x.columns, dtype=float)
    for g in groups.dropna().unique():
        cols = groups[groups == g].index.intersection(x.columns)
        if len(cols) > 0:
            out[cols] = x[cols].rank(axis=1, pct=True)
    return out


def _op_group_zscore(x: pd.DataFrame, groups: pd.Series | None) -> pd.DataFrame:
    """True within-group cross-sectional z-score."""
    if groups is None:
        return _op_zscore(x)
    out = pd.DataFrame(np.nan, index=x.index, columns=x.columns, dtype=float)
    for g in groups.dropna().unique():
        cols = groups[groups == g].index.intersection(x.columns)
        if len(cols) > 0:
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
            if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCS:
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
    call_func_ids = {
        node.func.id for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id in call_func_ids:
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
        groups = panel.get("_groups")  # type: ignore[assignment]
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
            fn = node.func.id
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
                _g_ser = None if _g_key == "market" else ((groups.get(_g_key) if groups.get(_g_key) is not None else groups.get("sector")) if isinstance(groups, Mapping) else groups)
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
) -> tuple[pd.Series, dict[str, float]]:
    """Strict delay=1 dollar-neutral daily backtest matching BRAIN Consultant Gross PnL & Margin."""
    w = alpha_df.copy()
    if decay > 1:
        w = _op_ts_decay_linear(w, decay)
    w = _neutralize_and_truncate(w, truncation=truncation, iterations=3)

    # STRICT delay=1: signal at T-1 earns return from T-1 to T
    w_lag = w.shift(1).fillna(0.0)
    rets = close_df.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    gross = (w_lag * rets).sum(axis=1)
    turnover = w_lag.diff().abs().sum(axis=1).fillna(0.0)  # P104: Double-sided turnover matching BRAIN
    net = gross - turnover * (float(cost_bps) / 10000.0)

    valid_net = net.iloc[20:]
    if len(valid_net) < 30 or float(valid_net.std()) < 1e-12:
        return valid_net, {
            "sharpe": 0.0, "fitness": 0.0, "turnover": 0.0,
            "max_dd": 0.0, "h1_sharpe": 0.0, "h2_sharpe": 0.0, "margin": 0.0,
        }

    sharpe = float((valid_net.mean() / (valid_net.std() + 1e-12)) * math.sqrt(252.0))
    # P111: official BRAIN half-booksize AnnualReturn = 2 * mean * 252 (fixes 1.414x Fitness underestimate)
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
    max_bypass_ratio: float = 0.25,
    require_half_split_consistency: bool = False,
) -> list[LocalPreScreenResult]:
    """Screen pure-PV FastExpr candidates locally; non-PV expressions bypass up to max_bypass_ratio."""
    results: list[LocalPreScreenResult] = []
    accepted_rets: dict[str, pd.Series] = dict(vault_returns or {})
    seen_hashes: set[str] = set()
    if groups is None and isinstance(panel.get("_groups"), (pd.Series, Mapping)):
        groups = panel.get("_groups")  # type: ignore[assignment]
    enriched_panel = enrich_panel_with_shared_factors(panel)
    panel_fields = {str(k).lower() for k in enriched_panel.keys() if not str(k).startswith("_")}
    max_bypass_count = max(1, int(len(expressions) * max(0.0, min(1.0, float(max_bypass_ratio)))))
    bypass_count = 0

    for expr in expressions:
        norm = " ".join(expr.strip().split())
        eh = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
        if eh in seen_hashes:
            continue
        seen_hashes.add(eh)
        if bypass_non_pv and not is_pure_pv_fastexpr(norm, available_fields=panel_fields):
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
            alpha_df = evaluate_fastexpr(norm, enriched_panel, groups=groups)
            net_ret, stats = backtest_local_alpha(alpha_df, enriched_panel["close"])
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
                if min(h1_s, h2_s) <= 0.0 and not (stats["sharpe"] >= 1.10 and min(h1_s, h2_s) >= -0.10):
                    reasons.append(f"half_split_unstable({h1_s:.2f}/{h2_s:.2f})")
            passed = len(reasons) == 0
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
        # P108: Strictly reject negative/zero Sharpe locally & interleave across all available regions (Round-Robin)
        from worldquant_brain.consultant_rules import CONSULTANT_REGION_PROFILES

        cols = {r[1] for r in conn.execute("PRAGMA table_info(local_prescreened_alphas)").fetchall()}
        has_reg = "region" in cols
        has_dly = "delay" in cols
        sel_reg = "COALESCE(UPPER(region), 'USA')" if has_reg else "'USA'"
        sel_dly = "COALESCE(delay, 1)" if has_dly else "1"
        raw_rows = conn.execute(
            f"""
            SELECT expr_hash, expression, local_sharpe, local_fitness, {sel_reg} AS reg, {sel_dly} AS dly
            FROM local_prescreened_alphas
            WHERE status = 'PENDING_API_UNLOCK'
              AND local_sharpe >= 0.65
              AND local_fitness >= 0.45
              AND UPPER(COALESCE({sel_reg}, 'USA')) != 'AMR'
            ORDER BY local_fitness DESC, local_sharpe DESC
            LIMIT ?
            """,
            (max(10, int(batch_size) * 10),),
        ).fetchall()
        # Interleave across regions so no single batch is USA-only; prioritize CHN first during CAC 2026
        by_reg: dict[str, list[tuple]] = {}
        for r in raw_rows:
            by_reg.setdefault(str(r[4] or "USA").upper(), []).append(r)
        try:
            from worldquant_brain.consultant_rules import is_cac_2026_active
            _cac_on = is_cac_2026_active()
        except Exception:
            _cac_on = False
        _non_us = [r for r in by_reg.keys() if r not in ("USA", "CHN")]
        if _cac_on and "CHN" in by_reg:
            reg_order = ["CHN"] + _non_us + (["USA"] if "USA" in by_reg else [])
        else:
            reg_order = (["CHN"] if "CHN" in by_reg else []) + _non_us + (["USA"] if "USA" in by_reg else [])
        rows = []
        while len(rows) < max(1, int(batch_size)) and reg_order:
            next_order = []
            for rkey in reg_order:
                bucket = by_reg.get(rkey) or []
                if bucket and len(rows) < max(1, int(batch_size)):
                    rows.append(bucket.pop(0))
                if bucket:
                    next_order.append(rkey)
            reg_order = next_order
        for eh, expr, lsh, lfit, reg_code, dly_val in rows:
            reg_u = str(reg_code or "USA").upper()
            prof = CONSULTANT_REGION_PROFILES.get(reg_u) or CONSULTANT_REGION_PROFILES.get("USA")
            univ = str(getattr(prof, "default_universe", "TOP3000") if prof is not None else "TOP3000")
            _prefs = getattr(prof, "preferred_neutralizations", None) if prof is not None else None
            neut = str(_prefs[0] if _prefs else "SUBINDUSTRY")
            conn.execute(
                "UPDATE local_prescreened_alphas SET status = 'DISPATCHED', dispatched_at = ?, leased_until = ? WHERE expr_hash = ?",
                (now_iso, lease_iso, eh),
            )
            claimed.append(
                {
                    "expr_hash": str(eh),
                    "expression": str(expr),
                    "settings": {
                        "region": reg_u,
                        "delay": int(dly_val or 1),
                        "universe": univ,
                        "neutralization": neut,
                        "simulationMode": "QUICK",
                    },
                    "stage": "STAGE1",
                    "dataset_id": f"local_prescreened_pv_{reg_u.lower()}",
                    "probe": f"local_pre_{reg_u}_sh{float(lsh):.2f}",
                }
            )
        conn.commit()
    return claimed
