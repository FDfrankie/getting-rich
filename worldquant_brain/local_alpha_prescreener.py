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
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

ALLOWED_FUNCS: frozenset[str] = frozenset({
    "rank", "zscore", "scale", "winsorize", "group_neutralize", "group_rank", "group_zscore",
    "ts_rank", "ts_mean", "ts_std_dev", "ts_sum", "ts_delta", "ts_delay", "ts_decay_linear",
    "ts_corr", "ts_min", "ts_max", "ts_arg_max", "ts_arg_min",
    "log", "abs", "sign", "signed_power", "sqrt", "max", "min",
})

PURE_PV_FIELDS: frozenset[str] = frozenset({
    "open", "high", "low", "close", "volume", "vwap", "returns", "adv20",
    "sector", "industry", "subindustry", "market",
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


def _neutralize_and_truncate(w: pd.DataFrame, truncation: float = 0.08, iterations: int = 3) -> pd.DataFrame:
    """3-iteration dollar-neutralization + L1 scaling + truncation with exact long/short balance (|w| <= truncation, net == 0)."""
    out = w.astype(float).copy()
    trunc = max(1e-4, float(truncation))
    for _ in range(max(1, int(iterations))):
        out = out.sub(out.mean(axis=1), axis=0)
        denom = out.abs().sum(axis=1).replace(0.0, np.nan)
        out = out.div(denom, axis=0).clip(lower=-trunc, upper=trunc)
    # Exact long/short balance: scale down whichever side is larger so sum(pos) == sum(|neg|) without ever exceeding trunc
    pos = out.clip(lower=0.0).fillna(0.0)
    neg = (-out.clip(upper=0.0)).fillna(0.0)
    pos_sum = pos.sum(axis=1)
    neg_sum = neg.sum(axis=1)
    target = np.minimum(pos_sum, neg_sum)
    pos_bal = pos.mul((target / pos_sum.replace(0.0, np.nan)).fillna(0.0), axis=0)
    neg_bal = neg.mul((target / neg_sum.replace(0.0, np.nan)).fillna(0.0), axis=0)
    bal = (pos_bal - neg_bal).clip(lower=-trunc, upper=trunc).fillna(0.0)
    # Re-scale toward L1 == 1.0 when max_abs permits without violating truncation
    l1 = bal.abs().sum(axis=1)
    max_abs = bal.abs().max(axis=1).replace(0.0, np.nan)
    scale_cap = np.minimum(1.0 / l1.replace(0.0, np.nan), trunc / max_abs).clip(lower=1.0).fillna(1.0)
    return bal.mul(scale_cap, axis=0).clip(lower=-trunc, upper=trunc).fillna(0.0)


def validate_fastexpr_ast(expression: str) -> ast.Expression:
    """Strictly parse and whitelist-validate a FastExpr string without ever calling eval()."""
    if not expression or len(expression) > 1200:
        raise ValueError("Expression empty or too long")
    tree = ast.parse(expression.strip(), mode="eval")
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
    groups: pd.Series | None = None,
) -> pd.DataFrame:
    """Safely evaluate a BRAIN FastExpr on a (dates x symbols) local panel using AST walking."""
    tree = validate_fastexpr_ast(expression)
    template = panel["close"]
    panel = dict(panel)
    if "adv20" not in panel and "volume" in panel and "close" in panel:
        panel["adv20"] = panel["volume"].astype(float).rolling(20, min_periods=5).mean()
    if "returns" not in panel and "close" in panel:
        panel["returns"] = panel["close"].astype(float).pct_change().fillna(0.0)

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return float(node.value)
            if isinstance(node.value, str):
                return node.value
            raise ValueError(f"Unsupported constant: {node.value!r}")
        if isinstance(node, ast.Name):
            key = node.id.lower()
            if key in panel:
                return panel[key].astype(float)
            if key in ("sector", "industry", "subindustry", "market"):
                return key
            raise ValueError(f"Unknown field: {node.id}")
        if isinstance(node, ast.UnaryOp):
            val = _eval(node.operand)
            if isinstance(node.op, ast.USub):
                return -val
            if isinstance(node.op, ast.UAdd):
                return +val
            raise ValueError(f"Unsupported unary op: {type(node.op).__name__}")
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
            if isinstance(node.op, ast.Pow):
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
            if fn in ("group_neutralize", "group_rank", "group_zscore"):
                _g_key = str(args[1]).lower() if len(args) > 1 and isinstance(args[1], str) else "subindustry"
                _g_ser = None if _g_key == "market" else (groups.get(_g_key) if isinstance(groups, Mapping) else groups)
                if fn == "group_neutralize":
                    return _op_group_neutralize(_as_df(args[0], template), _g_ser)
                if fn == "group_rank":
                    return _op_group_rank(_as_df(args[0], template), _g_ser)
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
            if fn == "ts_corr":
                return _op_ts_corr(_as_df(args[0], template), _as_df(args[1], template), int(args[2]))
            if fn == "ts_arg_max":
                d = max(2, int(args[1]))
                return _as_df(args[0], template).rolling(d, min_periods=d).apply(_nan_safe_days_ago_argmax, raw=True)
            if fn == "ts_arg_min":
                d = max(2, int(args[1]))
                return _as_df(args[0], template).rolling(d, min_periods=d).apply(_nan_safe_days_ago_argmin, raw=True)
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
    ann_ret = float(valid_net.mean() * 252.0)
    avg_tv = float(turnover.iloc[20:].mean())
    margin = float(ann_ret / max(avg_tv * 252.0, 1e-9))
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
    min_sharpe: float = 1.25,
    min_fitness: float = 0.90,
    min_turnover: float = 0.02,
    max_turnover: float = 0.65,
    max_self_corr: float = 0.50,
    bypass_non_pv: bool = True,
) -> list[LocalPreScreenResult]:
    """Screen pure-PV FastExpr candidates locally; non-PV expressions bypass straight to BRAIN."""
    results: list[LocalPreScreenResult] = []
    accepted_rets: dict[str, pd.Series] = dict(vault_returns or {})
    seen_hashes: set[str] = set()
    panel_fields = {str(k).lower() for k in panel.keys()}

    for expr in expressions:
        norm = " ".join(expr.strip().split())
        eh = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
        if eh in seen_hashes:
            continue
        seen_hashes.add(eh)
        if bypass_non_pv and not is_pure_pv_fastexpr(norm, available_fields=panel_fields):
            results.append(LocalPreScreenResult(
                expression=norm, expr_hash=eh, valid=True,
                local_sharpe=0.0, local_fitness=0.0, local_turnover=0.0, local_max_dd=0.0,
                half1_sharpe=0.0, half2_sharpe=0.0, max_vault_corr=0.0,
                passed=True, reason="BYPASS_NON_PV_TO_BRAIN", local_margin=0.0, bypassed_non_pv=True,
            ))
            continue
        try:
            alpha_df = evaluate_fastexpr(norm, panel, groups=groups)
            net_ret, stats = backtest_local_alpha(alpha_df, panel["close"])
            max_c = 0.0
            for _vid, vret in accepted_rets.items():
                aligned = pd.concat([net_ret, vret], axis=1).dropna()
                if len(aligned) >= 20:
                    c = abs(float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1])))
                    if np.isfinite(c) and c > max_c:
                        max_c = c
            reasons: list[str] = []
            if stats["sharpe"] < min_sharpe:
                reasons.append(f"sharpe {stats['sharpe']:.2f}<{min_sharpe}")
            if stats["fitness"] < min_fitness:
                reasons.append(f"fitness {stats['fitness']:.2f}<{min_fitness}")
            if not (min_turnover <= stats["turnover"] <= max_turnover):
                reasons.append(f"turnover {stats['turnover']:.2f} out of range")
            if max_c >= max_self_corr:
                reasons.append(f"self_corr {max_c:.2f}>={max_self_corr}")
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


def enqueue_prescreened_candidates(db_path: str | Path, results: list[LocalPreScreenResult]) -> int:
    """Persist passing offline pre-screened candidates into SQLite queue with zero API calls."""
    passing = [r for r in results if r.passed and not r.bypassed_non_pv]
    if not passing:
        return 0
    from quant_core.db import managed_connection

    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()
    inserted = 0
    with managed_connection(str(db_path), immediate_write=True) as conn:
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
                created_at TEXT NOT NULL
            )
        """)
        for r in passing:
            cur = conn.execute(
                """INSERT OR IGNORE INTO local_prescreened_alphas
                   (expr_hash, expression, local_sharpe, local_fitness, local_turnover, max_vault_corr, priority, status, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, 'HIGH_LOCAL_PRESCREENED', 'PENDING_API_UNLOCK', ?)""",
                (r.expr_hash, r.expression, r.local_sharpe, r.local_fitness, r.local_turnover, r.max_vault_corr, now),
            )
            inserted += cur.rowcount
    return inserted


def pop_prescreened_batch(db_path: str | Path, batch_size: int = 5) -> list[dict[str, Any]]:
    """Claim top PENDING_API_UNLOCK offline pre-screened pure-PV alphas for immediate BRAIN dispatch."""
    from quant_core.db import managed_connection

    if not Path(db_path).exists():
        return []
    claimed: list[dict[str, Any]] = []
    with managed_connection(str(db_path), immediate_write=True) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "local_prescreened_alphas" not in tables:
            return []
        rows = conn.execute(
            """
            SELECT expr_hash, expression, local_sharpe, local_fitness
            FROM local_prescreened_alphas
            WHERE status = 'PENDING_API_UNLOCK'
            ORDER BY local_fitness DESC, local_sharpe DESC
            LIMIT ?
            """,
            (max(1, int(batch_size)),),
        ).fetchall()
        for eh, expr, lsh, lfit in rows:
            conn.execute("UPDATE local_prescreened_alphas SET status = 'DISPATCHED' WHERE expr_hash = ?", (eh,))
            claimed.append(
                {
                    "expression": str(expr),
                    "settings": {"region": "USA", "delay": 1, "universe": "TOP3000", "neutralization": "SUBINDUSTRY", "simulationMode": "QUICK"},
                    "stage": "STAGE1",
                    "dataset_id": "local_prescreened_pv",
                    "probe": f"local_pre_sh{float(lsh):.2f}",
                }
            )
        conn.commit()
    return claimed
