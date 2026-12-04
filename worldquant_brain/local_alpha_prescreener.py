"""100% Offline Local WorldQuant BRAIN Alpha Pre-Screener (P89).

Runs zero-API-call local FastExpr AST evaluation, strict delay=1 dollar-neutral OOS scoring,
and pairwise self-correlation (< 0.50) screening against cached consultant_reserve Alphas so
the system continuously mines high-hit-rate Alphas even during BRAIN 429 standby lockouts.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import sqlite3
from dataclasses import asdict, dataclass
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
    d = max(1, int(d))
    w = np.arange(1, d + 1, dtype=float)
    w /= w.sum()
    return x.rolling(d, min_periods=max(1, d // 2)).apply(lambda a: float(np.dot(a, w[-len(a):]) / w[-len(a):].sum()), raw=True)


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


def validate_fastexpr_ast(expression: str) -> ast.Expression:
    """Strictly parse and whitelist-validate a FastExpr string without ever calling eval()."""
    if not expression or len(expression) > 1200:
        raise ValueError("Expression empty or too long")
    # Convert BRAIN ternary `cond ? a : b` is unsupported in Python AST; allow pure functional FastExpr
    tree = ast.parse(expression.strip(), mode="eval")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Lambda, ast.Attribute, ast.Subscript, ast.ListComp, ast.DictComp)):
            raise ValueError(f"Disallowed AST node: {type(node).__name__}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCS:
                fn_name = node.func.id if isinstance(node.func, ast.Name) else type(node.func).__name__
                raise ValueError(f"Disallowed function: {fn_name}")
    return tree


def evaluate_fastexpr(
    expression: str,
    panel: Mapping[str, pd.DataFrame],
    *,
    groups: pd.Series | None = None,
) -> pd.DataFrame:
    """Safely evaluate a BRAIN FastExpr on a (dates x symbols) local panel using AST walking."""
    tree = validate_fastexpr_ast(expression)
    template = panel["close"]

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return float(node.value)
            raise ValueError(f"Unsupported constant: {node.value!r}")
        if isinstance(node, ast.Name):
            key = node.id.lower()
            if key in panel:
                return panel[key].astype(float)
            if key in ("industry", "sector", "subindustry", "market"):
                return key
            raise ValueError(f"Unknown field: {node.id}")
        if isinstance(node, ast.UnaryOp):
            v = _eval(node.operand)
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return +v
            raise ValueError(f"Unsupported unary op: {type(node.op).__name__}")
        if isinstance(node, ast.BinOp):
            l = _eval(node.left)
            r = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return l + r
            if isinstance(node.op, ast.Sub):
                return l - r
            if isinstance(node.op, ast.Mult):
                return l * r
            if isinstance(node.op, ast.Div):
                if isinstance(r, pd.DataFrame):
                    return l / r.replace(0.0, np.nan)
                return l / (r if r != 0 else np.nan)
            if isinstance(node.op, ast.Pow):
                return l ** r
            raise ValueError(f"Unsupported binop: {type(node.op).__name__}")
        if isinstance(node, ast.Call):
            fn = node.func.id  # type: ignore[union-attr]
            args = [_eval(a) for a in node.args]
            if fn == "rank":
                return _op_rank(_as_df(args[0], template))
            if fn == "zscore":
                return _op_zscore(_as_df(args[0], template))
            if fn == "scale":
                return _op_scale(_as_df(args[0], template))
            if fn == "winsorize":
                return _op_winsorize(_as_df(args[0], template), float(args[1]) if len(args) > 1 else 4.0)
            if fn in ("group_neutralize", "group_rank", "group_zscore"):
                df0 = _as_df(args[0], template)
                gn = _op_group_neutralize(df0, groups)
                if fn == "group_rank":
                    return _op_rank(gn)
                if fn == "group_zscore":
                    return _op_zscore(gn)
                return gn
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
                return _as_df(args[0], template).rolling(d, min_periods=d).apply(lambda a: float(np.argmax(a)), raw=True)
            if fn == "ts_arg_min":
                d = max(2, int(args[1]))
                return _as_df(args[0], template).rolling(d, min_periods=d).apply(lambda a: float(np.argmin(a)), raw=True)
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
                p = float(args[1])
                return np.sign(df0) * (df0.abs() ** p)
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
    cost_bps: float = 10.0,
) -> tuple[pd.Series, dict[str, float]]:
    """Strict delay=1 dollar-neutral daily backtest matching BRAIN Consultant metrics."""
    w = alpha_df.copy()
    if decay > 1:
        w = _op_ts_decay_linear(w, decay)
    # Dollar-neutralize & scale to sum(|w|) == 1, truncate single-name weight
    w = w.sub(w.mean(axis=1), axis=0)
    denom = w.abs().sum(axis=1).replace(0.0, np.nan)
    w = w.div(denom, axis=0).clip(lower=-truncation, upper=truncation)
    denom2 = w.abs().sum(axis=1).replace(0.0, np.nan)
    w = w.div(denom2, axis=0).fillna(0.0)

    # STRICT delay=1: signal at T-1 earns return from T-1 to T
    w_lag = w.shift(1).fillna(0.0)
    rets = close_df.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    gross = (w_lag * rets).sum(axis=1)
    turnover = w_lag.diff().abs().sum(axis=1).fillna(0.0)
    net = gross - turnover * (float(cost_bps) / 10000.0)

    valid_net = net.iloc[20:]
    if len(valid_net) < 30 or float(valid_net.std()) < 1e-12:
        return valid_net, {"sharpe": 0.0, "fitness": 0.0, "turnover": 0.0, "max_dd": 0.0, "h1_sharpe": 0.0, "h2_sharpe": 0.0}

    sharpe = float((valid_net.mean() / (valid_net.std() + 1e-12)) * math.sqrt(252.0))
    ann_ret = float(valid_net.mean() * 252.0)
    avg_tv = float(turnover.iloc[20:].mean())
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
) -> list[LocalPreScreenResult]:
    """Screen a batch of FastExpr candidates locally with strict <0.50 self-correlation gating."""
    results: list[LocalPreScreenResult] = []
    accepted_rets: dict[str, pd.Series] = dict(vault_returns or {})
    seen_hashes: set[str] = set()

    for expr in expressions:
        norm = " ".join(expr.strip().split())
        eh = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
        if eh in seen_hashes:
            continue
        seen_hashes.add(eh)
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
            ))
        except Exception as exc:
            results.append(LocalPreScreenResult(
                expression=norm, expr_hash=eh, valid=False,
                local_sharpe=0.0, local_fitness=0.0, local_turnover=0.0, local_max_dd=0.0,
                half1_sharpe=0.0, half2_sharpe=0.0, max_vault_corr=0.0,
                passed=False, reason=f"ERROR: {type(exc).__name__}: {exc}",
            ))
    results.sort(key=lambda r: (r.passed, r.local_fitness, r.local_sharpe), reverse=True)
    return results


def enqueue_prescreened_candidates(db_path: str | Path, results: list[LocalPreScreenResult]) -> int:
    """Persist passing offline pre-screened candidates into SQLite queue with zero API calls."""
    passing = [r for r in results if r.passed]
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
