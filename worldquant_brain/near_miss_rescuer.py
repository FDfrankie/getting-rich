"""P109 Near-Miss Auto-Rescue Escalator & Offline Cooldown 10-Region Prescreen Engine."""
from __future__ import annotations

import hashlib
import logging
import math
import re
import sqlite3
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from quant_core.db import managed_connection

_logger = logging.getLogger(__name__)

P109_GOLD_IDLE_OPERATORS: tuple[str, ...] = (
    "vec_count",
    "vec_max",
    "vec_min",
    "vec_range",
    "vec_stddev",
    "inst_pnl",
    "equal",
    "not_equal",
    "greater",
    "greater_equal",
    "less",
    "less_equal",
)

P109_CROSS_REGION_DATASETS: tuple[str, ...] = (
    "analyst14",
    "analyst37",
    "analyst69",
    "fundamental65",
    "fundamental94",
    "insider",
    "macro38",
    "model25",
    "model26",
    "model77",
    "model109",
    "other",
    "other176",
    "other401",
    "other423",
    "other463",
    "pv1",
    "risk62",
    "risk69",
    "risk72",
)

P109_GOLD_OPERATOR_TEMPLATES: tuple[str, ...] = (
    "group_rank(ts_zscore(vec_stddev({vec_f}), 60), subindustry)",
    "group_rank(ts_rank(vec_max({vec_f}) - vec_min({vec_f}), 120), subindustry)",
    "rank(vec_range({vec_f}) / (abs(vec_avg({vec_f})) + 0.001))",
    "ts_decay_linear(rank(vec_count({vec_f}) * ts_delta(close, 5)), 6)",
    "trade_when(greater(ts_mean(inst_pnl({sig}), 20), 0), {sig}, -1)",
    "trade_when(greater_equal(ts_rank(ts_std_dev(returns, 20), 63), 0.5), ts_decay_linear({sig}, 6), -1)",
    "trade_when(less(abs(ts_zscore(volume, 20)), 2.5), hump({sig}, hump=0.01), -1)",
)


_P429_PROD_CORR_RESCUE_AND_ELITE_PRIORITY = True


def _norm_skel(expr: str) -> str:
    return re.sub(r"\b\d+(?:\.\d+)?\b", "N", re.sub(r"\s+", "", str(expr or "")))


def _safe_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool):
        return float(default)
    try:
        out = float(default if val is None else val)
        return out if math.isfinite(out) else float(default)
    except (TypeError, ValueError):
        return float(default)


_P611_RESCUER_SEMICOLON_AND_DOUBLE_WINSOR_HYGIENE = True


def _split_last_semicolon_stmt(expr: str) -> tuple[str, str]:
    s = str(expr or "").strip()
    if ";" not in s:
        return "", s
    depth = 0
    in_sq = False
    in_dq = False
    last_semi = -1
    for idx, ch in enumerate(s):
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif not in_sq and not in_dq:
            if ch == "(":
                depth += 1
            elif ch == ")" and depth > 0:
                depth -= 1
            elif ch == ";" and depth == 0:
                last_semi = idx
    if last_semi < 0:
        return "", s
    prefix = s[:last_semi].strip()
    tail = s[last_semi + 1 :].strip()
    if not tail:
        return "", s
    return prefix, tail


def _wrap_last_stmt(expr: str, fn: Callable[[str], str]) -> str:
    prefix, tail = _split_last_semicolon_stmt(expr)
    wrapped = fn(tail)
    return f"{prefix}; {wrapped}" if prefix else wrapped


def _strip_outer_neg_parens(expr: str) -> str:
    prefix, tail = _split_last_semicolon_stmt(expr)
    if tail.startswith("-(") and tail.endswith(")"):
        depth = 0
        for idx, ch in enumerate(tail[1:], start=1):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    if idx == len(tail) - 1:
                        inner = tail[2:-1].strip()
                        return f"{prefix}; {inner}" if prefix else inner
                    break
    if tail.startswith("-") and not tail.startswith("-("):
        inner = tail[1:].strip()
        return f"{prefix}; {inner}" if prefix else inner
    neg_tail = f"-({tail})"
    return f"{prefix}; {neg_tail}" if prefix else neg_tail


def _pick_distinct_2x_neut(preferred: str, current_neut: str, reg_u: str) -> str:
    from worldquant_brain.consultant_rules import get_region_profile

    cur_u = str(current_neut or "").strip().upper()
    pref_u = str(preferred or "").strip().upper()
    prof = get_region_profile(reg_u)
    unsupported = {str(u).strip().upper() for u in (prof.unsupported_neutralizations or ())}
    if pref_u and pref_u != cur_u and pref_u not in unsupported:
        return pref_u
    base_pool = (
        ("STATISTICAL", "SLOW_AND_FAST", "CROWDING", "FAST", "REVERSION_AND_MOMENTUM")
        if reg_u in {"USA", "GBR", "EUR", "JPN", "KOR", "TWN"}
        else ("CROWDING", "FAST", "REVERSION_AND_MOMENTUM", "STATISTICAL", "SLOW_AND_FAST")
    )
    reg_pref = tuple(str(n).strip().upper() for n in (prof.preferred_neutralizations or ()))
    for cand in (*base_pool, *reg_pref, "SUBINDUSTRY", "INDUSTRY", "SECTOR", "MARKET"):
        if cand and cand != cur_u and cand not in unsupported:
            return cand
    if pref_u and pref_u not in unsupported:
        return pref_u
    return "MARKET"


def build_near_miss_rescue_mutations(
    expression: str,
    *,
    sharpe: float = 0.0,
    fitness: float = 0.0,
    turnover: float = 0.20,
    fail_reason: str = "",
    region: str = "USA",
    current_neutralization: str = "",
) -> list[dict[str, Any]]:
    """Generate targeted BRAIN playbook rescue mutations for NEAR_MISS, FAILED_CHECKS/CORR, high-TO PENDING, and strong-negative sign-flip gems."""
    expr = str(expression or "").strip()
    sh_val = _safe_float(sharpe, 0.0)
    fit_val = _safe_float(fitness, 0.0)
    tvr_val = _safe_float(turnover, 0.0)
    reg_u = str(region or "USA").strip().upper() or "USA"
    cur_neut_u = str(current_neutralization or "").strip().upper()
    if not expr:
        return []
    out: list[dict[str, Any]] = []
    if sh_val < 0.0:
        min_neg_mag = 1.65 if reg_u in {"KOR", "TWN"} else 1.35
        if abs(sh_val) < min_neg_mag or fit_val > -0.75:
            return []
        neg_expr = _strip_outer_neg_parens(expr)
        out.append({"strategy": "neg_sign_flip", "expression": neg_expr})
        if reg_u == "CHN":
            out.append({"strategy": "chn_robust_sign_flip", "expression": _wrap_last_stmt(neg_expr, lambda t: f"trade_when(and(less(abs(returns), 0.095), greater(volume, 0)), {t}, -1)")})
        if "ts_decay_linear(" not in neg_expr:
            out.append({"strategy": "neg_flip_decay6", "expression": _wrap_last_stmt(neg_expr, lambda t: f"ts_decay_linear(({t}), 6)")})
        return out
    reason_u = str(fail_reason or "").upper()
    is_check_fail = any(k in reason_u for k in ("CHECK", "CONCENTRAT", "SUB_UNIVERSE", "LADDER", "2Y_SHARPE", "ROBUST"))
    is_corr_fail = "CORR" in reason_u
    is_high_to_pending = "HIGH_TO" in reason_u or (sh_val >= 1.60 and tvr_val > 0.30)

    from worldquant_brain.fastexpr_linter import contains_turnover_wrapper as _contains_tvr_wrap
    _has_tvr_wrap = _contains_tvr_wrap(expr)
    _expr_prefix, _expr_tail = _split_last_semicolon_stmt(expr)
    _tail_l = _expr_tail.lower()
    if tvr_val > 0.22 or "TURNOVER" in reason_u or "FITNESS" in reason_u or is_high_to_pending:
        _has_decay_lin = "ts_decay_linear(" in expr.lower()
        if (not _has_decay_lin) and (not _has_tvr_wrap):
            out.append({"strategy": "tvr_decay6", "expression": _wrap_last_stmt(expr, lambda t: f"ts_decay_linear(({t}), 6)")})
        if tvr_val > 0.30:
            if (not _has_decay_lin) and (not _has_tvr_wrap):
                out.append({"strategy": "tvr_decay8_trunc05", "expression": _wrap_last_stmt(expr, lambda t: f"ts_decay_linear(({t}), 8)"), "decay": 8, "truncation": 0.05})
                if sh_val >= 1.58:
                    out.append({"strategy": "tvr_decay10_trunc04", "expression": _wrap_last_stmt(expr, lambda t: f"ts_decay_linear(({t}), 10)"), "decay": 10, "truncation": 0.04})
            elif not _has_tvr_wrap:
                out.append({"strategy": "tvr_decay8_trunc05", "expression": _wrap_last_stmt(expr, lambda t: f"hump(({t}), hump=0.015)"), "decay": 8, "truncation": 0.05})
        if not _has_tvr_wrap:
            out.append({"strategy": "tvr_hump01", "expression": _wrap_last_stmt(expr, lambda t: f"hump(({t}), hump=0.01)")})
            out.append({"strategy": "tvr_target15", "expression": _wrap_last_stmt(expr, lambda t: f"ts_target_tvr_decay(({t}), lambda_min=0, lambda_max=1, target_tvr=0.15)")})
        if tvr_val >= 0.85 and "ts_decay_linear(" not in expr.lower() and not _has_tvr_wrap:
            out.append(
                {
                    "strategy": "tvr_spike_rank_decay12",
                    "expression": _wrap_last_stmt(expr, lambda t: f"hump(ts_decay_linear(rank(({t})), 12), hump=0.004)"),
                    "neutralization": "SUBINDUSTRY",
                    "decay": 12,
                    "truncation": 0.03,
                }
            )

    if is_check_fail:
        _alt_pref = "STATISTICAL" if reg_u in {"USA", "GBR"} else ("CROWDING" if reg_u in {"ASI", "GLB"} else "SECTOR")
        alt_neut = _pick_distinct_2x_neut(_alt_pref, cur_neut_u, reg_u)
        out.append({"strategy": "check_neut_sector_trunc04", "expression": expr, "neutralization": "SECTOR", "truncation": 0.04})
        if "winsorize(" not in expr.lower():
            out.append({"strategy": "check_winsorize_trunc04", "expression": _wrap_last_stmt(expr, lambda t: f"winsorize(({t}), std=3)"), "neutralization": alt_neut, "truncation": 0.04})
        else:
            out.append({"strategy": "check_trunc03_altneut", "expression": expr, "neutralization": alt_neut, "truncation": 0.03})
        if "CONCENTRAT" in reason_u and "tail(" not in expr.lower():
            from worldquant_brain.shared_constants import is_tail_unlocked

            _has_vneut = "vector_neut(" in expr.lower()
            _tail_inner = _expr_tail if _has_vneut else f"winsorize(rank({_expr_tail}), std=2.5)"
            if reg_u == "USA" and is_tail_unlocked():
                _tail_expr = f"tail({_tail_inner}, lower=-0.02, upper=0.02, newval=0)"
                out.append(
                    {
                        "strategy": "check_tail_trunc025",
                        "expression": f"{_expr_prefix}; {_tail_expr}" if _expr_prefix else _tail_expr,
                        "neutralization": "SECTOR",
                        "truncation": 0.025,
                    }
                )
            else:
                _cw_tail = f"winsorize(zscore({_expr_tail}), std=2.5)" if _has_vneut else _tail_inner
                out.append(
                    {
                        "strategy": "check_winsor_trunc025",
                        "expression": f"{_expr_prefix}; {_cw_tail}" if _expr_prefix else _cw_tail,
                        "neutralization": "SECTOR",
                        "truncation": 0.025,
                    }
                )
        if any(k in reason_u for k in ("LADDER", "2Y_SHARPE", "ROBUST", "SUB_UNIVERSE")):
            if "ts_decay_linear(" not in expr.lower() and not _has_tvr_wrap:
                out.append({"strategy": "check_ladder_decay8", "expression": _wrap_last_stmt(expr, lambda t: f"ts_decay_linear(({t}), 8)"), "neutralization": "INDUSTRY", "decay": 8})
            if "ROBUST" in reason_u or "SUB_UNIVERSE" in reason_u:
                _rob_pref = "SUBINDUSTRY" if reg_u in {"USA", "GBR", "JPN", "IND"} else "CROWDING"
                _rob_neut = _pick_distinct_2x_neut(_rob_pref, cur_neut_u, reg_u)
                _rob_inner = _expr_tail if "vector_neut(" in expr.lower() else f"winsorize(rank(({_expr_tail})), std=3.0)"
                _rob_full = f"group_neutralize({_rob_inner}, industry)"
                out.append(
                    {
                        "strategy": "check_robust_winsor_rank",
                        "expression": f"{_expr_prefix}; {_rob_full}" if _expr_prefix else _rob_full,
                        "neutralization": _rob_neut,
                        "decay": 8,
                        "truncation": 0.04,
                    }
                )
            if "quantile(" not in expr.lower():
                _q_inner = _expr_tail if "vector_neut(" in expr.lower() else f"winsorize(rank({_expr_tail}), std=3.0)"
                _q_full = f"quantile({_q_inner}, driver=gaussian, sigma=1.0)"
                out.append({"strategy": "check_subuniv_gauss", "expression": f"{_expr_prefix}; {_q_full}" if _expr_prefix else _q_full, "neutralization": alt_neut, "truncation": 0.04})

    if "trade_when(" not in expr and not is_high_to_pending and not (is_corr_fail and sh_val >= 1.58):
        out.append(
            {
                "strategy": "vol_regime_gate",
                "expression": _wrap_last_stmt(expr, lambda t: f"trade_when(greater(ts_rank(ts_std_dev(returns, 20), 63), 0.5), ({t}), -1)"),
            }
        )

    if "OLD_SIMULATION" in reason_u:
        if is_corr_fail:
            old_pref = "STATISTICAL" if reg_u in {"USA", "GBR", "EUR", "JPN"} else "CROWDING"
            old_neut = _pick_distinct_2x_neut(old_pref, cur_neut_u, reg_u)
            old_core = (
                _expr_tail
                if "vector_neut(" in expr.lower()
                else f"winsorize(zscore(vector_neut(winsorize(rank(({_expr_tail})), std=3.0), rank(returns))), std=3.0)"
            )
            old_tail = f"ts_decay_linear(({old_core}), 6)" if ("ts_decay_linear(" not in old_core.lower() and not _has_tvr_wrap) else old_core
            out.append(
                {
                    "strategy": "old_sim_fresh_decorr_resim",
                    "expression": f"{_expr_prefix}; {old_tail}" if _expr_prefix else old_tail,
                    "neutralization": old_neut,
                    "decay": 6,
                    "truncation": 0.04,
                }
            )
        else:
            out.append({"strategy": "old_sim_fresh_resim", "expression": expr})

    if "CLUSTER" in reason_u:
        cl_pref = "STATISTICAL" if reg_u in {"USA", "GBR", "EUR", "JPN"} else "CROWDING"
        cl_neut = _pick_distinct_2x_neut(cl_pref, cur_neut_u, reg_u)
        cl_core = (
            _expr_tail
            if "vector_neut(" in expr.lower()
            else f"winsorize(zscore(vector_neut(winsorize(rank(({_expr_tail})), std=3.0), rank(ts_sum(returns, 20)))), std=3.0)"
        )
        cl_tail = f"ts_decay_linear(({cl_core}), 8)" if ("ts_decay_linear(" not in cl_core.lower() and not _has_tvr_wrap) else cl_core
        out.append(
            {
                "strategy": "corr_cluster_stat_decay8",
                "expression": f"{_expr_prefix}; {cl_tail}" if _expr_prefix else cl_tail,
                "neutralization": cl_neut,
                "decay": 8,
                "truncation": 0.04,
            }
        )

    if is_corr_fail:
        corr_pref = "STATISTICAL" if reg_u in {"USA", "GBR", "EUR", "JPN"} else "CROWDING"
        corr_neut = _pick_distinct_2x_neut(corr_pref, cur_neut_u, reg_u)
        out.append({"strategy": "corr_neut_ortho", "expression": expr, "neutralization": corr_neut})
        if reg_u in {"USA", "EUR", "GBR", "JPN", "KOR", "TWN"}:
            rt_pref = "SLOW_AND_FAST"
        elif reg_u == "GLB":
            rt_pref = "FAST"
        elif reg_u in {"ASI", "IND", "CHN"}:
            rt_pref = "REVERSION_AND_MOMENTUM"
        else:
            rt_pref = ""
        if rt_pref:
            rt_neut = _pick_distinct_2x_neut(rt_pref, cur_neut_u, reg_u)
            if rt_neut != corr_neut:
                out.append({"strategy": "corr_neut_risk_theme", "expression": expr, "neutralization": rt_neut})
        from worldquant_brain.shared_constants import get_orthogonal_operator

        _orth_op = get_orthogonal_operator()
        if f"{_orth_op}(" not in expr and "regression_neut(" not in expr:
            out.append(
                {
                    "strategy": "corr_regneut_adv20",
                    "expression": _wrap_last_stmt(expr, lambda t: f"group_neutralize({_orth_op}(winsorize(rank({t}), std=3.0), rank(log(adv20 + 1.0))), industry)"),
                    "neutralization": corr_neut,
                    "truncation": 0.04,
                }
            )
        if "vector_neut(" not in expr:
            out.append(
                {
                    "strategy": "corr_vneut_cap",
                    "expression": _wrap_last_stmt(expr, lambda t: f"group_neutralize(vector_neut(winsorize(rank({t}), std=3.5), rank(log(cap + 1.0))), subindustry)"),
                }
            )
        if "ts_regression(" not in expr:
            out.append({"strategy": "corr_tsreg_returns", "expression": _wrap_last_stmt(expr, lambda t: f"winsorize(zscore(ts_regression(({t}), returns, 120, rettype=0)), std=3.0)")})
            if (not _has_tvr_wrap) and "ts_decay_linear(" not in expr.lower():
                out.append(
                    {
                        "strategy": "corr_tsreg_5d_decay6",
                        "expression": _wrap_last_stmt(expr, lambda t: f"winsorize(rank(ts_decay_linear(ts_regression(({t}), ts_mean(returns, 5), 60, rettype=0), 6)), std=3.0)"),
                        "neutralization": corr_neut,
                        "decay": 6,
                        "truncation": 0.04,
                    }
                )
        if "vector_neut(vector_neut(" not in expr:
            _dbl_pref = "REVERSION_AND_MOMENTUM" if corr_neut == "CROWDING" else corr_neut
            _dbl_neut = _pick_distinct_2x_neut(_dbl_pref, cur_neut_u, reg_u)
            _dbl_core = f"group_neutralize(vector_neut(vector_neut(winsorize(rank({_expr_tail}), std=3.0), rank(ts_mean(returns, 20))), rank(ts_std_dev(returns, 20))), subindustry)"
            _dbl_tail = _dbl_core if _has_tvr_wrap else f"hump({_dbl_core}, hump=0.008)"
            out.append(
                {
                    "strategy": "corr_double_vneut_mom_vol",
                    "expression": f"{_expr_prefix}; {_dbl_tail}" if _expr_prefix else _dbl_tail,
                    "neutralization": _dbl_neut,
                    "truncation": 0.05,
                }
            )
    if "CONCENTRATED_WEIGHT" in reason_u:
        cw_tail = (
            f"winsorize(rank(({_expr_tail})), std=3.0)"
            if _tail_l.startswith("group_neutralize(")
            else f"group_neutralize(winsorize(rank(({_expr_tail})), std=3.0), subindustry)"
        )
        out.append(
            {
                "strategy": "conc_weight_rank_trunc03",
                "expression": f"{_expr_prefix}; {cw_tail}" if _expr_prefix else cw_tail,
                "truncation": 0.03,
                "decay": 6,
            }
        )

    if "LOW_DURATION" in reason_u:
        _skip_ld_wrap = _tail_l.startswith("ts_decay_linear(") or _has_tvr_wrap
        ld_tail = (
            f"winsorize(rank(({_expr_tail})), std=3.0)"
            if _skip_ld_wrap
            else f"ts_decay_linear(winsorize(rank(({_expr_tail})), std=3.0), 12)"
        )
        out.append(
            {
                "strategy": "low_duration_decay12",
                "expression": f"{_expr_prefix}; {ld_tail}" if _expr_prefix else ld_tail,
                "decay": 12 if _skip_ld_wrap else 10,
                "truncation": 0.04,
            }
        )

    if ("IS_LADDER_SHARPE" in reason_u) or ("LOW_2Y_SHARPE" in reason_u):
        if _tail_l.startswith("ts_decay_linear(") or _has_tvr_wrap:
            ladder_tail = f"winsorize(rank(({_expr_tail})), std=3.0)"
        else:
            ladder_tail = f"winsorize(rank(ts_decay_linear(({_expr_tail}), 10)), std=3.0)"
        out.append(
            {
                "strategy": "is_ladder_stabilize_decay10",
                "expression": f"{_expr_prefix}; {ladder_tail}" if _expr_prefix else ladder_tail,
                "decay": 8,
                "truncation": 0.04,
            }
        )

    if (is_corr_fail or sh_val >= 1.45) and "vector_neut(" not in expr.lower():
        _cb_target = "rank(ts_mean(returns, 20))" if "rank(returns)" in expr.lower() else "rank(returns)"
        _cb_item: dict[str, Any] = {
            "strategy": "corr_breaker_vneut",
            "expression": _wrap_last_stmt(expr, lambda t: f"winsorize(zscore(vector_neut(winsorize(rank(({t})), std=3.0), {_cb_target})), std=3.0)"),
            "truncation": 0.04,
        }
        if is_corr_fail:
            _cb_pref = "STATISTICAL" if reg_u in {"USA", "GBR", "EUR", "JPN"} else "CROWDING"
            _cb_item["neutralization"] = _pick_distinct_2x_neut(_cb_pref, cur_neut_u, reg_u)
        out.append(_cb_item)

    return out


def build_rescue_mutations(
    expression: str,
    *,
    sharpe: float = 0.0,
    fitness: float = 0.0,
    turnover: float = 0.20,
    fail_reason: str = "",
    reason: str = "",
    region: str = "USA",
    current_neutralization: str = "",
) -> list[dict[str, Any]]:
    return build_near_miss_rescue_mutations(
        expression,
        sharpe=sharpe,
        fitness=fitness,
        turnover=turnover,
        fail_reason=fail_reason or reason,
        region=region,
        current_neutralization=current_neutralization,
    )


build_rescue_variants = build_rescue_mutations


def _extract_region_and_settings(settings_json: str | None, fallback_region: str = "USA") -> tuple[str, dict[str, Any]]:
    import json as _json

    try:
        parsed = _json.loads(settings_json or "{}") if settings_json else {}
    except Exception:
        parsed = {}
    if not isinstance(parsed, dict):
        parsed = {}
    reg = str(parsed.get("region") or fallback_region or "USA").strip().upper() or "USA"
    return reg, parsed


def load_near_miss_rescue_batch(
    db_path: str | Path,
    *,
    limit: int = 20,
    min_sharpe: float = 1.20,
    min_fitness: float = 0.75,
    homogeneous_region: bool = False,
    max_surrogate_corr_risk: float = 0.88,
    surrogate_model_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Load measured optimization candidates (FAILED_CHECKS, FAILED_CORR, high-TO PENDING, NEAR_MISS, strong negatives) and return deduplicated FULL rescue jobs."""
    from datetime import datetime, timezone

    db_p = Path(db_path)
    if not db_p.exists():
        return []
    jobs: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    try:
        conn = sqlite3.connect(str(db_p), timeout=5.0)
        conn.execute("PRAGMA busy_timeout=5000")
    except Exception as exc:
        _logger.debug("load_near_miss_rescue_batch open failed: %s", exc)
        return []
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS near_miss_rescue_history "
                "(rescue_hash TEXT PRIMARY KEY, expression TEXT NOT NULL, region TEXT NOT NULL, created_at TEXT NOT NULL)"
            )
            tried_history = {
                str(r[0]) for r in conn.execute("SELECT rescue_hash FROM near_miss_rescue_history").fetchall() if r[0]
            }
        except Exception:
            tried_history = set()
        src_rows: list[tuple[str, float, float, float, str, str, dict[str, Any]]] = []
        row_cap = max(10, int(limit) * 3)

        if "brain_candidate_pool" in tables:
            pool_cols = {r[1] for r in conn.execute("PRAGMA table_info(brain_candidate_pool)").fetchall()}
            if {"expression", "sharpe", "fitness", "turnover", "status"}.issubset(pool_cols):
                has_ref = "funnel_reference_db" in tables
                has_qa = "qualified_alpha_archive" in tables
                settings_subq = "NULL"
                if has_qa and has_ref:
                    settings_subq = (
                        "COALESCE((SELECT q.settings_json FROM qualified_alpha_archive q WHERE q.alpha_id = p.alpha_id LIMIT 1), "
                        "(SELECT f.settings_json FROM funnel_reference_db f WHERE f.expression = p.expression AND f.settings_json IS NOT NULL LIMIT 1))"
                    )
                elif has_ref:
                    settings_subq = "(SELECT f.settings_json FROM funnel_reference_db f WHERE f.expression = p.expression AND f.settings_json IS NOT NULL LIMIT 1)"
                elif has_qa:
                    settings_subq = "(SELECT q.settings_json FROM qualified_alpha_archive q WHERE q.alpha_id = p.alpha_id LIMIT 1)"
                reg_subq = "'USA'"
                if "alphas" in tables:
                    reg_subq = "COALESCE((SELECT UPPER(a.region) FROM alphas a WHERE a.alpha_id = p.alpha_id OR a.expression = p.expression LIMIT 1), 'USA')"
                st_sel = "UPPER(COALESCE(p.status, ''))"
                chk_sel = "COALESCE(p.is_check_status, '')" if "is_check_status" in pool_cols else "''"
                detail_parts: list[str] = []
                if has_ref:
                    ref_cols_p = {r[1] for r in conn.execute("PRAGMA table_info(funnel_reference_db)").fetchall()}
                    if "reason" in ref_cols_p:
                        detail_parts.append(
                            "(SELECT f.reason FROM funnel_reference_db f WHERE f.expression = p.expression AND COALESCE(f.reason, '') != '' ORDER BY f.rowid DESC LIMIT 1)"
                        )
                if "alphas" in tables:
                    alpha_cols_p = {r[1] for r in conn.execute("PRAGMA table_info(alphas)").fetchall()}
                    if "rejection_reason" in alpha_cols_p:
                        detail_parts.append(
                            "(SELECT a.rejection_reason FROM alphas a WHERE (a.alpha_id = p.alpha_id OR a.expression = p.expression) AND COALESCE(a.rejection_reason, '') != '' ORDER BY a.rowid DESC LIMIT 1)"
                        )
                    if "rejection_code" in alpha_cols_p:
                        detail_parts.append(
                            "(SELECT a.rejection_code FROM alphas a WHERE (a.alpha_id = p.alpha_id OR a.expression = p.expression) AND COALESCE(a.rejection_code, '') != '' ORDER BY a.rowid DESC LIMIT 1)"
                        )
                detail_subq = f"COALESCE({', '.join(detail_parts)}, '')" if detail_parts else "''"
                p_rows = conn.execute(
                    f"""
                    SELECT p.expression, p.sharpe, p.fitness, COALESCE(p.turnover, 0.20),
                           {st_sel}, {chk_sel}, {detail_subq}, {settings_subq}, {reg_subq}
                    FROM brain_candidate_pool p
                    WHERE (UPPER(COALESCE(p.status, '')) IN ('FAILED_CHECKS', 'FAILED_CORR') AND p.sharpe >= ?)
                       OR (UPPER(COALESCE(p.status, '')) = 'PENDING' AND p.sharpe >= 1.60 AND COALESCE(p.turnover, 0.0) > 0.30)
                    ORDER BY
                        CASE WHEN p.sharpe >= 2.0 AND p.fitness >= 1.5 THEN 0 ELSE 1 END ASC,
                        CASE WHEN UPPER({reg_subq}) != 'USA' THEN 0 ELSE 1 END ASC,
                        CASE UPPER(COALESCE(p.status, ''))
                            WHEN 'FAILED_CHECKS' THEN 0
                            WHEN 'FAILED_CORR' THEN 1
                            ELSE 2
                        END ASC,
                        p.sharpe DESC, p.fitness DESC
                    LIMIT ?
                    """,
                    (float(min_sharpe), row_cap),
                ).fetchall()
                for p_expr, p_sh, p_fit, p_tv, p_st, p_chk, p_det, p_sj, p_reg_fb in p_rows:
                    p_reg, p_sett = _extract_region_and_settings(p_sj, fallback_region=str(p_reg_fb or "USA"))
                    p_st_u = str(p_st or "").strip().upper()
                    if p_st_u == "PENDING":
                        reason_tag = "PENDING_HIGH_TO"
                    else:
                        tag_pieces = [x for x in (p_st_u, str(p_chk or "").strip(), str(p_det or "").strip()) if x]
                        reason_tag = ";".join(tag_pieces) if tag_pieces else "FAILED_CHECKS"
                    src_rows.append((str(p_expr or ""), float(p_sh or 0.0), float(p_fit or 0.0), float(p_tv or 0.20), p_reg, reason_tag, p_sett))

        if "funnel_reference_db" in tables:
            f_cols = {r[1] for r in conn.execute("PRAGMA table_info(funnel_reference_db)").fetchall()}
            _ts_col = "updated_at" if "updated_at" in f_cols else ("created_at" if "created_at" in f_cols else "")
            f_recency = f"(CASE WHEN COALESCE({_ts_col}, '') >= datetime('now', '-14 days') THEN 0 ELSE 1 END) ASC, " if _ts_col else ""
            _rsn_sel = "COALESCE(reason, '')" if "reason" in f_cols else "''"
            _out_sel = "COALESCE(outcome, '')" if "outcome" in f_cols else "''"
            _st_col_ref = "COALESCE(stage, '')" if "stage" in f_cols else "''"
            _stage_filter = "AND UPPER(COALESCE(stage, '')) != 'STAGE2_FULL_NEAR_MISS'" if "stage" in f_cols else ""
            ref_rows = conn.execute(
                f"""
                SELECT expression, sharpe, fitness, turnover, settings_json, {_out_sel}, {_rsn_sel}
                FROM funnel_reference_db
                WHERE sharpe IS NOT NULL AND fitness IS NOT NULL
                  AND ((sharpe >= ? AND fitness >= ?)
                       OR (sharpe <= -1.35 AND fitness <= -0.75))
                  AND ABS(sharpe) <= 10.0
                  AND LENGTH(COALESCE(expression, '')) <= 220
                  {_stage_filter}
                  AND outcome NOT IN ('PASSED', 'SUBMITTED')
                ORDER BY {f_recency}(CASE WHEN ABS(sharpe) >= 1.58 AND ABS(fitness) >= 1.00 THEN 0 ELSE 1 END) ASC, ABS(sharpe) DESC, ABS(fitness) DESC
                LIMIT ?
                """,
                (float(min_sharpe), float(min_fitness), row_cap),
            ).fetchall()
            for rexpr, rsh, rfit, rtv, rsj, routc, r_rsn in ref_rows:
                r_reg, r_sett = _extract_region_and_settings(rsj, fallback_region="USA")
                _comb_rsn = f"{routc};{r_rsn}" if r_rsn else str(routc or "")
                src_rows.append((str(rexpr or ""), float(rsh or 0.0), float(rfit or 0.0), float(rtv or 0.20), r_reg, _comb_rsn, r_sett))

        if "alphas" in tables:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(alphas)").fetchall()}
            if {"expression", "sharpe", "fitness"}.issubset(cols):
                reg_col = "COALESCE(UPPER(region), 'USA')" if "region" in cols else "'USA'"
                recency_sql = "(CASE WHEN COALESCE(created_at, '') >= datetime('now', '-14 days') THEN 0 ELSE 1 END) ASC, " if "created_at" in cols else ""
                tv_col = "COALESCE(turnover, 0.20)" if "turnover" in cols else "0.20"
                st_col = "COALESCE(UPPER(status), '')" if "status" in cols else "''"
                q = conn.execute(
                    f"""
                    SELECT expression, sharpe, fitness, {tv_col}, {reg_col}, {st_col}
                    FROM alphas
                    WHERE ((sharpe >= ? AND fitness >= ? AND fitness < 1.05)
                       OR (sharpe <= -1.35 AND fitness <= -0.75)
                       OR {st_col} IN ('NEAR_MISS', 'FAILED_CHECKS', 'FAILED_CORR'))
                      AND UPPER(COALESCE({reg_col}, 'USA')) NOT IN ('KOR', 'TWN', 'HKG')
                    ORDER BY {recency_sql}ABS(fitness) DESC, ABS(sharpe) DESC
                    LIMIT ?
                    """,
                    (float(min_sharpe), float(min_fitness), row_cap),
                ).fetchall()
                src_rows.extend((str(r[0] or ""), float(r[1] or 0.0), float(r[2] or 0.0), float(r[3] or 0.2), str(r[4] or "USA"), str(r[5] or ""), {}) for r in q)
        try:
            from worldquant_brain.consultant_rules import sanitize_regional_sim_settings
        except Exception:
            sanitize_regional_sim_settings = None
        from worldquant_brain.corr_immune import (
            CorrImmuneTracker,
            core_signal_signature,
            is_expression_region_compatible,
            load_region_field_index,
        )
        _corr_tracker = CorrImmuneTracker(db_p)
        _field_idx = load_region_field_index(db_path=db_p)
        _core_counts: dict[tuple[str, str], int] = {}
        now_iso = datetime.now(timezone.utc).isoformat()
        eff_limit = max(1, int(limit))
        cand_buckets: dict[tuple[str, str, int, str, int, str], list[tuple[str, str, dict[str, Any]]]] = {}
        flat_selected: list[tuple[str, str, dict[str, Any]]] = []
        for expr, sh, fit, tv, reg, st, base_sett in src_rows:
            reg_u = str(reg or "USA").strip().upper() or "USA"
            _cur_neut = str((base_sett or {}).get("neutralization") or "").strip().upper() if isinstance(base_sett, dict) else ""
            for mut in build_near_miss_rescue_mutations(expr, sharpe=sh, fitness=fit, turnover=tv, fail_reason=st, region=reg_u, current_neutralization=_cur_neut):
                m_expr = str(mut.get("expression") or "").strip()
                if not m_expr:
                    continue
                sett = dict(base_sett) if isinstance(base_sett, dict) else {}
                sett["region"] = reg_u
                sett.setdefault("delay", 1)
                for _ov_k in ("neutralization", "truncation", "decay"):
                    if _ov_k in mut and mut[_ov_k] is not None:
                        sett[_ov_k] = mut[_ov_k]
                sett["simulationMode"] = "FULL"
                sett["testPeriod"] = "P0Y0M"
                sett.pop("test_period", None)
                if sanitize_regional_sim_settings is not None:
                    try:
                        sett = sanitize_regional_sim_settings(sett, consultant_mode=True, quick_mode=False)
                        sett["simulationMode"] = "FULL"
                        sett["testPeriod"] = "P0Y0M"
                        sett.pop("test_period", None)
                    except Exception as _san_exc:
                        _logger.debug("sanitize_regional_sim_settings skipped for %s: %s", reg_u, _san_exc)
                _compat_ok, _ = is_expression_region_compatible(reg_u, m_expr, _field_idx)
                if not _compat_ok:
                    continue
                _blocked_c, _ = _corr_tracker.should_block_candidate(
                    reg_u,
                    m_expr,
                    is_rescue=True,
                    neutralization=str(sett.get("neutralization") or ""),
                )
                if _blocked_c:
                    continue
                _csig = core_signal_signature(m_expr)
                _targeted_rescue = str(mut.get("strategy") or "") in {
                    "conc_weight_rank_trunc03",
                    "low_duration_decay12",
                    "is_ladder_stabilize_decay10",
                    "corr_cluster_stat_decay8",
                    "old_sim_fresh_resim",
                    "old_sim_fresh_decorr_resim",
                }
                _core_cap = 1 if homogeneous_region else 2
                if (not _targeted_rescue) and _csig and _core_counts.get((reg_u, _csig), 0) >= _core_cap:
                    continue
                try:
                    from worldquant_brain.fastexpr_linter import lint_fastexpr
                    from worldquant_brain.two_stage_funnel import contains_locked_above_gold_operator
                    if contains_locked_above_gold_operator(m_expr) or not lint_fastexpr(m_expr, sett, consultant_mode=True).get("ok", False):
                        continue
                except Exception as _lint_exc:
                    _logger.debug("Near-miss lint check skipped for %s: %s", m_expr, _lint_exc)
                _sur_pass = 0.5
                _sur_corr = 0.0
                if float(max_surrogate_corr_risk or 0.0) > 0.0:
                    try:
                        from worldquant_brain.local_alpha_prescreener import (
                            resolve_effective_corr_threshold,
                            score_alpha_with_surrogate,
                        )
                        _sc = score_alpha_with_surrogate(
                            m_expr,
                            region=reg_u,
                            dataset_id=f"near_miss_rescue_{mut['strategy']}",
                            delay=int(sett.get("delay") if sett.get("delay") is not None else 1),
                            model_dir=surrogate_model_dir,
                        )
                        if _sc.get("surrogate_active"):
                            _sur_pass = float(_sc.get("pass_prob") or 0.5)
                            _sur_corr = float(_sc.get("corr_risk_prob") or 0.0)
                            if _sur_corr >= resolve_effective_corr_threshold(float(max_surrogate_corr_risk), _sc):
                                continue
                    except Exception as _sur_exc:
                        _logger.debug("Near-miss surrogate scoring skipped: %s", _sur_exc)
                if not homogeneous_region and _csig:
                    _core_counts[(reg_u, _csig)] = _core_counts.get((reg_u, _csig), 0) + 1
                _ov_sig = ""
                if any(k in mut for k in ("neutralization", "truncation", "decay")):
                    _ov_sig = f"|N={sett.get('neutralization','')}|T={sett.get('truncation','')}|D={sett.get('decay','')}"
                h = hashlib.sha256(f"{reg_u}|{_norm_skel(m_expr)}{_ov_sig}".encode("utf-8")).hexdigest()[:16]
                if h in seen_hashes or h in tried_history:
                    continue
                if homogeneous_region and _csig:
                    _core_counts[(reg_u, _csig)] = _core_counts.get((reg_u, _csig), 0) + 1
                seen_hashes.add(h)
                job_obj = {
                    "expression": m_expr,
                    "region": reg_u,
                    "stage": "STAGE2_FULL_NEAR_MISS",
                    "dataset_id": f"near_miss_rescue_{mut['strategy']}",
                    "probe": f"p135_opt_{mut['strategy']}_sh{sh:.2f}",
                    "settings": sett,
                    "surrogate_pass_prob": round(_sur_pass, 4),
                    "surrogate_corr_risk": round(_sur_corr, 4),
                }
                if homogeneous_region:
                    hsig = (
                        str(sett.get("region") or reg_u).upper(),
                        str(sett.get("universe") or "").upper(),
                        int(sett.get("delay") if sett.get("delay") is not None else 1),
                        str(sett.get("neutralization") or "SUBINDUSTRY").upper(),
                        int(sett.get("decay") if sett.get("decay") is not None else 4),
                        "FULL",
                    )
                    bkt = cand_buckets.setdefault(hsig, [])
                    bkt.append((h, reg_u, job_obj))
                    if len(bkt) >= eff_limit:
                        break
                else:
                    flat_selected.append((h, reg_u, job_obj))
                    if len(flat_selected) >= eff_limit:
                        break
            if (not homogeneous_region and len(flat_selected) >= eff_limit) or (homogeneous_region and any(len(b) >= eff_limit for b in cand_buckets.values())):
                break

        if homogeneous_region:
            if not cand_buckets:
                return []
            best_bkt = max(cand_buckets.values(), key=lambda b: min(len(b), eff_limit))
            chosen = best_bkt[:eff_limit]
        else:
            chosen = flat_selected[:eff_limit]

        new_hist = [(h, job_obj["expression"], r_u, now_iso) for h, r_u, job_obj in chosen]
        jobs = [job_obj for _, _, job_obj in chosen]
        if new_hist:
            try:
                with conn:
                    conn.executemany(
                        "INSERT OR IGNORE INTO near_miss_rescue_history (rescue_hash, expression, region, created_at) VALUES (?, ?, ?, ?)",
                        new_hist,
                    )
            except Exception as _hist_exc:
                _logger.warning("near_miss_rescue_history write failed: %s", _hist_exc)
    except Exception as exc:
        _logger.warning("load_near_miss_rescue_batch query warning: %s", exc)
    finally:
        conn.close()
    return jobs


_PURE_PV_DOMAINS: tuple[str, ...] = (
    "PV_RESIDUAL_HUMP",
    "VOLATILITY_LIQ_DECAY",
    "LOTTERY_MAX_EFFECT",
    "IDIOSYNCRATIC_VOL_IVOL",
    "AMIHUD_ILLIQUIDITY",
    "HIGHER_MOMENTS_SKEWNESS",
    "CRYPTO_PV1_NON_US_PYRAMID",
)


def _synthesize_parametric_pv_candidates(
    region: str,
    *,
    count: int = 24,
    seed_offset: int = 0,
) -> list[str]:
    """Synthesize diverse parametric pure-PV expressions so continuous mining stays novel."""
    import random as _rnd

    rng = _rnd.Random(f"{region}:{seed_offset}:{_rnd.getrandbits(32)}")
    reg_u = str(region or "USA").strip().upper() or "USA"
    wins_s = (2, 3, 5, 7, 10, 14)
    wins_m = (15, 20, 21, 30, 40, 42)
    wins_l = (60, 63, 90, 120, 252)
    grps = ("sector", "industry", "subindustry") if reg_u == "CHN" else ("subindustry", "industry", "sector", "market")
    decays = (2, 3, 4, 5, 6, 8, 10, 12)
    humps = ("0.002", "0.005", "0.01", "0.02")
    out: list[str] = []
    for _ in range(max(8, count * 3)):
        w1 = rng.choice(wins_s)
        w2 = rng.choice(wins_m)
        w3 = rng.choice(wins_l)
        d_len = rng.choice(decays)
        grp = rng.choice(grps)
        sign = rng.choice(("-", ""))
        core_pool = (
            f"{sign}ts_zscore(close / (vwap + 0.0001), {w2})",
            f"{sign}ts_delta(close, {w1}) / (ts_std_dev(close, {w2}) + 0.0001)",
            f"{sign}ts_mean((close - open) / (high - low + 0.0001), {w1})",
            f"{sign}ts_corr(close, volume, {w2})",
            f"{sign}ts_corr(returns, divide(volume, adv20), {w2})",
            f"{sign}ts_av_diff(close, {w2}) / (close + 0.0001)",
            f"{sign}ts_zscore(vwap / (close + 0.0001), {w2})",
            f"{sign}ts_mean(divide(abs(returns), volume * close), {w2})",
            f"{sign}(ts_mean(returns, {w1}) / (ts_std_dev(returns, {w1}) + 0.0001)) * rank(divide(volume, adv20))",
            f"rank(ts_std_dev(returns, {w1}) / (ts_std_dev(returns, {w3}) + 0.0001))",
            f"{sign}ts_regression((close - vwap) / (vwap + 0.0001), returns, {w2}, rettype=0)",
            f"{sign}ts_delta(ts_rank(close, {w2}), {w1})",
            f"rank(signed_power(-ts_delta(close, {w1}), {rng.choice(('0.75', '1.0', '1.25'))})) * rank(divide(volume, ts_mean(volume, {w2})))",
            f"{sign}ts_skewness(returns, {w2})",
            f"{sign}(ts_arg_max(close, {w2}) - ts_arg_min(close, {w2})) / {w2}.0",
            f"{sign}ts_rank((high - close) / (high - low + 0.0001), {w1})",
            f"{sign}ts_rank((open - ts_delay(close, 1)) / (ts_delay(close, 1) + 0.0001), {w1})",
            f"{sign}ts_zscore(divide(abs(returns), volume + 1.0), {w2})",
            f"vector_neut(rank(ts_zscore(close / (vwap + 0.0001), {w2})), rank(returns))",
        )
        core = rng.choice(core_pool)
        mode = rng.randint(0, 6)
        if mode == 0:
            expr = f"ts_decay_linear(group_rank({core}, {grp}), {d_len})"
        elif mode == 1:
            expr = f"group_neutralize(ts_decay_linear(rank({core}), {d_len}), {grp})"
        elif mode == 2:
            expr = f"hump(group_rank({core}, {grp}), hump={rng.choice(humps)})"
        elif mode == 3:
            cond = "abs(returns) < 0.095" if reg_u == "CHN" else f"volume > adv20 * {rng.choice(('0.5', '0.75', '1.0'))}"
            expr = f"trade_when({cond}, ts_decay_linear(group_rank({core}, {grp}), {d_len}), -1)"
        elif mode == 4:
            expr = f"hump(quantile(group_rank({core}, {grp}), driver=gaussian, sigma=1.0), hump={rng.choice(('0.002', '0.005'))})"
        elif mode == 5:
            expr = f"winsorize(group_rank(ts_decay_linear({core}, {d_len}), {grp}), std=3.5)"
        else:
            expr = f"group_rank(ts_decay_linear({core}, {d_len}), {grp})"
        if reg_u == "CHN" and "0.095" not in expr:
            expr = f"trade_when(and(less(abs(returns), 0.095), greater(volume, 0)), {expr}, -1)"
        out.append(expr)
        if len(out) >= count:
            break
    return out


def _build_offline_pv_candidates(
    region: str,
    *,
    max_candidates: int = 32,
    seed_offset: int = 0,
) -> list[str]:
    """Generate diverse pure-PV FastExpr candidates for zero-API offline prescreening."""
    reg_u = str(region or "USA").strip().upper() or "USA"
    out: list[str] = []
    seen: set[str] = set()

    def _add(expr: str) -> None:
        s = " ".join(str(expr or "").strip().split())
        if s and s not in seen and len(out) < max_candidates:
            seen.add(s)
            out.append(s)

    try:
        from worldquant_brain.local_alpha_prescreener import is_pure_pv_fastexpr
        for synth_e in _synthesize_parametric_pv_candidates(reg_u, count=max_candidates, seed_offset=seed_offset):
            if len(out) >= max_candidates:
                break
            if is_pure_pv_fastexpr(synth_e):
                _add(synth_e)
    except Exception as _synth_exc:
        _logger.debug("_synthesize_parametric_pv_candidates skipped for %s: %s", reg_u, _synth_exc)

    try:
        from worldquant_brain.alpha_template_expander import generate_diverse_domain_candidate
        from worldquant_brain.local_alpha_prescreener import is_pure_pv_fastexpr
        _grps = ("sector", "industry", "subindustry") if reg_u == "CHN" else ("subindustry", "industry", "sector")
        for idx in range(max(8, max_candidates // 3)):
            if len(out) >= max_candidates:
                break
            dom = _PURE_PV_DOMAINS[(seed_offset + idx) % len(_PURE_PV_DOMAINS)]
            cand = generate_diverse_domain_candidate(domain=dom, neutralization=_grps[idx % len(_grps)])
            e = str((cand or {}).get("expression") or "").strip()
            if e and is_pure_pv_fastexpr(e):
                _add(e)
    except Exception as _dom_exc:
        _logger.debug("generate_diverse_domain_candidate skipped for %s: %s", reg_u, _dom_exc)

    try:
        from worldquant_brain.local_alpha_prescreener import is_pure_pv_fastexpr
        from worldquant_brain.two_stage_funnel import load_compiled_kb_runtime_seeds
        for kb_e in load_compiled_kb_runtime_seeds(max_seeds=80, offset=seed_offset, power_pool_only=True):
            if len(out) >= max_candidates:
                break
            if is_pure_pv_fastexpr(kb_e):
                _add(kb_e)
    except Exception as _kb_exc:
        _logger.debug("load_compiled_kb_runtime_seeds skipped for %s: %s", reg_u, _kb_exc)

    baselines = (
        "ts_decay_linear(group_rank(-ts_zscore(close / vwap, 20), subindustry), 6)",
        "group_neutralize(rank(-ts_delta(close, 5)) * rank(volume / ts_mean(volume, 20)), industry)",
        "ts_decay_linear(rank(vwap / close - 1), 6)",
        "group_rank(-ts_zscore(returns, 20), subindustry)",
        "trade_when(greater(ts_rank(ts_std_dev(returns, 20), 63), 0.5), rank(-ts_delta(close, 10)), -1)",
        "hump(rank(ts_corr(close, volume, 20)), hump=0.01)",
        "ts_decay_linear(group_rank(-ts_rank(returns, 21) * ts_std_dev(returns, 20), industry), 6)",
        "group_neutralize(rank((close - low) / (high - low + 0.000001) - 0.5), subindustry)",
    )
    if reg_u == "CHN":
        baselines = (
            "trade_when(and(less(abs(returns), 0.095), greater(volume, 0)), ts_decay_linear(group_rank(-ts_zscore(close / vwap, 20), sector), 8), -1)",
            "trade_when(and(less(abs(returns), 0.095), greater(volume, 0)), ts_decay_linear(group_neutralize(-rank(ts_rank(returns, 21)), sector), 6), -1)",
            "trade_when(volume > adv20 * 0.5, ts_decay_linear(group_rank(-ts_delta(close, 10), sector), 8), abs(returns) > 0.095)",
        ) + baselines
    for b in baselines:
        _add(b)
    return out[:max_candidates]


def run_offline_cooldown_prescreen_cycle(
    db_path: str | Path,
    *,
    regions: Sequence[str] = ("EUR", "USA", "IND", "CHN"),
    candidate_expressions: Sequence[str] | None = None,
    min_local_sharpe: float = 1.15,
    seed_offset: int = 0,
    max_workers: int = 4,
    max_candidates: int = 48,
) -> dict[str, Any]:
    """P109/P140: Parallel multi-region offline local alpha mining & DB queuing (disables blind sign-flips on uncalibrated ASI/CHN/GBR panels)."""
    from concurrent.futures import ThreadPoolExecutor
    from worldquant_brain.consultant_rules import get_region_profile
    from worldquant_brain.local_alpha_prescreener import (
        LOW_CALIBRATION_PV_REGIONS,
        enqueue_prescreened_candidates,
        prescreen_candidates,
    )
    from worldquant_brain.local_cs_screener import attach_panel_groups, load_panel_for_region

    safe_min_local_sharpe = _safe_float(min_local_sharpe, 1.15)
    if safe_min_local_sharpe <= 0.0:
        safe_min_local_sharpe = 1.15
    safe_workers = 4
    if not isinstance(max_workers, bool):
        try:
            _fw = float(max_workers)
            if math.isfinite(_fw):
                safe_workers = max(1, int(_fw))
        except (TypeError, ValueError):
            safe_workers = 4
    summary: dict[str, Any] = {
        "regions_checked": 0,
        "panels_ready": 0,
        "accepted": 0,
        "enqueued": 0,
        "rejected_neg_sharpe": 0,
        "per_region": {},
    }
    target_regs = [(r_idx, str(reg or "USA").upper()) for r_idx, reg in enumerate(regions) if str(reg or "USA").upper() not in ("KOR", "TWN", "HKG")]
    summary["regions_checked"] = len(target_regs)
    if not target_regs:
        return summary

    seen_by_reg: dict[str, set[str]] = {}
    if db_path and Path(db_path).exists():
        try:
            with managed_connection(str(db_path), timeout=2.0, readonly=True) as _sc:
                if _sc.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='local_prescreened_alphas'").fetchone():
                    for _h, _hr in _sc.execute("SELECT expr_hash, UPPER(COALESCE(region, 'USA')) FROM local_prescreened_alphas").fetchall():
                        if _h:
                            seen_by_reg.setdefault(str(_hr), set()).add(str(_h))
        except Exception:
            seen_by_reg = {}

    def _screen_one_region(args: tuple[int, str]) -> tuple[str, dict[str, Any], list[Any], int]:
        r_idx, reg_u = args
        panel = load_panel_for_region(reg_u, allow_download=False)
        if not panel:
            return reg_u, {"status": "NO_LOCAL_PANEL", "accepted": 0, "enqueued": 0}, [], 0
        panel = attach_panel_groups(panel)
        if candidate_expressions is not None:
            exprs = list(candidate_expressions)
        else:
            _known = seen_by_reg.get(reg_u, set())
            _target_n = max(8, int(max_candidates or 48))
            from worldquant_brain.local_alpha_prescreener import _region_expr_hash, is_pure_pv_fastexpr
            _novel_exprs: list[str] = []
            _novel_seen: set[str] = set()
            _cand_raw = _build_offline_pv_candidates(reg_u, max_candidates=_target_n * 2, seed_offset=seed_offset + r_idx * 17)
            for _ce in _cand_raw:
                _cn = " ".join(str(_ce or "").strip().split())
                if not _cn or _cn in _novel_seen:
                    continue
                _ch = _region_expr_hash(reg_u, _cn)
                if _ch not in _known:
                    _novel_seen.add(_cn)
                    _novel_exprs.append(_cn)
                    if len(_novel_exprs) >= _target_n:
                        break
            if len(_novel_exprs) < _target_n:
                for _sx in _synthesize_parametric_pv_candidates(reg_u, count=_target_n * 2, seed_offset=seed_offset + r_idx * 97 + 1):
                    _cn = " ".join(str(_sx or "").strip().split())
                    if not _cn or _cn in _novel_seen or not is_pure_pv_fastexpr(_cn):
                        continue
                    if _region_expr_hash(reg_u, _cn) not in _known:
                        _novel_seen.add(_cn)
                        _novel_exprs.append(_cn)
                        if len(_novel_exprs) >= _target_n:
                            break
            exprs = _novel_exprs or _build_offline_pv_candidates(reg_u, max_candidates=_target_n, seed_offset=seed_offset + r_idx * 17)
        prof = get_region_profile(reg_u)
        neut = str(prof.preferred_neutralizations[0] if prof.preferred_neutralizations else "SUBINDUSTRY")
        _is_uncal = reg_u in LOW_CALIBRATION_PV_REGIONS
        if candidate_expressions is None and reg_u in ("GLB", "IND"):
            eff_sh = max(safe_min_local_sharpe * 1.25, 1.55)
            eff_fit = max(0.95, round(eff_sh * 0.65, 2))
        else:
            eff_sh = safe_min_local_sharpe * 1.25 if reg_u == "CHN" else (safe_min_local_sharpe * 1.45 if _is_uncal else safe_min_local_sharpe)
            eff_fit = max(0.45, round(eff_sh * 0.62, 2))
        res_list = prescreen_candidates(
            exprs,
            panel,
            min_sharpe=eff_sh,
            min_fitness=eff_fit,
            min_turnover=0.02,
            max_turnover=0.45,
            max_self_corr=0.50,
            bypass_non_pv=False,
            require_half_split_consistency=True,
            cost_bps=1.5,
            region=reg_u,
            neutralization=neut,
            auto_flip_strong_negative=(not _is_uncal),
        )
        pos_res = [r for r in res_list if r.passed and not r.bypassed_non_pv and r.local_sharpe > 0.0]
        return reg_u, {"status": "SCREENED", "accepted": len(pos_res), "enqueued": 0}, pos_res, max(0, len(exprs) - len(pos_res))

    eff_w = max(1, min(safe_workers, len(target_regs)))
    if eff_w > 1:
        with ThreadPoolExecutor(max_workers=eff_w, thread_name_prefix="offline-reg") as _pool:
            region_outputs = list(_pool.map(_screen_one_region, target_regs))
    else:
        region_outputs = [_screen_one_region(item) for item in target_regs]

    for reg_u, reg_meta, pos_res, rej_cnt in region_outputs:
        if reg_meta.get("status") == "SCREENED":
            summary["panels_ready"] += 1
        enq = 0
        if pos_res and db_path:
            try:
                enq = enqueue_prescreened_candidates(db_path, pos_res, region=reg_u, delay=1)
            except Exception as _enq_exc:
                _logger.debug("Offline cycle enqueue failed for %s: %s", reg_u, _enq_exc)
        reg_meta["enqueued"] = int(enq)
        summary["accepted"] += len(pos_res)
        summary["enqueued"] += int(enq)
        summary["rejected_neg_sharpe"] += rej_cnt
        summary["per_region"][reg_u] = reg_meta
    return summary
