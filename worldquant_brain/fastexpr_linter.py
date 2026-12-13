"""P42 (KB v78 Ch.71 Patrol R1-R3): Pre-simulation FastExpr AST Linter (FE01-FE15).

Zero-quota deterministic static gate executed before submitting FastExpr formulas to
WorldQuant BRAIN. Catches syntax pitfalls, Bronze-locked Genius operators, un-densified
pv13_* groupings, bare vector fields, invalid windows, raw placeholders, and high-turnover
un-decayed delta probes.
"""

from __future__ import annotations

import math
import re
from typing import Any, Mapping

from worldquant_brain.consultant_rules import GOLD_UNLOCKED_OPERATORS, get_region_profile
from worldquant_brain.multi_sim_client import BRONZE_UNLOCKED_OPERATORS, is_consultant_mode

_BARE_VEC_FIELD_RE = re.compile(
    r"(?<!vec_avg\()(?<!vec_sum\()(?<!vec_max\()(?<!vec_min\()"
    r"(?<!vec_stddev\()(?<!vec_count\()(?<!vec_range\()"
    r"\b(vec_[a-zA-Z0-9_]+)\b(?!\s*\()"
)
_FAST_DELTA_RE = re.compile(r"\bts_delta\s*\([^()]*,\s*([1-5])\s*\)", re.IGNORECASE)
_PLACEHOLDER_RE = re.compile(
    r"(\{[a-zA-Z0-9_]+\}|\bPLACEHOLDER\b|\bTODO\b|\bTBD\b|\bP05_FIELD\b|\bALT_0[78]\b|\bFIELD_NAME\b)",
    re.IGNORECASE,
)
_SCI_NOTATION_RE = re.compile(r"(?<![A-Za-z0-9_.])\d+(?:\.\d+)?[eE][+-]?\d+(?![A-Za-z0-9_])")
_GENIUS_ONLY_OPS: frozenset[str] = frozenset({
    "group_cartesian_product",
    "group_extra",
    "group_max",
    "group_min",
    "ts_kurtosis",
    "ts_skewness",
    "ts_theilsen",
    "ts_vector_neut",
    "ts_vector_proj",
})
_VALID_NEUTRALIZATIONS: frozenset[str] = frozenset({
    "NONE", "MARKET", "SECTOR", "INDUSTRY", "SUBINDUSTRY",
    "CROWDING", "FAST", "SLOW", "SLOW_AND_FAST", "STATISTICAL",
    "REVERSION_AND_MOMENTUM", "COUNTRY",
})
_TS_WINDOW_OPS: tuple[str, ...] = (
    "ts_arg_max", "ts_arg_min", "ts_av_diff", "ts_backfill", "ts_corr",
    "ts_count_nans", "ts_covariance", "ts_decay_linear", "ts_delay", "ts_delta",
    "ts_entropy", "ts_mean", "ts_min_diff", "ts_min_max_cps", "ts_min_max_diff",
    "ts_product", "ts_quantile", "ts_rank", "ts_regression", "ts_scale",
    "ts_skewness", "ts_std_dev", "ts_step", "ts_sum", "ts_target_tvr_decay",
    "ts_zscore", "kth_element", "last_diff_value", "group_backfill",
)
_GROUP_OPS: tuple[str, ...] = (
    "group_neutralize", "group_rank", "group_zscore", "group_scale", "group_mean", "group_backfill",
    "group_extra", "group_cartesian_product",
)


def _extract_func_calls(expr: str, func_name: str) -> list[str]:
    """Extract top-level argument strings inside balanced func_name(...) calls."""
    out: list[str] = []
    pat = re.compile(rf"\b{re.escape(func_name)}\s*\(", re.IGNORECASE)
    for m in pat.finditer(expr):
        i = m.end()
        depth = 1
        while i < len(expr) and depth > 0:
            if expr[i] == "(":
                depth += 1
            elif expr[i] == ")":
                depth -= 1
            i += 1
        if depth == 0:
            out.append(expr[m.end():i - 1])
    return out


def _split_top_args(arg_str: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    buf: list[str] = []
    for ch in arg_str:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
            continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def lint_fastexpr(
    expression: str,
    settings: Mapping[str, Any] | None = None,
    *,
    consultant_mode: bool | None = None,
) -> dict[str, Any]:
    """Run FE01-FE15 static checks on a FastExpr formula and simulation settings."""
    expr = str(expression or "").strip()
    sett = dict(settings or {})
    is_cons = is_consultant_mode() if consultant_mode is None else bool(consultant_mode)
    errors: list[str] = []
    warnings: list[str] = []
    rules: list[str] = []
    if "VEC:" in str(expression or "").upper():
        errors.append("FE04: Raw VEC: prefix must be stripped and wrapped in vec_* operator")
        rules.append("FE04")

    if not expr:
        return {"ok": False, "errors": ["FE15: empty expression"], "warnings": [], "rules_triggered": ["FE15"]}

    if expr.count("(") != expr.count(")"):
        errors.append("FE10: unbalanced parentheses")
        rules.append("FE10")

    # FE15: Zero raw placeholder tokens
    ph = _PLACEHOLDER_RE.findall(expr)
    if ph:
        errors.append(f"FE15: unresolved placeholder token(s): {sorted(set(ph))}")
        rules.append("FE15")

    # FE01: Single-input operators with optional kwargs MUST use named keyword arguments
    _FE01_NAMED_KWARGS: dict[str, tuple[str, ...]] = {
        "winsorize": ("std=",),
        "hump": ("hump=",),
        "normalize": ("usestd=", "limit="),
        "quantile": ("driver=", "sigma="),
        "scale": ("scale=", "longscale=", "shortscale="),
        "rank": ("rate=",),
    }
    for _fn_name, _req_kws in _FE01_NAMED_KWARGS.items():
        for arg_str in _extract_func_calls(expr, _fn_name):
            args = _split_top_args(arg_str)
            if len(args) >= 2 and not all(re.sub(r"\s+", "", a).lower().startswith(_req_kws) for a in args[1:]):
                errors.append(
                    f"FE01: {_fn_name}() optional parameter must be named ({'/'.join(k.rstrip('=') for k in _req_kws)}=...), got: {_fn_name}({arg_str})"
                )
                rules.append("FE01")

    # FE02: group_mean(x, weight, group) MUST pass 3 arguments
    for arg_str in _extract_func_calls(expr, "group_mean"):
        args = _split_top_args(arg_str)
        if len(args) != 3:
            errors.append(f"FE02: group_mean() requires 3 arguments (x, weight, group), got {len(args)}")
            rules.append("FE02")

    # FE03: pv13_* relation grouping fields MUST be wrapped with densify(...)
    for gop in _GROUP_OPS:
        for arg_str in _extract_func_calls(expr, gop):
            args = _split_top_args(arg_str)
            if not args:
                continue
            grp_arg = args[2] if gop == "group_mean" and len(args) >= 3 else (args[1] if len(args) >= 2 else "")
            if re.fullmatch(r"pv13_[a-zA-Z0-9_]+", grp_arg.strip(), re.IGNORECASE):
                errors.append(f"FE03: relation grouping field '{grp_arg.strip()}' must be wrapped with densify({grp_arg.strip()})")
                rules.append("FE03")

    # FE04: Bare vec_* array fields must be reduced via vec_avg()/vec_sum()
    for m in _BARE_VEC_FIELD_RE.finditer(expr):
        tok = m.group(1)
        if tok.lower() not in {"vec_avg", "vec_sum", "vec_max", "vec_min", "vec_stddev", "vec_count", "vec_range"}:
            errors.append(f"FE04: vector field '{tok}' must be reduced via vec_avg()/vec_sum()")
            rules.append("FE04")
    # FE04b: Reject bare operator names (e.g. vec_sum/vec_avg) passed as non-call variable tokens
    _bare_op_vars = {
        tok.lower()
        for tok in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b(?!\s*\()", expr)
        if tok.lower() in {"vec_avg", "vec_sum", "vec_max", "vec_min", "vec_stddev", "vec_count", "vec_range"}
    }
    if _bare_op_vars:
        errors.append(f"FE04: bare operator token(s) used as variables: {sorted(_bare_op_vars)}")
        rules.append("FE04")
    # FE04c: Reject known non-alpha event/filer metadata identifiers
    _non_alpha_re = re.compile(r"(?:_is_active\b|_filer\b|_status\b|_flag\b|transtime|msgtype|checksum)", re.IGNORECASE)
    for _id_tok in set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b(?!\s*\()", expr)):
        if _non_alpha_re.search(_id_tok):
            errors.append(f"FE04: non-alpha event/metadata field '{_id_tok}' rejected")
            rules.append("FE04")

    # FE05: Literal division by zero guard
    if re.search(r"/\s*0(?:\.0+)?(?![0-9.])", expr):
        errors.append("FE05: literal division by zero")
        rules.append("FE05")

    # FE08 / FE09 / FE14: Bronze 66-op vs Live 85-op Gold Consultant whitelist & 64-op depth limit
    calls = re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", expr)
    if len(calls) > 64:
        errors.append(f"FE14: expression uses {len(calls)} operators (> 64 limit)")
        rules.append("FE14")
    if not is_cons:
        locked = sorted({c for c in calls if c.lower() not in BRONZE_UNLOCKED_OPERATORS})
        if locked:
            genius_hits = [op for op in locked if op.lower() in _GENIUS_ONLY_OPS]
            if genius_hits:
                errors.append(f"FE09: Genius-only operator(s) blocked in Bronze/Silver mode: {genius_hits}")
                rules.append("FE09")
            other_locked = [op for op in locked if op.lower() not in _GENIUS_ONLY_OPS]
            if other_locked:
                errors.append(f"FE08: locked non-Bronze operator(s): {other_locked}")
                rules.append("FE08")
    else:
        locked_gold = sorted({c for c in calls if c.lower() not in GOLD_UNLOCKED_OPERATORS})
        if locked_gold:
            errors.append(f"FE08: locked non-Gold Consultant operator(s): {locked_gold}")
            rules.append("FE08")

    # FE10: Positive integer time-series windows across all 29 Gold window operators (incl. lookback=0.5 kwargs)
    _WINDOW_KWARG_KEYS = frozenset({"d", "lookback", "window", "periods"})
    for op_name in _TS_WINDOW_OPS:
        win_idx = 2 if op_name in {"ts_corr", "ts_covariance", "ts_regression", "group_backfill"} else 1
        for arg_str in _extract_func_calls(expr, op_name):
            args = _split_top_args(arg_str)
            if len(args) > win_idx:
                raw_w = args[win_idx].strip()
                if "=" not in raw_w and re.fullmatch(r"-?\d+(?:\.\d+)?", raw_w):
                    val = float(raw_w)
                    if val <= 0 or val != int(val):
                        errors.append(f"FE10: {op_name}() window must be a positive integer (got {raw_w})")
                        rules.append("FE10")
            for a_item in args:
                a_st = a_item.strip()
                if "=" in a_st:
                    k_part, v_part = a_st.split("=", 1)
                    if k_part.strip().lower() in _WINDOW_KWARG_KEYS and re.fullmatch(r"-?\d+(?:\.\d+)?", v_part.strip()):
                        fval = float(v_part.strip())
                        if fval <= 0 or fval != int(fval):
                            errors.append(f"FE10: {op_name}() integer lookback parameter invalid ({a_st})")
                            rules.append("FE10")

    # FE13: Scientific notation literals prohibited in FastExpr (use decimal, e.g. 0.000001)
    sci_hits = _SCI_NOTATION_RE.findall(expr)
    if sci_hits:
        errors.append(f"FE13: scientific notation literal(s) prohibited in FastExpr: {sorted(set(sci_hits))}")
        rules.append("FE13")

    # FE11: Neutralization & truncation bounds
    if sett:
        neut = str(sett.get("neutralization") or "").strip().upper()
        reg = str(sett.get("region") or "").strip().upper()
        if neut and neut not in _VALID_NEUTRALIZATIONS:
            errors.append(f"FE11: invalid neutralization '{neut}'")
            rules.append("FE11")
        elif reg and neut and neut in get_region_profile(reg).unsupported_neutralizations:
            errors.append(f"FE11: neutralization '{neut}' is unsupported in region {reg}")
            rules.append("FE11")
        trunc = sett.get("truncation")
        if trunc is not None:
            if isinstance(trunc, bool):
                errors.append(f"FE11: non-numeric truncation '{trunc}'")
                rules.append("FE11")
            else:
                try:
                    tval = float(trunc)
                    if not math.isfinite(tval):
                        errors.append(f"FE11: non-finite truncation '{trunc}'")
                        rules.append("FE11")
                    elif tval > 0.10 or tval < 0.0:
                        warnings.append(f"FE11: truncation={trunc} outside recommended [0.0, 0.10]")
                        rules.append("FE11")
                except (TypeError, ValueError):
                    errors.append(f"FE11: non-numeric truncation '{trunc}'")
                    rules.append("FE11")

    # FE12: Turnover control warning for un-decayed short-window ts_delta(..., 1..5)
    if _FAST_DELTA_RE.search(expr) and "ts_decay_linear" not in expr.lower() and "hump(" not in expr.lower():
        try:
            raw_decay = float(sett.get("decay", 0) or 0) if sett else 0.0
            decay_val = int(raw_decay) if math.isfinite(raw_decay) else 0
        except (TypeError, ValueError, OverflowError):
            decay_val = 0
        if decay_val < 6:
            warnings.append(f"FE12: short-window ts_delta with decay={decay_val}<6 and no ts_decay_linear/hump risks >90% turnover")
            rules.append("FE12")

    # P137/P138 FE17: maxTrade="ON" required for ASI/KOR/TWN/HKG when explicitly provided
    if sett and "maxTrade" in sett:
        _reg_u = str(sett.get("region") or "").strip().upper()
        _mt = str(sett.get("maxTrade") or "OFF").strip().upper()
        if _reg_u in ("ASI", "KOR", "TWN", "HKG") and _mt != "ON":
            errors.append(f"FE17: region {_reg_u} requires maxTrade='ON' (got '{_mt}')")
            rules.append("FE17")
    if sett:
        _reg_u = str(sett.get("region") or "").strip().upper()
        _uni = str(sett.get("universe") or "").strip().upper()
        if _reg_u and _uni:
            _rp_u = get_region_profile(_reg_u)
            if _rp_u.universes and _uni not in _rp_u.universes:
                warnings.append(f"FE16: universe '{_uni}' not in official {_reg_u} universes {_rp_u.universes}")
                rules.append("FE16")

    # P137 FE18: rank(vector_neut(...)) anti-pattern warning (breaks orthogonality)
    if re.search(r"\brank\s*\(\s*vector_neut\s*\(", expr, flags=re.IGNORECASE):
        warnings.append("FE18: rank(vector_neut(...)) breaks linear orthogonality; wrap vector_neut outside rank or use zscore")
        rules.append("FE18")

    # P215 FE19: Operator count & compute complexity gate (prevents 64-op & resource-timeout failures)
    _fe19_func_calls = re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", expr)
    _fe19_sym_ops = re.findall(r"(?:==|!=|<=|>=|&&|\|\||[+\-*/^?:<>])", expr)
    _fe19_est_ops = len(_fe19_func_calls) + len(_fe19_sym_ops)
    if _fe19_est_ops > 60:
        errors.append(
            f"FE19: estimated operator count {_fe19_est_ops} exceeds safe cap 60 (BRAIN hard limit 64)"
        )
        rules.append("FE19")
    _fe19_lower_calls = [c.lower() for c in _fe19_func_calls]
    _fe19_ts_reg_cnt = sum(1 for c in _fe19_lower_calls if c == "ts_regression")
    if _fe19_ts_reg_cnt >= 3:
        errors.append(
            f"FE19: {_fe19_ts_reg_cnt} ts_regression() calls risk BRAIN compute resource timeout (max 2)"
        )
        rules.append("FE19")
    _fe19_heavy_set = {
        "ts_regression",
        "ts_corr",
        "ts_covariance",
        "group_neutralize",
        "group_backfill",
        "group_zscore",
        "group_rank",
        "group_regression",
        "vector_neut",
    }
    _fe19_heavy_cnt = sum(1 for c in _fe19_lower_calls if c in _fe19_heavy_set)
    if _fe19_heavy_cnt >= 6:
        errors.append(
            f"FE19: {_fe19_heavy_cnt} stacked heavy ts/group operators risk BRAIN resource timeout (max 5)"
        )
        rules.append("FE19")

    # FE20: Reject double-nested ts_target_tvr_decay(...) / hump(...) turnover wrappers
    if has_nested_turnover_wrapper(expr):
        errors.append("FE20: nested ts_target_tvr_decay()/hump() turnover wrapper prohibited")
        rules.append("FE20")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "rules_triggered": sorted(set(rules)),
    }


_TURNOVER_WRAPPER_OPS = frozenset({"ts_target_tvr_decay", "hump"})


def contains_turnover_wrapper(expr: str) -> bool:
    """Return True if expr already calls ts_target_tvr_decay(...) or hump(...)."""
    low = str(expr or "").lower()
    return bool(re.search(r"\b(?:ts_target_tvr_decay|hump)\s*\(", low))


def has_nested_turnover_wrapper(expr: str) -> bool:
    """Return True if ts_target_tvr_decay(...) or hump(...) wraps another turnover wrapper call."""
    text = str(expr or "")
    if not text:
        return False
    wrapper_depths: list[int] = []
    depth = 0
    i = 0
    n = len(text)
    in_quote: str | None = None
    while i < n:
        ch = text[i]
        if in_quote:
            if ch == in_quote and (i == 0 or text[i - 1] != "\\"):
                in_quote = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_quote = ch
            i += 1
            continue
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            ident = text[i:j].lower()
            k = j
            while k < n and text[k].isspace():
                k += 1
            if k < n and text[k] == "(":
                if ident in _TURNOVER_WRAPPER_OPS:
                    if wrapper_depths:
                        return True
                    depth += 1
                    wrapper_depths.append(depth)
                    i = k + 1
                    continue
                depth += 1
                i = k + 1
                continue
            i = j
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            if wrapper_depths and wrapper_depths[-1] == depth:
                wrapper_depths.pop()
            depth = max(0, depth - 1)
        i += 1
    return False
