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
from worldquant_brain.shared_constants import get_effective_gold_operators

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
        in_q: str | None = None
        esc = False
        while i < len(expr) and depth > 0:
            ch = expr[i]
            if in_q is not None:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == in_q:
                    in_q = None
            else:
                if ch in ("'", '"'):
                    in_q = ch
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
            i += 1
        if depth == 0:
            out.append(expr[m.end():i - 1])
    return out


def _split_top_args(arg_str: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    in_q: str | None = None
    esc = False
    buf: list[str] = []
    for ch in arg_str:
        if in_q is not None:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == in_q:
                in_q = None
            buf.append(ch)
            continue
        if ch in ("'", '"'):
            in_q = ch
        elif ch in "([":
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

    _paren_depth = 0
    _paren_bad = False
    _semi_in_paren = False
    _brace_bad = False
    _in_q: str | None = None
    for _idx, _ch in enumerate(expr):
        if _in_q:
            if _ch == _in_q and (_idx == 0 or expr[_idx - 1] != "\\"):
                _in_q = None
            continue
        if _ch in ('"', "'"):
            _in_q = _ch
        elif _ch == "(":
            _paren_depth += 1
        elif _ch == ")":
            _paren_depth -= 1
            if _paren_depth < 0:
                _paren_bad = True
                break
        elif _ch == ";" and _paren_depth > 0:
            _semi_in_paren = True
        elif _ch in ("{", "}"):
            _brace_bad = True
    if _paren_bad or _paren_depth != 0:
        errors.append("FE10: unbalanced parentheses")
        rules.append("FE10")
    if _brace_bad:
        errors.append("FE10: unexpected brace character (template leak)")
        rules.append("FE10")
    if _in_q is not None:
        errors.append("FE10: unclosed string literal")
        rules.append("FE10")
    if _semi_in_paren:
        errors.append("FE10: semicolon statement separator inside parentheses")
        rules.append("FE10")

    ph = _PLACEHOLDER_RE.findall(expr)
    if ph:
        errors.append(f"FE15: unresolved placeholder token(s): {sorted(set(ph))}")
        rules.append("FE15")

    _FE01_NAMED_KWARGS: dict[str, tuple[str, ...]] = {
        "winsorize": ("std=",),
        "hump": ("hump=",),
        "tail": ("lower=", "upper=", "newval="),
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

    for arg_str in _extract_func_calls(expr, "group_mean"):
        args = _split_top_args(arg_str)
        if len(args) != 3:
            errors.append(f"FE02: group_mean() requires 3 arguments (x, weight, group), got {len(args)}")
            rules.append("FE02")

    for gop in _GROUP_OPS:
        for arg_str in _extract_func_calls(expr, gop):
            args = _split_top_args(arg_str)
            if not args:
                continue
            grp_arg = args[2] if gop == "group_mean" and len(args) >= 3 else (args[1] if len(args) >= 2 else "")
            if re.fullmatch(r"pv13_[a-zA-Z0-9_]+", grp_arg.strip(), re.IGNORECASE):
                errors.append(f"FE03: relation grouping field '{grp_arg.strip()}' must be wrapped with densify({grp_arg.strip()})")
                rules.append("FE03")

    for m in _BARE_VEC_FIELD_RE.finditer(expr):
        tok = m.group(1)
        if tok.lower() not in {"vec_avg", "vec_sum", "vec_max", "vec_min", "vec_stddev", "vec_count", "vec_range"}:
            errors.append(f"FE04: vector field '{tok}' must be reduced via vec_avg()/vec_sum()")
            rules.append("FE04")
    _bare_op_vars = {
        tok.lower()
        for tok in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b(?!\s*\()", expr)
        if tok.lower() in {"vec_avg", "vec_sum", "vec_max", "vec_min", "vec_stddev", "vec_count", "vec_range"}
    }
    if _bare_op_vars:
        errors.append(f"FE04: bare operator token(s) used as variables: {sorted(_bare_op_vars)}")
        rules.append("FE04")
    for _id_tok in set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b(?!\s*\()", expr)):
        if _NON_ALPHA_EVENT_FIELD_RE.search(_id_tok):
            errors.append(f"FE04: non-alpha event/metadata field '{_id_tok}' rejected")
            rules.append("FE04")

    if re.search(r"/\s*0(?:\.0+)?(?![0-9.])", expr):
        errors.append("FE05: literal division by zero")
        rules.append("FE05")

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
        effective_gold_ops = get_effective_gold_operators() | GOLD_UNLOCKED_OPERATORS
        locked_gold = sorted({c for c in calls if c.lower() not in effective_gold_ops})
        if locked_gold:
            errors.append(f"FE08: locked non-Gold Consultant operator(s): {locked_gold}")
            rules.append("FE08")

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

    sci_hits = _SCI_NOTATION_RE.findall(expr)
    if sci_hits:
        errors.append(f"FE13: scientific notation literal(s) prohibited in FastExpr: {sorted(set(sci_hits))}")
        rules.append("FE13")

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
        if "decay" in sett and sett.get("decay") is not None:
            _d_raw = sett.get("decay")
            if isinstance(_d_raw, bool):
                errors.append(f"FE11: invalid boolean decay '{_d_raw}'")
                rules.append("FE11")
            else:
                try:
                    _d_val = float(_d_raw)
                    if not math.isfinite(_d_val) or _d_val < 0.0 or _d_val > 512.0:
                        errors.append(f"FE11: decay={_d_raw} outside valid [0, 512] range")
                        rules.append("FE11")
                except (TypeError, ValueError):
                    errors.append(f"FE11: non-numeric decay '{_d_raw}'")
                    rules.append("FE11")
        if "delay" in sett and sett.get("delay") is not None:
            _dl_raw = sett.get("delay")
            if isinstance(_dl_raw, bool):
                errors.append(f"FE11: invalid boolean delay '{_dl_raw}'")
                rules.append("FE11")
            else:
                try:
                    _dl_val = int(_dl_raw)
                    if _dl_val not in (0, 1) or float(_dl_raw) != float(_dl_val):
                        errors.append(f"FE11: delay={_dl_raw} must be 0 or 1")
                        rules.append("FE11")
                except (TypeError, ValueError):
                    errors.append(f"FE11: non-integer delay '{_dl_raw}'")
                    rules.append("FE11")

    _has_fast_delta = bool(_FAST_DELTA_RE.search(expr))
    if not _has_fast_delta:
        for _td_call in _extract_func_calls(expr, "ts_delta"):
            _td_args = _split_top_args(_td_call)
            if len(_td_args) >= 2 and _td_args[1].isdigit() and 1 <= int(_td_args[1]) <= 5:
                _has_fast_delta = True
                break
    if (
        _has_fast_delta
        and "ts_decay_linear" not in expr.lower()
        and "hump(" not in expr.lower()
        and "ts_target_tvr_decay(" not in expr.lower()
    ):
        try:
            raw_decay = float(sett.get("decay", 0) or 0) if sett else 0.0
            decay_val = int(raw_decay) if math.isfinite(raw_decay) else 0
        except (TypeError, ValueError, OverflowError):
            decay_val = 0
        if decay_val < 6:
            warnings.append(f"FE12: short-window ts_delta with decay={decay_val}<6 and no ts_decay_linear/hump risks >90% turnover")
            rules.append("FE12")

    if sett and "maxTrade" in sett:
        _reg_u = str(sett.get("region") or "").strip().upper()
        _mt = str(sett.get("maxTrade") or "OFF").strip().upper()
        if _reg_u in ("ASI", "JPN", "CHN", "KOR", "TWN", "HKG") and _mt != "ON":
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

    if re.search(r"\b(?:rank|group_rank)\s*\(\s*(?:ts_decay_linear\s*\(\s*)?vector_neut\s*\(", expr, flags=re.IGNORECASE):
        warnings.append("FE18: rank/group_rank(vector_neut(...)) breaks linear orthogonality; wrap vector_neut outside rank/group_rank or use zscore")
        rules.append("FE18")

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

    if has_nested_turnover_wrapper(expr):
        errors.append("FE20: nested ts_target_tvr_decay()/hump() turnover wrapper prohibited")
        rules.append("FE20")

    _uni_unit_m = _UNIVERSE_UNIT_ARG_RE.search(expr) or _UNIVERSE_UNIT_MULTIARG_RE.search(expr)
    if _uni_unit_m:
        errors.append(
            f"FE21: universe membership field '{_uni_unit_m.group(1)}' has Unit[Universe] and cannot be cross-sectionally ranked/scaled"
        )
        rules.append("FE21")

    _fe22_stripped = re.sub(r"(['\"])(?:\\.|(?!\1).)*\1", " ", expr)
    _fe22_stripped = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\s*=", " ", _fe22_stripped)
    _fe22_toks = {t.lower() for t in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b(?!\s*\()", _fe22_stripped)}
    _fe22_banned_bare = {
        "adj_net_income_median",
        "fnd6_ebit",
        "inventory",
        "sue",
        "payables",
        "receivables",
        "sga",
        "working_capital",
        "short_interest",
        "pv98_cap_10",
        "pv63_d1_vwbi",
        "pv48_r3000e_subs_cur",
        "pv64_out_stal_rcode",
    }
    _fe22_bare_hits = sorted(_fe22_toks & _fe22_banned_bare)
    _fe22_trunc_hits = sorted(t for t in _fe22_toks if t.startswith(("pv52_yse_", "pv52_asdaq_")))
    _fe22_all_hits = _fe22_bare_hits + _fe22_trunc_hits
    if _fe22_all_hits:
        errors.append(f"FE22: unavailable/corrupted field(s) {_fe22_all_hits[:5]} blocked")
        rules.append("FE22")

    if sett:
        _fe22_reg = str(sett.get("region") or "").strip().upper()
        try:
            _fe22_dly = int(sett.get("delay")) if sett.get("delay") is not None else 1
        except (TypeError, ValueError):
            _fe22_dly = 1
        if "bonus_share_rate" in _fe22_toks and (_fe22_reg != "CHN" or _fe22_dly == 0):
            errors.append(f"FE22: 'bonus_share_rate' is only valid in CHN delay=1 (got {_fe22_reg} d={_fe22_dly})")
            rules.append("FE22")
        if "bookvalue_ps" in _fe22_toks and (_fe22_dly == 0 or _fe22_reg in {"CHN", "IND", "GBR", "DEU", "AMR"}):
            errors.append(f"FE22: 'bookvalue_ps' unavailable for ({_fe22_reg}, delay={_fe22_dly})")
            rules.append("FE22")
        if "fnd6_oancf" in _fe22_toks and _fe22_dly == 0:
            errors.append(f"FE22: 'fnd6_oancf' unavailable for ({_fe22_reg}, delay=0); use cashflow_op")
            rules.append("FE22")
        if _fe22_reg and _fe22_reg != "USA":
            _usa_univ_hits = sorted(_fe22_toks & {"topsp500", "top200", "top500", "top1000", "top2000", "top3000"})
            if _usa_univ_hits:
                errors.append(f"FE22: USA universe flag(s) {_usa_univ_hits} invalid in region {_fe22_reg}")
                rules.append("FE22")
        _banned_reg_ds = {
            "JPN": ("fnd109",),
            "EUR": ("fnd17", "anl8"),
            "ASI": ("mdl68", "anl4"),
        }
        _reg_ban_pfx = _banned_reg_ds.get(_fe22_reg, ())
        if _reg_ban_pfx:
            _ban_hits = sorted(
                t for t in _fe22_toks
                if any(t == p or t.startswith(f"{p}_") for p in _reg_ban_pfx)
            )
            if _ban_hits:
                errors.append(f"FE22: Gold-locked/banned dataset field(s) {_ban_hits[:3]} blocked in region {_fe22_reg}")
                rules.append("FE22")
        _banned_reg_dly = {
            ("USA", 0): ("fnd6_oancf", "bookvalue_ps", "bonus_share_rate", "fnd6_ebit", "fnd110_kic", "fnd110_calendar_year"),
            ("CHN", 0): ("bonus_share_rate", "bookvalue_ps"),
        }
        _rd_ban = set(_banned_reg_dly.get((_fe22_reg, _fe22_dly), ()))
        _rd_hits = sorted(_fe22_toks & _rd_ban)
        if _rd_hits:
            errors.append(f"FE22: field(s) {_rd_hits[:3]} quarantined for ({_fe22_reg}, delay={_fe22_dly})")
            rules.append("FE22")
        if _fe22_reg == "USA" and _fe22_dly == 0:
            _fnd110_hits = sorted(t for t in _fe22_toks if t.startswith("fnd110_") or t == "fundamental110")
            if _fnd110_hits:
                errors.append(f"FE22: fundamental110 field(s) {_fnd110_hits[:3]} blocked for (USA, delay=0)")
                rules.append("FE22")

    _fe23_stmts: list[str] = []
    _fe23_buf: list[str] = []
    _fe23_d = 0
    _fe23_q: str | None = None
    for _fi, _fc in enumerate(expr):
        if _fe23_q:
            _fe23_buf.append(_fc)
            if _fc == _fe23_q and (_fi == 0 or expr[_fi - 1] != "\\"):
                _fe23_q = None
            continue
        if _fc in ('"', "'"):
            _fe23_q = _fc
            _fe23_buf.append(_fc)
        elif _fc in "([":
            _fe23_d += 1
            _fe23_buf.append(_fc)
        elif _fc in ")]":
            _fe23_d = max(0, _fe23_d - 1)
            _fe23_buf.append(_fc)
        elif _fc == ";" and _fe23_d == 0:
            _s_part = "".join(_fe23_buf).strip()
            if _s_part:
                _fe23_stmts.append(_s_part)
            _fe23_buf = []
        else:
            _fe23_buf.append(_fc)
    _fe23_tail = "".join(_fe23_buf).strip()
    if _fe23_tail:
        _fe23_stmts.append(_fe23_tail)
    if _fe23_stmts:
        def _fe23_strip_expr(_raw: str) -> str:
            _cur = _raw.strip()
            while True:
                _eq_m = re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*=(?!=)\s*(.+)$", _cur, flags=re.DOTALL)
                if _eq_m:
                    _cur = _eq_m.group(1).strip()
                    continue
                if _cur.startswith(("+", "-")):
                    _cur = _cur[1:].strip()
                    continue
                if _cur.startswith("(") and _cur.endswith(")"):
                    _d_chk = 0
                    _q_chk: str | None = None
                    _wraps = True
                    for _ci, _cc in enumerate(_cur):
                        if _q_chk:
                            if _cc == _q_chk and (_ci == 0 or _cur[_ci - 1] != "\\"):
                                _q_chk = None
                            continue
                        if _cc in ('"', "'"):
                            _q_chk = _cc
                        elif _cc == "(":
                            _d_chk += 1
                        elif _cc == ")":
                            _d_chk -= 1
                            if _d_chk == 0 and _ci < len(_cur) - 1:
                                _wraps = False
                                break
                    if _wraps and _d_chk == 0 and _q_chk is None:
                        _cur = _cur[1:-1].strip()
                        continue
                break
            return _cur

        _fe23_bare_grp_re = re.compile(
            r"(?:sector|industry|subindustry|market|country|exchange|currency|country_iso|exchange_code|pv13_h_f[0-9]_[A-Za-z0-9_]+)",
            flags=re.IGNORECASE,
        )

        def _fe23_classify_group_unit(_val: str, _grp_vars: set[str]) -> str:
            _v = _fe23_strip_expr(_val)
            _grp_call = re.match(r"^(densify|bucket|group_cartesian_product)\s*\(", _v, flags=re.IGNORECASE)
            if _grp_call and _v.endswith(")"):
                _d_call = 0
                _q_call: str | None = None
                _end_match = True
                _sub = _v[_grp_call.end() - 1:]
                for _ci, _cc in enumerate(_sub):
                    if _q_call:
                        if _cc == _q_call and (_ci == 0 or _sub[_ci - 1] != "\\"):
                            _q_call = None
                        continue
                    if _cc in ('"', "'"):
                        _q_call = _cc
                    elif _cc == "(":
                        _d_call += 1
                    elif _cc == ")":
                        _d_call -= 1
                        if _d_call == 0 and _ci < len(_sub) - 1:
                            _end_match = False
                            break
                if _end_match and _d_call == 0 and _q_call is None:
                    return f"top-level {_grp_call.group(1)}() returns Unit[Group]"
            if _fe23_bare_grp_re.fullmatch(_v):
                return f"bare grouping field '{_v}' returns Unit[Group]"
            if _v.lower() in _grp_vars:
                return f"variable '{_v}' holds Unit[Group]"
            return ""

        _fe23_grp_vars: set[str] = set()
        for _stmt in _fe23_stmts[:-1]:
            _am = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)\s*(.+)$", _stmt.strip(), flags=re.DOTALL)
            if _am:
                _lhs = _am.group(1).strip().lower()
                _rhs = _am.group(2).strip()
                if _fe23_classify_group_unit(_rhs, _fe23_grp_vars):
                    _fe23_grp_vars.add(_lhs)
                else:
                    _fe23_grp_vars.discard(_lhs)
        _fe23_reason = _fe23_classify_group_unit(_fe23_stmts[-1], _fe23_grp_vars)
        if _fe23_reason:
            errors.append(f"FE23: expression ends with group unit value ({_fe23_reason})")
            rules.append("FE23")

    if "ts_quantile(" in expr.lower():
        for _tq_m in re.finditer(r"\bts_quantile\s*\(", expr, re.IGNORECASE):
            _start = _tq_m.end()
            _depth = 1
            _cur = _start
            _args: list[str] = []
            _seg_start = _start
            while _cur < len(expr) and _depth > 0:
                _ch = expr[_cur]
                if _ch == "(":
                    _depth += 1
                elif _ch == ")":
                    _depth -= 1
                    if _depth == 0:
                        _args.append(expr[_seg_start:_cur].strip())
                elif _ch == "," and _depth == 1:
                    _args.append(expr[_seg_start:_cur].strip())
                    _seg_start = _cur + 1
                _cur += 1
            if len(_args) >= 3:
                _a3 = _args[2]
                if "=" not in _a3 and re.match(r"^[+-]?\d+(?:\.\d+)?$", _a3):
                    errors.append(f"FE24: ts_quantile positional arg 3 must be driver string, not numeric '{_a3}'")
                    rules.append("FE24")
                    break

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


_NON_ALPHA_EVENT_FIELD_RE = re.compile(
    r"(?:_is_active\b|_filer\b|_status\b|_flag\b|transtime|msgtype|checksum)",
    re.IGNORECASE,
)
_UNIVERSE_FIELD_TOKEN_PATTERN = (
    r"(top200|top500|top1000|top2000|top3000|topsp500|minvol1m|illiquid_minvol1m|in_universe"
    r"|top_\d+_[a-z0-9_]*(?:grouping|cluster|univ)[a-z0-9_]*|[a-z0-9_]*_grouping_\d+(?:_clusters?)?)"
)
_UNIVERSE_UNIT_ARG_RE = re.compile(
    r"\b(?:rank|ts_rank|zscore|ts_zscore|scale|group_rank|group_zscore|group_neutralize|quantile|winsorize|signed_power|ts_delta|ts_mean|ts_corr|ts_covariance|ts_regression|ts_backfill|ts_av_diff|ts_ir)\s*\(\s*[+-]?\s*"
    + _UNIVERSE_FIELD_TOKEN_PATTERN
    + r"\s*(?:,|\))",
    re.IGNORECASE,
)
_UNIVERSE_UNIT_MULTIARG_RE = re.compile(
    r"\b(?:ts_corr|ts_covariance|ts_regression|ts_backfill|ts_av_diff|ts_ir)\s*\([^()]*,\s*[+-]?\s*"
    + _UNIVERSE_FIELD_TOKEN_PATTERN
    + r"\s*(?:,|\))",
    re.IGNORECASE,
)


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
