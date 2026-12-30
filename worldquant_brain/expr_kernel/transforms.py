from __future__ import annotations

import re
from typing import Callable

from worldquant_brain.expr_kernel.analyzer import split_last_semicolon_stmt, strip_outer_parens
from worldquant_brain.expr_kernel.ast_nodes import CallNode, SeqNode
from worldquant_brain.expr_kernel.parser import FastExprSyntaxError, parse_ast

BASE_PV_FIELDS: frozenset[str] = frozenset({
    "open", "high", "low", "close", "volume", "returns", "vwap", "cap", "adv20", "sharesout",
})


def wrap_last_statement(expr: str, wrapper_fn: Callable[[str], str]) -> str:
    prefix, tail = split_last_semicolon_stmt(expr)
    if not tail:
        return str(expr or "").strip()
    wrapped = wrapper_fn(tail)
    return f"{prefix}; {wrapped}" if prefix else wrapped


def _top_call_name(stmt: str) -> str:
    try:
        node = parse_ast(stmt)
    except FastExprSyntaxError:
        return ""
    if isinstance(node, SeqNode) and node.statements:
        node = node.statements[-1]
    if isinstance(node, CallNode):
        return node.func.lower()
    return ""


def winsorize_expr(expr: str, *, std: float = 3.0) -> str:
    def _fn(tail: str) -> str:
        t = strip_outer_parens(tail)
        if _top_call_name(t) == "winsorize":
            return tail
        return f"winsorize({t}, std={std})"
    return wrap_last_statement(expr, _fn)


def zscore_expr(expr: str) -> str:
    def _fn(tail: str) -> str:
        t = strip_outer_parens(tail)
        if _top_call_name(t) == "zscore":
            return tail
        return f"zscore({t})"
    return wrap_last_statement(expr, _fn)


def group_neutralize_expr(expr: str, group: str = "subindustry") -> str:
    def _fn(tail: str) -> str:
        t = strip_outer_parens(tail)
        if _top_call_name(t) == "group_neutralize":
            return tail
        return f"group_neutralize({t}, {group})"
    return wrap_last_statement(expr, _fn)


def decay_linear_expr(expr: str, window: int = 6) -> str:
    def _fn(tail: str) -> str:
        t = strip_outer_parens(tail)
        if _top_call_name(t) in ("ts_decay_linear", "hump", "ts_target_tvr_decay"):
            return tail
        return f"ts_decay_linear({t}, {int(window)})"
    return wrap_last_statement(expr, _fn)


def sign_flip_expr(expr: str) -> str:
    def _fn(tail: str) -> str:
        t = tail.strip()
        if t.startswith("-(") and t.endswith(")"):
            unwrapped = strip_outer_parens(t[1:])
            return unwrapped
        if t.startswith("-") and not t.startswith("-("):
            return t[1:].strip()
        return f"-({t})"
    return wrap_last_statement(expr, _fn)


def swap_group_token(expr: str, target_group: str) -> str:
    for g in ("subindustry", "industry", "sector", "country"):
        if g == target_group:
            continue
        pattern = rf"\b{re.escape(g)}\b"
        if re.search(pattern, expr):
            return re.sub(pattern, target_group, expr, count=1)
    return expr


def orthogonalize_expr(expr: str, factor_expr: str = "ts_zscore(returns, 20)") -> str:
    prefix, tail = split_last_semicolon_stmt(expr)
    low = tail.lower()
    full_low = str(expr or "").lower()

    def _join(new_tail: str) -> str:
        return f"{prefix}; {new_tail}" if prefix else new_tail

    if "vector_neut(" in full_low:
        if low.startswith("group_neutralize(winsorize(zscore("):
            if "quantile(" not in low:
                return _join(f"quantile({tail}, driver=gaussian, sigma=1.0)")
            return _join(f"signed_power(zscore({tail}), 1.5)")
        if low.startswith("winsorize(zscore("):
            if "group_neutralize(" not in low:
                return _join(f"group_neutralize({tail}, subindustry)")
            if "quantile(" not in low:
                return _join(f"quantile({tail}, driver=gaussian, sigma=1.0)")
            return str(expr or "").strip()
        if low.startswith("group_neutralize("):
            if "winsorize(" in low and "zscore(" in low:
                return _join(f"quantile({tail}, driver=gaussian, sigma=1.0)") if "quantile(" not in low else str(expr or "").strip()
            if "winsorize(" in low:
                return _join(f"zscore({tail})")
            if "zscore(" in low:
                return _join(f"winsorize({tail}, std=3.0)")
            return _join(f"winsorize(zscore({tail}), std=3.0)")
        if low.startswith("quantile(") or low.startswith("hump("):
            return _join(f"group_neutralize({tail}, subindustry)") if "group_neutralize(" not in low else str(expr or "").strip()
        if low.startswith("winsorize("):
            return _join(f"zscore({tail})") if "zscore(" not in low else _join(f"group_neutralize({tail}, subindustry)")
        if low.startswith("zscore("):
            return _join(f"winsorize({tail}, std=3.0)") if "winsorize(" not in low else _join(f"group_neutralize({tail}, subindustry)")
        return _join(f"group_neutralize(winsorize(zscore({tail}), std=3.0), subindustry)")

    f_ref = str(factor_expr or "").strip()
    f_low = f_ref.lower()
    if (
        not f_ref
        or ";" in f_ref
        or f_low == full_low
        or f_low == low
        or len(f_ref) > 160
        or any(op in f_low for op in ("ts_target_tvr_decay(", "hump(", "trade_when(", "vector_neut("))
    ):
        f_ref = "ts_zscore(returns, 20)"
    base = f"vector_neut({tail}, {f_ref})"
    top = _top_call_name(tail)
    wrapped = base if top == "zscore" else f"zscore({base})"
    if top != "winsorize" and not low.startswith("winsorize("):
        wrapped = f"winsorize({wrapped}, std=3.0)"
    return _join(wrapped)


def non_pv_fields(fields: frozenset[str] | set[str]) -> frozenset[str]:
    return frozenset(f.lower() for f in fields if f.lower() not in BASE_PV_FIELDS)
