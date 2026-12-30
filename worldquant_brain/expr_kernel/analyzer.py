from __future__ import annotations

import hashlib
from typing import Dict, List, Set, Tuple

from worldquant_brain.expr_kernel.ast_nodes import (
    AssignNode,
    BinOpNode,
    CallNode,
    ExprNode,
    IdentNode,
    KwArgNode,
    NumberLit,
    SeqNode,
    StringLit,
    UnaryOpNode,
    compute_ast_depth,
)
from worldquant_brain.expr_kernel.parser import FastExprSyntaxError, parse_ast

NON_FIELD_KEYWORDS: frozenset[str] = frozenset({
    "subindustry", "industry", "sector", "market", "country", "exchange",
    "std", "driver", "gaussian", "uniform", "cauchy", "true", "false", "nan",
    "hump", "target_tvr", "lambda_min", "lambda_max", "lag", "rettype",
    "filter", "scale", "range", "buckets", "sigma", "k", "dense", "ignore",
    "reverse", "strict", "weighted", "equal", "linear", "newval", "lower",
    "upper", "constant", "days", "skip", "pct", "mode", "longscale", "shortscale",
    "rate", "usestd", "limit",
})

DECAY_WRAPPER_OPS: frozenset[str] = frozenset({"ts_decay_linear", "decay_linear"})


def split_last_semicolon_stmt(expr: str) -> Tuple[str, str]:
    s = str(expr or "").strip()
    if ";" not in s:
        return "", s
    depth = 0
    in_q: str | None = None
    last_semi = -1
    for idx, ch in enumerate(s):
        if in_q is not None:
            if ch == in_q and (idx == 0 or s[idx - 1] != "\\"):
                in_q = None
            continue
        if ch in ("'", '"'):
            in_q = ch
        elif ch == "(":
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
        elif ch == ";" and depth == 0:
            last_semi = idx
    if last_semi < 0:
        return "", s
    prefix = s[:last_semi].strip()
    tail = s[last_semi + 1 :].strip()
    return (prefix, tail) if tail else ("", s)


def strip_outer_parens(expr: str) -> str:
    cur = str(expr or "").strip()
    while cur.startswith("(") and cur.endswith(")"):
        depth = 0
        in_q: str | None = None
        wraps = True
        for i, ch in enumerate(cur):
            if in_q is not None:
                if ch == in_q and (i == 0 or cur[i - 1] != "\\"):
                    in_q = None
                continue
            if ch in ("'", '"'):
                in_q = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(cur) - 1:
                    wraps = False
                    break
        if wraps and depth == 0 and in_q is None:
            cur = cur[1:-1].strip()
        else:
            break
    return cur


def _collect_locals(node: ExprNode, out: Set[str]) -> None:
    if isinstance(node, AssignNode):
        out.add(node.target.lower())
        _collect_locals(node.value, out)
    elif isinstance(node, SeqNode):
        for st in node.statements:
            _collect_locals(st, out)
    elif isinstance(node, CallNode):
        for a in node.args:
            _collect_locals(a, out)
    elif isinstance(node, BinOpNode):
        _collect_locals(node.left, out)
        _collect_locals(node.right, out)
    elif isinstance(node, (UnaryOpNode, KwArgNode)):
        _collect_locals(node.operand if isinstance(node, UnaryOpNode) else node.value, out)


def extract_local_vars(expr: str) -> frozenset[str]:
    try:
        node = parse_ast(expr)
    except FastExprSyntaxError:
        return frozenset()
    out: Set[str] = set()
    _collect_locals(node, out)
    return frozenset(out)


def extract_operator_counts(expr: str) -> Dict[str, int]:
    try:
        node = parse_ast(expr)
    except FastExprSyntaxError:
        return {}
    counts: Dict[str, int] = {}

    def _walk(cur: ExprNode) -> None:
        if isinstance(cur, CallNode):
            key = cur.func.lower()
            counts[key] = counts.get(key, 0) + 1
            for a in cur.args:
                _walk(a)
        elif isinstance(cur, BinOpNode):
            _walk(cur.left)
            _walk(cur.right)
        elif isinstance(cur, UnaryOpNode):
            _walk(cur.operand)
        elif isinstance(cur, (KwArgNode, AssignNode)):
            _walk(cur.value)
        elif isinstance(cur, SeqNode):
            for st in cur.statements:
                _walk(st)

    _walk(node)
    return counts


def extract_data_fields(expr: str) -> List[str]:
    try:
        node = parse_ast(expr)
    except FastExprSyntaxError:
        return []
    locals_set: Set[str] = set()
    _collect_locals(node, locals_set)
    found: List[str] = []
    seen: Set[str] = set()

    def _walk(cur: ExprNode) -> None:
        if isinstance(cur, IdentNode):
            low = cur.name.lower()
            if low not in locals_set and low not in NON_FIELD_KEYWORDS and low not in seen:
                seen.add(low)
                found.append(low)
        elif isinstance(cur, CallNode):
            for a in cur.args:
                _walk(a)
        elif isinstance(cur, BinOpNode):
            _walk(cur.left)
            _walk(cur.right)
        elif isinstance(cur, UnaryOpNode):
            _walk(cur.operand)
        elif isinstance(cur, (KwArgNode, AssignNode)):
            _walk(cur.value)
        elif isinstance(cur, SeqNode):
            for st in cur.statements:
                _walk(st)

    _walk(node)
    return found


def ast_depth(expr: str) -> int:
    try:
        return compute_ast_depth(parse_ast(expr))
    except FastExprSyntaxError:
        return 0


def _normalize_node(node: ExprNode, *, replace_nums: bool) -> str:
    if isinstance(node, NumberLit):
        return "#" if replace_nums else node.raw
    if isinstance(node, StringLit):
        return node.raw.lower()
    if isinstance(node, IdentNode):
        return node.name.lower()
    if isinstance(node, KwArgNode):
        return f"{node.name.lower()}={_normalize_node(node.value, replace_nums=replace_nums)}"
    if isinstance(node, UnaryOpNode):
        return f"{node.op}{_normalize_node(node.operand, replace_nums=replace_nums)}"
    if isinstance(node, BinOpNode):
        return f"({_normalize_node(node.left, replace_nums=replace_nums)}{node.op}{_normalize_node(node.right, replace_nums=replace_nums)})"
    if isinstance(node, AssignNode):
        return f"{node.target.lower()}={_normalize_node(node.value, replace_nums=replace_nums)}"
    if isinstance(node, CallNode):
        fn = node.func.lower()
        args_s = [_normalize_node(a, replace_nums=replace_nums) for a in node.args]
        return f"{fn}({','.join(args_s)})"
    if isinstance(node, SeqNode):
        return ";".join(_normalize_node(s, replace_nums=replace_nums) for s in node.statements)
    return ""


def _unwrap_decay(node: ExprNode) -> ExprNode:
    cur = node
    while isinstance(cur, CallNode) and cur.func.lower() in DECAY_WRAPPER_OPS and cur.args:
        cur = cur.args[0]
    return cur


def canonical_expression(expr: str) -> str:
    try:
        node = parse_ast(expr)
    except FastExprSyntaxError:
        return str(expr or "").strip().lower()
    return _normalize_node(node, replace_nums=False)


def structural_skeleton(expr: str) -> str:
    try:
        node = parse_ast(expr)
    except FastExprSyntaxError:
        return str(expr or "").strip().lower()
    if isinstance(node, SeqNode) and node.statements:
        prefix = [_normalize_node(s, replace_nums=True) for s in node.statements[:-1]]
        tail = _unwrap_decay(node.statements[-1])
        return ";".join((*prefix, _normalize_node(tail, replace_nums=True)))
    return _normalize_node(_unwrap_decay(node), replace_nums=True)


def canonical_hash(expr: str) -> str:
    return hashlib.sha256(canonical_expression(expr).encode("utf-8")).hexdigest()[:24]


def structural_hash(expr: str) -> str:
    return hashlib.sha256(structural_skeleton(expr).encode("utf-8")).hexdigest()[:24]
