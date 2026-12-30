from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from worldquant_brain.expr_kernel.ast_nodes import (
    AssignNode,
    BinOpNode,
    CallNode,
    ExprNode,
    KwArgNode,
    NumberLit,
    SeqNode,
    UnaryOpNode,
)
from worldquant_brain.expr_kernel.parser import FastExprSyntaxError, parse_ast, tokenize_fastexpr


@dataclass(frozen=True)
class SyntaxValidationResult:
    ok: bool
    errors: Tuple[str, ...]
    rules_triggered: Tuple[str, ...]


def validate_syntax(expr: str) -> SyntaxValidationResult:
    s = str(expr or "").strip()
    if not s:
        return SyntaxValidationResult(False, ("FE10: empty expression",), ("FE10",))
    errors = []
    rules = []
    try:
        tokenize_fastexpr(s)
        parse_ast(s)
    except FastExprSyntaxError as exc:
        errors.append(f"FE10: {exc}")
        rules.append("FE10")
    return SyntaxValidationResult(not errors, tuple(errors), tuple(dict.fromkeys(rules)))


def extract_non_backfill_max_window(expr: str, *, exclude_ops: Tuple[str, ...] = ("ts_backfill",)) -> int:
    excl = {op.lower() for op in exclude_ops}
    try:
        node = parse_ast(expr)
    except FastExprSyntaxError:
        return 0
    best = 0

    def _walk(cur: ExprNode) -> None:
        nonlocal best
        if isinstance(cur, CallNode):
            fn_l = cur.func.lower()
            if fn_l in excl:
                if cur.args:
                    _walk(cur.args[0])
                return
            if fn_l.startswith("ts_") or fn_l in ("decay_linear", "days_from_last_change", "hump_decay"):
                for arg in cur.args[1:]:
                    if isinstance(arg, NumberLit):
                        try:
                            val = int(float(arg.raw))
                            if 0 < val <= 2000 and val > best:
                                best = val
                        except ValueError:
                            continue
            for arg in cur.args:
                _walk(arg)
        elif isinstance(cur, (KwArgNode, AssignNode)):
            _walk(cur.value)
        elif isinstance(cur, UnaryOpNode):
            _walk(cur.operand)
        elif isinstance(cur, BinOpNode):
            _walk(cur.left)
            _walk(cur.right)
        elif isinstance(cur, SeqNode):
            for st in cur.statements:
                _walk(st)

    _walk(node)
    return best
