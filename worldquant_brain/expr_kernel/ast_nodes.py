from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Union

ExprNode = Union[
    "NumberLit",
    "StringLit",
    "IdentNode",
    "KwArgNode",
    "CallNode",
    "UnaryOpNode",
    "BinOpNode",
    "AssignNode",
    "SeqNode",
]


@dataclass(frozen=True)
class NumberLit:
    raw: str

    def render(self) -> str:
        return self.raw


@dataclass(frozen=True)
class StringLit:
    raw: str

    def render(self) -> str:
        return self.raw


@dataclass(frozen=True)
class IdentNode:
    name: str

    def render(self) -> str:
        return self.name


@dataclass(frozen=True)
class KwArgNode:
    name: str
    value: ExprNode

    def render(self) -> str:
        return f"{self.name}={self.value.render()}"


@dataclass(frozen=True)
class CallNode:
    func: str
    args: Tuple[ExprNode, ...]

    def render(self) -> str:
        inner = ", ".join(a.render() for a in self.args)
        return f"{self.func}({inner})"


@dataclass(frozen=True)
class UnaryOpNode:
    op: str
    operand: ExprNode

    def render(self) -> str:
        return f"{self.op}({self.operand.render()})"


@dataclass(frozen=True)
class BinOpNode:
    op: str
    left: ExprNode
    right: ExprNode

    def render(self) -> str:
        return f"({self.left.render()} {self.op} {self.right.render()})"


@dataclass(frozen=True)
class AssignNode:
    target: str
    value: ExprNode

    def render(self) -> str:
        return f"{self.target} = {self.value.render()}"


@dataclass(frozen=True)
class SeqNode:
    statements: Tuple[ExprNode, ...]

    def render(self) -> str:
        return "; ".join(s.render() for s in self.statements)


def compute_ast_depth(node: ExprNode) -> int:
    if isinstance(node, (NumberLit, StringLit, IdentNode)):
        return 1
    if isinstance(node, (KwArgNode, UnaryOpNode, AssignNode)):
        return 1 + compute_ast_depth(node.value if hasattr(node, "value") else node.operand)
    if isinstance(node, BinOpNode):
        return 1 + max(compute_ast_depth(node.left), compute_ast_depth(node.right))
    if isinstance(node, CallNode):
        if not node.args:
            return 1
        return 1 + max(compute_ast_depth(a) for a in node.args)
    if isinstance(node, SeqNode):
        if not node.statements:
            return 0
        return max(compute_ast_depth(s) for s in node.statements)
    return 1
