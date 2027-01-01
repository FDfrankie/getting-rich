from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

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
)


@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    pos: int


class FastExprSyntaxError(ValueError):
    def __init__(self, message: str, pos: int = 0) -> None:
        super().__init__(message)
        self.pos = pos


def tokenize_fastexpr(expr: str) -> List[Token]:
    s = str(expr or "")
    n = len(s)
    i = 0
    tokens: List[Token] = []
    paren_depth = 0
    while i < n:
        ch = s[i]
        if ch.isspace():
            i += 1
            continue
        if ch in ("{", "}"):
            raise FastExprSyntaxError(f"Unexpected brace character '{ch}' (template leak)", i)
        if ch in ('"', "'"):
            quote = ch
            start = i
            i += 1
            escaped = False
            closed = False
            while i < n:
                c2 = s[i]
                if escaped:
                    escaped = False
                elif c2 == "\\":
                    escaped = True
                elif c2 == quote:
                    i += 1
                    closed = True
                    break
                i += 1
            if not closed:
                raise FastExprSyntaxError("Unclosed string literal", start)
            tokens.append(Token("STRING", s[start:i], start))
            continue
        two = s[i : i + 2]
        if two in ("==", "!=", "<=", ">=", "&&", "||"):
            tokens.append(Token("OP", two, i))
            i += 2
            continue
        if ch == "(":
            paren_depth += 1
            tokens.append(Token("LPAREN", ch, i))
            i += 1
            continue
        if ch == ")":
            paren_depth -= 1
            if paren_depth < 0:
                raise FastExprSyntaxError("Unbalanced parentheses", i)
            tokens.append(Token("RPAREN", ch, i))
            i += 1
            continue
        if ch == ";":
            if paren_depth > 0:
                raise FastExprSyntaxError("Semicolon statement separator inside parentheses", i)
            tokens.append(Token("SEMI", ch, i))
            i += 1
            continue
        if ch == ",":
            tokens.append(Token("COMMA", ch, i))
            i += 1
            continue
        if ch == "=":
            tokens.append(Token("EQ", ch, i))
            i += 1
            continue
        if ch in "+-*/<>!^?:":
            tokens.append(Token("OP", ch, i))
            i += 1
            continue
        if ch.isdigit() or (ch == "." and i + 1 < n and s[i + 1].isdigit()):
            start = i
            has_dot = ch == "."
            i += 1
            while i < n and (s[i].isdigit() or (s[i] == "." and not has_dot)):
                if s[i] == ".":
                    has_dot = True
                i += 1
            if i < n and s[i] in ("e", "E"):
                j = i + 1
                if j < n and s[j] in ("+", "-"):
                    j += 1
                if j < n and s[j].isdigit():
                    i = j
                    while i < n and s[i].isdigit():
                        i += 1
            tokens.append(Token("NUMBER", s[start:i], start))
            continue
        if ch.isalpha() or ch == "_":
            start = i
            i += 1
            while i < n and (s[i].isalnum() or s[i] == "_"):
                i += 1
            tokens.append(Token("IDENT", s[start:i], start))
            continue
        raise FastExprSyntaxError(f"Unexpected character '{ch}'", i)
    if paren_depth != 0:
        raise FastExprSyntaxError("Unbalanced parentheses", n)
    return tokens


class _Parser:
    def __init__(self, tokens: List[Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def _peek(self, offset: int = 0) -> Optional[Token]:
        idx = self.pos + offset
        if 0 <= idx < len(self.tokens):
            return self.tokens[idx]
        return None

    def _eat(self) -> Token:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse_program(self) -> ExprNode:
        stmts: List[ExprNode] = []
        while self._peek() is not None:
            while self._peek() is not None and self._peek().kind == "SEMI":
                self._eat()
            if self._peek() is None:
                break
            stmts.append(self._parse_stmt())
            if self._peek() is not None:
                if self._peek().kind == "SEMI":
                    self._eat()
                else:
                    t = self._peek()
                    raise FastExprSyntaxError(f"Expected ';' or end of expression, got '{t.value}'", t.pos)
        if not stmts:
            raise FastExprSyntaxError("Empty expression", 0)
        if isinstance(stmts[-1], AssignNode):
            raise FastExprSyntaxError("Assignment cannot be the final statement", 0)
        return stmts[0] if len(stmts) == 1 else SeqNode(tuple(stmts))

    def _parse_stmt(self) -> ExprNode:
        t0 = self._peek()
        t1 = self._peek(1)
        if t0 is not None and t0.kind == "IDENT" and t1 is not None and t1.kind == "EQ":
            name = self._eat().value
            self._eat()
            val = self._parse_ternary()
            return AssignNode(name, val)
        return self._parse_ternary()

    def _parse_ternary(self) -> ExprNode:
        cond = self._parse_or()
        t = self._peek()
        if t is not None and t.kind == "OP" and t.value == "?":
            self._eat()
            yes_expr = self._parse_ternary()
            sep = self._peek()
            if sep is None or sep.value != ":":
                raise FastExprSyntaxError("Expected ':' in ternary expression", t.pos)
            self._eat()
            no_expr = self._parse_ternary()
            return CallNode("if_else", (cond, yes_expr, no_expr))
        return cond

    def _parse_or(self) -> ExprNode:
        node = self._parse_and()
        while True:
            t = self._peek()
            if t is not None and t.kind == "OP" and t.value == "||":
                self._eat()
                node = BinOpNode("||", node, self._parse_and())
            else:
                break
        return node

    def _parse_and(self) -> ExprNode:
        node = self._parse_cmp()
        while True:
            t = self._peek()
            if t is not None and t.kind == "OP" and t.value == "&&":
                self._eat()
                node = BinOpNode("&&", node, self._parse_cmp())
            else:
                break
        return node

    def _parse_cmp(self) -> ExprNode:
        node = self._parse_add()
        while True:
            t = self._peek()
            if t is not None and t.kind == "OP" and t.value in ("==", "!=", "<", "<=", ">", ">="):
                op = self._eat().value
                node = BinOpNode(op, node, self._parse_add())
            else:
                break
        return node

    def _parse_add(self) -> ExprNode:
        node = self._parse_mul()
        while True:
            t = self._peek()
            if t is not None and t.kind == "OP" and t.value in ("+", "-"):
                op = self._eat().value
                node = BinOpNode(op, node, self._parse_mul())
            else:
                break
        return node

    def _parse_mul(self) -> ExprNode:
        node = self._parse_pow()
        while True:
            t = self._peek()
            if t is not None and t.kind == "OP" and t.value in ("*", "/"):
                op = self._eat().value
                node = BinOpNode(op, node, self._parse_pow())
            else:
                break
        return node

    def _parse_pow(self) -> ExprNode:
        node = self._parse_unary()
        t = self._peek()
        if t is not None and t.kind == "OP" and t.value == "^":
            self._eat()
            node = BinOpNode("^", node, self._parse_pow())
        return node

    def _parse_unary(self) -> ExprNode:
        t = self._peek()
        if t is not None and t.kind == "OP" and t.value in ("-", "+", "!"):
            op = self._eat().value
            return UnaryOpNode(op, self._parse_unary())
        return self._parse_atom()

    def _parse_atom(self) -> ExprNode:
        t = self._peek()
        if t is None:
            raise FastExprSyntaxError("Unexpected end of expression", 0)
        if t.kind == "NUMBER":
            self._eat()
            return NumberLit(t.value)
        if t.kind == "STRING":
            self._eat()
            return StringLit(t.value)
        if t.kind == "LPAREN":
            self._eat()
            inner = self._parse_ternary()
            cl = self._peek()
            if cl is None or cl.kind != "RPAREN":
                raise FastExprSyntaxError("Unbalanced parentheses", t.pos)
            self._eat()
            return inner
        if t.kind == "IDENT":
            ident = self._eat().value
            nxt = self._peek()
            if nxt is not None and nxt.kind == "LPAREN":
                self._eat()
                args: List[ExprNode] = []
                saw_kwarg = False
                if self._peek() is not None and self._peek().kind != "RPAREN":
                    while True:
                        a0 = self._peek()
                        a1 = self._peek(1)
                        if a0 is not None and a0.kind == "IDENT" and a1 is not None and a1.kind == "EQ":
                            saw_kwarg = True
                            kw = self._eat().value
                            self._eat()
                            val = self._parse_ternary()
                            args.append(KwArgNode(kw, val))
                        else:
                            if saw_kwarg:
                                raise FastExprSyntaxError("Positional argument follows keyword argument", a0.pos if a0 else t.pos)
                            args.append(self._parse_ternary())
                        sep = self._peek()
                        if sep is not None and sep.kind == "COMMA":
                            self._eat()
                            continue
                        break
                else:
                    raise FastExprSyntaxError(f"Empty argument list in call '{ident}()'", t.pos)
                cl = self._peek()
                if cl is None or cl.kind != "RPAREN":
                    raise FastExprSyntaxError(f"Unclosed call '{ident}('", t.pos)
                self._eat()
                return CallNode(ident, tuple(args))
            return IdentNode(ident)
        raise FastExprSyntaxError(f"Unexpected token '{t.value}'", t.pos)


def parse_ast(expr: str) -> ExprNode:
    tokens = tokenize_fastexpr(expr)
    return _Parser(tokens).parse_program()


def try_parse_ast(expr: str) -> Tuple[Optional[ExprNode], Optional[str]]:
    try:
        return parse_ast(expr), None
    except FastExprSyntaxError as exc:
        return None, str(exc)
