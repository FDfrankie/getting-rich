from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import random
import re
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from quant_core.io_utils import atomic_write_json
from worldquant_brain.ai_tuned_triage_index import (
    _POSTING_CAP,
    _RegionDelayInvertedIndex,
    _USA_D0_DEAD_DATASETS,
    _extract_ast_tokens,
    _load_surrogate_artifact,
    _parse_region_delay,
    _score_batch_with_surrogate,
    default_surrogate_model_dir,
    default_vault_db_path,
)
from worldquant_brain.consultant_rules import get_delay_submission_thresholds
from worldquant_brain.d0_and_ast_engine import validate_usa_d0_expression
from worldquant_brain.fastexpr_linter import has_nested_turnover_wrapper, lint_fastexpr
from worldquant_brain.shared_constants import NON_FIELD_TOKENS
from worldquant_brain.superalpha_optimizer import load_cached_superalpha_sim

_logger = logging.getLogger(__name__)
_P656_AST_GENETIC_HARDENING = True


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0, *, min_val: int | None = None) -> int:
    if val is None or isinstance(val, bool):
        out = default
    else:
        try:
            f = float(val)
            out = int(f) if math.isfinite(f) else default
        except (TypeError, ValueError):
            out = default
    if min_val is not None:
        out = max(min_val, out)
    return out

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_BATCH_OUT = _REPO_ROOT / "ai_tuned_alphas" / "ai_tuned_batch_20261227_usa_d0_genetic_p585.json"
_DEFAULT_ROLLING_OUT = _REPO_ROOT / "ai_tuned_alphas" / "ai_tuned_batch_genetic_rolling.json"
_DEFAULT_REPORT_OUT = _REPO_ROOT / "data_persistence" / "ast_genetic_synthesis_p585.json"

_POISON_RE = re.compile(r"\bfnd110_[a-z0-9_]*\b|\bfundamental110\b|\bts_target_tvr_decay\b", re.IGNORECASE)
_LONG_WIN_RE = re.compile(r"\bts_[a-z0-9_]+\([^;]+,\s*(?:[6-9]\d\d|\d{4,})\s*(?:,|\))", re.IGNORECASE)

_D0_NEUTS: tuple[str, ...] = ("CROWDING", "FAST", "REVERSION_AND_MOMENTUM", "SUBINDUSTRY", "INDUSTRY")
_D1_NEUTS: tuple[str, ...] = ("CROWDING", "FAST", "REVERSION_AND_MOMENTUM", "SUBINDUSTRY", "INDUSTRY")
_UNIV_MAP: dict[str, str] = {
    "USA": "TOP3000",
    "EUR": "TOP2500",
    "ASI": "MINVOL1M",
    "GLB": "TOP3000",
    "JPN": "TOP1600",
    "CHN": "TOP2000U",
    "IND": "TOP500",
}
_MAX_TRADE_ON: frozenset[str] = frozenset({"ASI", "JPN", "CHN"})
_ORTHO_WRAPS: tuple[str, ...] = (
    "winsorize(zscore({x}), std=3.0)",
    "winsorize(rank({x}), std=3.0)",
    "winsorize(group_rank({x}, industry), std=3.0)",
    "winsorize(zscore(ts_decay_linear({x}, 5)), std=3.0)",
    "hump(winsorize(zscore({x}), std=3.0), hump=0.005)",
    "vector_neut(winsorize(zscore({x}), std=3.0), rank(returns))",
)
_TS_SMOOTH_MUTS: tuple[tuple[str, str], ...] = (
    ("ts_zscore", "ts_rank"),
    ("group_zscore", "group_rank"),
    ("ts_delta", "ts_av_diff"),
    ("ts_mean", "ts_decay_linear"),
)
_D0_WIN_MAP: dict[int, int] = {5: 10, 10: 15, 20: 25, 30: 40, 40: 60, 60: 45, 63: 40, 120: 60, 252: 120}


@dataclass
class ASTNode:
    kind: str
    value: str
    args: list[ASTNode]

    def to_expr(self) -> str:
        if self.kind == "call":
            return f"{self.value}({', '.join(a.to_expr() for a in self.args)})"
        if self.kind == "binop":
            return f"({self.args[0].to_expr()} {self.value} {self.args[1].to_expr()})"
        if self.kind == "unary":
            return f"{self.value}{self.args[0].to_expr()}"
        return self.value

    def size(self) -> int:
        return 1 + sum(a.size() for a in self.args)

    def clone(self) -> ASTNode:
        return ASTNode(self.kind, self.value, [a.clone() for a in self.args])


def _tokenize_fastexpr(expr: str) -> list[str]:
    pat = re.compile(r'"[^"]*"|\'[^\']*\'|[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|<=|>=|==|!=|[()+\-*/,<>=]')
    return pat.findall(str(expr or "").strip())


class _FastExprParser:
    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> str:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else ""

    def take(self) -> str:
        tok = self.peek()
        self.pos += 1
        return tok

    def parse_expr(self) -> ASTNode:
        return self.parse_add()

    def parse_add(self) -> ASTNode:
        node = self.parse_mul()
        while self.peek() in ("+", "-"):
            op = self.take()
            right = self.parse_mul()
            node = ASTNode("binop", op, [node, right])
        return node

    def parse_mul(self) -> ASTNode:
        node = self.parse_unary()
        while self.peek() in ("*", "/"):
            op = self.take()
            right = self.parse_unary()
            node = ASTNode("binop", op, [node, right])
        return node

    def parse_unary(self) -> ASTNode:
        if self.peek() in ("-", "+"):
            op = self.take()
            return ASTNode("unary", op, [self.parse_unary()])
        return self.parse_primary()

    def parse_primary(self) -> ASTNode:
        tok = self.peek()
        if not tok:
            return ASTNode("atom", "0", [])
        if tok == "(":
            self.take()
            inner = self.parse_expr()
            if self.peek() == ")":
                self.take()
            return inner
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", tok):
            name = self.take()
            if self.peek() == "(":
                self.take()
                args: list[ASTNode] = []
                if self.peek() != ")":
                    while True:
                        if (
                            self.pos + 1 < len(self.tokens)
                            and re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", self.peek())
                            and self.tokens[self.pos + 1] == "="
                        ):
                            kw = self.take()
                            self.take()
                            val = self.parse_expr()
                            args.append(ASTNode("atom", f"{kw}={val.to_expr()}", []))
                        else:
                            args.append(self.parse_expr())
                        if self.peek() == ",":
                            self.take()
                            continue
                        break
                if self.peek() == ")":
                    self.take()
                return ASTNode("call", name, args)
            return ASTNode("atom", name, [])
        return ASTNode("atom", self.take(), [])


def parse_fastexpr_ast(expr: str) -> ASTNode | None:
    s = str(expr or "").strip()
    if not s or ";" in s or "?" in s:
        return None
    toks = _tokenize_fastexpr(s)
    if not toks or len(toks) > 120:
        return None
    parser = _FastExprParser(toks)
    node = parser.parse_expr()
    if parser.pos != len(toks):
        return None
    return node


def _collect_signal_subtrees(node: ASTNode, out: list[ASTNode]) -> None:
    if node.kind == "call" and node.value.lower() not in ("vec_avg", "vec_sum", "ts_backfill"):
        if 2 <= node.size() <= 14:
            out.append(node)
    for arg in node.args:
        _collect_signal_subtrees(arg, out)


def _extract_core_subtree(expr: str) -> str:
    node = parse_fastexpr_ast(expr)
    if node is None:
        return ""
    cur = node
    unwrap_ops = {"winsorize", "rank", "zscore", "group_rank", "group_neutralize", "hump", "quantile", "scale", "normalize"}
    for _ in range(4):
        if cur.kind == "call" and cur.value.lower() in unwrap_ops and cur.args:
            first = cur.args[0]
            if first.kind == "atom" and "=" in first.value:
                break
            cur = first
        else:
            break
    rendered = cur.to_expr()
    return rendered if 4 <= len(rendered) <= 140 else ""


def crossover_expressions(parent_a: str, parent_b: str, rng: random.Random) -> list[str]:
    children: list[str] = []
    core_a = _extract_core_subtree(parent_a)
    core_b = _extract_core_subtree(parent_b)
    if core_a and core_b and core_a != core_b:
        children.append(f"winsorize(zscore(add(rank({core_a}), rank({core_b}))), std=3.0)")
        children.append(f"winsorize(zscore(subtract(rank({core_a}), rank({core_b}))), std=3.0)")
        children.append(f"vector_neut(winsorize(zscore({core_a}), std=3.0), winsorize(zscore({core_b}), std=3.0))")
        children.append(f"winsorize(group_rank(add(zscore({core_a}), zscore({core_b})), industry), std=3.0)")
    node_a = parse_fastexpr_ast(parent_a)
    node_b = parse_fastexpr_ast(parent_b)
    if node_a is not None and node_b is not None:
        subs_a: list[ASTNode] = []
        subs_b: list[ASTNode] = []
        _collect_signal_subtrees(node_a, subs_a)
        _collect_signal_subtrees(node_b, subs_b)
        if subs_a and subs_b:
            ca = node_a.clone()
            ca_subs: list[ASTNode] = []
            _collect_signal_subtrees(ca, ca_subs)
            if ca_subs:
                target = rng.choice(ca_subs)
                donor = rng.choice(subs_b).clone()
                if donor.value.lower() != target.value.lower():
                    target.kind, target.value, target.args = donor.kind, donor.value, donor.args
                    children.append(ca.to_expr())
    return list(dict.fromkeys(children))


def mutate_expression_orthogonal(expr: str, *, delay: int, rng: random.Random) -> list[str]:
    out: list[str] = []
    core = _extract_core_subtree(expr) or expr.strip()
    wrap = rng.choice(_ORTHO_WRAPS)
    out.append(wrap.format(x=core))
    if core.startswith("-"):
        out.append(f"winsorize(zscore({core[1:].strip()}), std=3.0)")
    else:
        out.append(f"winsorize(zscore(-({core})), std=3.0)")
    for src_op, dst_op in _TS_SMOOTH_MUTS:
        if f"{src_op}(" in expr.lower():
            swapped = re.sub(rf"\b{re.escape(src_op)}\s*\(", f"{dst_op}(", expr, count=1, flags=re.IGNORECASE)
            out.append(swapped)
            break
    if delay == 0:
        for old_w, new_w in _D0_WIN_MAP.items():
            pat = rf",\s*{old_w}\s*\)"
            if re.search(pat, expr):
                out.append(re.sub(pat, f", {new_w})", expr, count=1))
                break
    return list(dict.fromkeys(out))


def _dominates(a: Mapping[str, Any], b: Mapping[str, Any], keys: Sequence[str]) -> bool:
    ge_all = True
    gt_one = False
    for k in keys:
        va = _safe_float(a.get(k), 0.0)
        vb = _safe_float(b.get(k), 0.0)
        if va < vb - 1e-12:
            ge_all = False
            break
        if va > vb + 1e-12:
            gt_one = True
    return ge_all and gt_one


def select_pareto_frontier(
    candidates: list[dict[str, Any]],
    *,
    objective_keys: Sequence[str] = ("pass_prob", "ortho_score", "novelty_score", "low_to_score"),
    limit: int = 60,
) -> list[dict[str, Any]]:
    safe_limit = _safe_int(limit, 60, min_val=0)
    if safe_limit <= 0:
        return []
    remaining = [c for c in candidates if isinstance(c, Mapping)]
    selected: list[dict[str, Any]] = []
    while remaining and len(selected) < safe_limit:
        front_idx: list[int] = []
        for i, ci in enumerate(remaining):
            if not any(_dominates(remaining[j], ci, objective_keys) for j in range(len(remaining)) if j != i):
                front_idx.append(i)
        if not front_idx:
            break
        front = [remaining[i] for i in front_idx]
        front.sort(
            key=lambda c: (
                1 if (str(c.get("region") or "").upper() == "USA" and _safe_int(c.get("delay"), 1) == 0) else 0,
                _safe_float(c.get("pass_prob"), 0.0)
                * _safe_float(c.get("ortho_score"), 0.0)
                * (0.6 + 0.4 * _safe_float(c.get("novelty_score"), 0.0))
                * _safe_float(c.get("advisor_arm_weight"), 1.0),
            ),
            reverse=True,
        )
        for item in front:
            if len(selected) >= safe_limit:
                break
            selected.append(item)
        idx_set = set(front_idx)
        remaining = [remaining[i] for i in range(len(remaining)) if i not in idx_set]
    return selected


def _infer_seed_category(dataset_id: str, expr: str) -> str:
    ds_l = str(dataset_id or "").lower()
    if ds_l.startswith("pv") or "_pv" in ds_l:
        return "pv"
    if ds_l.startswith(("fnd", "fund")):
        return "fundamental"
    if ds_l.startswith(("anl", "analyst")):
        return "analyst"
    if ds_l.startswith(("mdl", "model")):
        return "model"
    if ds_l.startswith("opt"):
        return "option"
    ex_l = str(expr or "").lower()
    if any(k in ex_l for k in ("implied_volatility", "pcr_", "option")):
        return "option"
    if any(k in ex_l for k in ("sales", "assets", "equity", "debt", "ebitda", "cashflow", "operating_income", "fnd6_")):
        return "fundamental"
    if any(k in ex_l for k in ("close", "vwap", "volume", "returns", "adv20")):
        return "pv"
    return "other"


def load_targeted_parent_seeds(
    vault_db_path: Path,
    *,
    targeted_parent_ids: Sequence[str] | None = None,
    include_clean_usa_d0: bool = True,
) -> dict[tuple[str, int], list[dict[str, Any]]]:
    buckets: dict[tuple[str, int], list[dict[str, Any]]] = {}
    if not vault_db_path.is_file():
        return buckets
    req_ids = [str(x).strip() for x in (targeted_parent_ids or ()) if str(x or "").strip()]
    uri = f"file:{vault_db_path.as_posix()}?mode=ro"
    rows: list[tuple[Any, ...]] = []
    with closing(sqlite3.connect(uri, uri=True, timeout=5.0)) as conn:
        conn.execute("PRAGMA busy_timeout=5000")
        tables = {
            str(r[0])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if req_ids and "funnel_reference_db" in tables:
            ph = ",".join("?" for _ in req_ids)
            rows.extend(conn.execute(
                f"""
                SELECT alpha_id, expression, settings_json, dataset_id, outcome, reason, sharpe, fitness, turnover
                FROM funnel_reference_db
                WHERE alpha_id IN ({ph})
                  AND expression IS NOT NULL
                """,
                req_ids,
            ).fetchall())
        if req_ids and "qualified_alpha_archive" in tables:
            arch_cols = {
                str(r[1]).lower()
                for r in conn.execute("PRAGMA table_info(qualified_alpha_archive)").fetchall()
            }
            sett_col = "COALESCE(settings_json, '')" if "settings_json" in arch_cols else "''"
            src_col = "COALESCE(source, 'targeted')" if "source" in arch_cols else "'targeted'"
            sub_col = "COALESCE(submit_status, 'ARCHIVED')" if "submit_status" in arch_cols else "'ARCHIVED'"
            ph = ",".join("?" for _ in req_ids)
            rows.extend(conn.execute(
                f"""
                SELECT alpha_id, expression, {sett_col}, {src_col}, {sub_col}, '', sharpe, fitness, turnover
                FROM qualified_alpha_archive
                WHERE alpha_id IN ({ph})
                  AND expression IS NOT NULL
                """,
                req_ids,
            ).fetchall())
        if req_ids and "brain_candidate_pool" in tables:
            has_arch = "qualified_alpha_archive" in tables
            arch_cols = (
                {
                    str(r[1]).lower()
                    for r in conn.execute("PRAGMA table_info(qualified_alpha_archive)").fetchall()
                }
                if has_arch
                else set()
            )
            q_sett = "COALESCE(q.settings_json, '')" if (has_arch and "settings_json" in arch_cols) else "''"
            q_src = "COALESCE(q.source, 'targeted')" if (has_arch and "source" in arch_cols) else "'targeted'"
            ph = ",".join("?" for _ in req_ids)
            join_clause = "LEFT JOIN qualified_alpha_archive q ON p.alpha_id = q.alpha_id" if has_arch else ""
            rows.extend(conn.execute(
                f"""
                SELECT p.alpha_id, p.expression, {q_sett}, {q_src}, p.status, '', p.sharpe, p.fitness, p.turnover
                FROM brain_candidate_pool p
                {join_clause}
                WHERE p.alpha_id IN ({ph})
                  AND p.expression IS NOT NULL
                """,
                req_ids,
            ).fetchall())
        if include_clean_usa_d0 and "funnel_reference_db" in tables:
            rows.extend(conn.execute(
                """
                SELECT alpha_id, expression, settings_json, dataset_id, outcome, reason, sharpe, fitness, turnover
                FROM funnel_reference_db
                WHERE UPPER(json_extract(settings_json, '$.region')) = 'USA'
                  AND COALESCE(CAST(json_extract(settings_json, '$.delay') AS INT), 1) = 0
                  AND sharpe >= 1.10 AND sharpe <= 6.5
                  AND COALESCE(turnover, 1.0) >= 0.01 AND COALESCE(turnover, 1.0) <= 0.65
                  AND expression IS NOT NULL
                  AND length(expression) BETWEEN 8 AND 260
                  AND (
                    LOWER(expression) LIKE '%cashflow_op%'
                    OR LOWER(expression) LIKE '%ebitda%'
                    OR LOWER(expression) LIKE '%operating_income%'
                    OR LOWER(expression) LIKE '%vwap%'
                    OR LOWER(expression) LIKE '%implied_volatility%'
                    OR LOWER(expression) LIKE '%sales%'
                  )
                ORDER BY COALESCE(fitness, 0.0) DESC, COALESCE(sharpe, 0.0) DESC
                LIMIT 40
                """
            ).fetchall())

    seen_keys: set[tuple[str, int, str]] = set()
    req_set = set(req_ids)
    for aid, expr, sj, ds_id, outcome, _rsn, sh, fit, to_v in rows:
        expr_s = str(expr or "").strip()
        if not expr_s or _POISON_RE.search(expr_s) or _LONG_WIN_RE.search(expr_s):
            continue
        if has_nested_turnover_wrapper(expr_s):
            continue
        low_e = expr_s.lower()
        if any(bad in low_e for bad in ("bookvalue_ps", "fnd6_oancf", "bonus_share_rate", "fnd6_ebit")):
            continue
        reg, dly = _parse_region_delay(sj, fallback_region="USA", fallback_delay=0 if str(aid) in req_set else 1)
        if reg not in _UNIV_MAP or dly not in (0, 1):
            continue
        ds_l = str(ds_id or "unknown").strip().lower()
        if reg == "USA" and dly == 0 and ds_l in _USA_D0_DEAD_DATASETS:
            continue
        ek = (reg, dly, re.sub(r"\s+", "", expr_s.lower()))
        if ek in seen_keys:
            continue
        seen_keys.add(ek)
        buckets.setdefault((reg, dly), []).append({
            "alpha_id": str(aid or ""),
            "expression": expr_s,
            "region": reg,
            "delay": dly,
            "dataset_id": ds_l,
            "category": _infer_seed_category(ds_l, expr_s),
            "outcome": str(outcome or ""),
            "sharpe": float(sh or 0.0),
            "fitness": float(fit or 0.0),
            "turnover": float(to_v or 0.25),
            "targeted": str(aid or "") in req_set,
        })
    return buckets


def load_clean_genetic_seeds(
    vault_db_path: Path,
    *,
    max_per_bucket: int = 36,
) -> dict[tuple[str, int], list[dict[str, Any]]]:
    buckets: dict[tuple[str, int], list[dict[str, Any]]] = {}
    if not vault_db_path.is_file():
        return buckets
    uri = f"file:{vault_db_path.as_posix()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=5.0)) as conn:
        rows = conn.execute(
            """
            SELECT alpha_id, expression, settings_json, dataset_id, outcome, reason, sharpe, fitness, turnover
            FROM funnel_reference_db
            WHERE sharpe >= 1.15
              AND sharpe <= 7.5
              AND COALESCE(turnover, 1.0) >= 0.01
              AND COALESCE(turnover, 1.0) < 0.70
              AND outcome IN ('PASSED', 'NEAR_MISS', 'SUBMITTED')
              AND UPPER(COALESCE(reason, '')) NOT LIKE '%CORR%'
              AND expression IS NOT NULL
              AND length(expression) BETWEEN 8 AND 260
            ORDER BY
              CASE WHEN UPPER(json_extract(settings_json, '$.region')) = 'USA'
                    AND COALESCE(CAST(json_extract(settings_json, '$.delay') AS INT), 1) = 0
                   THEN 0 ELSE 1 END ASC,
              COALESCE(fitness, 0.0) DESC,
              COALESCE(sharpe, 0.0) DESC
            LIMIT 2500
            """
        ).fetchall()
    seen_exprs: set[tuple[str, int, str]] = set()
    for aid, expr, sj, ds_id, outcome, _rsn, sh, fit, to_v in rows:
        expr_s = str(expr or "").strip()
        if not expr_s or _POISON_RE.search(expr_s) or _LONG_WIN_RE.search(expr_s):
            continue
        if has_nested_turnover_wrapper(expr_s):
            continue
        reg, dly = _parse_region_delay(sj)
        if reg not in _UNIV_MAP or dly not in (0, 1):
            continue
        ds_l = str(ds_id or "unknown").strip().lower()
        if reg == "USA" and dly == 0 and ds_l in _USA_D0_DEAD_DATASETS:
            continue
        if _POISON_RE.search(ds_l):
            continue
        bkey = (reg, dly)
        cur = buckets.setdefault(bkey, [])
        if len(cur) >= max_per_bucket:
            continue
        ek = (reg, dly, re.sub(r"\s+", "", expr_s.lower()))
        if ek in seen_exprs:
            continue
        seen_exprs.add(ek)
        cur.append({
            "alpha_id": str(aid or ""),
            "expression": expr_s,
            "region": reg,
            "delay": dly,
            "dataset_id": ds_l,
            "category": _infer_seed_category(ds_l, expr_s),
            "outcome": str(outcome or ""),
            "sharpe": float(sh or 0.0),
            "fitness": float(fit or 0.0),
            "turnover": float(to_v or 0.25),
            "targeted": False,
        })
    return buckets


def _build_vault_clone_index(vault_db_path: Path) -> _RegionDelayInvertedIndex:
    idx = _RegionDelayInvertedIndex(posting_cap=_POSTING_CAP)
    if not vault_db_path.is_file():
        return idx
    uri = f"file:{vault_db_path.as_posix()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=5.0)) as conn:
        for expr, sj in conn.execute("SELECT expression, settings_json FROM funnel_reference_db LIMIT 90000"):
            if expr:
                reg, dly = _parse_region_delay(sj)
                idx.add(reg, dly, str(expr), include_ast_clone=True, include_field_overlap=False)
    return idx


def _build_candidate_settings(reg: str, dly: int, neut: str, decay: int) -> dict[str, Any]:
    return {
        "instrumentType": "EQUITY",
        "region": reg,
        "universe": _UNIV_MAP.get(reg, "TOP3000"),
        "delay": int(dly),
        "decay": int(decay),
        "neutralization": neut,
        "truncation": 0.04 if (reg == "USA" and dly == 0) else 0.05,
        "pasteurization": "ON",
        "unitHandling": "VERIFY",
        "nanHandling": "ON",
        "maxTrade": "ON" if reg in _MAX_TRADE_ON else "OFF",
        "language": "FASTEXPR",
        "visualization": False,
        "simulationMode": "FULL" if (reg == "USA" and dly == 0) else "QUICK",
        "testPeriod": "P0Y0M" if (reg == "USA" and dly == 0) else "P2Y0M",
    }


def run_ast_genetic_synthesis(
    *,
    vault_db_path: str | Path | None = None,
    surrogate_model_dir: str | Path | None = None,
    batch_output_path: str | Path | None = None,
    report_output_path: str | Path | None = None,
    target_usa_d0: int = 36,
    target_blue_ocean: int = 24,
    rolling_merge: bool = False,
    advisor_targets: Sequence[tuple[str, int]] | None = None,
    targeted_parent_ids: Sequence[str] | None = None,
    advisor_arm_weights: Mapping[str, float] | None = None,
    superalpha_sim_path: str | Path | None = None,
    max_pairs_usa_d0: int = 90,
    max_pairs_other: int = 45,
    seed: int = 585,
) -> dict[str, Any]:
    t0 = time.monotonic()
    rng = random.Random(seed)
    v_path = Path(vault_db_path) if vault_db_path else default_vault_db_path()
    m_dir = Path(surrogate_model_dir) if surrogate_model_dir else default_surrogate_model_dir()
    out_batch = Path(batch_output_path) if batch_output_path else (_DEFAULT_ROLLING_OUT if rolling_merge else _DEFAULT_BATCH_OUT)
    out_rep = Path(report_output_path) if report_output_path else _DEFAULT_REPORT_OUT

    cached_sim = load_cached_superalpha_sim(sim_path=superalpha_sim_path) if advisor_arm_weights is None else {}
    raw_arm_weights = (
        dict(advisor_arm_weights)
        if advisor_arm_weights is not None
        else (cached_sim.get("family_weights") or {})
    )
    eff_arm_weights: dict[str, float] = {
        str(k).strip().upper(): fv
        for k, v in raw_arm_weights.items()
        if math.isfinite(fv := _safe_float(v, float("nan")))
    }

    buckets = load_clean_genetic_seeds(v_path)
    eff_targeted_ids = list(targeted_parent_ids) if targeted_parent_ids is not None else ["LLz6XbW9"]
    targeted_buckets = load_targeted_parent_seeds(
        v_path,
        targeted_parent_ids=eff_targeted_ids,
        include_clean_usa_d0=True,
    )
    targeted_loaded_ids: list[str] = []
    for bkey, t_list in targeted_buckets.items():
        cur_list = buckets.setdefault(bkey, [])
        seen_norm = {re.sub(r"\s+", "", str(x.get("expression") or "").lower()) for x in cur_list}
        merged_head: list[dict[str, Any]] = []
        for t_seed in t_list:
            tnorm = re.sub(r"\s+", "", str(t_seed.get("expression") or "").lower())
            if tnorm in seen_norm:
                continue
            seen_norm.add(tnorm)
            merged_head.append(t_seed)
            if t_seed.get("targeted"):
                targeted_loaded_ids.append(str(t_seed.get("alpha_id") or ""))
        if merged_head:
            buckets[bkey] = merged_head + cur_list
    for cur_list in buckets.values():
        for x in cur_list:
            if str(x.get("alpha_id") or "") in eff_targeted_ids and str(x.get("alpha_id") or "") not in targeted_loaded_ids:
                x["targeted"] = True
                targeted_loaded_ids.append(str(x.get("alpha_id") or ""))

    vault_idx = _build_vault_clone_index(v_path)
    surrogate_art, _ = _load_surrogate_artifact(m_dir)

    seen_norms: set[tuple[str, int, str]] = set()
    existing_rolling_candidates: list[dict[str, Any]] = []
    if rolling_merge and out_batch.is_file():
        try:
            prev_raw = json.loads(out_batch.read_text(encoding="utf-8-sig"))
            prev_list = prev_raw.get("candidates") if isinstance(prev_raw, Mapping) else (prev_raw if isinstance(prev_raw, list) else [])
            if isinstance(prev_list, list):
                for prev_item in prev_list:
                    if not isinstance(prev_item, Mapping):
                        continue
                    existing_rolling_candidates.append(dict(prev_item))
                    p_expr = str(prev_item.get("expression") or "")
                    p_sett = prev_item.get("settings") if isinstance(prev_item.get("settings"), Mapping) else {}
                    p_reg = str(p_sett.get("region") or "USA").strip().upper()
                    p_dly = _safe_int(p_sett.get("delay"), 1)
                    if p_expr:
                        seen_norms.add((p_reg, p_dly, re.sub(r"\s+", "", p_expr.lower())))
        except Exception as _roll_exc:
            _logger.debug("rolling batch read skipped for %s: %s", out_batch, _roll_exc)
            existing_rolling_candidates = []
    raw_pool: list[dict[str, Any]] = []
    seed_counts = {f"{r}|D{d}": len(lst) for (r, d), lst in sorted(buckets.items())}

    default_buckets: list[tuple[str, int]] = [("USA", 0), ("GLB", 1), ("ASI", 1), ("JPN", 1), ("EUR", 1), ("IND", 1)]
    sim_targets: list[tuple[str, int]] = []
    if advisor_targets:
        sim_targets = [(str(reg_t).strip().upper(), int(dly_t)) for reg_t, dly_t in advisor_targets]
    elif isinstance(cached_sim.get("recommended_genetic_targets"), list):
        for pair in cached_sim["recommended_genetic_targets"]:
            if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                sim_targets.append((str(pair[0]).strip().upper(), int(pair[1])))
    if sim_targets:
        merged_targets: list[tuple[str, int]] = []
        for tk in sim_targets + default_buckets:
            if tk not in merged_targets and tk[0] not in ("KOR", "TWN", "HKG"):
                merged_targets.append(tk)
        target_buckets = merged_targets
    else:
        target_buckets = default_buckets
    for reg, dly in target_buckets:
        seeds = buckets.get((reg, dly)) or []
        if not seeds:
            continue
        neuts = _D0_NEUTS if (reg == "USA" and dly == 0) else _D1_NEUTS
        offspring_exprs: list[tuple[str, str, str, float, str, float]] = []
        seed_weights: list[float] = []
        for sd in seeds:
            s_cat = str(sd.get("category") or _infer_seed_category(sd.get("dataset_id", ""), sd.get("expression", ""))).lower()
            arm_k = f"{reg}|D{dly}|{s_cat}".upper()
            w_arm = float(eff_arm_weights.get(arm_k, 1.0))
            try:
                from worldquant_brain.catalog_value_prior import compute_catalog_value_multiplier as _cvm_ags
                w_arm *= _cvm_ags(
                    reg,
                    dly,
                    str(sd.get("dataset_id") or ""),
                    str(sd.get("expression") or ""),
                    min_mult=0.80,
                    max_mult=1.40,
                )
            except Exception as _cvm_exc:
                import logging as _lg_cvm
                _lg_cvm.getLogger(__name__).debug("catalog_value_prior seed weight skipped: %s", _cvm_exc)
            if sd.get("targeted"):
                w_arm *= 1.75
            elif reg == "USA" and dly == 0:
                w_arm *= 1.25
            seed_weights.append(max(0.1, w_arm))

        max_pairs = max(10, int(max_pairs_usa_d0)) if (reg == "USA" and dly == 0) else max(10, int(max_pairs_other))
        for _ in range(max_pairs):
            pa = rng.choices(seeds, weights=seed_weights, k=1)[0]
            pb = rng.choices(seeds, weights=seed_weights, k=1)[0]
            if pa["alpha_id"] != pb["alpha_id"]:
                pa_cat = str(pa.get("category") or _infer_seed_category(pa.get("dataset_id", ""), pa.get("expression", ""))).lower()
                arm_w_c = float(eff_arm_weights.get(f"{reg}|D{dly}|{pa_cat}".upper(), 1.0))
                if pa.get("targeted") or pb.get("targeted"):
                    arm_w_c = max(arm_w_c, 1.25)
                for child_e in crossover_expressions(pa["expression"], pb["expression"], rng):
                    ds_tag = pa["dataset_id"] if pa["dataset_id"] != "unknown" else pb["dataset_id"]
                    to_est = 0.5 * (pa["turnover"] + pb["turnover"])
                    offspring_exprs.append((child_e, ds_tag, f"{pa['alpha_id']}x{pb['alpha_id']}", to_est, pa_cat, arm_w_c))
        mutate_seeds = list(seeds[:24])
        for sd in seeds:
            if sd.get("targeted") and sd not in mutate_seeds:
                mutate_seeds.append(sd)
        for sd in mutate_seeds:
            s_cat = str(sd.get("category") or _infer_seed_category(sd.get("dataset_id", ""), sd.get("expression", ""))).lower()
            arm_w_m = float(eff_arm_weights.get(f"{reg}|D{dly}|{s_cat}".upper(), 1.0))
            if sd.get("targeted"):
                arm_w_m = max(arm_w_m, 1.25)
            for mut_e in mutate_expression_orthogonal(sd["expression"], delay=dly, rng=rng):
                offspring_exprs.append((mut_e, sd["dataset_id"], f"mut:{sd['alpha_id']}", max(0.05, sd["turnover"] * 0.85), s_cat, arm_w_m))

        for expr, ds_tag, parent_tag, to_est, cat_tag, arm_w_val in offspring_exprs:
            if not expr or _POISON_RE.search(expr) or _LONG_WIN_RE.search(expr) or has_nested_turnover_wrapper(expr):
                continue
            norm = re.sub(r"\s+", "", expr.lower())
            nk = (reg, dly, norm)
            if nk in seen_norms:
                continue
            seen_norms.add(nk)
            neut = rng.choice(neuts)
            decay = rng.choice((2, 3, 4)) if dly == 0 else rng.choice((4, 6, 8, 10))
            sett = _build_candidate_settings(reg, dly, neut, decay)
            if not lint_fastexpr(expr, sett, consultant_mode=True).get("ok", False):
                continue
            if reg == "USA" and dly == 0 and not validate_usa_d0_expression(expr, sett).get("ok", False):
                continue
            op_set, field_set, sorted_ops = _extract_ast_tokens(expr)
            if not field_set or len(field_set) > 8:
                continue
            vault_sim = vault_idx.max_ast_similarity(reg, dly, norm, op_set, field_set, sorted_ops)
            if vault_sim > 0.85:
                continue
            req_sh_t, req_fit_t = get_delay_submission_thresholds(reg, dly)
            _vs_prior_ags = 1.0
            try:
                from worldquant_brain.catalog_value_prior import compute_catalog_value_multiplier as _cvm_ags2
                _vs_prior_ags = _cvm_ags2(reg, dly, str(ds_tag or ""), expr, min_mult=0.80, max_mult=1.40)
            except Exception as _cvm_exc:
                import logging as _lg_cvm
                _lg_cvm.getLogger(__name__).debug("catalog_value_prior raw_pool skipped: %s", _cvm_exc)
            raw_pool.append({
                "expression": expr,
                "region": reg,
                "delay": dly,
                "category": cat_tag,
                "dataset_id": ds_tag or "ast_genetic_p585",
                "settings": sett,
                "parent_alpha_id": parent_tag,
                "advisor_arm_weight": round(arm_w_val, 4),
                "value_score_prior": round(_vs_prior_ags, 4),
                "target_sharpe": req_sh_t,
                "target_fitness": req_fit_t,
                "novelty_score": round(max(0.0, 1.0 - vault_sim), 4),
                "low_to_score": round(max(0.0, 1.0 - min(1.0, to_est)), 4),
                "field_count": len(field_set),
                "op_count": len(op_set),
            })

    pass_p, corr_r, _ = _score_batch_with_surrogate(raw_pool, surrogate_art)
    for i, item in enumerate(raw_pool):
        item["pass_prob"] = round(float(pass_p[i]), 4)
        item["corr_risk"] = round(float(corr_r[i]), 4)
        item["ortho_score"] = round(max(0.0, 1.0 - float(corr_r[i])), 4)

    usa_d0_pool = [c for c in raw_pool if c["region"] == "USA" and int(c["delay"]) == 0]
    blue_pool = [c for c in raw_pool if not (c["region"] == "USA" and int(c["delay"]) == 0)]

    selected_d0 = select_pareto_frontier(usa_d0_pool, limit=target_usa_d0)
    selected_blue = select_pareto_frontier(blue_pool, limit=target_blue_ocean)
    elites = selected_d0 + selected_blue

    batch_candidates = [
        {
            "expression": e["expression"],
            "settings": e["settings"],
            "dataset_id": e["dataset_id"],
            "source": "AST_GENETIC_PARETO_P585",
            "parent_alpha_id": e["parent_alpha_id"],
            "priority": int(round((140 if (e["region"] == "USA" and int(e["delay"]) == 0) else 115) * float(e.get("advisor_arm_weight") or 1.0))),
            "target_sharpe": float(e.get("target_sharpe") or get_delay_submission_thresholds(e["region"], int(e["delay"]))[0]),
            "target_fitness": float(e.get("target_fitness") or get_delay_submission_thresholds(e["region"], int(e["delay"]))[1]),
            "tuning_rationale": (
                f"P590 Pareto AST elite (pass={e['pass_prob']}, ortho={e['ortho_score']}, "
                f"novelty={e['novelty_score']}, low_to={e['low_to_score']}, arm_w={e.get('advisor_arm_weight', 1.0)}, "
                f"hurdle={e.get('target_sharpe', 1.58):.2f}/{e.get('target_fitness', 1.0):.2f})"
            ),
            "track_hint": "EXPERT_USA_D0" if (e["region"] == "USA" and int(e["delay"]) == 0) else "REGULAR",
        }
        for e in elites
    ]

    if batch_candidates:
        merged_candidates = (existing_rolling_candidates + batch_candidates) if rolling_merge else batch_candidates
        atomic_write_json(
            out_batch,
            {
                "batch_id": (
                    "ast_genetic_rolling"
                    if rolling_merge
                    else f"ast_genetic_p585_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M')}"
                ),
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "generator": "worldquant_brain.ast_genetic_synthesizer",
                "rolling_merge": bool(rolling_merge),
                "candidates": merged_candidates,
            },
            indent=2,
            ensure_ascii=False,
        )

    by_rd: dict[str, int] = {}
    for e in elites:
        rk = f"{e['region']}|D{e['delay']}"
        by_rd[rk] = by_rd.get(rk, 0) + 1

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "vault_db_path": str(v_path),
        "surrogate_model_loaded": surrogate_art is not None,
        "rolling_merge": bool(rolling_merge),
        "prior_rolling_count": len(existing_rolling_candidates),
        "new_elites_appended": len(batch_candidates),
        "total_rolling_count": (len(existing_rolling_candidates) + len(batch_candidates)) if rolling_merge else len(batch_candidates),
        "advisor_arm_weights_applied": bool(eff_arm_weights),
        "advisor_arm_weights_count": len(eff_arm_weights),
        "targeted_parents_loaded": sorted(set(targeted_loaded_ids)),
        "seed_counts_by_bucket": seed_counts,
        "raw_valid_offspring": len(raw_pool),
        "selected_elites_total": len(elites),
        "selected_by_region_delay": dict(sorted(by_rd.items())),
        "usa_d0_elite_stats": {
            "count": len(selected_d0),
            "avg_pass_prob": round(sum(x["pass_prob"] for x in selected_d0) / max(1, len(selected_d0)), 4),
            "avg_corr_risk": round(sum(x["corr_risk"] for x in selected_d0) / max(1, len(selected_d0)), 4),
            "avg_novelty": round(sum(x["novelty_score"] for x in selected_d0) / max(1, len(selected_d0)), 4),
        },
        "batch_output_path": str(out_batch) if batch_candidates else "",
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    atomic_write_json(out_rep, report, indent=2, ensure_ascii=False)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P585 Multi-Objective AST Genetic Crossover Synthesizer")
    parser.add_argument("--vault-db", type=str, default=None)
    parser.add_argument("--target-usa-d0", type=int, default=36)
    parser.add_argument("--target-blue-ocean", type=int, default=24)
    args = parser.parse_args(list(argv) if argv is not None else None)
    rep = run_ast_genetic_synthesis(
        vault_db_path=args.vault_db,
        target_usa_d0=args.target_usa_d0,
        target_blue_ocean=args.target_blue_ocean,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
