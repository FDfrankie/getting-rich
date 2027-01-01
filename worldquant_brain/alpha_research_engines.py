"""Research-backed Alpha Discovery Engines for slow, high-precision BRAIN mining.

Implements:
1. Sliding-Window UCB Multi-Armed Bandit (DomainBanditAllocator) over 7 data domains
   (ref: https://arxiv.org/abs/2406.07451).
2. MCTS-style UCT Formula Tree Search (FormulaMCTSSearch)
   (ref: Alpha-Jungle https://arxiv.org/html/2505.11122v1).
3. Warm-Start Structural Mutation & DiCo Originality/Complementarity Penalty
   (ref: Warm-Start GP https://arxiv.org/html/2412.00896v1,
         AlphaAgent https://arxiv.org/html/2502.16789v2,
         QuantEvolver https://arxiv.org/html/2605.15412v1).
"""
from __future__ import annotations

import contextlib
import math
import os
import random
import re
import sqlite3
from datetime import datetime, timezone
from typing import Any, Sequence
from worldquant_brain.sqlite_resilience import ensure_schema_from_ddl


def _coerce_expr_list(existing_expressions: Sequence[str] | Any) -> list[str]:
    if existing_expressions is None or isinstance(existing_expressions, (bytes, bytearray)):
        return []
    if isinstance(existing_expressions, str):
        return [existing_expressions]
    try:
        return [str(x) for x in existing_expressions if x is not None and not isinstance(x, (bytes, bytearray))]
    except TypeError:
        return []


DEFAULT_DOMAINS: tuple[str, ...] = (
    "FUNDAMENTAL_CF_EV",
    "FUNDAMENTAL_ROA_DELEVERAGE",
    "ANALYST_EPS_DISPERSION",
    "SENTIMENT_BUZZ_MOMENTUM",
    "OPTIONS_IV_SLOPE",
    "PV_RESIDUAL_HUMP",
    "VOLATILITY_LIQ_DECAY",
)


def tokenize_expression(expr: str) -> set[str]:
    """Extract operator and data-field tokens for Jaccard originality/DiCo similarity checks."""
    if expr is None or isinstance(expr, (bytes, bytearray)):
        return set()
    return set(re.findall(r"[a-z_][a-z0-9_]*", str(expr).lower()))


def compute_dico_similarity_penalty(
    candidate_expr: str,
    existing_expressions: Sequence[str],
    *,
    max_penalty: float = 45.0,
) -> float:
    """QuantEvolver DiCo + AlphaAgent Originality Regularization:
    Penalize candidates that share high token/structural overlap with existing vault/pool formulas.
    """
    cand_tokens = tokenize_expression(candidate_expr)
    expr_list = _coerce_expr_list(existing_expressions)
    if not cand_tokens or not expr_list:
        return 0.0
    if isinstance(max_penalty, bool):
        cap_penalty = 45.0
    else:
        try:
            cap_penalty = float(max_penalty)
        except (TypeError, ValueError):
            cap_penalty = 45.0
        if not math.isfinite(cap_penalty) or cap_penalty < 6.0:
            cap_penalty = 45.0
    max_sim = 0.0
    for ex in expr_list:
        ex_toks = tokenize_expression(ex)
        if not ex_toks:
            continue
        inter = len(cand_tokens & ex_toks)
        union = len(cand_tokens | ex_toks)
        if union > 0:
            sim = inter / float(union)
            if sim > max_sim:
                max_sim = sim
    if max_sim <= 0.60:
        return round(max_sim * 10.0, 2)
    excess = (max_sim - 0.60) / 0.40
    return round(6.0 + excess * (cap_penalty - 6.0), 2)


_BOILERPLATE_TOKENS: frozenset[str] = frozenset({
    "hump", "group_neutralize", "group_rank", "winsorize", "rank", "scale",
    "ts_zscore", "ts_delta", "ts_mean", "ts_std_dev", "ts_regression",
    "ts_decay_linear", "ts_backfill", "ts_ir", "ts_corr", "ts_correlation",
    "ts_min", "ts_max", "ts_av_diff", "ts_skewness", "ts_delay", "ts_rank",
    "signed_power", "trade_when", "abs", "log", "sqrt", "sign",
    "subindustry", "industry", "sector", "market", "std", "rettype", "lag", "dense",
})


def estimate_local_structural_correlation(
    candidate_expr: str,
    existing_expressions: Sequence[str],
) -> tuple[float, bool]:
    """Estimate pre-simulation structural correlation and raw field sharing against existing alphas."""
    cand_tokens = tokenize_expression(candidate_expr)
    expr_list = _coerce_expr_list(existing_expressions)
    if not cand_tokens or not expr_list:
        return 0.15, False
    cand_fields = cand_tokens - _BOILERPLATE_TOKENS
    best_est = 0.0
    best_fld_sim = 0.0
    for ex in expr_list:
        ex_toks = tokenize_expression(ex)
        if not ex_toks:
            continue
        inter_t = len(cand_tokens & ex_toks)
        union_t = len(cand_tokens | ex_toks)
        tok_sim = (inter_t / float(union_t)) if union_t > 0 else 0.0

        ex_fields = ex_toks - _BOILERPLATE_TOKENS
        if cand_fields or ex_fields:
            union_f = len(cand_fields | ex_fields)
            fld_sim = (len(cand_fields & ex_fields) / float(union_f)) if union_f > 0 else 0.0
        else:
            fld_sim = 0.0

        pair_est = 0.55 * fld_sim + 0.45 * tok_sim * 0.85
        if tok_sim >= 0.82 and fld_sim >= 0.80:
            pair_est = max(pair_est, 0.58)
        else:
            pair_est = min(0.42, pair_est)

        if pair_est > best_est:
            best_est = pair_est
        if fld_sim > best_fld_sim:
            best_fld_sim = fld_sim

    max_corr = round(max(0.15, min(0.85, best_est)), 4)
    shares_raw = bool(best_fld_sim >= 0.75 and len(cand_fields) > 0)
    return max_corr, shares_raw


def warm_start_structural_mutate(
    seed_expr: str,
    *,
    domain: str = "",
) -> str | None:
    """Warm-Start GP (arXiv:2412.00896): swap equivalent fields/windows/hump inside a proven structure
    without increasing tree depth or nesting ts_decay_linear."""
    expr = (seed_expr or "").strip()
    if not expr or "ts_decay_linear(ts_decay_linear(" in expr.lower():
        return None
    field_swaps = {
        "operating_cashflow": ("cashflow_op", "operating_income", "ebitda"),
        "cashflow_op": ("operating_income", "ebitda"),
        "operating_income": ("cashflow_op", "ebitda"),
        "ebitda": ("cashflow_op", "operating_income"),
        "assets": ("(cap + debt)", "(assets - liabilities)"),
        "cap": ("assets", "(cap + debt)"),
        "debt": ("liabilities",),
        "liabilities": ("debt",),
        "eps_consensus_mean": ("est_eps", "anl4_qf_az_eps"),
        "est_eps": ("anl4_qf_az_eps", "anl4_fs_detail_estimate_1qf_v4_nd_epsr_mean"),
        "subindustry": ("industry", "sector"),
        "industry": ("subindustry",),
        "sector": ("subindustry", "industry"),
        "returns": ("(ts_delta(close, 1) / (close + 0.001))", "((close - vwap) / (vwap + 0.0001))"),
        "vwap": ("ts_mean(close, 5)",),
    }
    mutated = expr
    swapped = False
    present_keys = [k for k in field_swaps if re.search(rf"\b{re.escape(k)}\b", mutated)]
    random.shuffle(present_keys)
    for src in present_keys:
        mutated = re.sub(rf"\b{re.escape(src)}\b", random.choice(field_swaps[src]), mutated, count=1)
        swapped = True
        break
    nums = re.findall(r"\b(3|5|7|8|10|11|13|15|17|19|20|23|29|30|31|37|40|43|53|60|63|73|89|90|107|120|127|157|180|240)\b", mutated)
    if nums:
        old_w = random.choice(nums)
        choices = [
            w for w in ("5", "7", "8", "10", "11", "13", "15", "17", "19", "20", "23", "29", "31", "37", "40", "43", "53", "60", "63", "73", "89", "107", "120", "127", "157")
            if w != old_w
        ]
        if choices:
            mutated = re.sub(rf"\b{old_w}\b", random.choice(choices), mutated, count=1)
            swapped = True
    hm = re.search(r"hump=(0\.005|0\.008|0\.01|0\.012|0\.015|0\.02)\b", mutated)
    if hm:
        old_h = hm.group(1)
        h_choices = [h for h in ("0.005", "0.008", "0.01", "0.012", "0.015", "0.02") if h != old_h]
        if h_choices:
            mutated = mutated.replace(f"hump={old_h}", f"hump={random.choice(h_choices)}", 1)
            swapped = True
    return mutated if (swapped and mutated != expr) else None


class DomainBanditAllocator:
    """Sliding-Window UCB Multi-Armed Bandit for allocating 3-minute BRAIN simulations across data domains."""

    def __init__(
        self,
        db_path: str | None = None,
        domains: Sequence[str] = DEFAULT_DOMAINS,
        window_size: int = 40,
        exploration_c: float = 0.85,
    ) -> None:
        self.db_path = db_path or os.path.join(os.path.dirname(__file__), "alpha_vault.db")
        if isinstance(domains, str):
            clean_domains = (domains.strip(),) if domains.strip() else DEFAULT_DOMAINS
        elif domains is None or isinstance(domains, (bytes, bytearray)):
            clean_domains = DEFAULT_DOMAINS
        else:
            try:
                clean_domains = tuple(str(d).strip() for d in domains if str(d or "").strip())
            except TypeError:
                clean_domains = DEFAULT_DOMAINS
        self.domains = clean_domains or DEFAULT_DOMAINS
        ws_val = self._safe_float(window_size)
        self.window_size = max(1, int(ws_val)) if ws_val is not None else 40
        ec_val = self._safe_float(exploration_c)
        self.exploration_c = max(0.0, ec_val) if ec_val is not None else 0.85
        self._init_db()

    def _init_db(self) -> None:
        if self.db_path == ":memory:":
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        with contextlib.closing(sqlite3.connect(self.db_path, timeout=10.0)) as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS brain_domain_bandit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    domain TEXT NOT NULL,
                    reward REAL NOT NULL,
                    sharpe REAL,
                    passed INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """
            )
            ensure_schema_from_ddl(conn, '\n                CREATE TABLE IF NOT EXISTS brain_domain_bandit (\n                    id INTEGER PRIMARY KEY AUTOINCREMENT,\n                    domain TEXT NOT NULL,\n                    reward REAL NOT NULL,\n                    sharpe REAL,\n                    passed INTEGER NOT NULL DEFAULT 0,\n                    created_at TEXT NOT NULL\n                )\n                ')

    @staticmethod
    def _safe_float(value: Any) -> float | None:
        if value is None or isinstance(value, bool):
            return None
        try:
            num = float(value)
        except (TypeError, ValueError):
            return None
        return num if math.isfinite(num) else None

    def record_outcome(
        self,
        domain: str,
        *,
        sharpe: float | None,
        passed: bool,
        self_corr: float | None = None,
        prod_corr: float | None = None,
        fitness: float | None = None,
        margin: float | None = None,
    ) -> float:
        if domain not in self.domains:
            domain = self.domains[0]
        sr_val = self._safe_float(sharpe)
        sr = sr_val if sr_val is not None else 0.0
        fit_val = self._safe_float(fitness)
        m_val = self._safe_float(margin)
        sc_val = self._safe_float(self_corr)
        pc_val = self._safe_float(prod_corr)
        reward = 0.0
        if passed:
            reward += 0.55
        if sr >= 1.25:
            reward += min(0.30, (sr - 1.0) * 0.25)
        if fit_val is not None and fit_val >= 1.0:
            reward += min(0.10, (fit_val - 0.8) * 0.12)
        if m_val is not None:
            norm_m = m_val / 10000.0 if m_val > 0.5 else m_val
            if norm_m >= 0.0012:
                reward += 0.05
        max_corr = max(
            (abs(c) for c in (sc_val, pc_val) if c is not None),
            default=0.0,
        )
        if max_corr >= 0.70:
            reward -= 0.40
        reward = max(0.0, min(1.0, reward)) if math.isfinite(reward) else 0.0
        if self.db_path != ":memory:":
            now = datetime.now(timezone.utc).isoformat()
            with contextlib.closing(sqlite3.connect(self.db_path, timeout=10.0)) as conn, conn:
                conn.execute(
                    "INSERT INTO brain_domain_bandit (domain, reward, sharpe, passed, created_at) VALUES (?, ?, ?, ?, ?)",
                    (domain, reward, sr, 1 if passed else 0, now),
                )
        return round(reward, 4)

    def select_domain(self) -> str:
        if self.db_path == ":memory:" or not os.path.exists(self.db_path):
            return random.choice(self.domains)
        with contextlib.closing(sqlite3.connect(self.db_path, timeout=10.0)) as conn:
            rows = conn.execute(
                "SELECT domain, reward FROM brain_domain_bandit ORDER BY id DESC LIMIT ?",
                (self.window_size,),
            ).fetchall()
        counts: dict[str, int] = {d: 0 for d in self.domains}
        sums: dict[str, float] = {d: 0.0 for d in self.domains}
        for dom, rew in rows:
            rew_f = self._safe_float(rew)
            if dom in counts and rew_f is not None:
                counts[dom] += 1
                sums[dom] += rew_f
        unexplored = [d for d in self.domains if counts[d] == 0]
        if unexplored:
            return unexplored[0]
        total_n = max(1, sum(counts.values()))
        best_dom = self.domains[0]
        best_ucb = -1.0
        for d in self.domains:
            mean_r = sums[d] / counts[d]
            ucb = mean_r + self.exploration_c * math.sqrt(math.log(total_n) / counts[d])
            if ucb > best_ucb:
                best_ucb = ucb
                best_dom = d
        return best_dom


class FormulaMCTSSearch:
    """Lightweight UCT Monte Carlo Tree Search over (domain, transform, neutralization) nodes."""

    TRANSFORMS: tuple[str, ...] = (
        "WINSORIZE_HUMP",
        "TS_REGRESSION_RESID",
        "ZSCORE_RANK",
        "SUB_UNIVERSE_LIQ_BOOST",
        "NONLINEAR_SIGNED_POWER",
    )
    NEUTRALIZATIONS: tuple[str, ...] = ("subindustry", "industry")

    def __init__(self, exploration_weight: float = 1.1, subtree_avoidance_threshold: int = 4) -> None:
        ew = DomainBanditAllocator._safe_float(exploration_weight)
        self.exploration_weight = max(0.0, ew) if ew is not None else 1.1
        sat = DomainBanditAllocator._safe_float(subtree_avoidance_threshold)
        self.subtree_avoidance_threshold = max(2, int(sat)) if sat is not None else 4
        self.visits: dict[tuple[str, str, str], int] = {}
        self.rewards: dict[tuple[str, str, str], float] = {}
        self.subtree_counts: dict[str, int] = {}
        self.subtree_rewards: dict[str, float] = {}

    def subtree_penalty(self, branch: tuple[str, str, str]) -> float:
        key = f"{branch[1]}:{branch[2]}"
        cnt = self.subtree_counts.get(key, 0)
        if cnt < self.subtree_avoidance_threshold:
            return 0.0
        avg_r = self.subtree_rewards.get(key, 0.0) / max(1, cnt)
        if avg_r >= 0.65:
            return 0.0
        return min(0.45, 0.08 * (cnt - self.subtree_avoidance_threshold + 1))

    def select_branch(self, domain: str) -> tuple[str, str, str]:
        branches = [(domain, t, n) for t in self.TRANSFORMS for n in self.NEUTRALIZATIONS]
        unvisited = [b for b in branches if self.visits.get(b, 0) == 0]
        if unvisited:
            return random.choice(unvisited)
        total_v = sum(self.visits.get(b, 0) for b in branches)
        best_b = branches[0]
        best_uct = -1.0
        for b in branches:
            v = self.visits[b]
            q = self.rewards[b] / v
            uct = q + self.exploration_weight * math.sqrt(math.log(max(1, total_v)) / v) - self.subtree_penalty(b)
            if uct > best_uct:
                best_uct = uct
                best_b = b
        return best_b

    def backpropagate(self, branch: tuple[str, str, str], reward: float) -> None:
        rew_val = DomainBanditAllocator._safe_float(reward)
        rew = rew_val if rew_val is not None else 0.0
        self.visits[branch] = self.visits.get(branch, 0) + 1
        self.rewards[branch] = self.rewards.get(branch, 0.0) + rew
        key = f"{branch[1]}:{branch[2]}"
        self.subtree_counts[key] = self.subtree_counts.get(key, 0) + 1
        self.subtree_rewards[key] = self.subtree_rewards.get(key, 0.0) + rew
