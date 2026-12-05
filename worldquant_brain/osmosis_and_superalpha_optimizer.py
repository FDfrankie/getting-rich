"""P98 Consultant Profit-Max: SuperAlpha <=8,000 Ops Guard & Weekly 100,000-pt Osmosis Optimizer."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

SUPERALPHA_MAX_OPS = 8000
SUPERALPHA_MIN_SELECTIONS = 10
SUPERALPHA_MIN_TURNOVER = 0.02
SUPERALPHA_MAX_TURNOVER = 0.40
WEEKLY_OSMOSIS_POINT_BUDGET = 100_000


@dataclass(frozen=True)
class SuperAlphaBasketResult:
    ok: bool
    selected_ids: list[str]
    total_ops: int
    avg_turnover: float
    avg_sharpe: float
    reasons: list[str]


def estimate_ops_count(expr: str) -> int:
    if not expr:
        return 0
    funcs = len(re.findall(r"[A-Za-z_][A-Za-z0-9_]*\s*\(", expr))
    arith = len(re.findall(r"[+\-*/?:<>]=?|&&|\|\|", expr))
    return max(1, funcs + arith)


def build_superalpha_basket(
    candidates: Sequence[Mapping[str, Any]],
    *,
    max_ops: int = SUPERALPHA_MAX_OPS,
    min_selections: int = SUPERALPHA_MIN_SELECTIONS,
    max_pairwise_corr: float = 0.55,
    max_count: int = 25,
) -> SuperAlphaBasketResult:
    """Greedily select an orthogonal SuperAlpha basket strictly under the 8,000-op ceiling."""
    reasons: list[str] = []
    ranked = sorted(
        candidates,
        key=lambda c: (float(c.get("fitness", 0.0)) * 0.5 + float(c.get("sharpe", 0.0)) * 0.5),
        reverse=True,
    )
    selected: list[Mapping[str, Any]] = []
    seen_skeletons: set[str] = set()
    total_ops = 0

    for c in ranked:
        if len(selected) >= max_count:
            break
        if str(c.get("simulationMode") or (c.get("settings") or {}).get("simulationMode") or "").upper() == "QUICK":
            continue
        tv = float(c.get("turnover", 0.0))
        if tv < SUPERALPHA_MIN_TURNOVER or tv > SUPERALPHA_MAX_TURNOVER:
            continue
        corr = float(c.get("self_correlation", 0.0))
        if corr >= max_pairwise_corr:
            continue
        ops = int(c.get("ops_count") or estimate_ops_count(str(c.get("expression") or "")))
        if total_ops + ops > max_ops:
            continue
        skel = str(c.get("skeleton") or c.get("alpha_id") or "")
        if skel and skel in seen_skeletons:
            continue
        selected.append(c)
        if skel:
            seen_skeletons.add(skel)
        total_ops += ops

    if len(selected) < min_selections:
        reasons.append(f"SUPERALPHA_UNDER_MIN_SELECTIONS ({len(selected)} < {min_selections})")
    if total_ops > max_ops:
        reasons.append(f"SUPERALPHA_OPS_EXCEEDED ({total_ops} > {max_ops})")

    avg_tv = sum(float(c.get("turnover", 0.0)) for c in selected) / max(1, len(selected))
    avg_sh = sum(float(c.get("sharpe", 0.0)) for c in selected) / max(1, len(selected))
    return SuperAlphaBasketResult(
        ok=(len(reasons) == 0),
        selected_ids=[str(c.get("alpha_id") or "") for c in selected],
        total_ops=total_ops,
        avg_turnover=round(avg_tv, 5),
        avg_sharpe=round(avg_sh, 4),
        reasons=reasons,
    )


def optimize_weekly_osmosis_allocation(
    candidates: Sequence[Mapping[str, Any]],
    *,
    weekly_budget: int = WEEKLY_OSMOSIS_POINT_BUDGET,
    max_self_corr: float = 0.70,
) -> dict[str, Any]:
    """Allocate weekly 100,000-pt Osmosis submission budget by marginal quality-per-point efficiency."""
    eligible: list[tuple[float, int, Mapping[str, Any]]] = []
    for c in candidates:
        if str(c.get("simulationMode") or (c.get("settings") or {}).get("simulationMode") or "").upper() == "QUICK":
            continue
        sc = float(c.get("self_correlation", 0.0))
        if sc >= max_self_corr:
            continue
        cost = max(1, int(c.get("osmosis_cost_points", 5000)))
        sh = float(c.get("sharpe", 0.0))
        fit = float(c.get("fitness", 0.0))
        pp_mult = 1.25 if c.get("power_pool_eligible") else 1.0
        atom_mult = 1.15 if c.get("atom_eligible") else 1.0
        marginal_score = max(0.0, (0.55 * sh + 0.45 * fit) * (1.0 - sc) * pp_mult * atom_mult)
        efficiency = marginal_score / cost
        eligible.append((efficiency, cost, c))

    eligible.sort(key=lambda x: x[0], reverse=True)
    chosen: list[dict[str, Any]] = []
    spent = 0
    total_score = 0.0
    for eff, cost, c in eligible:
        if spent + cost > weekly_budget:
            continue
        spent += cost
        total_score += eff * cost
        chosen.append(
            {
                "alpha_id": str(c.get("alpha_id") or ""),
                "region": str(c.get("region") or "USA"),
                "cost_points": cost,
                "efficiency": round(eff * 10000.0, 4),
            }
        )
    return {
        "weekly_budget": weekly_budget,
        "spent_points": spent,
        "remaining_points": weekly_budget - spent,
        "selected_count": len(chosen),
        "expected_marginal_score": round(total_score, 4),
        "allocations": chosen,
    }
