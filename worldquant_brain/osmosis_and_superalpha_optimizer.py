"""P98 Consultant Profit-Max: SuperAlpha <=8,000 Ops Guard & Weekly 100,000-pt Osmosis Optimizer."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from worldquant_brain.consultant_rules import safe_float, safe_int

SUPERALPHA_MAX_OPS = 8000
SUPERALPHA_MIN_SELECTIONS = 10
SUPERALPHA_MIN_TURNOVER = 0.02
SUPERALPHA_MAX_TURNOVER = 0.40
WEEKLY_OSMOSIS_POINT_BUDGET = 100_000
P313_MARKER = "P313_OSMOSIS_FINITE_GUARD"


def _finite_float(val: Any, default: float = 0.0) -> float:
    f = safe_float(val, default)
    return f if math.isfinite(f) else default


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
    max_pairwise_corr: float = 0.45,
    max_count: int = 20,
    pairwise_corr_matrix: Mapping[tuple[str, str], float] | None = None,
    require_pairwise_matrix: bool = False,
) -> SuperAlphaBasketResult:
    """P103: Strictly group by (region, universe, delay), enforce 10-20 alphas, <=8,000 ops, 2%-40% turnover & pairwise corr < 0.45."""
    reasons: list[str] = []
    cohorts: dict[tuple[str, str, int], list[Mapping[str, Any]]] = {}
    for c in candidates:
        sett = c.get("settings") if isinstance(c.get("settings"), Mapping) else {}
        if str(c.get("simulationMode") or sett.get("simulationMode") or "").upper() == "QUICK":
            continue
        reg = str(c.get("region") or sett.get("region") or "USA").strip().upper()
        uni = str(c.get("universe") or sett.get("universe") or "TOP3000").strip().upper()
        dly = safe_int(c.get("delay") if c.get("delay") is not None else sett.get("delay"), 1)
        cohorts.setdefault((reg, uni, dly), []).append(c)

    best_selected: list[Mapping[str, Any]] = []
    best_ops = 0
    for _key, cohort_items in sorted(
        cohorts.items(),
        key=lambda kv: (
            len(kv[1]),
            sum(_finite_float(x.get("fitness"), 0.0) * 0.5 + _finite_float(x.get("sharpe"), 0.0) * 0.5 for x in kv[1])
            / max(1, len(kv[1])),
        ),
        reverse=True,
    ):
        ranked = sorted(
            cohort_items,
            key=lambda c: (_finite_float(c.get("fitness"), 0.0) * 0.5 + _finite_float(c.get("sharpe"), 0.0) * 0.5),
            reverse=True,
        )
        cur_sel: list[Mapping[str, Any]] = []
        seen_skels: set[str] = set()
        cur_ops = 0
        for c in ranked:
            if len(cur_sel) >= min(20, safe_int(max_count, 20)):
                break
            tv = _finite_float(c.get("turnover"), 0.0)
            if tv < SUPERALPHA_MIN_TURNOVER or tv > SUPERALPHA_MAX_TURNOVER:
                continue
            aid = str(c.get("alpha_id") or "")
            if pairwise_corr_matrix is not None:
                corr_ok = True
                for prev in cur_sel:
                    pid = str(prev.get("alpha_id") or "")
                    pair_val = pairwise_corr_matrix.get((aid, pid))
                    if pair_val is None:
                        pair_val = pairwise_corr_matrix.get((pid, aid))
                    if pair_val is None:
                        if require_pairwise_matrix:
                            corr_ok = False
                            break
                    elif abs(safe_float(pair_val, 1.0)) >= max_pairwise_corr:
                        corr_ok = False
                        break
                if not corr_ok:
                    continue
            elif require_pairwise_matrix:
                continue
            else:
                corr = safe_float(c.get("self_correlation"), 0.0)
                if corr >= max_pairwise_corr:
                    continue
            ops = safe_int(c.get("ops_count"), 0) or estimate_ops_count(str(c.get("expression") or ""))
            if cur_ops + ops > max_ops:
                continue
            skel = str(c.get("skeleton") or aid)
            if skel and skel in seen_skels:
                continue
            cur_sel.append(c)
            if skel:
                seen_skels.add(skel)
            cur_ops += ops
        if len(cur_sel) > len(best_selected):
            best_selected = cur_sel
            best_ops = cur_ops

    selected = best_selected
    total_ops = best_ops

    if len(selected) < min_selections:
        reasons.append(f"SUPERALPHA_UNDER_MIN_SELECTIONS ({len(selected)} < {min_selections})")
    if total_ops > max_ops:
        reasons.append(f"SUPERALPHA_OPS_EXCEEDED ({total_ops} > {max_ops})")

    avg_tv = sum(_finite_float(c.get("turnover"), 0.0) for c in selected) / max(1, len(selected))
    avg_sh = sum(_finite_float(c.get("sharpe"), 0.0) for c in selected) / max(1, len(selected))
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
    min_selections: int = 10,
    min_scopes: int = 3,
) -> dict[str, Any]:
    """Allocate weekly 100,000-pt Osmosis submission budget by marginal quality-per-point efficiency."""
    budget = max(0, safe_int(weekly_budget, WEEKLY_OSMOSIS_POINT_BUDGET))
    eligible: list[tuple[float, int, str, str, Mapping[str, Any]]] = []
    seen_osmosis_ids: set[str] = set()
    for c in candidates:
        sett = c.get("settings") if isinstance(c.get("settings"), Mapping) else {}
        if str(c.get("simulationMode") or sett.get("simulationMode") or "").upper() == "QUICK":
            continue
        aid = str(c.get("alpha_id") or "").strip()
        if aid:
            if aid in seen_osmosis_ids:
                continue
            seen_osmosis_ids.add(aid)
        sc = _finite_float(c.get("self_correlation"), 0.0)
        if sc >= max_self_corr:
            continue
        eff_sc = max(0.0, sc)
        cost = max(1, safe_int(c.get("osmosis_cost_points"), 5000))
        sh = _finite_float(c.get("sharpe"), 0.0)
        fit = _finite_float(c.get("fitness"), 0.0)
        pp_mult = 1.25 if c.get("power_pool_eligible") else 1.0
        atom_mult = 1.15 if c.get("atom_eligible") else 1.0
        marginal_score = max(0.0, (0.55 * sh + 0.45 * fit) * (1.0 - eff_sc) * pp_mult * atom_mult)
        efficiency = marginal_score / cost
        reg = str(c.get("region") or sett.get("region") or "USA").strip().upper() or "USA"
        dly = safe_int(c.get("delay") if c.get("delay") is not None else sett.get("delay"), 1)
        scope = str(c.get("scope") or f"{reg}_D{dly}").strip().upper()
        eligible.append((efficiency, cost, scope, reg, c))

    eligible.sort(key=lambda x: x[0], reverse=True)
    chosen: list[dict[str, Any]] = []
    chosen_indices: set[int] = set()
    scopes_seen: set[str] = set()
    spent = 0
    total_score = 0.0

    for idx, (eff, cost, scope, reg, c) in enumerate(eligible):
        if len(scopes_seen) >= min_scopes:
            break
        if scope in scopes_seen or spent + cost > budget:
            continue
        scopes_seen.add(scope)
        chosen_indices.add(idx)
        spent += cost
        total_score += eff * cost
        chosen.append(
            {
                "alpha_id": str(c.get("alpha_id") or ""),
                "region": reg,
                "scope": scope,
                "cost_points": cost,
                "efficiency": round(eff * 10000.0, 4),
            }
        )

    for idx, (eff, cost, scope, reg, c) in enumerate(eligible):
        if idx in chosen_indices:
            continue
        if spent + cost > budget:
            continue
        scopes_seen.add(scope)
        spent += cost
        total_score += eff * cost
        chosen.append(
            {
                "alpha_id": str(c.get("alpha_id") or ""),
                "region": reg,
                "scope": scope,
                "cost_points": cost,
                "efficiency": round(eff * 10000.0, 4),
            }
        )

    reasons: list[str] = []
    if len(chosen) < min_selections:
        reasons.append(f"OSMOSIS_UNDER_MIN_SELECTIONS ({len(chosen)} < {min_selections})")
    if len(scopes_seen) < min_scopes:
        reasons.append(f"OSMOSIS_UNDER_MIN_SCOPES ({len(scopes_seen)} < {min_scopes})")

    return {
        "ok": len(reasons) == 0,
        "reasons": reasons,
        "weekly_budget": budget,
        "spent_points": spent,
        "remaining_points": budget - spent,
        "selected_count": len(chosen),
        "scope_count": len(scopes_seen),
        "scopes": sorted(scopes_seen),
        "expected_marginal_score": round(total_score, 4),
        "allocations": chosen,
    }
