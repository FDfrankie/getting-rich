"""Legacy compatibility wrapper (superseded in production by superalpha_optimizer.py as of P592)."""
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
P653_OSMOSIS_MARKER = "P653_OSMOSIS_FINITE_AND_BUDGET_GUARD"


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


def _round_exact_points(weights: list[float], total_pts: int = 100000, step: int = 100) -> list[int]:
    if not weights:
        return []
    safe_step = max(1, safe_int(step, 100))
    safe_total = max(0, safe_int(total_pts, 100000))
    units_total = safe_total // safe_step
    clean_w = [max(0.0, _finite_float(w, 0.0)) for w in weights]
    w_sum = sum(clean_w)
    if w_sum <= 0.0 or not math.isfinite(w_sum):
        norm = [1.0 / len(clean_w)] * len(clean_w)
    else:
        norm = [w / w_sum for w in clean_w]
    raw_u = [x * units_total for x in norm]
    floored = [int(math.floor(x)) for x in raw_u]
    rem = units_total - sum(floored)
    order = sorted(range(len(raw_u)), key=lambda i: (raw_u[i] - floored[i], norm[i]), reverse=True)
    for k in range(max(0, rem)):
        floored[order[k % len(order)]] += 1
    return [u * safe_step for u in floored]


def build_osmosis_allocation_plan(
    active_alphas: Sequence[Mapping[str, Any]],
    *,
    pnl_cache: Mapping[str, Sequence[float]] | None = None,
    target_lock_est: str = "2027-01-03T23:59:00-05:00",
    required_scopes: int = 3,
    min_alphas_per_scope: int = 10,
    scope_budget_points: int = 100000,
    max_ic_drop_ratio: float = 0.60,
    max_single_weight: float = 0.18,
    min_floor_weight: float = 0.0,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    import numpy as _np
    from datetime import datetime, timezone

    safe_req_scopes = max(1, safe_int(required_scopes, 3))
    safe_min_alphas = max(1, safe_int(min_alphas_per_scope, 10))
    safe_budget_pts = max(100, safe_int(scope_budget_points, 100000))
    safe_max_ic_drop = max(0.0, min(1.0, _finite_float(max_ic_drop_ratio, 0.60)))
    safe_floor_w = max(0.0, min(1.0, _finite_float(min_floor_weight, 0.0)))
    safe_cap_w = max(safe_floor_w, min(1.0, _finite_float(max_single_weight, 0.18)))

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in active_alphas:
        if not isinstance(row, Mapping):
            continue
        aid = str(row.get("alpha_id") or row.get("id") or "").strip()
        if not aid:
            continue
        sett = row.get("settings") if isinstance(row.get("settings"), Mapping) else {}
        reg = str(row.get("region") or sett.get("region") or "").strip().upper()
        if not reg or reg in ("ALL", "KOR", "TWN", "HKG"):
            continue
        dly_raw = row.get("delay") if row.get("delay") is not None else sett.get("delay")
        dly = safe_int(dly_raw, 1)
        sh = _finite_float(row.get("sharpe"), 0.0)
        ic_sh_raw = row.get("ic_sharpe")
        if ic_sh_raw is None:
            is_obj = row.get("is") if isinstance(row.get("is"), Mapping) else {}
            ic_obj = is_obj.get("investabilityConstrained") if isinstance(is_obj.get("investabilityConstrained"), Mapping) else {}
            ic_sh_raw = ic_obj.get("sharpe")
        ic_sh = _finite_float(ic_sh_raw, sh) if ic_sh_raw is not None else sh
        ic_drop = ((sh - ic_sh) / sh) if sh > 1e-6 else 0.0
        skey = f"{reg}_D{dly}"
        grouped.setdefault(skey, []).append(
            {
                "alpha_id": aid,
                "region": reg,
                "delay": dly,
                "sharpe": round(sh, 4),
                "fitness": round(_finite_float(row.get("fitness"), 0.0), 4),
                "turnover": round(_finite_float(row.get("turnover"), 0.0), 4),
                "ic_sharpe": round(ic_sh, 4),
                "ic_drop_pct": round(ic_drop * 100.0, 2),
                "ic_excluded": bool(sh > 0.0 and ic_drop >= safe_max_ic_drop),
                "category": str(row.get("category") or "").strip().lower(),
            }
        )

    scopes_out: dict[str, Any] = {}
    eligible_count = 0
    for skey in sorted(grouped.keys()):
        all_rows = grouped[skey]
        excluded = [r for r in all_rows if r["ic_excluded"]]
        clean = [r for r in all_rows if not r["ic_excluded"]]
        clean.sort(key=lambda r: (r["ic_sharpe"], r["sharpe"], r["fitness"]), reverse=True)
        gap_raw = max(0, safe_min_alphas - len(all_rows))
        gap_clean = max(0, safe_min_alphas - len(clean))
        is_ready = len(clean) >= safe_min_alphas
        if is_ready:
            eligible_count += 1
        allocations: list[dict[str, Any]] = []
        proxy_ic_sharpe = 0.0
        sum_pts = 0
        if is_ready:
            use_n = len(clean)
            if use_n > 14:
                selected = clean[:14]
            else:
                selected = list(clean)
            base_scores = _np.array([max(0.05, _finite_float(r["ic_sharpe"], 0.0) * math.sqrt(max(0.1, _finite_float(r["fitness"], 0.0)))) for r in selected], dtype=float)
            m = len(selected)
            if pnl_cache:
                cols = []
                valid_idx = []
                for idx_s, r in enumerate(selected):
                    arr = pnl_cache.get(r["alpha_id"])
                    if arr is not None and len(arr) >= 60:
                        clean_arr = [_finite_float(x, 0.0) for x in arr[-252:]]
                        if len(clean_arr) >= 60:
                            cols.append(_np.asarray(clean_arr, dtype=float))
                            valid_idx.append(idx_s)
                if len(cols) >= 2:
                    min_len = min(len(a) for a in cols)
                    mat = _np.vstack([a[-min_len:] for a in cols])
                    stds = _np.std(mat, axis=1)
                    stds = _np.where(stds > 1e-12, stds, 1.0)
                    corr = _np.corrcoef(mat)
                    corr = _np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
                    _np.fill_diagonal(corr, 1.0)
                    pen = _np.ones(m, dtype=float)
                    for ii, orig_i in enumerate(valid_idx):
                        others = [max(0.0, _finite_float(corr[ii, jj], 0.0)) for jj in range(len(valid_idx)) if jj != ii]
                        avg_c = float(sum(others) / max(1, len(others)))
                        pen[orig_i] = 1.0 / (1.0 + 1.5 * avg_c)
                    base_scores = base_scores * pen
            w = base_scores / max(1e-12, float(_np.sum(base_scores)))
            for _ in range(8):
                w = _np.clip(w, safe_floor_w, safe_cap_w)
                ws = float(_np.sum(w))
                if ws <= 0.0 or not math.isfinite(ws):
                    w = _np.full(m, 1.0 / m)
                else:
                    w = w / ws
            pts_list = _round_exact_points(w.tolist(), total_pts=safe_budget_pts, step=100)
            sum_pts = sum(pts_list)
            for r, pts in zip(selected, pts_list):
                wt = pts / float(safe_budget_pts)
                proxy_ic_sharpe += wt * _finite_float(r.get("ic_sharpe"), 0.0)
                allocations.append(
                    {
                        "alpha_id": r["alpha_id"],
                        "points": int(pts),
                        "weight_pct": round(_finite_float(wt * 100.0, 0.0), 2),
                        "sharpe": _finite_float(r.get("sharpe"), 0.0),
                        "ic_sharpe": _finite_float(r.get("ic_sharpe"), 0.0),
                        "ic_drop_pct": _finite_float(r.get("ic_drop_pct"), 0.0),
                        "fitness": _finite_float(r.get("fitness"), 0.0),
                        "turnover": _finite_float(r.get("turnover"), 0.0),
                        "category": r["category"],
                    }
                )
            allocations.sort(key=lambda x: (-x["points"], x["alpha_id"]))
            status = "READY"
        else:
            status = f"NEEDS_{gap_raw}_MORE_ALPHAS" if gap_raw > 0 else f"NEEDS_{gap_clean}_IC_CLEAN_ALPHAS"
        scopes_out[skey] = {
            "status": status,
            "active_count": len(all_rows),
            "ic_clean_count": len(clean),
            "gap_raw": gap_raw,
            "gap_ic_clean": gap_clean,
            "sum_points": int(sum_pts),
            "proxy_ic_sharpe": round(_finite_float(proxy_ic_sharpe, 0.0), 4),
            "excluded_ic60": [
                {
                    "alpha_id": r["alpha_id"],
                    "sharpe": _finite_float(r.get("sharpe"), 0.0),
                    "ic_sharpe": _finite_float(r.get("ic_sharpe"), 0.0),
                    "ic_drop_pct": _finite_float(r.get("ic_drop_pct"), 0.0),
                }
                for r in excluded
            ],
            "allocations": allocations,
        }

    shortfall_scopes = max(0, safe_req_scopes - eligible_count)
    action_needed = (
        "SUBMIT_AND_LOCK_ALL_3_SCOPES"
        if shortfall_scopes == 0
        else f"UNLOCK_{shortfall_scopes}_MORE_SCOPE(S)_BEFORE_SUNDAY_2359_EST"
    )
    plan: dict[str, Any] = {
        "ok": True,
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_lock_est": target_lock_est,
        "required_scopes": safe_req_scopes,
        "min_alphas_per_scope": safe_min_alphas,
        "scope_budget_points": safe_budget_pts,
        "eligible_scope_count": eligible_count,
        "shortfall_scopes": shortfall_scopes,
        "action_needed": action_needed,
        "read_only_recommendation": True,
        "scopes": scopes_out,
    }
    if output_path is not None:
        from pathlib import Path as _Path_osm
        from quant_core.io_utils import atomic_write_json as _awj_osm
        out_p = _Path_osm(output_path)
        _awj_osm(out_p, plan, indent=2, ensure_ascii=False, allow_nan=False)
    return plan
