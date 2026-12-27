from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from quant_core.io_utils import atomic_write_json
from worldquant_brain.ai_tuned_triage_index import default_surrogate_model_dir, default_vault_db_path
from worldquant_brain.ast_genetic_synthesizer import (
    crossover_expressions,
    load_targeted_parent_seeds,
    mutate_expression_orthogonal,
)
from worldquant_brain.d0_and_ast_engine import (
    ASTFamilyPruner,
    SQLiteEVPriorityQueue,
    generate_usa_d0_candidates,
    validate_usa_d0_expression,
)
from worldquant_brain.fastexpr_linter import has_nested_turnover_wrapper, lint_fastexpr
from worldquant_brain.local_alpha_prescreener import (
    resolve_effective_corr_threshold,
    score_alpha_with_surrogate,
)
from worldquant_brain.pre_sim_guard import PreSimSevenGateGuard
from worldquant_brain.superalpha_optimizer import run_superalpha_optimization

_DEFAULT_SIM_OUT = _REPO_ROOT / "data_persistence" / "superalpha_portfolio_sim_p587.json"
_DEFAULT_BATCH_OUT = _REPO_ROOT / "ai_tuned_alphas" / "ai_tuned_batch_20261227_usa_d0_targeted_p587.json"
_DEFAULT_VAULT_JSON = _REPO_ROOT / "data_persistence" / "qualified_alpha_formulas_vault.json"
_DEFAULT_FEEDBACK_JSON = _REPO_ROOT / "data_persistence" / "failed_checks_feedback.json"
_POISON_RE = re.compile(r"\bfnd110_[a-z0-9_]*\b|\bfundamental110\b|\bts_target_tvr_decay\b|\bbookvalue_ps\b|\bfnd6_oancf\b|\bbonus_share_rate\b", re.IGNORECASE)

_D0_SAFE_NEUTS: tuple[str, ...] = (
    "CROWDING",
    "FAST",
    "REVERSION_AND_MOMENTUM",
    "SUBINDUSTRY",
    "INDUSTRY",
    "STATISTICAL",
)


def _default_queue_db_path() -> Path:
    state_dir = Path(os.getenv("QUANT_LOCAL_STATE_DIR") or r"C:\quant_envs\state")
    return state_dir / "ev_priority_queue.db"


def _make_usa_d0_settings(neut: str, decay: int, *, truncation: float = 0.04) -> dict[str, Any]:
    return {
        "instrumentType": "EQUITY",
        "region": "USA",
        "universe": "TOP3000",
        "delay": 0,
        "decay": int(decay),
        "neutralization": str(neut).upper(),
        "truncation": float(truncation),
        "pasteurization": "ON",
        "unitHandling": "VERIFY",
        "nanHandling": "ON",
        "maxTrade": "OFF",
        "language": "FASTEXPR",
        "visualization": False,
        "simulationMode": "FULL",
        "testPeriod": "P0Y0M",
    }


def _infer_theme(expr: str, dataset_id: str = "") -> str:
    low = f"{dataset_id} {expr}".lower()
    if any(k in low for k in ("implied_volatility", "pcr_", "opt_d0", "option")):
        return "option"
    if any(k in low for k in ("cashflow_op", "ebitda", "operating_income", "sales", "assets", "equity", "debt", "fnd")):
        return "fundamental"
    return "pv"


def _build_llz6xbw9_and_d0_seed_candidates(
    vault_db_path: Path,
    *,
    seed: int = 587,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    targeted_buckets = load_targeted_parent_seeds(
        vault_db_path,
        targeted_parent_ids=("LLz6XbW9",),
        include_clean_usa_d0=True,
    )
    usa_d0_parents = list(targeted_buckets.get(("USA", 0)) or [])

    llz_core = "divide(ts_backfill(sales, 60), add(abs(ts_backfill(assets, 60)), 1.0))"
    llz_parent = next((p for p in usa_d0_parents if p.get("alpha_id") == "LLz6XbW9"), None)

    raw_items: list[dict[str, Any]] = []

    llz_variants: list[tuple[str, str, str, int, str]] = [
        (
            "winsorize(zscore(vector_neut(ts_zscore(divide(ts_backfill(sales, 60), add(abs(ts_backfill(assets, 60)), 1.0)), 40), rank(returns))), std=3.0)",
            "fundamental",
            "CROWDING",
            4,
            "LLz6XbW9_ortho_z40_returns",
        ),
        (
            "group_neutralize(winsorize(vector_neut(ts_rank(divide(ts_backfill(sales, 60), add(abs(ts_backfill(assets, 60)), 1.0)), 63), rank(ts_std_dev(returns, 20))), std=3.0), subindustry)",
            "fundamental",
            "FAST",
            4,
            "LLz6XbW9_ortho_r63_vol",
        ),
        (
            "hump(group_neutralize(winsorize(vector_neut(ts_delta(divide(ts_backfill(sales, 60), add(abs(ts_backfill(assets, 60)), 1.0)), 21), rank(adv20)), std=3.0), industry), hump=0.002)",
            "fundamental",
            "REVERSION_AND_MOMENTUM",
            3,
            "LLz6XbW9_ortho_d21_adv20",
        ),
        (
            "winsorize(zscore(ts_decay_linear(vector_neut(divide(ts_backfill(sales, 60), add(abs(ts_backfill(assets, 60)), 1.0)), rank(cap)), 4)), std=3.0)",
            "fundamental",
            "SUBINDUSTRY",
            4,
            "LLz6XbW9_ortho_cap_decay4",
        ),
        (
            "group_neutralize(winsorize(vector_neut(add(rank(divide(ts_backfill(sales, 60), add(abs(ts_backfill(assets, 60)), 1.0))), rank(divide(ts_backfill(cashflow_op, 60), add(abs(ts_backfill(assets, 60)), 1.0)))), rank(returns)), std=3.0), subindustry)",
            "fundamental",
            "CROWDING",
            4,
            "LLz6XbW9_x_cashflow_op",
        ),
        (
            "winsorize(zscore(vector_neut(add(rank(divide(ts_backfill(sales, 60), add(abs(ts_backfill(assets, 60)), 1.0))), rank(divide(ts_backfill(ebitda, 60), add(abs(ts_backfill(sales, 60)), 1.0)))), rank(ts_std_dev(returns, 20)))), std=3.0)",
            "fundamental",
            "FAST",
            4,
            "LLz6XbW9_x_ebitda",
        ),
        (
            "group_neutralize(winsorize(vector_neut(add(rank(divide(ts_backfill(sales, 60), add(abs(ts_backfill(assets, 60)), 1.0))), rank(divide(ts_backfill(operating_income, 60), add(abs(ts_backfill(assets, 60)), 1.0)))), rank(adv20)), std=3.0), industry)",
            "fundamental",
            "REVERSION_AND_MOMENTUM",
            3,
            "LLz6XbW9_x_operating_income",
        ),
        (
            "winsorize(zscore(vector_neut(subtract(rank(divide(ts_backfill(sales, 60), add(abs(ts_backfill(assets, 60)), 1.0))), rank(divide(subtract(close, vwap), add(ts_std_dev(close, 15), 0.0001)))), rank(returns))), std=3.0)",
            "fundamental",
            "CROWDING",
            3,
            "LLz6XbW9_x_vwap_rev",
        ),
        (
            "winsorize(zscore(vector_neut(add(rank(divide(ts_backfill(sales, 60), add(abs(ts_backfill(assets, 60)), 1.0))), rank(subtract(ts_backfill(implied_volatility_call_30, 60), ts_backfill(implied_volatility_put_30, 60)))), rank(returns))), std=3.0)",
            "option",
            "SUBINDUSTRY",
            4,
            "LLz6XbW9_x_iv_skew",
        ),
    ]
    for expr_v, ds_v, neut_v, dec_v, tag_v in llz_variants:
        raw_items.append({
            "expression": expr_v,
            "dataset_id": ds_v,
            "theme": _infer_theme(expr_v, ds_v),
            "parent_alpha_id": f"LLz6XbW9:{tag_v}",
            "settings": _make_usa_d0_settings(neut_v, dec_v, truncation=0.04),
            "is_llz_lineage": True,
        })

    template_pack = generate_usa_d0_candidates(limit=36)
    target_keywords = (
        "cashflow_op",
        "ebitda",
        "operating_income",
        "vwap",
        "close",
        "implied_volatility",
        "sales",
    )
    template_seeds: list[dict[str, Any]] = []
    for item in template_pack:
        ex_t = str(item.get("expression") or "")
        if _POISON_RE.search(ex_t):
            continue
        if any(k in ex_t.lower() for k in target_keywords):
            sett_t = dict(item.get("settings") or {})
            neut_t = str(sett_t.get("neutralization") or "CROWDING").upper()
            if neut_t not in _D0_SAFE_NEUTS:
                neut_t = "CROWDING"
            dec_t = min(4, max(2, int(sett_t.get("decay") or 3)))
            raw_items.append({
                "expression": ex_t,
                "dataset_id": str(item.get("dataset_id") or item.get("theme") or "usa_d0"),
                "theme": _infer_theme(ex_t, str(item.get("dataset_id") or "")),
                "parent_alpha_id": str(item.get("id") or "usa_d0_tpl"),
                "settings": _make_usa_d0_settings(neut_t, dec_t, truncation=0.04),
                "is_llz_lineage": ("sales" in ex_t.lower() and "assets" in ex_t.lower()),
            })
            template_seeds.append({
                "alpha_id": str(item.get("id") or "tpl"),
                "expression": ex_t,
                "dataset_id": str(item.get("dataset_id") or "usa_d0"),
                "turnover": 0.20,
            })

    combined_parents = list(usa_d0_parents) + template_seeds
    if llz_parent is None:
        combined_parents.insert(0, {
            "alpha_id": "LLz6XbW9",
            "expression": f"group_rank(winsorize({llz_core}, std=3.0), industry)",
            "dataset_id": "fundamental_core",
            "turnover": 0.0752,
        })

    for pa in combined_parents[:24]:
        for mut_e in mutate_expression_orthogonal(str(pa.get("expression") or ""), delay=0, rng=rng):
            if _POISON_RE.search(mut_e) or has_nested_turnover_wrapper(mut_e):
                continue
            raw_items.append({
                "expression": mut_e,
                "dataset_id": str(pa.get("dataset_id") or "usa_d0"),
                "theme": _infer_theme(mut_e, str(pa.get("dataset_id") or "")),
                "parent_alpha_id": f"mut:{pa.get('alpha_id') or 'd0'}",
                "settings": _make_usa_d0_settings(rng.choice(_D0_SAFE_NEUTS), rng.choice((2, 3, 4)), truncation=0.04),
                "is_llz_lineage": str(pa.get("alpha_id") or "") == "LLz6XbW9",
            })

    for i in range(min(len(combined_parents), 16)):
        pa = combined_parents[i]
        for j in range(i + 1, min(len(combined_parents), 18)):
            pb = combined_parents[j]
            if pa.get("alpha_id") != "LLz6XbW9" and (i + j) % 2 != 0:
                continue
            for child_e in crossover_expressions(str(pa.get("expression") or ""), str(pb.get("expression") or ""), rng):
                if _POISON_RE.search(child_e) or has_nested_turnover_wrapper(child_e):
                    continue
                ds_c = str(pa.get("dataset_id") or pb.get("dataset_id") or "usa_d0")
                raw_items.append({
                    "expression": child_e,
                    "dataset_id": ds_c,
                    "theme": _infer_theme(child_e, ds_c),
                    "parent_alpha_id": f"{pa.get('alpha_id') or 'p1'}x{pb.get('alpha_id') or 'p2'}",
                    "settings": _make_usa_d0_settings(rng.choice(_D0_SAFE_NEUTS), rng.choice((2, 3, 4)), truncation=0.04),
                    "is_llz_lineage": ("LLz6XbW9" in (str(pa.get("alpha_id") or ""), str(pb.get("alpha_id") or ""))),
                })

    return raw_items


def generate_and_validate_targeted_batch(
    *,
    vault_db_path: str | Path | None = None,
    queue_db_path: str | Path | None = None,
    surrogate_model_dir: str | Path | None = None,
    batch_output_path: str | Path | None = None,
    family_weights: Mapping[str, float] | None = None,
    max_corr_risk: float = 0.72,
    target_count: int = 36,
    skip_enqueue: bool = False,
    seed: int = 587,
) -> dict[str, Any]:
    v_path = Path(vault_db_path) if vault_db_path else default_vault_db_path()
    q_path = Path(queue_db_path) if queue_db_path else _default_queue_db_path()
    m_dir = Path(surrogate_model_dir) if surrogate_model_dir else default_surrogate_model_dir()
    out_batch = Path(batch_output_path) if batch_output_path else _DEFAULT_BATCH_OUT

    guard = PreSimSevenGateGuard(
        vault_path=_DEFAULT_VAULT_JSON if _DEFAULT_VAULT_JSON.is_file() else None,
        feedback_path=_DEFAULT_FEEDBACK_JSON if _DEFAULT_FEEDBACK_JSON.is_file() else None,
    )
    pruner = ASTFamilyPruner(max_similarity=0.80)
    fw_lookup = {str(k).upper(): float(v) for k, v in (family_weights or {}).items() if v is not None}

    raw_items = _build_llz6xbw9_and_d0_seed_candidates(v_path, seed=seed)
    gate_stats: Counter[str] = Counter()
    seen_norm: set[str] = set()
    survivors: list[dict[str, Any]] = []

    for item in raw_items:
        expr = str(item["expression"]).strip()
        sett = dict(item["settings"])
        norm = re.sub(r"\s+", "", expr.lower())
        if not expr or norm in seen_norm:
            gate_stats["DUPLICATE"] += 1
            continue
        seen_norm.add(norm)

        lr = lint_fastexpr(expr, sett, consultant_mode=True)
        if not lr.get("ok"):
            gate_stats["LINT_FAIL"] += 1
            continue

        d0_chk = validate_usa_d0_expression(expr, sett)
        if not d0_chk.get("ok"):
            gate_stats["USA_D0_FAIL"] += 1
            continue

        g_res = guard.evaluate(expr, sett)
        if not g_res.get("passed"):
            gate_stats[f"PRESIM_FAIL:{g_res.get('blocked_gate') or 'GUARD'}"] += 1
            continue

        ok_ast, _sim, _matched = pruner.check(expr)
        if not ok_ast:
            gate_stats["AST_PRUNED"] += 1
            continue

        ds_id = str(item.get("dataset_id") or d0_chk.get("theme") or "usa_d0")
        sc = score_alpha_with_surrogate(expr, region="USA", dataset_id=ds_id, delay=0, model_dir=m_dir)
        pp = float(sc.get("pass_prob") or 0.15)
        cr = float(sc.get("corr_risk_prob") or 0.0)
        eff_thr = resolve_effective_corr_threshold(float(max_corr_risk), sc)
        if sc.get("surrogate_active") and cr >= eff_thr:
            gate_stats["SURROGATE_CORR_FAIL"] += 1
            continue

        pruner.add(expr, item_id=str(item.get("parent_alpha_id") or norm[:16]))
        theme = str(d0_chk.get("theme") or item.get("theme") or "fundamental")
        arm_k = f"USA|D0|{theme}".upper()
        arm_w = float(fw_lookup.get(arm_k, 1.25))
        llz_boost = 1.15 if item.get("is_llz_lineage") else 1.0
        ev_score = round(pp * max(0.05, 1.0 - cr) * arm_w * llz_boost, 6)
        gate_stats["SURVIVOR"] += 1

        survivors.append({
            "expression": expr,
            "settings": sett,
            "dataset_id": ds_id,
            "theme": theme,
            "source": "SUPERALPHA_TARGETED_USA_D0_P587",
            "parent_alpha_id": str(item.get("parent_alpha_id") or ""),
            "is_llz_lineage": bool(item.get("is_llz_lineage")),
            "priority": int(round((155 if item.get("is_llz_lineage") else 145) * max(1.0, arm_w))),
            "pass_prob": round(pp, 4),
            "corr_risk_prob": round(cr, 4),
            "effective_corr_threshold": round(eff_thr, 4),
            "ev_score": ev_score,
            "ev_per_sec": round(ev_score * 2.6 / 12.0, 6),
            "estimated_sec": 12.0,
            "track_hint": "EXPERT_USA_D0",
            "tuning_rationale": (
                f"P587 SuperAlpha targeted USA|D0|{theme} "
                f"(pass={round(pp, 4)}, corr={round(cr, 4)}<{round(eff_thr, 4)}, arm_w={round(arm_w, 3)})"
            ),
        })

    survivors.sort(
        key=lambda r: (
            1 if r["is_llz_lineage"] else 0,
            r["ev_score"],
            r["pass_prob"] - r["corr_risk_prob"],
        ),
        reverse=True,
    )
    selected = survivors[: max(1, int(target_count))]

    by_theme = Counter(s["theme"] for s in selected)
    llz_count = sum(1 for s in selected if s["is_llz_lineage"])
    batch_payload = {
        "batch_id": "usa_d0_targeted_p587_20261227",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generator": "scripts/run_superalpha_optimizer.py",
        "parent_focus": ["LLz6XbW9", "USA_D0_FUNDAMENTAL", "USA_D0_PV", "USA_D0_OPTION"],
        "validation_summary": {
            "raw_candidates_evaluated": len(raw_items),
            "survivors_total": len(survivors),
            "selected_count": len(selected),
            "llz6xbw9_lineage_count": llz_count,
            "by_theme": dict(by_theme),
            "gate_stats": dict(gate_stats),
        },
        "candidates": selected,
    }
    atomic_write_json(out_batch, batch_payload, indent=2, ensure_ascii=False)

    enqueued_count = 0
    if not skip_enqueue and selected:
        queue = SQLiteEVPriorityQueue(q_path)
        try:
            q_items = []
            for s in selected:
                digest = hashlib.sha1(f"USA|0|{s['expression']}".encode("utf-8")).hexdigest()[:16]
                q_items.append({
                    "queue_id": f"sa587_{digest}",
                    "expression": s["expression"],
                    "region": "USA",
                    "delay": 0,
                    "universe": "TOP3000",
                    "dataset_id": s["dataset_id"],
                    "neutralization": s["settings"]["neutralization"],
                    "decay": s["settings"]["decay"],
                    "truncation": s["settings"]["truncation"],
                    "ev_per_sec": s["ev_per_sec"],
                    "pass_prob": s["pass_prob"],
                    "corr_risk_prob": s["corr_risk_prob"],
                    "estimated_sec": s["estimated_sec"],
                    "source": s["source"],
                    "settings": s["settings"],
                })
            enqueued_count = queue.enqueue_batch(q_items)
        finally:
            queue.close()

    return {
        "ok": True,
        "batch_output_path": str(out_batch),
        "queue_db_path": str(q_path) if not skip_enqueue else "",
        "enqueued_count": int(enqueued_count),
        "raw_candidates_evaluated": len(raw_items),
        "survivors_total": len(survivors),
        "selected_count": len(selected),
        "llz6xbw9_lineage_count": llz_count,
        "by_theme": dict(by_theme),
        "gate_stats": dict(gate_stats),
    }


def run_all(
    *,
    vault_db_path: str | Path | None = None,
    queue_db_path: str | Path | None = None,
    surrogate_model_dir: str | Path | None = None,
    sim_output_path: str | Path | None = None,
    batch_output_path: str | Path | None = None,
    max_corr_risk: float = 0.72,
    target_count: int = 36,
    skip_enqueue: bool = False,
) -> dict[str, Any]:
    t0 = time.monotonic()
    sim_res = run_superalpha_optimization(
        vault_db_path=vault_db_path,
        output_path=sim_output_path or _DEFAULT_SIM_OUT,
    )
    if not sim_res.get("ok"):
        return {"ok": False, "error": sim_res.get("error", "superalpha_sim_failed"), "sim": sim_res}

    batch_res = generate_and_validate_targeted_batch(
        vault_db_path=vault_db_path,
        queue_db_path=queue_db_path,
        surrogate_model_dir=surrogate_model_dir,
        batch_output_path=batch_output_path or _DEFAULT_BATCH_OUT,
        family_weights=sim_res.get("family_weights") or {},
        max_corr_risk=max_corr_risk,
        target_count=target_count,
        skip_enqueue=skip_enqueue,
    )
    return {
        "ok": True,
        "sim_output_path": str(sim_output_path or _DEFAULT_SIM_OUT),
        "universe_counts": sim_res.get("universe_counts"),
        "account_correlation_summary": {
            k: v
            for k, v in (sim_res.get("account_correlation_matrix") or {}).items()
            if k not in ("matrix", "alpha_ids")
        },
        "pyramid_osmosis_summary": {
            "pyramid_filled": (sim_res.get("pyramid_osmosis_gap_map") or {}).get("pyramid_filled"),
            "pyramid_total": (sim_res.get("pyramid_osmosis_gap_map") or {}).get("pyramid_total"),
            "top_5_cells": ((sim_res.get("pyramid_osmosis_gap_map") or {}).get("top_gap_cells") or [])[:5],
        },
        "superalpha_baskets_summary": [
            {
                "target_size": b["target_basket_size"],
                "actual_size": b["actual_basket_size"],
                "sim_sharpe": b["simulated_portfolio_sharpe"],
                "marginal_lift_vs_best": b["marginal_sharpe_lift_vs_best"],
                "avg_pw_corr": b["avg_pairwise_corr"],
                "max_pw_corr": b["max_pairwise_corr"],
                "effective_max_weight": b["effective_max_weight"],
                "portfolio_turnover": b["portfolio_turnover"],
                "payout_mult_lift": b["consultant_payout_multiplier_lift"],
            }
            for b in ((sim_res.get("superalpha_simulation") or {}).get("baskets") or [])
        ],
        "targeted_batch_summary": batch_res,
        "elapsed_seconds": round(time.monotonic() - t0, 3),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P587 SuperAlpha Optimizer & Targeted USA D0 Batch Generator")
    parser.add_argument("--vault-db", type=str, default=None)
    parser.add_argument("--queue-db", type=str, default=None)
    parser.add_argument("--surrogate-model-dir", type=str, default=None)
    parser.add_argument("--sim-out", type=str, default=None)
    parser.add_argument("--batch-out", type=str, default=None)
    parser.add_argument("--max-corr-risk", type=float, default=0.72)
    parser.add_argument("--target-count", type=int, default=36)
    parser.add_argument("--skip-enqueue", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    summary = run_all(
        vault_db_path=args.vault_db,
        queue_db_path=args.queue_db,
        surrogate_model_dir=args.surrogate_model_dir,
        sim_output_path=args.sim_out,
        batch_output_path=args.batch_out,
        max_corr_risk=args.max_corr_risk,
        target_count=args.target_count,
        skip_enqueue=bool(args.skip_enqueue),
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
