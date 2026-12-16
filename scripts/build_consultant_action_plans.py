"""Generate Consultant reserve activation, cross-region porting, Pyramid coverage, and SuperAlpha plans.

Read-only script: never modifies alpha_vault.db or submits any Alpha to WorldQuant BRAIN.
Outputs:
  - data_persistence/consultant_reserve_port_plan.json
  - data_persistence/consultant_pyramid_and_superalpha_plan.json
"""
from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_persistence.state_paths import resolve_sqlite_path
from quant_core.io_utils import atomic_write_json
from worldquant_brain.alpha_miner import extract_expression_skeleton
from worldquant_brain.consultant_rules import (
    CONSULTANT_REGION_PROFILES,
    assemble_superalpha_candidate_basket,
    build_consultant_overfit_probes,
    build_reserve_activation_and_port_plan,
    build_superalpha_selection_plan,
    compute_dynamic_slot_allocation,
    compute_pyramid_coverage,
    tag_special_alpha_programs,
)
from worldquant_brain.pre_submission_gate import compute_deflated_sharpe_ratio


def _atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_json(path, payload, indent=2, ensure_ascii=False, fsync=True)

DEFAULT_PENDING_STATUS = PROJECT_ROOT / "data_persistence" / "brain_pending_status.json"
DEFAULT_MASTER_VAULT = PROJECT_ROOT / "BRAIN_官方知識庫與研究紀錄" / "consultant_retest_master_vault.json"


def infer_dataset_id_from_expression(expression: str) -> str:
    """Backfill Brain dataset_id from expression field prefixes when archive metadata omits dataset_id."""
    low = str(expression or "").lower()
    if any(t in low for t in ("est_", "anl4_", "adj_net_income")):
        return "analyst4"
    if any(t in low for t in ("fn_", "fnd6_", "fnd2_", "fnd17_", "operating_income", "cashflow", "ebitda", "assets", "liabilities", "equity", "sga")):
        return "fundamental6"
    if any(t in low for t in ("iv_", "implied_volatility", "historical_volatility", "pcr_oi")):
        return "option8"
    if any(t in low for t in ("mdl", "fscore_")):
        return "model16"
    if any(t in low for t in ("news", "nws")):
        return "news12"
    if any(t in low for t in ("scl12_", "social")):
        return "socialmedia12"
    if any(t in low for t in ("rsk", "beta_last_")):
        return "risk69"
    if any(t in low for t in ("close", "open", "high", "low", "volume", "vwap", "adv20", "returns")):
        return "pv1"
    return ""


def _resolve_historical_tried_total(pending_status_path: Path = DEFAULT_PENDING_STATUS) -> int:
    data = _load_json_safe(pending_status_path)
    if isinstance(data, dict):
        for key in ("historical_tried_total", "total_tried", "simulations_tried_total"):
            val = data.get(key)
            if val is not None:
                try:
                    n = int(val)
                    if n > 0:
                        return n
                except (TypeError, ValueError) as _int_exc:
                    _logger.debug("Invalid tried count %r for %s: %s", val, key, _int_exc)
    return 19972
DEFAULT_FORMULA_VAULT = PROJECT_ROOT / "data_persistence" / "qualified_alpha_formulas_vault.json"
DEFAULT_DB_PATH = Path(
    resolve_sqlite_path(
        "BRAIN_DB_PATH",
        "alpha_vault.db",
        PROJECT_ROOT / "worldquant_brain" / "alpha_vault.db",
    )
)
DEFAULT_RESERVE_PLAN_OUT = PROJECT_ROOT / "data_persistence" / "consultant_reserve_port_plan.json"
DEFAULT_PYRAMID_PLAN_OUT = PROJECT_ROOT / "data_persistence" / "consultant_pyramid_and_superalpha_plan.json"


def _load_json_safe(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else default
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        fv = float(val)
        return int(fv) if math.isfinite(fv) else default
    except (TypeError, ValueError, OverflowError):
        return default


def _normalize_record(raw: dict[str, Any]) -> dict[str, Any]:
    sett = raw.get("settings") if isinstance(raw.get("settings"), dict) else {}
    region = str(raw.get("region") or sett.get("region") or "USA").strip().upper() or "USA"
    universe = str(raw.get("universe") or sett.get("universe") or "TOP3000").strip().upper() or "TOP3000"
    raw_delay = raw.get("delay") if raw.get("delay") is not None else sett.get("delay")
    delay = _safe_int(raw_delay, 1)
    raw_decay = raw.get("decay") if raw.get("decay") is not None else sett.get("decay")
    decay = _safe_int(raw_decay, 4)
    norm_sett = dict(sett)
    norm_sett.setdefault("region", region)
    norm_sett.setdefault("universe", universe)
    norm_sett.setdefault("delay", delay)
    norm_sett.setdefault("decay", decay)

    to_val = _safe_float(raw.get("turnover"), 0.0)
    if 2.0 < to_val <= 100.0:
        to_val /= 100.0

    mg_val = _safe_float(raw.get("margin"), 0.0)

    return {
        "alpha_id": str(raw.get("alpha_id") or raw.get("brain_alpha_id") or "").strip(),
        "status": str(raw.get("status") or raw.get("submit_status") or "").strip().upper(),
        "tier": str(raw.get("tier") or "").strip().upper(),
        "expression": str(raw.get("expression") or "").strip(),
        "sharpe": _safe_float(raw.get("sharpe"), 0.0),
        "fitness": _safe_float(raw.get("fitness"), 0.0),
        "turnover": round(to_val, 6),
        "margin": mg_val,
        "sub_universe_sharpe": raw.get("sub_universe_sharpe"),
        "fail_count": _safe_int(raw.get("fail_count"), 0),
        "fail_checks": list(raw.get("fail_checks") or []),
        "region": region,
        "universe": universe,
        "delay": delay,
        "decay": decay,
        "settings": norm_sett,
        "dataset_id": str(raw.get("dataset_id") or "").strip() or infer_dataset_id_from_expression(str(raw.get("expression") or "")),
    }


def _read_db_readonly(db_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read qualified_alpha_archive and submitted/candidate tables read-only."""
    if not db_path.exists():
        return [], []
    archive_rows: list[dict[str, Any]] = []
    submitted_rows: list[dict[str, Any]] = []
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
    except Exception:
        return [], []
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "qualified_alpha_archive" in tables:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(qualified_alpha_archive)").fetchall()}
            for r in conn.execute("SELECT * FROM qualified_alpha_archive").fetchall():
                d = dict(r)
                sett = {}
                if d.get("settings_json"):
                    try:
                        sett = json.loads(d["settings_json"])
                    except Exception:
                        sett = {}
                if "region" in cols and d.get("region") and "region" not in sett:
                    sett["region"] = d["region"]
                d["settings"] = sett
                norm = _normalize_record(d)
                if norm["expression"]:
                    archive_rows.append(norm)
                    if norm["status"] in {"SUBMITTED", "ACTIVE"}:
                        submitted_rows.append(norm)
        if "alphas" in tables:
            for r in conn.execute("SELECT * FROM alphas").fetchall():
                d = dict(r)
                norm = _normalize_record(d)
                if norm["expression"] and norm["status"] in {"SUBMITTED", "ACTIVE"}:
                    submitted_rows.append(norm)
    except Exception as _db_exc:
        _logger.warning("Failed reading DB %s: %s", db_path, _db_exc)
    finally:
        conn.close()
    return archive_rows, submitted_rows


def build_consultant_plans(
    *,
    master_vault_path: Path = DEFAULT_MASTER_VAULT,
    formula_vault_path: Path = DEFAULT_FORMULA_VAULT,
    db_path: Path = DEFAULT_DB_PATH,
    reserve_out_path: Path = DEFAULT_RESERVE_PLAN_OUT,
    pyramid_out_path: Path = DEFAULT_PYRAMID_PLAN_OUT,
) -> tuple[dict[str, Any], dict[str, Any]]:
    now_utc = datetime.now(timezone.utc).isoformat()
    master_data = _load_json_safe(master_vault_path)
    master_items = master_data.get("alphas", []) if isinstance(master_data, dict) else []
    formula_data = _load_json_safe(formula_vault_path)
    formula_items: list[dict[str, Any]] = []
    if isinstance(formula_data, list):
        formula_items.extend(x for x in formula_data if isinstance(x, dict))
    elif isinstance(formula_data, dict):
        for _vault_key in ("consultant_reserve", "bronze_submittable_worst_first", "submitted", "alphas"):
            _bucket = formula_data.get(_vault_key)
            if isinstance(_bucket, list):
                formula_items.extend(x for x in _bucket if isinstance(x, dict))
    db_archive, db_submitted = _read_db_readonly(db_path)

    merged_by_id: dict[str, dict[str, Any]] = {}
    skel_to_aid: dict[str, str] = {}
    for src in (db_archive, formula_items, master_items):
        for raw in src:
            if not isinstance(raw, dict):
                continue
            norm = _normalize_record(raw)
            if not norm["expression"]:
                continue
            skel = extract_expression_skeleton(norm["expression"])
            aid = norm["alpha_id"] or skel_to_aid.get(skel) or f"expr:{skel}"
            if skel and skel not in skel_to_aid:
                skel_to_aid[skel] = aid
            if aid not in merged_by_id:
                merged_by_id[aid] = norm

    submitted_map: dict[str, dict[str, Any]] = {}
    for rec in db_submitted:
        skel = extract_expression_skeleton(rec["expression"])
        aid = rec["alpha_id"] or skel_to_aid.get(skel) or f"expr:{skel}"
        submitted_map[aid] = rec

    submitted_aids = set(submitted_map.keys())
    reserve_pool: list[dict[str, Any]] = []
    for aid, rec in merged_by_id.items():
        if aid in submitted_aids or rec["status"] in {"SUBMITTED", "ACTIVE"} or rec["tier"] == "SUBMITTED_ACTIVE":
            submitted_map.setdefault(aid, rec)
        else:
            if rec["fail_count"] == 0 or rec["sharpe"] >= 1.50 or rec["fitness"] >= 1.20:
                reserve_pool.append(rec)

    submitted_list = list(submitted_map.values())
    from worldquant_brain.consultant_rules import (
        cluster_orthogonal_reserve_alphas,
        load_live_gold_catalog,
        sanitize_regional_sim_settings,
    )
    from worldquant_brain.local_alpha_prescreener import is_pure_pv_fastexpr
    _cat_info = load_live_gold_catalog()
    _unavail = {str(r).strip().upper() for r in (_cat_info.get("regions_unavailable") or ())}
    _unavail.add("AMR")
    target_regions = tuple(
        r for r in CONSULTANT_REGION_PROFILES.keys()
        if r != "USA" and r.upper() not in _unavail
    )
    reserve_plan = build_reserve_activation_and_port_plan(
        reserve_pool,
        target_regions=target_regions,
        skeleton_fn=extract_expression_skeleton,
        max_port_families=10,
    )
    _port_pool = [
        rec for rec in reserve_pool
        if is_pure_pv_fastexpr(str(rec.get("expression") or ""))
        and float(rec.get("sharpe") or 0.0) >= 1.50
    ]
    if _port_pool:
        _ortho_pv = cluster_orthogonal_reserve_alphas(
            _port_pool, max_per_cluster=1, jaccard_threshold=0.55, skeleton_fn=extract_expression_skeleton
        )
        _pv_cands = sorted(
            _ortho_pv.get("selected") or _port_pool,
            key=lambda r: (float(r.get("fitness") or 0.0), float(r.get("sharpe") or 0.0)),
            reverse=True,
        )
        _seen_pv_fams: set[str] = set()
        _clean_port_jobs: list[dict[str, Any]] = []
        for _row in _pv_cands:
            _expr = str(_row.get("expression") or "").strip()
            _fam = extract_expression_skeleton(_expr) or _expr[:64]
            if _fam in _seen_pv_fams:
                continue
            _seen_pv_fams.add(_fam)
            for _reg in target_regions:
                _prof = CONSULTANT_REGION_PROFILES.get(_reg)
                if _prof is None:
                    continue
                _lo_d, _hi_d = _prof.recommended_decay_range
                _sett = sanitize_regional_sim_settings(
                    {
                        "region": _reg,
                        "universe": _prof.default_universe,
                        "delay": 1,
                        "neutralization": _prof.preferred_neutralizations[0],
                        "decay": (_lo_d + _hi_d) // 2,
                        "maxTrade": "ON" if _prof.require_max_trade_on else "OFF",
                        "truncation": 0.06,
                    },
                    consultant_mode=True,
                    quick_mode=True,
                )
                _clean_port_jobs.append({
                    "source_alpha_id": str(_row.get("alpha_id") or ""),
                    "expression": _expr,
                    "target_region": _reg,
                    "settings": _sett,
                })
            if len(_seen_pv_fams) >= 10:
                break
        if _clean_port_jobs:
            reserve_plan["cross_region_port_jobs"] = _clean_port_jobs
            reserve_plan["cross_region_port_jobs_count"] = len(_clean_port_jobs)
            reserve_plan["port_families_selected"] = len(_seen_pv_fams)

    tagged_activation: list[dict[str, Any]] = []
    power_pool_count = 0
    atom_count = 0
    hist_trials = _resolve_historical_tried_total()
    for act in reserve_plan.get("submission_ladder", []):
        ds_used = str(act.get("dataset_id") or "").strip() or infer_dataset_id_from_expression(act.get("expression", ""))
        tags = tag_special_alpha_programs(
            act.get("expression", ""),
            datasets_used=[ds_used] if ds_used else (),
            sharpe=float(act.get("sharpe") or 0.0),
            region=str((act.get("settings") or {}).get("region") or act.get("region") or "USA"),
        )
        dsr_info = compute_deflated_sharpe_ratio(
            sharpe=float(act.get("sharpe") or 0.0),
            n_trials=hist_trials,
        )
        if tags.get("power_pool_eligible"):
            power_pool_count += 1
        if tags.get("atom_eligible"):
            atom_count += 1
        enriched = dict(act)
        enriched["dataset_id"] = ds_used
        enriched["dsr_prob"] = dsr_info["dsr_prob"]
        enriched["dsr_n_trials"] = hist_trials
        enriched["program_tags"] = tags
        tagged_activation.append(enriched)

    port_jobs = list(reserve_plan.get("cross_region_port_jobs", []))
    reserve_output = {
        "generated_at_utc": now_utc,
        "read_only_sources": {
            "master_vault_exists": master_vault_path.exists(),
            "formula_vault_exists": formula_vault_path.exists(),
            "alpha_vault_db_exists": db_path.exists(),
        },
        "summary": {
            "total_merged_alphas": len(merged_by_id),
            "submitted_active_count": len(submitted_list),
            "reserve_pool_scanned": len(reserve_pool),
            "orthogonal_cluster_count": int(reserve_plan.get("orthogonal_cluster_count", 0)),
            "orthogonal_selected_count": int(reserve_plan.get("orthogonal_selected_count", 0)),
            "activation_ready_count": len(tagged_activation),
            "submission_ladder_count": int(reserve_plan.get("submission_ladder_count", len(tagged_activation))),
            "power_pool_eligible_count": power_pool_count,
            "atom_eligible_count": atom_count,
            "dsr_n_trials": hist_trials,
            "port_families_selected": int(reserve_plan.get("port_families_selected", 0)),
            "cross_region_port_jobs_count": int(reserve_plan.get("cross_region_port_jobs_count", len(port_jobs))),
        },
        "activation_candidates": tagged_activation,
        "submission_ladder": tagged_activation,
        "cross_region_port_jobs": port_jobs,
    }

    pyramid_cov = compute_pyramid_coverage(submitted_list)
    superalpha_pool = tagged_activation if tagged_activation else reserve_pool
    superalpha_plan = build_superalpha_selection_plan(
        superalpha_pool,
        skeleton_fn=extract_expression_skeleton,
        max_components=12,
        combo_mode="low_turnover_fitness",
    )

    top_sorted = sorted(
        tagged_activation or reserve_pool,
        key=lambda r: (float(r.get("fitness") or 0.0), float(r.get("sharpe") or 0.0)),
        reverse=True,
    )[:10]
    overfit_probes = []
    for gem in top_sorted:
        probes = build_consultant_overfit_probes(
            gem.get("expression", ""),
            gem.get("settings") or {},
        )
        overfit_probes.append({
            "alpha_id": gem.get("alpha_id", ""),
            "sharpe": gem.get("sharpe", 0.0),
            "fitness": gem.get("fitness", 0.0),
            "turnover": gem.get("turnover", 0.0),
            "expression": gem.get("expression", ""),
            "probe_count": len(probes),
            "probes": probes,
        })

    pyramid_output = {
        "generated_at_utc": now_utc,
        "submitted_active_count": len(submitted_list),
        "pyramid_coverage": pyramid_cov,
        "superalpha_plan": superalpha_plan,
        "top_10_overfit_probes": overfit_probes,
    }

    os.makedirs(reserve_out_path.parent, exist_ok=True)
    _atomic_write_json(reserve_out_path, reserve_output)
    basket_out_path = reserve_out_path.parent / "superalpha_basket_plan.json"
    basket = assemble_superalpha_candidate_basket(
        superalpha_pool,
        max_alphas=10,
        max_pairwise_corr=0.45,
        max_per_family=2,
        max_ops=5,
        require_pairwise_corr=False,
        skeleton_fn=extract_expression_skeleton,
        output_path=basket_out_path,
    )
    pyramid_output["superalpha_basket_summary"] = {
        "selected_count": basket.get("selected_count", 0),
        "regions_represented": basket.get("regions_represented", []),
        "categories_represented": basket.get("categories_represented", []),
    }
    pyramid_output["dynamic_slot_allocation"] = compute_dynamic_slot_allocation(submitted_list, total_slots=8)
    _atomic_write_json(pyramid_out_path, pyramid_output)
    return reserve_output, pyramid_output


def main() -> int:
    reserve_out, pyramid_out = build_consultant_plans()
    print(json.dumps({
        "reserve_summary": reserve_out["summary"],
        "pyramid_coverage_ratio": pyramid_out["pyramid_coverage"].get("coverage_ratio"),
        "filled_pyramids": pyramid_out["pyramid_coverage"].get("filled_pyramids"),
        "total_blueprint_pyramids": pyramid_out["pyramid_coverage"].get("total_blueprint_pyramids"),
        "superalpha_selected_count": pyramid_out["superalpha_plan"].get("selected_count"),
        "overfit_probe_alphas": len(pyramid_out["top_10_overfit_probes"]),
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
