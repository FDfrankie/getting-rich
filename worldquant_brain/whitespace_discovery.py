from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

REGION_UNIVERSE_DEFAULTS: dict[str, tuple[str, str]] = {
    "USA": ("TOP3000", "OFF"),
    "EUR": ("TOP2500", "OFF"),
    "GBR": ("TOP500", "OFF"),
    "GLB": ("TOP3000", "OFF"),
    "ASI": ("MINVOL1M", "ON"),
    "JPN": ("TOP1600", "ON"),
    "CHN": ("TOP2000U", "ON"),
    "IND": ("TOP500", "OFF"),
    "AMR": ("TOP600", "OFF"),
    "DEU": ("TOP300", "OFF"),
}

PYRAMID_DEFICIT_TARGETS: tuple[tuple[str, int, float], ...] = (
    ("USA", 0, 2.0),
    ("GLB", 1, 1.8),
    ("JPN", 1, 1.7),
    ("CHN", 1, 1.7),
    ("DEU", 1, 1.6),
    ("ASI", 1, 1.6),
    ("AMR", 1, 1.6),
    ("EUR", 1, 1.4),
    ("IND", 1, 1.4),
    ("GBR", 1, 1.3),
)


def compute_vault_coverage(vault_json: str | Path) -> dict[str, Any]:
    vp = Path(vault_json)
    cov: Counter[tuple[str, int]] = Counter()
    submitted_n = 0
    reserve_n = 0
    if vp.is_file():
        raw = json.loads(vp.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, Mapping):
            raw = {}
        sub = raw.get("submitted") or []
        res = raw.get("consultant_reserve") or []
        submitted_n = len(sub)
        reserve_n = len(res)
        for item in list(sub) + list(res):
            if not isinstance(item, Mapping):
                continue
            sett = item.get("settings") if isinstance(item.get("settings"), Mapping) else {}
            reg = str(sett.get("region") or item.get("region") or "USA").strip().upper()
            dly = int(sett.get("delay") if sett.get("delay") is not None else 1)
            cov[(reg, dly)] += 1
    deficits: list[dict[str, Any]] = []
    for reg, dly, pmult in PYRAMID_DEFICIT_TARGETS:
        cur = int(cov.get((reg, dly), 0))
        if cur < 5:
            deficits.append({
                "region": reg,
                "delay": dly,
                "current_count": cur,
                "deficit_score": round(pmult * (5 - cur) / 5.0, 4),
                "pyramid_multiplier": pmult,
            })
    deficits.sort(key=lambda x: (-float(x["deficit_score"]), x["region"], x["delay"]))
    return {
        "submitted": submitted_n,
        "reserve": reserve_n,
        "coverage": {f"{r}_D{d}": c for (r, d), c in sorted(cov.items())},
        "deficits": deficits,
    }


def run_whitespace_discovery(
    *,
    vault_json: str | Path,
    seeds_json: str | Path,
    ev_queue_db: str | Path,
    model_dir: str | Path | None = None,
    db_path: str | Path | None = None,
    max_per_deficit: int = 8,
    max_total_enqueue: int = 48,
    dry_run: bool = False,
) -> dict[str, Any]:
    from worldquant_brain.crowded_factor_bank import CrowdedFactorBank
    from worldquant_brain.d0_and_ast_engine import (
        SQLiteEVPriorityQueue,
        generate_usa_d0_candidates,
    )
    from worldquant_brain.fastexpr_linter import lint_fastexpr
    from worldquant_brain.local_alpha_prescreener import (
        resolve_effective_corr_threshold,
        score_alpha_with_surrogate,
    )

    cov_info = compute_vault_coverage(vault_json)
    deficit_map = {(d["region"], int(d["delay"])): d for d in cov_info["deficits"]}
    if not deficit_map:
        return {"ok": True, "coverage": cov_info, "scanned": 0, "survivors": 0, "enqueued": 0, "by_target": {}}

    bank = CrowdedFactorBank(vault_path=vault_json if Path(vault_json).is_file() else None)
    pool_by_target: dict[tuple[str, int], list[dict[str, Any]]] = {k: [] for k in deficit_map}

    if ("USA", 0) in deficit_map:
        for cand in generate_usa_d0_candidates(limit=max(12, max_per_deficit * 2)):
            if isinstance(cand, Mapping) and cand.get("expression"):
                pool_by_target[("USA", 0)].append({
                    "expression": str(cand["expression"]).strip(),
                    "region": "USA",
                    "delay": 0,
                    "universe": str((cand.get("settings") or {}).get("universe") or "TOP3000").upper(),
                    "dataset_id": str(cand.get("dataset_id") or "usa_d0_whitespace"),
                    "neutralization": str((cand.get("settings") or {}).get("neutralization") or "SUBINDUSTRY").upper(),
                    "decay": int((cand.get("settings") or {}).get("decay") or 4),
                    "truncation": float((cand.get("settings") or {}).get("truncation") or 0.04),
                    "source": "WHITESPACE_USA_D0",
                })

    sp = Path(seeds_json)
    if sp.is_file():
        raw_seeds = json.loads(sp.read_text(encoding="utf-8-sig"))
        seeds_list = raw_seeds.get("seeds") if isinstance(raw_seeds, Mapping) else (raw_seeds if isinstance(raw_seeds, list) else [])
        for s in seeds_list:
            if not isinstance(s, Mapping):
                continue
            expr = str(s.get("expression") or s.get("formula") or "").strip()
            if not expr:
                continue
            sett = s.get("settings") if isinstance(s.get("settings"), Mapping) else {}
            reg = str(sett.get("region") or s.get("region") or "USA").strip().upper()
            dly = int(sett.get("delay") if sett.get("delay") is not None else (s.get("delay") if s.get("delay") is not None else 1))
            if (reg, dly) not in deficit_map:
                continue
            def_univ, _ = REGION_UNIVERSE_DEFAULTS.get(reg, ("TOP500", "OFF"))
            pool_by_target[(reg, dly)].append({
                "expression": expr,
                "region": reg,
                "delay": dly,
                "universe": str(sett.get("universe") or def_univ).upper(),
                "dataset_id": str(s.get("dataset_id") or f"kb_ws_{reg.lower()}"),
                "neutralization": str(sett.get("neutralization") or "SUBINDUSTRY").upper(),
                "decay": int(sett.get("decay") if sett.get("decay") is not None else 4),
                "truncation": float(sett.get("truncation") if sett.get("truncation") is not None else 0.04),
                "source": f"WHITESPACE_KB_{reg}_D{dly}",
            })

    if db_path is not None and Path(db_path).is_file():
        import sqlite3
        try:
            dc = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True, timeout=3.0)
            try:
                tbls = {r[0] for r in dc.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "funnel_reference_db" in tbls:
                    nm_rows = dc.execute(
                        "SELECT expression, settings_json, reason, sharpe, fitness FROM funnel_reference_db "
                        "WHERE outcome = 'NEAR_MISS' AND sharpe >= 1.50 AND fitness >= 0.90 "
                        "AND LENGTH(COALESCE(expression, '')) BETWEEN 8 AND 180 "
                        "ORDER BY sharpe DESC LIMIT 200"
                    ).fetchall()
                    for expr_r, sjson_r, rsn_r, _sh_r, _fi_r in nm_rows:
                        try:
                            s_r = json.loads(sjson_r or "{}") if sjson_r else {}
                        except Exception:
                            s_r = {}
                        reg_r = str(s_r.get("region") or "USA").strip().upper()
                        dly_r = int(s_r.get("delay") if s_r.get("delay") is not None else 1)
                        if reg_r == "USA" and dly_r == 1:
                            continue
                        if (reg_r, dly_r) not in deficit_map:
                            continue
                        e_clean = str(expr_r or "").strip()
                        rsn_u = str(rsn_r or "").upper()
                        if "CONCENTRATED_WEIGHT" in rsn_u and "winsorize(" not in e_clean:
                            e_clean = f"winsorize({e_clean}, std=2.5)"
                        elif "HIGH_TURNOVER" in rsn_u and "ts_target_tvr_decay(" not in e_clean and "hump(" not in e_clean:
                            e_clean = f"ts_target_tvr_decay({e_clean}, lambda_min=0, lambda_max=1, target_tvr=0.18)"
                        elif "SUB_UNIVERSE" in rsn_u and "group_neutralize(" not in e_clean:
                            e_clean = f"group_neutralize({e_clean}, subindustry)"
                        def_univ_r, _ = REGION_UNIVERSE_DEFAULTS.get(reg_r, ("TOP500", "OFF"))
                        pool_by_target[(reg_r, dly_r)].append({
                            "expression": e_clean,
                            "region": reg_r,
                            "delay": dly_r,
                            "universe": str(s_r.get("universe") or def_univ_r).upper(),
                            "dataset_id": f"nm_repair_{reg_r.lower()}",
                            "neutralization": str(s_r.get("neutralization") or "SUBINDUSTRY").upper(),
                            "decay": int(s_r.get("decay") if s_r.get("decay") is not None else 6),
                            "truncation": 0.04,
                            "source": f"NEAR_MISS_REPAIR_{reg_r}_D{dly_r}",
                        })
                if "brain_candidate_pool" in tbls:
                    sb_rows = dc.execute(
                        "SELECT expression, sharpe, fitness FROM brain_candidate_pool "
                        "WHERE status IN ('THEME_STANDBY', 'LOW_VF_STANDBY') AND fitness >= 1.20 AND sharpe >= 1.25 "
                        "ORDER BY fitness DESC, sharpe DESC LIMIT 60"
                    ).fetchall()
                    for expr_sb, _sh_sb, _fi_sb in sb_rows:
                        e_sb = str(expr_sb or "").strip()
                        if not e_sb or len(e_sb) > 180:
                            continue
                        for target_k in (("AMR", 1), ("GLB", 1), ("JPN", 1), ("DEU", 1), ("EUR", 1), ("CHN", 1), ("ASI", 1)):
                            if target_k in deficit_map and len(pool_by_target[target_k]) < max_per_deficit * 3:
                                t_reg, t_dly = target_k
                                t_univ, _ = REGION_UNIVERSE_DEFAULTS.get(t_reg, ("TOP500", "OFF"))
                                pool_by_target[target_k].append({
                                    "expression": e_sb,
                                    "region": t_reg,
                                    "delay": t_dly,
                                    "universe": t_univ,
                                    "dataset_id": f"standby_port_{t_reg.lower()}",
                                    "neutralization": "INDUSTRY",
                                    "decay": 6,
                                    "truncation": 0.04,
                                    "source": f"STANDBY_PORT_{t_reg}_D{t_dly}",
                                })
            finally:
                dc.close()
        except Exception as _db_exc:
            import logging
            logging.getLogger(__name__).debug("whitespace_discovery DB feeder skipped: %s", _db_exc)

    existing_qids: set[str] = set()
    evq_path_obj = Path(ev_queue_db)
    if evq_path_obj.is_file():
        import sqlite3 as _eq_sq3
        try:
            _eq_c = _eq_sq3.connect(f"file:{evq_path_obj.as_posix()}?mode=ro", uri=True, timeout=2.0)
            try:
                existing_qids = {
                    str(r[0])
                    for r in _eq_c.execute("SELECT queue_id FROM ev_priority_queue").fetchall()
                    if r and r[0]
                }
            finally:
                _eq_c.close()
        except Exception as _eq_exc:
            import logging
            logging.getLogger(__name__).debug("whitespace_discovery existing queue_id load skipped: %s", _eq_exc)

    import hashlib as _ws_hl
    scanned = 0
    lint_rejected = 0
    surrogate_rejected = 0
    ortho_applied = 0
    already_queued_skipped = 0
    survivors: list[dict[str, Any]] = []
    by_target_counts: dict[str, int] = {}

    for key, cands in pool_by_target.items():
        reg, dly = key
        dmeta = deficit_map[key]
        pmult = float(dmeta["pyramid_multiplier"])
        def_univ, max_trade = REGION_UNIVERSE_DEFAULTS.get(reg, ("TOP500", "OFF"))
        picked_for_target: list[dict[str, Any]] = []
        seen_exprs: set[str] = set()
        for c in cands:
            if len(picked_for_target) >= max_per_deficit * 2:
                break
            scanned += 1
            expr = c["expression"]
            ce = bank.evaluate_crowding(expr, region=reg)
            if ce.get("is_crowded"):
                alt = str(ce.get("auto_orthogonalized_expr") or "").strip()
                if alt and alt != expr:
                    expr = alt
                    ortho_applied += 1
            if expr in seen_exprs:
                continue
            seen_exprs.add(expr)
            _cand_qid = f"evq_{_ws_hl.sha1(f'{reg}|{dly}|{expr}'.encode('utf-8')).hexdigest()[:20]}"
            if _cand_qid in existing_qids:
                already_queued_skipped += 1
                continue
            sett = {
                "region": reg,
                "delay": dly,
                "universe": c.get("universe") or def_univ,
                "neutralization": c.get("neutralization") or "SUBINDUSTRY",
                "decay": int(c.get("decay") or 4),
                "truncation": float(c.get("truncation") or 0.04),
                "maxTrade": max_trade,
            }
            lint_res = lint_fastexpr(expr, settings=sett)
            if not lint_res.get("ok"):
                lint_rejected += 1
                continue
            sc = score_alpha_with_surrogate(
                expr,
                region=reg,
                dataset_id=c["dataset_id"],
                delay=dly,
                model_dir=model_dir,
            )
            pass_p = float(sc.get("pass_prob") or 0.25)
            corr_p = float(sc.get("corr_risk_prob") or 0.15)
            if sc.get("surrogate_active") and dly != 0:
                thr = resolve_effective_corr_threshold(0.88, sc)
                if corr_p >= thr:
                    surrogate_rejected += 1
                    continue
            est_sec = 45.0 if reg in ("ASI", "JPN", "CHN", "GLB") else 25.0
            ev_ps = round((pass_p * max(0.05, 1.0 - corr_p) * pmult) / est_sec, 6)
            picked_for_target.append({
                "expression": expr,
                "region": reg,
                "delay": dly,
                "universe": sett["universe"],
                "dataset_id": c["dataset_id"],
                "neutralization": sett["neutralization"],
                "decay": sett["decay"],
                "truncation": sett["truncation"],
                "ev_per_sec": ev_ps,
                "pass_prob": round(pass_p, 4),
                "corr_risk_prob": round(corr_p, 4),
                "estimated_sec": est_sec,
                "source": c["source"],
            })
        picked_for_target.sort(key=lambda x: -float(x["ev_per_sec"]))
        top_t = picked_for_target[:max_per_deficit]
        if top_t:
            by_target_counts[f"{reg}_D{dly}"] = len(top_t)
            survivors.extend(top_t)

    survivors.sort(key=lambda x: -float(x["ev_per_sec"]))
    to_enqueue = survivors[:max_total_enqueue]
    enqueued = 0
    if not dry_run and to_enqueue:
        q = SQLiteEVPriorityQueue(ev_queue_db)
        try:
            enqueued = int(q.enqueue_batch(to_enqueue))
        finally:
            q.close()

    return {
        "ok": True,
        "coverage": cov_info,
        "scanned": scanned,
        "lint_rejected": lint_rejected,
        "surrogate_rejected": surrogate_rejected,
        "ortho_applied": ortho_applied,
        "survivors": len(to_enqueue),
        "enqueued": enqueued,
        "by_target": by_target_counts,
        "dry_run": bool(dry_run),
    }
