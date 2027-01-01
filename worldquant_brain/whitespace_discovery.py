from __future__ import annotations

import json
import logging
import math
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

_logger = logging.getLogger(__name__)


def _ws_safe_int(val: Any, default: int) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        f_val = float(val)
        return int(f_val) if math.isfinite(f_val) else default
    except (TypeError, ValueError):
        return default


def _ws_safe_float(val: Any, default: float) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        out = float(val)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default

REGION_UNIVERSE_DEFAULTS: dict[str, tuple[str, str]] = {
    "USA": ("TOP3000", "OFF"),
    "EUR": ("TOP2500", "OFF"),
    "GBR": ("TOP700", "OFF"),
    "GLB": ("TOP3000", "OFF"),
    "ASI": ("MINVOL1M", "ON"),
    "JPN": ("TOP1600", "ON"),
    "CHN": ("TOP2000U", "ON"),
    "IND": ("TOP500", "OFF"),
    "AMR": ("TOP600", "OFF"),
    "DEU": ("TOP500", "OFF"),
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
        try:
            raw = json.loads(vp.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            _logger.debug("compute_vault_coverage read skipped (%s): %s", vp, exc)
            raw = {}
        if not isinstance(raw, Mapping):
            raw = {}
        raw_sub = raw.get("submitted")
        raw_res = raw.get("consultant_reserve")
        sub = raw_sub if isinstance(raw_sub, list) else []
        res = raw_res if isinstance(raw_res, list) else []
        submitted_n = len(sub)
        reserve_n = len(res)
        for item in sub + res:
            if not isinstance(item, Mapping):
                continue
            sett = item.get("settings") if isinstance(item.get("settings"), Mapping) else {}
            reg = str(sett.get("region") or item.get("region") or "USA").strip().upper()
            dly = _ws_safe_int(sett.get("delay"), 1)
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
    from worldquant_brain.consultant_rules import get_region_profile
    from worldquant_brain.crowded_factor_bank import CrowdedFactorBank
    from worldquant_brain.d0_and_ast_engine import (
        SQLiteEVPriorityQueue,
        generate_usa_d0_candidates,
    )
    from worldquant_brain.fastexpr_linter import contains_turnover_wrapper, lint_fastexpr
    from worldquant_brain.local_alpha_prescreener import (
        resolve_effective_corr_threshold,
        score_alpha_with_surrogate,
    )

    import os as _ws_os
    max_per_deficit = max(1, _ws_safe_int(max_per_deficit, 8))
    max_total_enqueue = max(0, _ws_safe_int(max_total_enqueue, 48))
    _skip_amr = _ws_os.getenv("BRAIN_SKIP_AMR_400", "true").strip().lower() in ("1", "true", "yes")
    _cooled_rd: set[tuple[str, int]] = set()
    try:
        _fb_p = Path(__file__).resolve().parents[1] / "data_persistence" / "continuous_feedback_state.json"
        if _fb_p.is_file():
            _fb_raw = json.loads(_fb_p.read_text(encoding="utf-8-sig"))
            _fb_brain = _fb_raw.get("brain") if isinstance(_fb_raw, Mapping) else None
            _fb_cooled = _fb_brain.get("cooled_down_region_delays") if isinstance(_fb_brain, Mapping) else None
            for _crd in (_fb_cooled if isinstance(_fb_cooled, list) else []):
                _ps = str(_crd).split("|")
                if len(_ps) == 2:
                    _cr = _ps[0].strip().upper()
                    _cd = _ws_safe_int(str(_ps[1]).strip().upper().lstrip("D"), -1)
                    if _cr and _cd >= 0 and not (_cr == "USA" and _cd == 0):
                        _cooled_rd.add((_cr, _cd))
    except Exception as _crd_exc:
        _logger.debug("whitespace_discovery cooldown load skipped: %s", _crd_exc)
    cov_info = compute_vault_coverage(vault_json)
    _osm_gaps: dict[tuple[str, int], int] = {}
    try:
        _osm_p = Path(__file__).resolve().parents[1] / "data_persistence" / "osmosis_allocation_plan.json"
        if _osm_p.is_file():
            _osm_raw = json.loads(_osm_p.read_text(encoding="utf-8-sig"))
            _osm_scopes = _osm_raw.get("scopes") if isinstance(_osm_raw, Mapping) else None
            if isinstance(_osm_scopes, Mapping):
                for _osk, _osv in _osm_scopes.items():
                    if isinstance(_osv, Mapping):
                        _gap_n = _ws_safe_int(_osv.get("gap_ic_clean"), 0)
                        if _gap_n > 0:
                            _oparts = str(_osk).upper().split("_D")
                            if len(_oparts) == 2 and _oparts[1].isdigit():
                                _osm_gaps[(_oparts[0].strip(), int(_oparts[1]))] = _gap_n
    except Exception as _osm_exc:
        _logger.debug("whitespace_discovery osmosis gap load skipped: %s", _osm_exc)
    deficit_map = {
        (d["region"], int(d["delay"])): d
        for d in cov_info["deficits"]
        if not (_skip_amr and str(d["region"]).upper() == "AMR")
        and ((str(d["region"]).upper(), int(d["delay"])) not in _cooled_rd or (str(d["region"]).upper(), int(d["delay"])) in _osm_gaps)
    }
    for (_or, _od), _ogap in _osm_gaps.items():
        if _skip_amr and _or == "AMR":
            continue
        if (_or, _od) not in deficit_map:
            _osm_entry = {
                "region": _or,
                "delay": _od,
                "current_count": int((cov_info.get("coverage") or {}).get(f"{_or}_D{_od}", 0)),
                "deficit_score": round(
                    (1.8 + 0.25 * max(1.0, 10.0 - float(_ogap)))
                    if 1 <= int(_ogap) <= 4
                    else (1.8 + 0.10 * max(1.0, 10.0 - float(_ogap))),
                    4,
                ),
                "pyramid_multiplier": 1.8,
            }
            deficit_map[(_or, _od)] = _osm_entry
            cov_info["deficits"].insert(0, _osm_entry)
    if not deficit_map:
        return {"ok": True, "coverage": cov_info, "scanned": 0, "survivors": 0, "enqueued": 0, "by_target": {}}

    bank = CrowdedFactorBank(vault_path=vault_json if Path(vault_json).is_file() else None)
    pool_by_target: dict[tuple[str, int], list[dict[str, Any]]] = {k: [] for k in deficit_map}

    if ("USA", 0) in deficit_map:
        for cand in generate_usa_d0_candidates(limit=max(36, max_per_deficit * 4)):
            if isinstance(cand, Mapping) and cand.get("expression"):
                _csett = cand.get("settings") if isinstance(cand.get("settings"), Mapping) else {}
                pool_by_target[("USA", 0)].append({
                    "expression": str(cand["expression"]).strip(),
                    "region": "USA",
                    "delay": 0,
                    "universe": str(_csett.get("universe") or "TOP3000").upper(),
                    "dataset_id": str(cand.get("dataset_id") or "usa_d0_whitespace"),
                    "neutralization": str(_csett.get("neutralization") or "SUBINDUSTRY").upper(),
                    "decay": _ws_safe_int(_csett.get("decay"), 4),
                    "truncation": _ws_safe_float(_csett.get("truncation"), 0.04),
                    "source": "WHITESPACE_USA_D0",
                })

    sp = Path(seeds_json)
    if sp.is_file():
        try:
            raw_seeds = json.loads(sp.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            _logger.debug("whitespace_discovery seeds read skipped (%s): %s", sp, exc)
            raw_seeds = []
        seeds_list = raw_seeds.get("seeds") if isinstance(raw_seeds, Mapping) else (raw_seeds if isinstance(raw_seeds, list) else [])
        for s in seeds_list:
            if not isinstance(s, Mapping):
                continue
            expr = str(s.get("expression") or s.get("formula") or "").strip()
            if not expr:
                continue
            sett = s.get("settings") if isinstance(s.get("settings"), Mapping) else {}
            reg = str(sett.get("region") or s.get("region") or "USA").strip().upper()
            dly = _ws_safe_int(sett.get("delay") if sett.get("delay") is not None else s.get("delay"), 1)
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
                "decay": _ws_safe_int(sett.get("decay"), 4),
                "truncation": _ws_safe_float(sett.get("truncation"), 0.04),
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
                            _parsed_sr = json.loads(sjson_r or "{}") if sjson_r else {}
                            s_r = _parsed_sr if isinstance(_parsed_sr, Mapping) else {}
                        except Exception:
                            s_r = {}
                        reg_r = str(s_r.get("region") or "USA").strip().upper()
                        dly_r = _ws_safe_int(s_r.get("delay"), 1)
                        if reg_r == "USA" and dly_r == 1:
                            if ("USA", 0) in deficit_map:
                                _e_d0 = str(expr_r or "").strip()
                                _s_d0 = {
                                    "region": "USA",
                                    "delay": 0,
                                    "universe": "TOP3000",
                                    "neutralization": str(s_r.get("neutralization") or "SUBINDUSTRY").upper(),
                                    "decay": min(4, max(0, _ws_safe_int(s_r.get("decay"), 4))),
                                    "truncation": 0.04,
                                    "pasteurization": "ON",
                                    "unitHandling": "VERIFY",
                                    "nanHandling": "ON",
                                }
                                try:
                                    from worldquant_brain.d0_and_ast_engine import validate_usa_d0_expression as _val_d0
                                    if _val_d0(_e_d0, _s_d0).get("ok"):
                                        pool_by_target[("USA", 0)].append({
                                            "expression": _e_d0,
                                            "region": "USA",
                                            "delay": 0,
                                            "universe": "TOP3000",
                                            "dataset_id": "nm_port_usa_d0",
                                            "neutralization": _s_d0["neutralization"],
                                            "decay": _s_d0["decay"],
                                            "truncation": 0.04,
                                            "source": "NEAR_MISS_PORT_USA_D1_TO_D0",
                                        })
                                except Exception as _d0_port_exc:
                                    _logger.debug("USA D1->D0 port skipped: %s", _d0_port_exc)
                            continue
                        if (reg_r, dly_r) not in deficit_map:
                            continue
                        e_clean = str(expr_r or "").strip()
                        rsn_u = str(rsn_r or "").upper()
                        if ";" not in e_clean:
                            if "CONCENTRATED_WEIGHT" in rsn_u and "winsorize(" not in e_clean:
                                e_clean = f"winsorize({e_clean}, std=2.5)"
                            elif "HIGH_TURNOVER" in rsn_u and (not contains_turnover_wrapper(e_clean)):
                                e_clean = f"ts_decay_linear({e_clean}, 6)"
                            elif "SUB_UNIVERSE" in rsn_u and "group_neutralize(" not in e_clean:
                                e_clean = f"group_neutralize({e_clean}, subindustry)"
                        def_univ_r, _ = REGION_UNIVERSE_DEFAULTS.get(reg_r, ("TOP500", "OFF"))
                        _raw_dec_r = _ws_safe_int(s_r.get("decay"), 4 if (reg_r == "USA" and dly_r == 0) else 6)
                        if reg_r == "USA" and dly_r == 0:
                            _raw_dec_r = min(4, max(0, _raw_dec_r))
                        pool_by_target[(reg_r, dly_r)].append({
                            "expression": e_clean,
                            "region": reg_r,
                            "delay": dly_r,
                            "universe": str(s_r.get("universe") or def_univ_r).upper(),
                            "dataset_id": f"nm_repair_{reg_r.lower()}",
                            "neutralization": str(s_r.get("neutralization") or "SUBINDUSTRY").upper(),
                            "decay": _raw_dec_r,
                            "truncation": 0.04,
                            "source": f"NEAR_MISS_REPAIR_{reg_r}_D{dly_r}",
                        })
            finally:
                dc.close()
        except Exception as _db_exc:
            _logger.debug("whitespace_discovery DB feeder skipped: %s", _db_exc)

    import hashlib as _ws_hl
    existing_qids: set[str] = set()
    evq_path_obj = Path(ev_queue_db)
    if evq_path_obj.is_file():
        import sqlite3 as _eq_sq3
        try:
            _eq_c = _eq_sq3.connect(f"file:{evq_path_obj.as_posix()}?mode=ro", uri=True, timeout=2.0)
            try:
                from datetime import datetime as _eq_dt, timedelta as _eq_td, timezone as _eq_tz
                _eq_cut = (_eq_dt.now(_eq_tz.utc) - _eq_td(hours=72)).isoformat().replace("+00:00", "Z")
                existing_qids = {
                    str(r[0])
                    for r in _eq_c.execute(
                        "SELECT queue_id FROM ev_priority_queue WHERE status = 'PENDING' OR (status = 'POPPED' AND COALESCE(popped_at_utc, '') >= ?)",
                        (_eq_cut,),
                    ).fetchall()
                    if r and r[0]
                }
            finally:
                _eq_c.close()
        except Exception as _eq_exc:
            _logger.debug("whitespace_discovery existing queue_id load skipped: %s", _eq_exc)

    if db_path is not None and Path(db_path).is_file():
        import sqlite3 as _sb_sq3
        try:
            _sb_c = _sb_sq3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True, timeout=3.0)
            try:
                _sb_tbls = {r[0] for r in _sb_c.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "brain_candidate_pool" in _sb_tbls:
                    sb_rows = _sb_c.execute(
                        "SELECT expression, sharpe, fitness FROM brain_candidate_pool "
                        "WHERE status IN ('THEME_STANDBY', 'LOW_VF_STANDBY') AND fitness >= 1.20 AND sharpe >= 1.25 "
                        "ORDER BY fitness DESC, sharpe DESC LIMIT 60"
                    ).fetchall()
                    unseen_by_target: dict[tuple[str, int], int] = {}
                    for tk, tlist in pool_by_target.items():
                        tr, td = tk
                        _cnt = 0
                        for item in tlist:
                            _ix = item["expression"]
                            _iq = f"evq_{_ws_hl.sha1(f'{tr}|{td}|{_ix}'.encode('utf-8')).hexdigest()[:20]}"
                            if _iq not in existing_qids:
                                _cnt += 1
                        unseen_by_target[tk] = _cnt
                    for expr_sb, _sh_sb, _fi_sb in sb_rows:
                        e_sb = str(expr_sb or "").strip()
                        if not e_sb or len(e_sb) > 180:
                            continue
                        for target_k in (("USA", 0), ("AMR", 1), ("GLB", 1), ("JPN", 1), ("DEU", 1), ("EUR", 1), ("CHN", 1), ("ASI", 1), ("GBR", 1)):
                            if target_k in deficit_map and unseen_by_target.get(target_k, 0) < max_per_deficit * 3:
                                t_reg, t_dly = target_k
                                _sb_qid = f"evq_{_ws_hl.sha1(f'{t_reg}|{t_dly}|{e_sb}'.encode('utf-8')).hexdigest()[:20]}"
                                if _sb_qid in existing_qids:
                                    continue
                                t_univ, _ = REGION_UNIVERSE_DEFAULTS.get(t_reg, ("TOP500", "OFF"))
                                _sb_decay = 4 if (t_reg == "USA" and t_dly == 0) else 6
                                if t_reg == "USA" and t_dly == 0:
                                    try:
                                        from worldquant_brain.d0_and_ast_engine import validate_usa_d0_expression as _val_sb_d0
                                        if not _val_sb_d0(e_sb, {"region": "USA", "delay": 0, "universe": "TOP3000", "decay": _sb_decay, "neutralization": "SUBINDUSTRY"}).get("ok"):
                                            continue
                                    except Exception as _sb_d0_exc:
                                        _logger.debug("standby USA D0 validation skipped: %s", _sb_d0_exc)
                                        continue
                                pool_by_target[target_k].append({
                                    "expression": e_sb,
                                    "region": t_reg,
                                    "delay": t_dly,
                                    "universe": t_univ,
                                    "dataset_id": f"standby_port_{t_reg.lower()}",
                                    "neutralization": "SUBINDUSTRY" if (t_reg == "USA" and t_dly == 0) else "INDUSTRY",
                                    "decay": _sb_decay,
                                    "truncation": 0.04,
                                    "source": f"STANDBY_PORT_{t_reg}_D{t_dly}",
                                })
                                unseen_by_target[target_k] = unseen_by_target.get(target_k, 0) + 1
            finally:
                _sb_c.close()
        except Exception as _sb_exc:
            _logger.debug("whitespace_discovery standby feeder skipped: %s", _sb_exc)
    _p621_ws_marker = "P621_WHITESPACE_LOGGING_CORR_TRACKER_AND_ZERO_PRESERVE"
    _ci_tracker = None
    try:
        from worldquant_brain.corr_immune import CorrImmuneTracker
        _ci_tracker = CorrImmuneTracker(db_path)
    except Exception as _ci_init_exc:
        _logger.debug("whitespace CorrImmuneTracker init skipped: %s", _ci_init_exc)
    scanned = 0
    lint_rejected = 0
    surrogate_rejected = 0
    ortho_applied = 0
    already_queued_skipped = 0
    per_target_top: dict[tuple[str, int], list[dict[str, Any]]] = {}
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
            if isinstance(ce, Mapping) and ce.get("is_crowded"):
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
            _rp_ws = get_region_profile(reg)
            _unsup_ws = {str(n).strip().upper() for n in getattr(_rp_ws, "unsupported_neutralizations", ())}
            if reg == "IND":
                _unsup_ws.add("STATISTICAL")
            _neut_ws = str(c.get("neutralization") or "SUBINDUSTRY").strip().upper() or "SUBINDUSTRY"
            if _neut_ws in _unsup_ws:
                _prefs_ws = [str(n).strip().upper() for n in getattr(_rp_ws, "preferred_neutralizations", ()) if str(n).strip().upper() not in _unsup_ws]
                _neut_ws = _prefs_ws[0] if _prefs_ws else "SUBINDUSTRY"
            _dec_ws = _ws_safe_int(c.get("decay"), 4)
            if reg == "USA" and dly == 0:
                _dec_ws = min(4, max(0, _dec_ws))
            sett = {
                "region": reg,
                "delay": dly,
                "universe": c.get("universe") or def_univ,
                "neutralization": _neut_ws,
                "decay": _dec_ws,
                "truncation": _ws_safe_float(c.get("truncation"), 0.04),
                "maxTrade": max_trade,
            }
            lint_res = lint_fastexpr(expr, settings=sett, consultant_mode=True)
            if not lint_res.get("ok"):
                lint_rejected += 1
                continue
            sc_raw = score_alpha_with_surrogate(
                expr,
                region=reg,
                dataset_id=c["dataset_id"],
                delay=dly,
                model_dir=model_dir,
            )
            sc = sc_raw if isinstance(sc_raw, Mapping) else {}
            pass_p = max(0.0, min(1.0, _ws_safe_float(sc.get("pass_prob"), 0.25)))
            corr_p = max(0.0, min(1.0, _ws_safe_float(sc.get("corr_risk_prob"), 0.15)))
            if sc.get("surrogate_active") and (sc.get("corr_gate_trusted") is not False):
                thr = _ws_safe_float(resolve_effective_corr_threshold(0.88, sc), 0.88)
                if corr_p >= thr:
                    surrogate_rejected += 1
                    continue
            if _ci_tracker is not None:
                try:
                    if _ci_tracker.should_block_candidate(
                        reg,
                        expr,
                        is_rescue=False,
                        neutralization=str(sett.get("neutralization") or ""),
                    )[0]:
                        surrogate_rejected += 1
                        continue
                except Exception as _ci_exc:
                    _logger.debug("whitespace CorrImmuneTracker check skipped: %s", _ci_exc)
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
                "maxTrade": sett.get("maxTrade", "OFF"),
                "ev_per_sec": ev_ps,
                "pass_prob": round(pass_p, 4),
                "corr_risk_prob": round(corr_p, 4),
                "estimated_sec": est_sec,
                "source": c["source"],
            })
        picked_for_target.sort(key=lambda x: -float(x["ev_per_sec"]))
        top_t = picked_for_target[:max_per_deficit]
        if top_t:
            per_target_top[key] = top_t

    ordered_keys = [
        (d["region"], int(d["delay"]))
        for d in cov_info["deficits"]
        if (d["region"], int(d["delay"])) in per_target_top
    ]
    to_enqueue: list[dict[str, Any]] = []
    rr_idx = 0
    while len(to_enqueue) < max_total_enqueue:
        added_round = False
        for k in ordered_keys:
            if len(to_enqueue) >= max_total_enqueue:
                break
            bucket = per_target_top[k]
            if rr_idx < len(bucket):
                to_enqueue.append(bucket[rr_idx])
                added_round = True
        if not added_round:
            break
        rr_idx += 1

    by_target_counts = {}
    for item in to_enqueue:
        tk_label = f"{item['region']}_D{int(item['delay'])}"
        by_target_counts[tk_label] = by_target_counts.get(tk_label, 0) + 1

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
        "already_queued_skipped": already_queued_skipped,
        "survivors": len(to_enqueue),
        "enqueued": enqueued,
        "by_target": by_target_counts,
        "dry_run": bool(dry_run),
    }
