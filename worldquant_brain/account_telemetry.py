from __future__ import annotations
import logging
_logger = logging.getLogger(__name__)

import json
import math
import os
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

TAIPEI_TZ = timezone(timedelta(hours=8))
BRAIN_BASE_URL = "https://api.worldquantbrain.com"
DEFAULT_TTL_SEC = 300.0


def _load_json_safe(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    from quant_core.io_utils import atomic_write_json

    atomic_write_json(path, payload, indent=2, ensure_ascii=False, fsync=False, max_retries=8)


def _norm_theme_cat(raw_cat: Any) -> str:
    s = str(raw_cat or "").strip().lower()
    if not s:
        return "other"
    try:
        from worldquant_brain.consultant_rules import _infer_pyramid_category
        return str(_infer_pyramid_category({"category": s, "dataset_id": s}) or s).strip().lower()
    except Exception:
        return s


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        if val is None or isinstance(val, bool):
            return default
        return int(float(val))
    except Exception:
        return default


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or isinstance(val, bool):
            return default
        out = float(val)
        return out if math.isfinite(out) else default
    except Exception:
        return default


def _parse_pyramid_counts(pyr_alphas: Any, pyr_mults: Any, pending_snap: dict[str, Any]) -> dict[str, Any]:
    filled = 0
    total = 0
    missing_themes: list[str] = []
    if isinstance(pyr_alphas, dict):
        items = pyr_alphas.get("alphas") or pyr_alphas.get("results") or pyr_alphas.get("pyramids") or []
        if isinstance(items, list) and items:
            filled = sum(1 for x in items if isinstance(x, dict) and _safe_int(x.get("count", x.get("alphaCount", 1)), 0) > 0)
            total = max(total, len(items))
        if pyr_alphas.get("count") is not None and filled == 0:
            filled = _safe_int(pyr_alphas.get("count"), 0)
    elif isinstance(pyr_alphas, list):
        filled = sum(1 for x in pyr_alphas if isinstance(x, dict) and _safe_int(x.get("count", x.get("alphaCount", 1)), 0) > 0)
        total = max(total, len(pyr_alphas))

    if isinstance(pyr_mults, dict):
        mlist = pyr_mults.get("pyramids") or pyr_mults.get("results") or pyr_mults.get("multipliers") or []
    elif isinstance(pyr_mults, list):
        mlist = pyr_mults
    else:
        mlist = []

    local_sub_counts: dict[tuple[str, int, str], dict[str, int]] = {}
    if not os.getenv("PYTEST_CURRENT_TEST"):
        try:
            import sqlite3 as _sq_at
            _vdb_at = Path(os.getenv("QUANT_LOCAL_STATE_DIR", "").strip() or r"C:\quant_envs\state") / "alpha_vault.db"
            if _vdb_at.is_file():
                _cat_conn = _sq_at.connect(f"file:{_vdb_at.as_posix()}?mode=ro", uri=True, timeout=3.0)
                try:
                    for _rg, _dl, _pc, _st in _cat_conn.execute(
                        "SELECT region, delay, pyramid_category, COALESCE(UPPER(submission_type), 'REGULAR') FROM brain_daily_submissions"
                    ).fetchall():
                        _k_at = (str(_rg or "USA").upper(), _safe_int(_dl, 1), _norm_theme_cat(_pc))
                        _rec_at = local_sub_counts.setdefault(_k_at, {"total": 0, "pp_pure": 0})
                        _rec_at["total"] += 1
                        if str(_st or "").upper() == "POWER_POOL_PURE":
                            _rec_at["pp_pure"] += 1
                finally:
                    _cat_conn.close()
        except Exception as _at_exc:
            _logger.debug("local submission theme cross-check skipped: %s", _at_exc)

    if mlist:
        total = max(total, len(mlist))
        for item in mlist:
            if not isinstance(item, dict):
                continue
            mult = _safe_float(item.get("multiplier"), 1.0)
            cnt = _safe_int(item.get("alphaCount", item.get("count", 0)), 0)
            if mult >= 1.2 and cnt == 0:
                cat = item.get("category")
                cat_name = cat.get("id") if isinstance(cat, dict) else str(cat or item.get("name") or "")
                reg = str(item.get("region") or "").upper()
                dly = _safe_int(item.get("delay"), 1)
                _lc = local_sub_counts.get((reg, dly, _norm_theme_cat(cat_name)))
                if _lc and _lc.get("total", 0) > 0:
                    _pp_tag = f",PP={_lc['pp_pure']}" if _lc.get("pp_pure", 0) > 0 else ""
                    label = f"{reg} D{dly} {cat_name}({_lc['total']}/3{_pp_tag})".strip()
                else:
                    label = f"{reg} D{dly} {cat_name}".strip()
                if label and label not in missing_themes:
                    missing_themes.append(label)

    pcov = pending_snap.get("pyramid_coverage") if isinstance(pending_snap.get("pyramid_coverage"), dict) else {}
    if total <= 0:
        total = _safe_int(pcov.get("total_blueprint_pyramids"), 0)
    if filled <= 0:
        filled = _safe_int(pcov.get("filled_pyramids"), 0)
    if not missing_themes and isinstance(pcov.get("missing_targets"), list):
        for mt in pcov.get("missing_targets")[:6]:
            if isinstance(mt, dict):
                label = f"{mt.get('region', '')} D{mt.get('delay', 1)} {mt.get('category', '')}".strip()
            else:
                label = str(mt).strip()
            if label:
                missing_themes.append(label)

    return {
        "filled": filled,
        "total": total,
        "missing_themes": missing_themes[:6],
    }


def _compute_next_goal(
    *,
    level: str,
    alpha_count: int,
    pyramid_filled: int,
    pyramid_total: int,
    osmosis_regions: int,
    missing_themes: list[str],
    spc_segments_count: int | None = None,
) -> dict[str, Any]:
    lvl_up = str(level or "GOLD").strip().upper()
    if "MASTER" in lvl_up:
        target = "Grandmaster"
        need_alphas = max(0, 200 - alpha_count)
        need_pyramids = max(0, max(30, pyramid_total) - pyramid_filled)
        need_regions = max(0, 6 - osmosis_regions)
    elif "EXPERT" in lvl_up:
        target = "Master"
        need_alphas = max(0, 100 - alpha_count)
        need_pyramids = max(0, 20 - pyramid_filled)
        need_regions = max(0, 5 - osmosis_regions)
    elif "GOLD" in lvl_up:
        target = "Expert"
        need_alphas = max(0, 40 - alpha_count)
        need_pyramids = max(0, 12 - pyramid_filled)
        need_regions = max(0, 4 - osmosis_regions)
    else:
        target = "Gold"
        need_alphas = max(0, 20 - alpha_count)
        need_pyramids = max(0, 6 - pyramid_filled)
        need_regions = max(0, 3 - osmosis_regions)

    gaps: list[str] = []
    if need_alphas > 0:
        gaps.append(f"Alpha差{need_alphas}支")
    if need_pyramids > 0:
        gaps.append(f"Pyramid差{need_pyramids}格")
    if need_regions > 0:
        gaps.append(f"Osmosis缺{need_regions}區")
    if spc_segments_count is not None and spc_segments_count < 5:
        gaps.append(f"SPC Segments差{5 - spc_segments_count}段")
    if missing_themes and (need_alphas > 0 or need_pyramids > 0 or need_regions > 0):
        gaps.append(f"缺主題:{'/'.join(missing_themes[:2])}")
    if not gaps:
        gaps.append("已達階段門檻")

    return {
        "current_level": lvl_up or "GOLD",
        "next_target": target,
        "need_alphas": need_alphas,
        "need_pyramids": need_pyramids,
        "need_regions": need_regions,
        "gaps": gaps,
    }


def refresh_brain_account_telemetry(
    root: Path,
    *,
    state_dir: Path | None = None,
    session: Any = None,
    allow_network: bool = True,
    ttl_sec: float | None = None,
) -> dict[str, Any]:
    eff_ttl = max(
        30.0,
        _safe_float(ttl_sec, DEFAULT_TTL_SEC)
        if ttl_sec is not None
        else _safe_float(os.getenv("BRAIN_ACCOUNT_TELEMETRY_TTL_SEC", str(DEFAULT_TTL_SEC)), DEFAULT_TTL_SEC),
    )
    drive_path = root / "data_persistence" / "brain_account_telemetry.json"
    eff_state_dir = state_dir
    if eff_state_dir is None:
        env_state = os.getenv("QUANT_LOCAL_STATE_DIR", "").strip()
        if env_state:
            eff_state_dir = Path(env_state)
        elif os.name == "nt" and Path(r"C:\quant_envs\state").is_dir():
            eff_state_dir = Path(r"C:\quant_envs\state")
    local_path = (eff_state_dir / "brain_account_telemetry.json") if eff_state_dir is not None else None
    cached_candidates = [p for p in (local_path, drive_path) if p is not None and p.is_file()]
    cached: dict[str, Any] = {}
    best_key = (-1.0, -1.0)
    for cand_p in cached_candidates:
        d = _load_json_safe(cand_p)
        if not d:
            continue
        ts_val = _safe_float(d.get("fetched_ts"), 0.0)
        try:
            mt_val = cand_p.stat().st_mtime
        except OSError:
            mt_val = 0.0
        if (ts_val, mt_val) > best_key:
            best_key = (ts_val, mt_val)
            cached = d
    now_ts = time.time()
    if cached.get("ok") and (now_ts - _safe_float(cached.get("fetched_ts"), 0.0)) < eff_ttl:
        out = dict(cached)
        out["from_cache"] = True
        return out

    pending_snap = _load_json_safe(state_dir / "brain_pending_status.json") if (state_dir and (state_dir / "brain_pending_status.json").exists()) else _load_json_safe(root / "data_persistence" / "brain_pending_status.json")

    raw_self: dict[str, Any] = {}
    raw_summary: dict[str, Any] = {}
    raw_pyr_alphas: Any = {}
    raw_pyr_mults: Any = {}
    raw_osmosis: dict[str, Any] = {}
    fetched_any = False

    if allow_network and session is not None:
        endpoints = (
            ("self", "/users/self"),
            ("summary", "/users/self/consultant/summary"),
            ("pyr_alphas", "/users/self/activities/pyramid-alphas"),
            ("pyr_mults", "/users/self/activities/pyramid-multipliers"),
            ("osmosis", "/users/self/osmosis/summary"),
        )
        bag: dict[str, Any] = {}
        for key, ep in endpoints:
            try:
                resp = session.get(f"{BRAIN_BASE_URL}{ep}", timeout=10.0)
                if getattr(resp, "status_code", 0) == 200 and getattr(resp, "content", None):
                    bag[key] = resp.json()
                    fetched_any = True
            except Exception:
                continue
        raw_self = bag.get("self") if isinstance(bag.get("self"), dict) else {}
        raw_summary = bag.get("summary") if isinstance(bag.get("summary"), dict) else {}
        raw_pyr_alphas = bag.get("pyr_alphas")
        raw_pyr_mults = bag.get("pyr_mults")
        raw_osmosis = bag.get("osmosis") if isinstance(bag.get("osmosis"), (dict, list)) else {}

    if not fetched_any and cached:
        out = dict(cached)
        out["from_cache"] = True
        out["stale"] = True
        return out

    pool = pending_snap.get("candidate_pool_counts") if isinstance(pending_snap.get("candidate_pool_counts"), dict) else {}
    submitted_local = _safe_int(pool.get("SUBMITTED"), 0)

    genius_obj = raw_self.get("genius") if isinstance(raw_self.get("genius"), dict) else {}
    level = str(
        raw_summary.get("geniusLevel")
        or raw_summary.get("level")
        or genius_obj.get("level")
        or raw_self.get("level")
        or "GOLD"
    ).strip()
    rank = (
        raw_summary.get("rank")
        or raw_summary.get("geniusRank")
        or genius_obj.get("rank")
        or raw_self.get("rank")
    )
    alpha_count = max(
        _safe_int(raw_summary.get("alphaCount"), 0),
        _safe_int(genius_obj.get("alphaCount"), 0),
        submitted_local,
    )
    pyr_info = _parse_pyramid_counts(raw_pyr_alphas, raw_pyr_mults, pending_snap)

    osm_scopes_raw: list[Any] = []
    if isinstance(raw_osmosis, list):
        osm_scopes_raw = raw_osmosis
    elif isinstance(raw_osmosis, dict):
        for _ok in ("results", "scopes", "summary", "osmosis"):
            if isinstance(raw_osmosis.get(_ok), list):
                osm_scopes_raw = raw_osmosis[_ok]
                break
    if not osm_scopes_raw and isinstance(raw_summary.get("osmosis"), list):
        osm_scopes_raw = raw_summary["osmosis"]

    osm_allocated_scopes = 0
    osm_eligible_scopes = 0
    osm_daily_rank: float | None = None
    osm_weight_factor: float | None = None
    osm_value_factor: float | None = None
    if isinstance(raw_summary, dict):
        _lb = raw_summary.get("leaderboard") if isinstance(raw_summary.get("leaderboard"), dict) else {}
        if _lb.get("rank") is not None and rank in (None, "", 0):
            rank = _lb.get("rank")
        if raw_summary.get("dailyOsmosisRank") is not None:
            osm_daily_rank = _safe_float(raw_summary.get("dailyOsmosisRank"), 0.0)
        if raw_summary.get("weightFactor") is not None:
            osm_weight_factor = _safe_float(raw_summary.get("weightFactor"), 0.0)
        if raw_summary.get("valueFactor") is not None:
            osm_value_factor = _safe_float(raw_summary.get("valueFactor"), 0.0)

    if osm_scopes_raw:
        _alloc_set: set[str] = set()
        _elig_set: set[str] = set()
        _pts_sum = 0.0
        for _sx in osm_scopes_raw:
            if not isinstance(_sx, dict):
                continue
            _sreg = str(_sx.get("region") or "").upper()
            _sdly = _safe_int(_sx.get("delay"), 1)
            if not _sreg or _sreg == "ALL":
                continue
            _sa_cnt = _safe_int(_sx.get("alphas"), 0)
            _spts = _safe_float(_sx.get("pointsAllocated"), 0.0)
            _skey = f"{_sreg}_D{_sdly}"
            if _sa_cnt >= 10:
                _elig_set.add(_skey)
                if _spts > 0.0:
                    _alloc_set.add(_skey)
            _pts_sum += _spts
        osm_allocated_scopes = len(_alloc_set)
        osm_eligible_scopes = len(_elig_set)
        osm_regions = osm_allocated_scopes
        osm_score = round(_pts_sum, 4) if _pts_sum > 0.0 else (osm_daily_rank if osm_daily_rank is not None else 0.0)
    else:
        osm_score = next(
            (
                v
                for v in (
                    (raw_osmosis.get("osmosis") if isinstance(raw_osmosis, dict) else None),
                    (raw_osmosis.get("score") if isinstance(raw_osmosis, dict) else None),
                    (raw_osmosis.get("total") if isinstance(raw_osmosis, dict) else None),
                    raw_summary.get("osmosis"),
                )
                if v is not None and not isinstance(v, list)
            ),
            None,
        )
        osm_regions_raw = raw_osmosis.get("regions") if isinstance(raw_osmosis, dict) and isinstance(raw_osmosis.get("regions"), list) else []
        osm_regions = len(osm_regions_raw) if osm_regions_raw else len(pending_snap.get("regions_unlocked") or [])

    _raw_spc = pending_snap.get("spc_segments_count")
    if _raw_spc is None and isinstance(cached, dict):
        _raw_spc = cached.get("spc_segments_count")
    spc_segments_count = _safe_int(_raw_spc, -1) if _raw_spc is not None else None
    if spc_segments_count is not None and spc_segments_count < 0:
        spc_segments_count = None
    spc_segments_target = 5
    spc_segments_met = (spc_segments_count >= spc_segments_target) if spc_segments_count is not None else None

    next_goal = _compute_next_goal(
        level=level,
        alpha_count=alpha_count,
        pyramid_filled=pyr_info["filled"],
        pyramid_total=pyr_info["total"],
        osmosis_regions=osm_regions,
        missing_themes=pyr_info["missing_themes"],
        spc_segments_count=spc_segments_count,
    )

    payload: dict[str, Any] = {
        "ok": True,
        "live_fetched": fetched_any,
        "fetched_ts": now_ts,
        "updated_at_taipei": datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M:%S+08:00"),
        "level": level,
        "rank": rank,
        "alpha_count": alpha_count,
        "pyramid_filled": pyr_info["filled"],
        "pyramid_total": pyr_info["total"],
        "pyramid_missing_themes": pyr_info["missing_themes"],
        "osmosis_score": osm_score,
        "osmosis_regions": osm_regions,
        "osmosis_allocated_scopes": osm_allocated_scopes,
        "osmosis_eligible_scopes": osm_eligible_scopes,
        "daily_osmosis_rank": osm_daily_rank,
        "weight_factor": osm_weight_factor,
        "value_factor": osm_value_factor,
        "spc_segments_count": spc_segments_count,
        "spc_segments_target": spc_segments_target,
        "spc_segments_met": spc_segments_met,
        "next_goal": next_goal,
    }
    try:
        _write_json_atomic(drive_path, payload)
    except Exception as _srm_exc:
        _logger.debug("Suppressed %s at account_telemetry.py:%d: %s", type(_srm_exc).__name__, 295, _srm_exc)
    if local_path is not None:
        try:
            _write_json_atomic(local_path, payload)
        except Exception as _srm_exc:
            _logger.debug("Suppressed %s at account_telemetry.py:%d: %s", type(_srm_exc).__name__, 300, _srm_exc)
    return payload


def format_account_progress_line(
    telemetry: dict[str, Any],
    *,
    submitted_count: Any = "?",
    today_count: Any = 0,
    daily_cap: Any = 2,
    quota_summary_label: str = "",
) -> str:
    _p358_acct = "P358_GOLD_SYNC_LABEL_FIX"
    _ = _p358_acct
    lvl = str(telemetry.get("level") or "GOLD").upper()
    rank = telemetry.get("rank")
    pf = _safe_int(telemetry.get("pyramid_filled"), 0)
    pt = _safe_int(telemetry.get("pyramid_total"), 0)
    is_synced = bool(telemetry.get("ok") or telemetry.get("live_fetched") or pf > 0)
    if rank not in (None, "", 0):
        lvl_tag = f"{lvl} #{rank}"
    elif is_synced:
        lvl_tag = lvl
    else:
        lvl_tag = f"{lvl} 未同步"
    pyr_str = f"{pf}/{pt}" if pt > 0 else f"{pf}"
    osm = telemetry.get("osmosis_score")
    osm_reg = _safe_int(telemetry.get("osmosis_regions"), 0)
    osm_valid = isinstance(osm, (int, float)) and not isinstance(osm, bool) and math.isfinite(float(osm))
    osm_str = f"{_safe_float(osm):.2f}({osm_reg}區)" if osm_valid else f"{osm_reg}區"
    ng = telemetry.get("next_goal") if isinstance(telemetry.get("next_goal"), dict) else {}
    target = str(ng.get("next_target") or "Expert")
    gaps = ng.get("gaps") if isinstance(ng.get("gaps"), list) else []
    gap_str = "、".join(str(g) for g in gaps[:3]) if gaps else "待同步"
    _spc_n = telemetry.get("spc_segments_count")
    _spc_t = _safe_int(telemetry.get("spc_segments_target"), 5)
    _spc_part = f"｜SPC {_safe_int(_spc_n, 0)}/{_spc_t}" if _spc_n is not None else ""
    _today_part = f"今 {quota_summary_label}" if quota_summary_label else f"今 {today_count}/{daily_cap}"
    return (
        f"• 🏆 帳號進度：{lvl_tag}｜Pyramid {pyr_str}｜Osmosis {osm_str}{_spc_part}｜"
        f"已交 {submitted_count}({_today_part})｜距{target}：{gap_str}"
    )


_HIGH_VALUE_PYRAMID_CATS = frozenset({"analyst", "fundamental", "model", "news", "option", "sentiment", "socialmedia", "earnings", "macro"})


def compute_marginal_efficacy_priority(
    *,
    region: str,
    delay: int = 1,
    category: str = "",
    sharpe: float = 0.0,
    fitness: float = 0.0,
    turnover: float = 0.25,
    margin: float = 0.0,
    pyr_submitted_count: int = 0,
    reg_submitted_count: int = 0,
    today_regions: set[str] | frozenset[str] | None = None,
    live_pyr_mult: float = 1.0,
) -> dict[str, Any]:
    reg_u = str(region or "USA").strip().upper() or "USA"
    cat_l = str(category or "").strip().lower()
    mg_raw = _safe_float(margin, 0.0)
    mg_bps = (mg_raw * 10000.0) if abs(mg_raw) < 0.5 else mg_raw
    to_val = _safe_float(turnover, 0.25)
    if to_val > 1.0:
        to_val = to_val / 100.0
    mult = max(1.0, _safe_float(live_pyr_mult, 1.0))

    shortlist_bonus = 0.0
    track_bonus = 0.0
    tags: list[str] = []

    opens_new_pyramid = bool(cat_l) and pyr_submitted_count == 0
    if opens_new_pyramid:
        shortlist_bonus += 1.80
        track_bonus += 35.0
        tags.append("新金字塔")
    elif bool(cat_l) and pyr_submitted_count == 1:
        shortlist_bonus += 0.70
        track_bonus += 12.0

    opens_new_region = reg_submitted_count == 0
    if opens_new_region:
        shortlist_bonus += 1.40
        track_bonus += 28.0
        tags.append("新地區")
    elif reg_submitted_count <= 2:
        shortlist_bonus += 0.80
        track_bonus += 16.0
        tags.append("低佔比區")
    elif reg_submitted_count <= 5:
        shortlist_bonus += 0.30
        track_bonus += 6.0

    already_today = bool(today_regions and reg_u in today_regions)
    if already_today:
        shortlist_bonus -= 1.20
        track_bonus -= 25.0

    if mult > 1.0:
        shortlist_bonus += 0.60 * (mult - 1.0)
        track_bonus += 18.0 * (mult - 1.0)
        if mult >= 1.30:
            tags.append(f"{mult:.1f}x")

    if cat_l in _HIGH_VALUE_PYRAMID_CATS:
        shortlist_bonus += 0.50
        track_bonus += 10.0

    if mg_bps >= 25.0 and to_val <= 0.20:
        shortlist_bonus += 0.60
        track_bonus += 12.0
        tags.append("高Margin")
    elif mg_bps >= 15.0 and to_val <= 0.25:
        shortlist_bonus += 0.30
        track_bonus += 6.0

    slot2_efficacy_ok = (
        (opens_new_pyramid or opens_new_region or (not already_today and reg_submitted_count <= 2))
        and _safe_float(sharpe, 0.0) >= 1.58
        and _safe_float(fitness, 0.0) >= 1.00
        and 0.01 <= to_val <= 0.35
    )

    return {
        "shortlist_bonus": round(shortlist_bonus, 4),
        "track_bonus": round(track_bonus, 4),
        "opens_new_pyramid": opens_new_pyramid,
        "opens_new_region": opens_new_region,
        "already_today": already_today,
        "slot2_efficacy_ok": slot2_efficacy_ok,
        "tags": tags,
    }


def interleave_candidates_by_region(
    candidates: list[dict[str, Any]],
    *,
    today_regions: set[str] | frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    if len(candidates) <= 1:
        return list(candidates)
    buckets: dict[str, list[dict[str, Any]]] = {}
    region_order: list[str] = []
    for item in candidates:
        sett = item.get("settings") if isinstance(item.get("settings"), dict) else {}
        reg = str(item.get("region") or sett.get("region") or "USA").strip().upper() or "USA"
        if reg not in buckets:
            buckets[reg] = []
            region_order.append(reg)
        buckets[reg].append(item)

    today_set = {str(r).strip().upper() for r in (today_regions or set()) if str(r).strip()}
    fresh_order = [r for r in region_order if r not in today_set]
    repeat_order = [r for r in region_order if r in today_set]
    ordered_regions = fresh_order + repeat_order

    out: list[dict[str, Any]] = []
    idx = 0
    while len(out) < len(candidates):
        added = False
        for reg in ordered_regions:
            b = buckets[reg]
            if idx < len(b):
                out.append(b[idx])
                added = True
        if not added:
            break
        idx += 1
    return out


def _is_corr_blocked_pending(row: dict[str, Any]) -> bool:
    if bool(row.get("corr_blocked")):
        return True
    for key in ("prod_correlation", "self_correlation", "local_self_correlation"):
        val = row.get(key)
        if val is not None and abs(_safe_float(val, 0.0)) >= 0.68:
            return True
    return False


def format_elite_list_block(brain_pending: dict[str, Any], *, limit: int = 5) -> str:
    mstats = brain_pending.get("miner_stats") if isinstance(brain_pending.get("miner_stats"), dict) else {}
    lfs = mstats.get("last_flush_summary") if isinstance(mstats.get("last_flush_summary"), dict) else {}
    lfs_dbg = lfs.get("debug") if isinstance(lfs.get("debug"), dict) else {}
    rows = brain_pending.get("pending_alphas") if isinstance(brain_pending.get("pending_alphas"), list) else []
    from worldquant_brain.telemetry_contract import filter_submit_ready_elites, is_viable_empty_queue
    if is_viable_empty_queue(str(lfs_dbg.get("stage") or ""), rows) and _safe_int(lfs.get("attempted"), 0) == 0:
        return "• ⭐ 菁英列表：0 支可送（高分候選已被相關性/門檻過濾）"
    elites = filter_submit_ready_elites(rows, max_abs_corr=0.68, min_sharpe=1.58, min_fitness=1.00)
    if not elites:
        return "• ⭐ 菁英列表：目前無達標可送菁英（Sharpe>=1.58 且 Fitness>=1.00）"
    diversified = interleave_candidates_by_region(elites)
    distinct_regs = len({str(r.get("region") or (r.get("settings") or {}).get("region") or "?").upper() for r in elites})
    head = f"• ⭐ 菁英列表（可送 {len(elites)} 支/{distinct_regs}區，跨區精選 Top {min(limit, len(diversified))}）："
    lines = [head]
    for idx, item in enumerate(diversified[:limit], 1):
        aid = str(item.get("alpha_id") or "?")
        sett = item.get("settings") if isinstance(item.get("settings"), dict) else {}
        reg = str(item.get("region") or sett.get("region") or "").upper()
        cat = str(item.get("category") or item.get("pyramid_category") or "").strip().lower()
        cat_part = f" {cat}" if cat and cat != "other" else ""
        reg_tag = f"[{reg}{cat_part}] " if reg else ""
        sh = _safe_float(item.get("sharpe"), 0.0)
        fit = _safe_float(item.get("fitness"), 0.0)
        to = _safe_float(item.get("turnover"), 0.0)
        sc = _safe_float(item.get("score"), 0.0)
        lines.append(f"  {idx}. {reg_tag}{aid}｜S={sh:.2f} F={fit:.2f} T={to*100:.1f}% Sc={sc:.1f}")
    return "\n".join(lines)
def load_cached_brain_account_telemetry(
    *,
    root: Path | None = None,
    state_dir: Path | None = None,
) -> dict[str, Any]:
    candidates: list[Path] = []
    env_state = os.getenv("QUANT_LOCAL_STATE_DIR", "").strip()
    if state_dir is not None:
        candidates.append(Path(state_dir) / "brain_account_telemetry.json")
    if env_state:
        candidates.append(Path(env_state) / "brain_account_telemetry.json")
    elif os.name == "nt" and Path(r"C:\quant_envs\state").is_dir() and not os.getenv("PYTEST_CURRENT_TEST"):
        candidates.append(Path(r"C:\quant_envs\state") / "brain_account_telemetry.json")
    base_root = Path(root) if root is not None else Path(__file__).resolve().parent.parent
    candidates.append(base_root / "data_persistence" / "brain_account_telemetry.json")
    seen: set[str] = set()
    best_data: dict[str, Any] = {}
    best_key = (-1.0, -1.0)
    for path in candidates:
        key_p = str(path).lower()
        if key_p in seen:
            continue
        seen.add(key_p)
        data = _load_json_safe(path)
        if not data:
            continue
        ts_val = _safe_float(data.get("fetched_ts"), 0.0)
        try:
            mt_val = path.stat().st_mtime
        except OSError:
            mt_val = 0.0
        if (ts_val, mt_val) > best_key:
            best_key = (ts_val, mt_val)
            best_data = data
    return best_data


def enrich_telemetry_with_osmosis_plan(telemetry: dict[str, Any], root: Path | None = None) -> dict[str, Any]:
    out = dict(telemetry) if isinstance(telemetry, dict) else {}
    base_root = Path(root) if root is not None else Path(__file__).resolve().parent.parent
    osm_p = base_root / "data_persistence" / "osmosis_allocation_plan.json"
    if osm_p.is_file():
        osm = _load_json_safe(osm_p)
        if isinstance(osm, dict):
            out["osmosis_plan_eligible_scopes"] = _safe_int(osm.get("eligible_scope_count"), 0)
            sc = osm.get("scopes") if isinstance(osm.get("scopes"), dict) else {}
            eur = sc.get("EUR_D1") if isinstance(sc.get("EUR_D1"), dict) else {}
            out["osmosis_eur_d1_gap_ic_clean"] = _safe_int(eur.get("gap_ic_clean"), 0)
    return out


def compute_telemetry_submission_bonus(
    *,
    region: str,
    delay: int,
    category: str,
    telemetry: dict[str, Any] | None = None,
    live_pyr_map: dict[Any, float] | None = None,
    reg_submitted_count: int = 0,
    bw5_active: bool = True,
) -> dict[str, Any]:
    tel = telemetry if isinstance(telemetry, dict) else {}
    reg = str(region or "").strip().upper()
    dly = _safe_int(delay, 1)
    cat = _norm_theme_cat(category) if str(category or "").strip() else ""
    shortlist_bonus = 0.0
    track_bonus = 0.0
    pyramid_gap_hit = False
    osmosis_gap_hit = False
    promote_tier0 = False
    live_mult = 1.0

    missing_themes = tel.get("pyramid_missing_themes") if isinstance(tel.get("pyramid_missing_themes"), list) else []
    for raw_label in missing_themes:
        cleaned_label = re.sub(r"\([^)]*\)", "", str(raw_label or "")).strip()
        parts = [p.strip() for p in cleaned_label.split("/") if p.strip()]
        for part in (parts or [cleaned_label]):
            toks = [t.strip().lower() for t in part.split() if t.strip()]
            if not toks:
                continue
            reg_match = reg.lower() in toks
            dly_match = (f"d{dly}" in toks) or (not any(t.startswith("d") and t[1:].isdigit() for t in toks))
            cat_toks = [t for t in toks if t != reg.lower() and not (t.startswith("d") and t[1:].isdigit())]
            cat_match = bool(cat) and any(_norm_theme_cat(ct) == cat or ct == cat for ct in cat_toks)
            if reg_match and dly_match and cat_match:
                pyramid_gap_hit = True
                shortlist_bonus += 1.20
                track_bonus += 25.0
                if not bw5_active:
                    promote_tier0 = True
                break
        if pyramid_gap_hit:
            break

    if isinstance(live_pyr_map, dict) and live_pyr_map:
        for k in ((reg, dly, cat), (reg, cat), f"{reg}:{dly}:{cat}", f"{reg}:{cat}"):
            if k in live_pyr_map:
                live_mult = max(live_mult, _safe_float(live_pyr_map.get(k), 1.0))
        if live_mult >= 1.50:
            shortlist_bonus += 0.50 * (live_mult - 1.0)
            track_bonus += 15.0 * live_mult
            if not bw5_active:
                promote_tier0 = True

    ng = tel.get("next_goal") if isinstance(tel.get("next_goal"), dict) else {}
    need_regions = _safe_int(ng.get("need_regions"), 0)
    if need_regions > 0 and reg in ("EUR", "GBR", "IND", "ASI", "GLB", "CHN", "KOR", "TWN", "HKG") and reg_submitted_count < 3:
        osmosis_gap_hit = True
        shortlist_bonus += 0.60
        track_bonus += 12.0

    return {
        "shortlist_bonus": round(shortlist_bonus, 4),
        "track_bonus": round(track_bonus, 4),
        "pyramid_gap_hit": pyramid_gap_hit,
        "osmosis_gap_hit": osmosis_gap_hit,
        "promote_tier0": promote_tier0,
        "live_mult": round(live_mult, 4),
    }
