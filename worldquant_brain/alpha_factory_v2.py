"""
AlphaFactoryV2 (P169_r3): Closed-Loop Multi-Region Consultant Alpha Factory (>=100 Usable Alphas/Day).

P169_r3 Critical Reliability & Yield Fixes (Root-Cause Audit 2026-12-11):
1. 100% Homogeneous Multi-Sim Batches: Every item in a Multi-Sim batch shares identical
   (region, universe, delay, neutralization, decay, nanHandling, maxTrade, simulationMode).
   Rotates neutralization & decay ACROSS batches instead of mixing them inside one batch
   (eliminates BRAIN Multi-Sim parent aborts & MULTI_SIM_NO_CHILDREN).
2. Dataset-Calibrated nanHandling: Uses nanHandling="OFF" ONLY for pure PV datasets (pv1/pv*),
   and nanHandling="ON" for ALL non-PV datasets (fundamental, analyst, model, news, socialmedia,
   sentiment, option, short, pv13), preventing sparse-data NaN collapses.
3. Safe CHN Limit-Guard: Replaces `if_else(abs(returns) < 0.095, expr, nan)` with
   `trade_when(abs(returns) < 0.095, expr, -1)` (zero invalid `nan` literal).
4. Dataset Isolation & Auto-Quarantine: Stage-1 batches pack at most 2 datasets per batch
   (prioritizing high-coverage datasets before sparse event datasets) and auto-quarantine
   any (region, dataset_id) that hits 2 consecutive zero-completion batch failures for 6 hours.
5. 429 Rate-Limit Hash Release: Never permanently burns `afv2_tried` hashes on HTTP 429
   RATE_LIMITED responses so throttled candidates retry cleanly after cooldown.
6. Daily 4/4 Fast-Start Seed Booster (`seed_daily_fast_start`): Automatically seeds
   100% homogeneous 10/10 FULL batches for 0-submitted Blue-Ocean regions (JPN, ASI, GLB,
   DEU, AMR, CHN) + top CONSULTANT_RESERVE decay/turnover rescues so daily 4/4 quota fills fast.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import random
import re
import sqlite3
import time
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

from worldquant_brain.fastexpr_linter import contains_turnover_wrapper, has_nested_turnover_wrapper
from worldquant_brain.grammar_synthesizer import (
    synthesize_power_pool_pairwise,
    synthesize_power_pool_single,
    synthesize_regular_grammar,
)
from worldquant_brain.shared_constants import (
    FUNC_CALL_RE as _FUNC_RE,
    IDENT_TOKEN_RE as _TOKEN_RE,
    REGION_CONFIGS,
    UNLOCKED_CONSULTANT_REGIONS,
    VECTOR_PREFIX_RE as _VECTOR_PREFIX_RE,
    get_effective_gold_operators,
    get_orthogonal_operator,
    is_tail_unlocked,
    wrap_chn_limit_guard as _wrap_chn_limit_guard,
    wrap_dispersion_guard,
    wrap_field_with_vec_and_backfill as wrap_field_safe,
)
from worldquant_brain.throughput_and_prescreen import (
    PreFlightAlphaScreener as _P246Screener,
    get_feedback_circuit_breaker as _p246_circuit_breaker,
)
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

_logger = logging.getLogger(__name__)
GOLD_OPERATORS: frozenset[str] = get_effective_gold_operators() | {"ts_decay_exp_window"}

_BAD_FIELD_SUBSTRS: tuple[str, ...] = (
    "_is_active", "_filer", "_status", "_flag", "company_is_active", "_id", "_code",
    "_name", "_desc", "_text", "_date", "_currency", "_country", "_ticker", "_cusip",
    "_isin", "_sedol", "_cik", "_url", "_source", "_headline", "_body", "_title", "_increment",
    "calendar_year", "calendar_period", "fiscal_period", "fiscal_year",
    "period_start", "period_end", "revision_number", "_preliminary", "_original_value",
    "_curcd", "_cur_cd", "_end_dt", "_start_dt",
)
_CAT_FIELD_SUFFIXES: tuple[str, ...] = (
    "_sector", "_industry", "_subindustry", "_country", "_exchange", "_cluster", "_group", "_bucket",
)

_HIGH_RELIABILITY_DS_PREFIXES: tuple[str, ...] = (
    "pv1", "fundamental", "model", "analyst", "earnings", "short", "option", "pv13",
)
_SPARSE_EVENT_DS_PREFIXES: tuple[str, ...] = (
    "news", "social", "sentiment", "other", "insiders",
)


def _is_pure_pv_dataset(dataset_id: str) -> bool:
    ds = str(dataset_id or "").strip().lower()
    if not ds:
        return False
    if ds.startswith("pv13"):
        return False
    return ds in ("pv", "pv1", "price_volume", "afv2_blue_ocean_pv") or ds.startswith("pv1_") or ds.startswith("blue_ocean_pv")


def _default_nan_handling(dataset_id: str) -> str:
    return "OFF" if _is_pure_pv_dataset(dataset_id) else "ON"


def _dataset_priority_tier(dataset_id: str, *, region: str = "USA", delay: int = 1) -> int:
    """Rank high-reliability non-PV datasets (Tier 0) ahead of pure PV (Tier 1) and sparse events (Tier 2)."""
    ds = str(dataset_id or "").strip().lower()
    if ds in ("pv1", "pv", "price_volume", "afv2_blue_ocean_pv"):
        return 1
    if not (ds.startswith("univ") or "_univ" in ds):
        try:
            from worldquant_brain.catalog_value_prior import get_dataset_value_meta as _get_vm_afv2
            _vm_t = _get_vm_afv2(region, delay, ds)
            if isinstance(_vm_t, dict) and float(_vm_t.get("value_score") or 0.0) >= 4.0:
                return 0
        except Exception as _vm_exc:
            _logger.debug("dataset tier value meta skipped: %s", _vm_exc)
    if any(ds.startswith(p) for p in _HIGH_RELIABILITY_DS_PREFIXES):
        return 0
    if any(ds.startswith(p) for p in _SPARSE_EVENT_DS_PREFIXES):
        return 2
    return 1


def get_active_regions() -> list[str]:
    _skip_amr = os.getenv("BRAIN_SKIP_AMR_400", "1").strip().lower() not in ("0", "false", "no", "off")
    env_r = os.getenv("BRAIN_AFV2_REGIONS", "").strip()
    if env_r:
        regs = [r.strip().upper() for r in env_r.split(",") if r.strip().upper() in REGION_CONFIGS and (not (_skip_amr and r.strip().upper() == "AMR"))]
        if regs:
            return regs
    return [r for r in UNLOCKED_CONSULTANT_REGIONS if not (_skip_amr and str(r).upper() == "AMR")]


def _infer_dataset_category(dataset_id: str) -> str:
    """P218_OSMOSIS_PYRAMID_SCHEDULER: Map dataset_id prefix to BRAIN Pyramid category."""
    d = str(dataset_id or "").strip().lower()
    for prefix, cat in (
        ("fundamental", "fundamental"),
        ("fnd", "fundamental"),
        ("analyst", "analyst"),
        ("anl", "analyst"),
        ("model", "model"),
        ("mdl", "model"),
        ("option", "option"),
        ("opt", "option"),
        ("risk", "risk"),
        ("rsk", "risk"),
        ("macro", "macro"),
        ("mcr", "macro"),
        ("news", "news"),
        ("nws", "news"),
        ("socialmedia", "socialmedia"),
        ("scl", "socialmedia"),
        ("sentiment", "sentiment"),
        ("short", "short"),
        ("insider", "insider"),
        ("pv", "pv"),
        ("univ", "pv"),
    ):
        if d.startswith(prefix):
            return cat
    return "other"


def _combine_dataset_pair(ds_a: str, ds_b: str) -> str:
    parts: list[str] = []
    for raw in (ds_a, ds_b):
        for seg in str(raw or "").split("_x_"):
            tok = seg.strip()
            if tok and tok not in parts:
                parts.append(tok)
    if not parts:
        return "mixed"
    return "_x_".join(parts[:2])


_P634_ALPHA_FACTORY_V2_HARDENING = True


def _safe_p634_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return int(f)


def get_weighted_region_ring() -> list[str]:
    """P218_OSMOSIS_PYRAMID_SCHEDULER: Boost blank-pyramid Sprint regions (ASI/EUR/GLB/USA/IND/JPN)."""
    allow_chn = os.getenv("BRAIN_ALLOW_CHN_EXPLORE", "0").strip() in ("1", "true", "TRUE")
    base = [r for r in get_active_regions() if allow_chn or r != "CHN"]
    sprint_raw = os.getenv("BRAIN_OSMOSIS_SPRINT_REGIONS", "EUR,GBR,ASI,GLB,USA").strip()
    sprint_regs = {x.strip().upper() for x in sprint_raw.split(",") if x.strip()} or {"EUR", "GBR", "ASI", "GLB", "USA"}
    secondary_blue = {"JPN", "IND", "DEU", "AMR"}
    if is_usa_d0_priority_window():
        sprint_regs.add("USA")
    deficit_regs: set[str] = set()
    try:
        bps_p = Path(__file__).resolve().parents[1] / "data_persistence" / "brain_pending_status.json"
        if bps_p.exists():
            bps = json.loads(bps_p.read_text(encoding="utf-8-sig", errors="ignore"))
            for mt in ((bps.get("pyramid_coverage") or {}).get("missing_targets") or []):
                if isinstance(mt, Mapping) and _safe_p634_int(mt.get("deficit"), 0) > 0:
                    r_u = str(mt.get("region") or "").strip().upper()
                    if r_u:
                        deficit_regs.add(r_u)
    except Exception as _silent_exc:
        _logger.debug("Suppressed %s at alpha_factory_v2.py:180: %s", type(_silent_exc).__name__, _silent_exc)
    weighted: list[tuple[str, int]] = []
    for r in base:
        copies = 4 if r in sprint_regs else (2 if (r in secondary_blue or r in deficit_regs) else 1)
        weighted.append((r, copies))
    ring: list[str] = []
    max_c = max((c for _, c in weighted), default=0)
    for round_i in range(max_c):
        for r, c in weighted:
            if round_i < c:
                ring.append(r)
    return ring or ["EUR", "GBR", "GLB", "IND", "USA", "DEU", "ASI", "JPN"]


def is_usable_numeric_field(raw_field: str) -> bool:
    f = str(raw_field or "").strip()
    if not f or len(f) < 2:
        return False
    m = _VECTOR_PREFIX_RE.match(f)
    clean = m.group(1).strip() if m else f
    low = clean.lower()
    if not re.match(r"^[a-z_][a-z0-9_]*$", low):
        return False
    if any(low.endswith(s) or s in low for s in _BAD_FIELD_SUBSTRS):
        return False
    if any(low.endswith(suf) for suf in _CAT_FIELD_SUFFIXES):
        return False
    if low.endswith(("_metric", "_metric_fast_d1")):
        return False
    if low == "in_universe" or low.startswith("top_") or "_grouping_" in low or low.endswith(("_cluster", "_clusters")):
        return False
    return True


def _arch_group_rank_level(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    return f"winsorize(group_rank({x}, {grp}), std=3)", 4


def _arch_industry_zscore_mom(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    return f"group_neutralize(ts_zscore({x}, {win}), {grp})", 4


def _arch_long_ts_rank(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    w = max(120, win)
    return f"group_rank(ts_rank({x}, {w}), {grp})", 2


def _arch_yoy_delta_scale(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    return f"group_scale(zscore(ts_delta({x}, 252)), {grp})", 0


def _arch_tanh_zscore_decay(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    core = f"-(group_neutralize(tanh(ts_zscore({x}, {win})), {grp}))"
    if reg == "CHN":
        core = _wrap_chn_limit_guard(core, reg)
    return f"ts_decay_linear({core}, 6)", 4


def _arch_vol_regime_trade_when(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    return (
        f"winsorize(trade_when(greater(ts_rank(ts_std_dev(returns, 20), 63), 0.5), "
        f"group_rank(ts_zscore({x}, {win}), {grp}), -1), std=3)",
        4,
    )


def _arch_skewness_moment(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    return f"winsorize(-(group_rank(-ts_skewness({x}, {win}), {grp})), std=3)", 4


def _arch_signed_power_nl(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    return f"group_neutralize(signed_power(rank({x}), 0.7), {grp})", 4


def _arch_liq_tiered_dual_decay(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    sig = f"group_neutralize(rank({x}), {grp})"
    return f"ts_decay_linear({sig}, 5) * rank(volume * close) + ts_decay_linear({sig}, 10) * (1 - rank(volume * close))", 2


def _arch_cap_norm_ratio(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    return f"group_rank(ts_rank({x} / (cap + 1.0), 252), {grp})", 0


def _arch_ret_orthog_resid(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    return f"group_neutralize(ts_regression(winsorize(rank({x}), std=3.5), returns, {win}, lag=0, rettype=0), {grp})", 4


def _arch_av_diff_hump(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    return f"hump(group_rank(ts_av_diff({x}, {win}), {grp}), hump=0.001)", 2


def _arch_liq_bucket_neutralize(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    return f'group_neutralize(rank({x}), densify(bucket(rank(volume), range="0,1,0.1")))', 4


def _arch_size_bucket_neutralize(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    return f'group_neutralize(ts_zscore({x}, {win}), densify(bucket(rank(cap), range="0,1,0.2")))', 4


def _arch_quantile_gauss_decay(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    return f"ts_decay_linear(quantile(group_rank({x}, {grp}), driver=gaussian, sigma=1.0), 6)", 4


def _arch_trade_when_vol_gate(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    return f"trade_when(greater(volume, ts_mean(volume, 20)), hump(group_rank(ts_zscore({x}, {win}), {grp}), hump=0.002), -1)", 4


def _arch_hump_double_neut(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    reg_u = str(reg or "USA").strip().upper()
    second = "sector" if reg_u in ("USA", "CHN", "JPN") else "country"
    first = "subindustry" if second == "sector" else "industry"
    return f"hump(group_neutralize(ts_decay_linear(rank({x}), 6), densify(group_cartesian_product({first}, {second}))), hump=0.002)", 4


def _arch_sector_country_rank(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    eff_grp = "country" if str(reg or "").upper() in ("EUR", "GLB", "ASI", "AMR") else "sector"
    return f"winsorize(group_rank(ts_decay_linear(ts_delta({x}, 5), 6), {eff_grp}), std=3.5)", 6


def _arch_quantile_gauss_hump(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    return f"hump(quantile(group_rank({x}, {grp}), driver=gaussian, sigma=1.0), hump=0.002)", 4


def _arch_trade_when_liq_gauss(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    return f"trade_when(greater(volume, ts_mean(volume, 60)), ts_decay_linear(quantile({x}, driver=gaussian, sigma=1.0), 8), -1)", 4


def _arch_target_tvr_orthog(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    return f"ts_target_tvr_decay(group_neutralize(vector_neut(winsorize(rank({x}), std=3.5), rank(returns)), {grp}), lambda_min=0, lambda_max=1, target_tvr=0.14)", 0


def _arch_vneut_trunc_hump(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    orth_op = get_orthogonal_operator()
    orth = f"{orth_op}(winsorize(rank({x}), std=3.5), rank(returns))"
    return f"hump(group_neutralize({orth}, {grp}), hump=0.002)", 4


def _arch_tail_gauss_neut(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    if str(reg or "").strip().upper() == "USA" and is_tail_unlocked():
        return f"group_neutralize(tail(quantile(group_rank({x}, {grp}), driver=gaussian, sigma=1.0), lower=-0.35, upper=0.35, newval=0), {grp})", 4
    return f"group_neutralize(winsorize(quantile(group_rank({x}, {grp}), driver=gaussian, sigma=1.0), std=3.0), {grp})", 4


def _arch_tail_orthog_vneut(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    orth_op = get_orthogonal_operator()
    if str(reg or "").strip().upper() == "USA" and is_tail_unlocked():
        return f"hump(group_neutralize({orth_op}(tail(rank({x}), lower=0.35, upper=0.65, newval=0), rank(returns)), {grp}), hump=0.002)", 4
    return f"hump(group_neutralize({orth_op}(winsorize(rank({x}), std=3.0), rank(returns)), {grp}), hump=0.002)", 4


def _arch_vec_tail_dispersion(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    if str(reg or "").strip().upper() == "USA" and is_tail_unlocked():
        return f"winsorize(group_neutralize(tail(group_rank(ts_zscore({x}, {win}), {grp}), lower=0.30, upper=0.70, newval=0), {grp}), std=3.0)", 6
    return f"winsorize(group_neutralize(group_rank(ts_zscore({x}, {win}), {grp}), {grp}), std=3.0)", 6


def _arch_vec_sum_orth(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    orth_op = get_orthogonal_operator()
    base_expr = str(x or "")
    sum_expr = base_expr.replace("vec_avg(", "vec_sum(", 1) if "vec_avg(" in base_expr else base_expr
    return f"hump(group_neutralize({orth_op}(winsorize(group_rank(ts_zscore({sum_expr}, {min(63, max(20, win))}), {grp}), std=3.0), rank(returns)), {grp}), hump=0.002)", 4


def _pp_grp_vneut(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    orth_op = get_orthogonal_operator()
    return f"group_rank({orth_op}(ts_zscore({x}, {min(63, max(20, win))}), returns), {grp})", 4


def _pp_hump_vneut(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    orth_op = get_orthogonal_operator()
    return f"hump({orth_op}(group_rank({x}, {grp}), rank(returns)), hump=0.002)", 4


def _pp_decay_vneut(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    orth_op = get_orthogonal_operator()
    return f"ts_decay_linear({orth_op}(ts_rank({x}, {min(63, max(20, win))}), returns), 6)", 4


def _pp_trade_when_grp(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    return f"trade_when(greater(volume, adv20), group_rank({x}, {grp}), -1)", 4


def _pp_target_tvr_vneut(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    orth_op = get_orthogonal_operator()
    return f"ts_target_tvr_decay({orth_op}(group_neutralize(rank({x}), {grp}), rank(returns)), lambda_min=0, lambda_max=1, target_tvr=0.14)", 0


def _pp_tail_vneut(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    orth_op = get_orthogonal_operator()
    if str(reg or "").strip().upper() == "USA" and is_tail_unlocked():
        return f"group_rank({orth_op}(tail(rank({x}), lower=0.35, upper=0.65, newval=0), returns), {grp})", 4
    return f"group_rank({orth_op}(winsorize(rank({x}), std=3.0), returns), {grp})", 4


def _pp_vec_sum_orth(x: str, grp: str, win: int, reg: str) -> tuple[str, int]:
    orth_op = get_orthogonal_operator()
    base_expr = str(x or "")
    sum_expr = base_expr.replace("vec_avg(", "vec_sum(", 1) if "vec_avg(" in base_expr else base_expr
    return f"group_rank({orth_op}(ts_decay_linear({sum_expr}, 4), returns), {grp})", 4


POWER_POOL_ORTHO_ARCHETYPES: tuple[tuple[str, Callable[[str, str, int, str], tuple[str, int]]], ...] = (
    ("PP01_pp_grp_vneut", _pp_grp_vneut),
    ("PP02_pp_hump_vneut", _pp_hump_vneut),
    ("PP03_pp_decay_vneut", _pp_decay_vneut),
    ("PP04_pp_tw_grp", _pp_trade_when_grp),
    ("PP05_pp_tvr_vneut", _pp_target_tvr_vneut),
    ("PP06_pp_tail_vneut", _pp_tail_vneut),
    ("PP07_pp_vec_sum_orth", _pp_vec_sum_orth),
)


_KB_SEED_CACHE: dict[str, Any] = {"ts": 0.0, "mtime": -1.0, "seeds": []}
_FB_WEIGHTS_CACHE: dict[str, Any] = {"ts": 0.0, "mtime": -1.0, "data": {}}
_USA_D0_PRIORITY_AFTER_UTC = "2026-12-16T00:05:00+00:00"


def load_kb_runtime_seeds(root: Path | None = None, *, limit: int = 120) -> list[dict[str, Any]]:
    now = time.monotonic()
    base = Path(root) if root else Path(__file__).resolve().parents[1]
    seeds_path = base / "data_persistence" / "kb_runtime_seeds.json"
    path_key = str(seeds_path.resolve())
    if _KB_SEED_CACHE.get("path") == path_key and now - float(_KB_SEED_CACHE.get("ts") or 0.0) < 300.0 and _KB_SEED_CACHE.get("seeds"):
        return list(_KB_SEED_CACHE["seeds"])[:limit]
    if not seeds_path.exists():
        return []
    try:
        mt = seeds_path.stat().st_mtime
        if _KB_SEED_CACHE.get("path") == path_key and mt == _KB_SEED_CACHE.get("mtime") and _KB_SEED_CACHE.get("seeds"):
            _KB_SEED_CACHE["ts"] = now
            return list(_KB_SEED_CACHE["seeds"])[:limit]
        raw = json.loads(seeds_path.read_text(encoding="utf-8-sig", errors="ignore"))
        cleaned: list[dict[str, Any]] = []
        for item in raw.get("seeds") or []:
            if not isinstance(item, Mapping):
                continue
            expr = str(item.get("expression") or "").strip()
            raw_ops = _safe_p634_int(item.get("op_count"), 0)
            ops = raw_ops if raw_ops > 0 else len(_FUNC_RE.findall(expr))
            if not expr or ops <= 0 or ops > 14 or "1e-" in expr.lower():
                continue
            entry = dict(item)
            entry["op_count"] = ops
            if "power_pool_op_ok" not in entry:
                entry["power_pool_op_ok"] = ops <= 8
            cleaned.append(entry)
        cleaned.sort(key=lambda x: (0 if x.get("power_pool_op_ok") else 1, _safe_p634_int(x.get("op_count"), 99)))
        _KB_SEED_CACHE.update({"path": path_key, "ts": now, "mtime": mt, "seeds": cleaned[:400]})
        return list(_KB_SEED_CACHE["seeds"])[:limit]
    except Exception:
        return []


def load_feedback_failure_weights(root: Path | None = None) -> dict[str, Any]:
    now = time.monotonic()
    base = Path(root) if root else Path(__file__).resolve().parents[1]
    fb_path = Path(os.getenv("BRAIN_FAILED_CHECKS_FEEDBACK_PATH") or (base / "data_persistence" / "failed_checks_feedback.json"))
    path_key = str(fb_path.resolve())
    if _FB_WEIGHTS_CACHE.get("path") == path_key and now - float(_FB_WEIGHTS_CACHE.get("ts") or 0.0) < 120.0 and _FB_WEIGHTS_CACHE.get("data"):
        return dict(_FB_WEIGHTS_CACHE["data"])
    default_out = {"corr_pressure": 0.0, "robust_pressure": 0.0, "tvr_weight_pressure": 0.0, "counts": {}, "total": 0}
    if not fb_path.exists():
        return default_out
    try:
        mt = fb_path.stat().st_mtime
        if _FB_WEIGHTS_CACHE.get("path") == path_key and mt == _FB_WEIGHTS_CACHE.get("mtime") and _FB_WEIGHTS_CACHE.get("data"):
            _FB_WEIGHTS_CACHE["ts"] = now
            return dict(_FB_WEIGHTS_CACHE["data"])
        raw = json.loads(fb_path.read_text(encoding="utf-8-sig", errors="ignore"))
        counts_raw = raw.get("failure_code_counts") or {}
        counts = {
            str(k).upper(): _safe_p634_int(v, 0)
            for k, v in counts_raw.items()
            if _safe_p634_int(v, 0) > 0
        }
        total = max(1, sum(counts.values()))
        corr_n = counts.get("PROD_CORRELATION", 0) + counts.get("SELF_CORRELATION", 0) + counts.get("CLUSTER_TEST", 0)
        robust_n = (
            counts.get("LOW_ROBUST_UNIVERSE_SHARPE", 0)
            + counts.get("LOW_2Y_SHARPE", 0)
            + counts.get("IS_LADDER_SHARPE", 0)
            + counts.get("LOW_SUB_UNIVERSE_SHARPE", 0)
            + counts.get("LOW_ASI_JPN_SHARPE", 0)
        )
        tvr_w_n = counts.get("HIGH_TURNOVER", 0) + counts.get("CONCENTRATED_WEIGHT", 0)
        hot_field_counts: dict[str, int] = {}
        _skip_toks = {
            "rank", "group_rank", "group_neutralize", "group_zscore", "group_mean", "winsorize",
            "ts_decay_linear", "ts_target_tvr_decay", "ts_backfill", "ts_zscore", "ts_rank",
            "ts_delta", "ts_mean", "ts_std_dev", "ts_regression", "ts_corr", "ts_skewness",
            "ts_delay", "ts_sum", "ts_scale", "ts_av_diff", "vector_neut", "signed_power",
            "trade_when", "if_else", "greater", "hump", "quantile", "vec_avg", "vec_sum",
            "vec_count", "vec_stddev", "abs", "log", "sign", "subindustry", "industry",
            "sector", "country", "market", "close", "open", "high", "low", "volume", "vwap",
            "returns", "cap", "adv20", "std", "lag", "rettype", "driver", "gaussian", "sigma",
            "lambda_min", "lambda_max", "target_tvr",
        }
        for _rec in (raw.get("recent_failures") or []):
            if not isinstance(_rec, dict):
                continue
            _fc = [str(c).upper() for c in (_rec.get("failed_codes") or [])]
            if not any(c in _fc for c in ("PROD_CORRELATION", "SELF_CORRELATION", "CLUSTER_TEST")):
                continue
            _expr_s = str(_rec.get("expression") or "")
            for _tok in set(_TOKEN_RE.findall(_expr_s)):
                _tl = _tok.lower()
                if len(_tl) >= 5 and _tl not in _skip_toks and not _tl.isdigit():
                    hot_field_counts[_tl] = hot_field_counts.get(_tl, 0) + 1
        hot_corr_fields = sorted(k for k, v in hot_field_counts.items() if v >= 2)
        out = {
            "corr_pressure": round(corr_n / float(total), 4),
            "robust_pressure": round(robust_n / float(total), 4),
            "tvr_weight_pressure": round(tvr_w_n / float(total), 4),
            "counts": counts,
            "total": sum(counts.values()),
            "hot_corr_fields": hot_corr_fields,
        }
        _FB_WEIGHTS_CACHE.update({"path": path_key, "ts": now, "mtime": mt, "data": out})
        return dict(out)
    except Exception:
        return default_out


def is_usa_d0_priority_window(*, now_utc: datetime | None = None, auth_state_path: str | Path | None = None) -> bool:
    if os.getenv("BRAIN_FORCE_USA_D0", "").strip().lower() in ("1", "true", "yes"):
        return True
    ref_now = now_utc or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    try:
        cutoff = datetime.fromisoformat(_USA_D0_PRIORITY_AFTER_UTC)
        if ref_now < cutoff:
            return False
    except Exception as _silent_exc:
        _logger.debug("Suppressed %s at alpha_factory_v2.py:507: %s", type(_silent_exc).__name__, _silent_exc)
    try:
        state_p = Path(auth_state_path or os.getenv("QUANT_AUTH_STATE_PATH") or (Path(os.getenv("QUANT_LOCAL_STATE_DIR") or r"C:\quant_envs\state") / "brain_auth_state.json"))
        if state_p.exists():
            st = json.loads(state_p.read_text(encoding="utf-8-sig", errors="ignore"))
            blocked_until = str(st.get("auth_429_blocked_until_utc") or "").strip()
            if blocked_until:
                bu_norm = blocked_until[:-1] + "+00:00" if blocked_until.endswith("Z") else blocked_until
                bu_dt = datetime.fromisoformat(bu_norm)
                if bu_dt.tzinfo is None:
                    bu_dt = bu_dt.replace(tzinfo=timezone.utc)
                if ref_now < bu_dt:
                    return False
    except Exception as _silent_exc:
        _logger.debug("Suppressed %s at alpha_factory_v2.py:521: %s", type(_silent_exc).__name__, _silent_exc)
    return True


_P473_ADAPTIVE_PYRAMID_FEEDBACK_SCHEDULER = True
_KB_REGIONAL_MARGIN_TARGETS: dict[str, tuple[float, float]] = {
    "USA": (0.0005, 0.0010),
    "EUR": (0.0008, 0.0015),
    "ASI": (0.0008, 0.0015),
    "GLB": (0.0008, 0.0015),
    "JPN": (0.0008, 0.0015),
    "IND": (0.0008, 0.0015),
    "GBR": (0.0008, 0.0015),
    "CHN": (0.0008, 0.0015),
    "DEU": (0.0008, 0.0015),
    "AMR": (0.0008, 0.0015),
    "KOR": (0.0008, 0.0015),
    "TWN": (0.0008, 0.0015),
    "HKG": (0.0008, 0.0015),
}
_KB_THEME_MULTIPLIER_BONUS: dict[str, float] = {
    "AMR": 0.45,
    "GLB": 0.35,
    "ASI": 0.35,
    "EUR": 0.30,
    "JPN": 0.30,
    "IND": 0.25,
    "GBR": 0.25,
    "CHN": 0.20,
    "DEU": 0.15,
    "KOR": 0.30,
    "TWN": 0.30,
    "HKG": 0.25,
    "USA": 0.05,
}
_ADAPTIVE_FEEDBACK_CACHE: dict[str, Any] = {"ts": 0.0, "db": "", "data": None}


def get_regional_margin_targets(region: str) -> tuple[float, float]:
    reg_u = str(region or "USA").strip().upper() or "USA"
    return _KB_REGIONAL_MARGIN_TARGETS.get(reg_u, (0.0008, 0.0015))


def _infer_operator_family(expression: str) -> str:
    low = str(expression or "").lower()
    if "vector_neut(" in low or "regression_neut(" in low:
        return "orthogonal"
    if "ts_decay_linear(" in low or "hump(" in low or "ts_target_tvr_decay(" in low:
        return "smoothed"
    if "trade_when(" in low:
        return "regime_gated"
    if "group_rank(" in low or "group_neutralize(" in low or "group_zscore(" in low:
        return "grouped"
    if "ts_zscore(" in low or "ts_rank(" in low:
        return "ts_norm"
    return "raw"


def compute_adaptive_region_dataset_weights(
    *,
    db_path: str | Path | None = None,
    root: Path | None = None,
    regions: Sequence[str] | None = None,
    lookback_days: int = 7,
    feedback_path: str | Path | None = None,
) -> dict[str, Any]:
    import sqlite3 as _sq3

    base = Path(root) if root else Path(__file__).resolve().parents[1]
    state_dir = Path(os.getenv("QUANT_LOCAL_STATE_DIR") or r"C:\quant_envs\state")
    resolved_db = Path(db_path) if db_path else (state_dir / "alpha_vault.db")
    fb_p = Path(feedback_path or os.getenv("BRAIN_FAILED_CHECKS_FEEDBACK_PATH") or (base / "data_persistence" / "failed_checks_feedback.json"))
    bps_p = base / "data_persistence" / "brain_pending_status.json"

    deficit_by_region: dict[str, int] = {}
    deficit_by_region_delay: dict[tuple[str, int], int] = {}
    if bps_p.is_file():
        try:
            bps = json.loads(bps_p.read_text(encoding="utf-8", errors="ignore"))
            for mt in ((bps.get("pyramid_coverage") or {}).get("missing_targets") or []):
                if isinstance(mt, Mapping) and int(mt.get("deficit") or 0) > 0:
                    ru = str(mt.get("region") or "").strip().upper()
                    dly_m = int(mt.get("delay") if mt.get("delay") is not None else 1)
                    if ru:
                        deficit_by_region[ru] = deficit_by_region.get(ru, 0) + int(mt.get("deficit") or 0)
                        deficit_by_region_delay[(ru, dly_m)] = deficit_by_region_delay.get((ru, dly_m), 0) + int(mt.get("deficit") or 0)
        except Exception as _exc:
            _logger.debug("Adaptive scheduler failed reading pending status: %s", _exc)

    region_stats: dict[str, dict[str, int]] = {}
    region_delay_stats: dict[tuple[str, int], dict[str, int]] = {}
    combo_stats: dict[tuple[str, str, str], dict[str, int]] = {}
    total_all = 0
    if resolved_db.is_file():
        conn = None
        try:
            conn = _sq3.connect(f"file:{resolved_db.as_posix()}?mode=ro", uri=True, timeout=5.0)
            days_i = max(1, int(lookback_days))
            rows = conn.execute(
                """
                SELECT COALESCE(json_extract(settings_json, '$.region'), 'UNK'),
                       COALESCE(CAST(json_extract(settings_json, '$.delay') AS INTEGER), 1),
                       COALESCE(dataset_id, 'unknown'),
                       COALESCE(expression, ''),
                       COALESCE(outcome, ''),
                       COALESCE(reason, '')
                FROM funnel_reference_db
                WHERE datetime(updated_at) >= datetime('now', ?)
                """,
                (f"-{days_i} days",),
            ).fetchall()
            for reg_raw, dly_raw, ds_raw, expr_raw, out_raw, reason_raw in rows:
                ru = str(reg_raw or "UNK").strip().upper() or "UNK"
                if ru == "UNK":
                    continue
                try:
                    dly_i = int(dly_raw) if dly_raw is not None else 1
                except (TypeError, ValueError):
                    dly_i = 1
                ds = str(ds_raw or "unknown").strip().lower() or "unknown"
                op_fam = _infer_operator_family(expr_raw)
                out_u = str(out_raw or "").strip().upper()
                rsn_u = str(reason_raw or "").upper()
                rs = region_stats.setdefault(ru, {"total": 0, "passed": 0, "near_miss": 0, "rejected": 0, "corr_fail": 0})
                rds = region_delay_stats.setdefault((ru, dly_i), {"total": 0, "passed": 0, "near_miss": 0, "rejected": 0, "corr_fail": 0})
                cs = combo_stats.setdefault((ru, ds, op_fam), {"total": 0, "passed": 0, "near_miss": 0, "rejected": 0, "corr_fail": 0})
                for bucket in (rs, rds, cs):
                    bucket["total"] += 1
                    if out_u in ("PASSED", "SUBMITTED", "ACCEPTED"):
                        bucket["passed"] += 1
                    elif out_u == "NEAR_MISS":
                        bucket["near_miss"] += 1
                    else:
                        bucket["rejected"] += 1
                    if any(k in rsn_u for k in ("PROD_CORRELATION", "SELF_CORRELATION", "CLUSTER_TEST")):
                        bucket["corr_fail"] += 1
                total_all += 1
        except Exception as _exc:
            _logger.warning("Adaptive scheduler SQLite read warning on %s: %s", resolved_db, _exc)
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception as _c_exc:
                    _logger.debug("Adaptive scheduler close warning: %s", _c_exc)

    fb_corr_rate = 0.0
    if fb_p.is_file():
        try:
            fb = json.loads(fb_p.read_text(encoding="utf-8", errors="ignore"))
            fc = fb.get("failure_code_counts") or {}
            fc_tot = max(1, sum(int(v or 0) for v in fc.values()))
            corr_tot = int(fc.get("PROD_CORRELATION") or 0) + int(fc.get("CLUSTER_TEST") or 0) + int(fc.get("SELF_CORRELATION") or 0)
            fb_corr_rate = corr_tot / float(fc_tot)
        except Exception as _exc:
            _logger.debug("Adaptive scheduler feedback read warning: %s", _exc)

    target_regs = list(
        dict.fromkeys(
            str(r).strip().upper()
            for r in (regions or get_active_regions())
            if str(r).strip()
        )
    )
    if not target_regs:
        _skip_amr_f = os.getenv("BRAIN_SKIP_AMR_400", "1").strip().lower() not in ("0", "false", "no", "off")
        target_regs = ["EUR", "GLB", "ASI", "JPN", "IND", "GBR", "CHN", "DEU", "USA"] if _skip_amr_f else ["EUR", "GLB", "ASI", "JPN", "IND", "GBR", "CHN", "DEU", "AMR", "USA"]

    region_scores: dict[str, dict[str, Any]] = {}
    cooldown_combos: list[dict[str, Any]] = []
    for ru in target_regs:
        rs = region_stats.get(ru, {"total": 0, "passed": 0, "near_miss": 0, "rejected": 0, "corr_fail": 0})
        n_tot = int(rs["total"])
        n_pass = int(rs["passed"])
        n_nm = int(rs["near_miss"])
        n_corr = int(rs["corr_fail"])
        yield_rate = (n_pass + 0.35 * n_nm + 1.0) / (n_tot + 3.0)
        ucb_bonus = 0.35 * math.sqrt(math.log(max(2, total_all + 2)) / float(n_tot + 1))
        deficit_val = int(deficit_by_region.get(ru, 0))
        pyramid_bonus = min(0.55, 0.04 * deficit_val)
        theme_bonus = float(_KB_THEME_MULTIPLIER_BONUS.get(ru, 0.15))
        corr_rate = n_corr / float(max(1, n_tot))
        penalty = 0.50 * corr_rate
        rd1 = region_delay_stats.get((ru, 1), {"total": 0, "passed": 0, "near_miss": 0, "rejected": 0, "corr_fail": 0})
        rd0 = region_delay_stats.get((ru, 0), {"total": 0, "passed": 0, "near_miss": 0, "rejected": 0, "corr_fail": 0})
        d1_tot = int(rd1["total"])
        d1_pass = int(rd1["passed"])
        d0_tot = int(rd0["total"])
        d0_pass = int(rd0["passed"])
        d0_nm = int(rd0["near_miss"])
        d0_deficit = int(deficit_by_region_delay.get((ru, 0), 0))
        d0_exempt = (ru == "USA") and (d0_deficit > 0) and (d0_pass == 0 or (d0_tot < 150) or (d0_nm > 0 and d0_tot < 1000))
        saturated_usa_d1 = (ru == "USA") and (d1_tot >= 150) and ((d1_pass / float(max(1, d1_tot))) < 0.01)
        saturated_usa = saturated_usa_d1 and (not d0_exempt)
        if saturated_usa_d1 and not d0_exempt:
            penalty += 0.45 + 0.20 * fb_corr_rate
        if (not d0_exempt) and n_tot >= 80 and n_pass == 0 and n_nm <= 1:
            penalty += 0.30
        score = max(0.05, round(yield_rate + ucb_bonus + pyramid_bonus + theme_bonus - penalty, 4))
        m_floor, m_target = get_regional_margin_targets(ru)
        region_scores[ru] = {
            "score": score,
            "yield_rate": round(yield_rate, 4),
            "ucb_bonus": round(ucb_bonus, 4),
            "pyramid_deficit": deficit_val,
            "d0_pyramid_deficit": d0_deficit,
            "d0_tot": d0_tot,
            "d0_pass": d0_pass,
            "d0_nm": d0_nm,
            "d0_deficit": d0_deficit,
            "d0_exempt_from_cooldown": bool(d0_exempt),
            "theme_bonus": theme_bonus,
            "corr_penalty": round(penalty, 4),
            "cooled_down": bool(saturated_usa or ((not d0_exempt) and n_tot >= 80 and n_pass == 0 and n_nm <= 1)),
            "d1_cooled_down": bool(saturated_usa_d1 or (d1_tot >= 80 and d1_pass == 0 and int(rd1["near_miss"]) <= 1)),
            "margin_floor": m_floor,
            "margin_target": m_target,
            "stats": dict(rs),
        }

    cooled_down_region_delays: list[str] = []
    for (ru_k, dly_k), rds_k in sorted(region_delay_stats.items()):
        dtot = int(rds_k["total"])
        dpass = int(rds_k["passed"])
        dnm = int(rds_k["near_miss"])
        sat_k = (ru_k == "USA" and dly_k == 1 and dtot >= 150 and (dpass / float(max(1, dtot))) < 0.01)
        zero_k = (dtot >= 80 and dpass == 0 and dnm <= 1)
        if sat_k or zero_k:
            if ru_k == "USA" and dly_k == 0 and bool((region_scores.get("USA") or {}).get("d0_exempt_from_cooldown")):
                continue
            cooled_down_region_delays.append(f"{ru_k}|D{dly_k}")

    for (ru, ds, op_fam), cs in combo_stats.items():
        ct = int(cs["total"])
        cp = int(cs["passed"])
        cn = int(cs["near_miss"])
        cc = int(cs["corr_fail"])
        if ct >= 20 and cp == 0 and (cn / float(ct) < 0.02 or cc / float(ct) >= 0.25):
            cooldown_combos.append(
                {
                    "region": ru,
                    "dataset_id": ds,
                    "operator_family": op_fam,
                    "total": ct,
                    "passed": cp,
                    "near_miss": cn,
                    "corr_fail": cc,
                }
            )
    cooldown_combos.sort(key=lambda x: (-x["corr_fail"], -x["total"]))
    ranked_regions = sorted(target_regs, key=lambda r: (-region_scores[r]["score"], r))
    return {
        "total_events_7d": total_all,
        "feedback_corr_rate": round(fb_corr_rate, 4),
        "ranked_regions": ranked_regions,
        "region_scores": region_scores,
        "cooled_down_region_delays": cooled_down_region_delays,
        "cooldown_combos": cooldown_combos[:40],
        "deficit_by_region": deficit_by_region,
    }


class AdaptivePyramidFeedbackScheduler:
    def __init__(self, *, db_path: str | Path | None = None, root: Path | None = None, cache_ttl_sec: float = 180.0) -> None:
        self.db_path = Path(db_path) if db_path else None
        self.root = Path(root) if root else Path(__file__).resolve().parents[1]
        self.cache_ttl_sec = max(10.0, float(cache_ttl_sec))
        self._last_ts = 0.0
        self._snapshot: dict[str, Any] = {}

    def refresh(self, *, regions: Sequence[str] | None = None, force: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        if (not force) and self._snapshot and (now - self._last_ts) < self.cache_ttl_sec:
            return self._snapshot
        snap = compute_adaptive_region_dataset_weights(
            db_path=self.db_path,
            root=self.root,
            regions=regions,
        )
        self._snapshot = snap
        self._last_ts = now
        return snap

    def is_combo_cooled_down(self, region: str, dataset_id: str, operator_family: str = "") -> bool:
        snap = self.refresh()
        ru = str(region or "").strip().upper()
        ds = str(dataset_id or "").strip().lower()
        op_f = str(operator_family or "").strip().lower()
        for item in snap.get("cooldown_combos") or []:
            if item.get("region") == ru and item.get("dataset_id") == ds:
                if (not op_f) or item.get("operator_family") == op_f:
                    return True
        return False

    def build_weighted_ring(self, regions: Sequence[str]) -> list[str]:
        snap = self.refresh(regions=regions)
        scores = snap.get("region_scores") or {}
        ring: list[str] = []
        weighted_active: list[tuple[str, int]] = []
        cooled_tail: list[str] = []
        seen_regs: set[str] = set()
        for raw_r in snap.get("ranked_regions") or list(regions):
            r = str(raw_r or "").strip().upper()
            if not r or r in seen_regs:
                continue
            seen_regs.add(r)
            meta = scores.get(r) or {}
            sc = float(meta.get("score") or 0.5)
            cooled = bool(meta.get("cooled_down")) or (bool(meta.get("d1_cooled_down")) and not bool(meta.get("d0_exempt_from_cooldown")))
            if cooled:
                cooled_tail.append(r)
            else:
                copies = max(1, min(4, int(round(sc * 2.5))))
                weighted_active.append((r, copies))
        max_c = max((c for _, c in weighted_active), default=0)
        for round_i in range(max_c):
            for r, c in weighted_active:
                if round_i < c:
                    ring.append(r)
        ring.extend(cooled_tail)
        return ring or list(dict.fromkeys(str(r).strip().upper() for r in regions if str(r).strip()))


def _usa_d0_deficit_active(root: Path | None = None) -> bool:
    if os.getenv("BRAIN_FORCE_USA_D0", "").strip().lower() in ("1", "true", "yes"):
        return True
    base = Path(root) if root else Path(__file__).resolve().parents[1]
    bps_p = base / "data_persistence" / "brain_pending_status.json"
    if not bps_p.is_file():
        return False
    try:
        bps = json.loads(bps_p.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return False
    for mt in ((bps.get("pyramid_coverage") or {}).get("missing_targets") or []):
        if not isinstance(mt, Mapping):
            continue
        if str(mt.get("region") or "").strip().upper() == "USA" and int(mt.get("delay", 1) or 0) == 0 and int(mt.get("deficit") or 0) > 0:
            return True
    return False


USA_D0_PV_TEMPLATES: tuple[tuple[str, str], ...] = (
    ("D0_PV_VWAP_VNEUT", "hump(group_neutralize(vector_neut(winsorize(rank((vwap - close) / (vwap + 0.0001)), std=3.5), rank(returns)), subindustry), hump=0.002)"),
    ("D0_PV_GAP_TRADE", "trade_when(greater(volume, adv20), hump(group_neutralize(vector_neut(-rank((open - ts_delay(close, 1)) / (ts_delay(close, 1) + 0.0001)), rank(volume * close)), industry), hump=0.002), -1)"),
    ("D0_PV_RANGE_REV", "ts_target_tvr_decay(group_neutralize(vector_neut(winsorize(rank((close - open) / (high - low + 0.0001)), std=3.0), rank(cap)), subindustry), lambda_min=0, lambda_max=1, target_tvr=0.16)"),
    ("D0_PV_AMIHUD_TW", "trade_when(greater(volume, ts_mean(volume, 20)), group_neutralize(ts_decay_linear(-ts_zscore(abs(returns) / (volume * close + 1.0), 20), 4), industry), -1)"),
    ("D0_PV_TAIL_GAP", "hump(group_neutralize(vector_neut(winsorize(rank((close - vwap) / (high - low + 0.0001)), std=3.0), rank(returns)), subindustry), hump=0.002)"),
    ("D0_PV_P394_ORTHO_VWAP", "hump(group_neutralize(vector_neut(vector_neut(winsorize(rank(ts_zscore((vwap - close) / (high - low + 0.0001), 20)), std=3.0), rank(ts_mean(returns, 20))), rank(ts_std_dev(returns, 20))), subindustry), hump=0.008)"),
    ("D0_PV_P394_SKEW_DECAY", "ts_target_tvr_decay(group_neutralize(vector_neut(winsorize(rank(-ts_skewness(returns, 20)), std=3.0), rank(log(cap + 1.0))), industry), lambda_min=0, lambda_max=1, target_tvr=0.14)"),
    ("D0_PV_P394_VOL_IMPULSE", "hump(group_neutralize(vector_neut(winsorize(rank(ts_corr(rank(volume), rank(close - open), 10)), std=3.0), rank(returns)), subindustry), hump=0.008)"),
    ("D0_PV_P394_LIQ_RESID", "trade_when(greater(volume, adv20), hump(group_neutralize(vector_neut(winsorize(rank(ts_delta(vwap / (close + 0.0001), 5)), std=3.0), rank(ts_std_dev(returns, 20))), industry), hump=0.008), -1)"),
    ("D0_PV_PP_HIGHLOW_VOL", "group_rank(vector_neut(ts_decay_linear((vwap - low) / (high - low + 0.0001) - 0.5, 4), returns), subindustry)"),
    ("D0_PV_GAUSS_TURNOVER", "hump(group_neutralize(quantile(group_rank(ts_zscore(volume / (adv20 + 1.0) * sign(close - vwap), 15), industry), driver=gaussian, sigma=1.0), subindustry), hump=0.004)"),
    ("D0_PV_IDIO_MOM_RESID", "ts_target_tvr_decay(group_neutralize(vector_neut(winsorize(group_rank(ts_mean(returns, 10) / (ts_std_dev(returns, 20) + 0.0001), subindustry), std=3.0), rank(volume * close)), industry), lambda_min=0, lambda_max=1, target_tvr=0.15)"),
)

USA_D0_FUND_TEMPLATES: tuple[tuple[str, str], ...] = (
    ("D0_FND_CHE_CEQ", "hump(group_neutralize(vector_neut(group_rank(ts_rank((ts_backfill(fnd6_che, 60) - ts_backfill(fnd6_dlc, 60)) / (abs(ts_backfill(fnd6_ceq, 60)) + 0.0001), 63), subindustry), rank(returns)), subindustry), hump=0.002)"),
    ("D0_FND_CAPX_COGS", "trade_when(greater(volume, adv20), group_neutralize(vector_neut(winsorize(rank(ts_delta(ts_backfill(fnd6_capxv, 60) / (abs(ts_backfill(fnd6_cogs, 60)) + 1.0), 20)), std=3.5), rank(cap)), industry), -1)"),
    ("D0_FND_CI_CEQT_TAIL", "hump(group_neutralize(vector_neut(winsorize(group_rank(ts_zscore(ts_backfill(fnd6_ci, 60) / (abs(ts_backfill(fnd6_ceqt, 60)) + 0.0001), 63), subindustry), std=3.0), rank(cap)), industry), hump=0.002)"),
    ("D0_FND_CSHO_COGS", "ts_target_tvr_decay(group_neutralize(vector_neut(group_rank(ts_rank(ts_backfill(fnd6_cogs, 60) / (abs(ts_backfill(fnd6_csho, 60) * close) + 1.0), 63), subindustry), rank(returns)), subindustry), lambda_min=0, lambda_max=1, target_tvr=0.14)"),
    ("D0_FND_GENERIC_VNEUT", "hump(group_neutralize(vector_neut(winsorize(group_rank(ts_zscore({x}, 40), subindustry), std=3.5), rank(returns)), industry), hump=0.002)"),
    ("D0_FND_GENERIC_TW", "trade_when(greater(volume, ts_mean(volume, 20)), ts_target_tvr_decay(group_neutralize(vector_neut(rank({x}), rank(cap)), subindustry), lambda_min=0, lambda_max=1, target_tvr=0.14), -1)"),
    ("D0_FND_P394_OANCF_AT", "hump(group_neutralize(vector_neut(vector_neut(winsorize(group_rank(ts_zscore(ts_backfill(cashflow_op, 60) / (abs(ts_backfill(fnd6_at, 60)) + 1.0), 63), subindustry), std=3.0), rank(ts_mean(returns, 20))), rank(cap)), subindustry), hump=0.008)"),
    ("D0_FND_P394_EB_SALE", "ts_target_tvr_decay(group_neutralize(vector_neut(winsorize(group_rank(ts_rank(ts_backfill(fnd6_ebitda, 60) / (abs(ts_backfill(fnd6_sale, 60)) + 1.0), 63), subindustry), std=3.0), rank(returns)), industry), lambda_min=0, lambda_max=1, target_tvr=0.12)"),
    ("D0_FND_P394_INV_COGS", "hump(group_neutralize(vector_neut(winsorize(group_rank(-ts_delta(ts_backfill(fnd6_invt, 60) / (abs(ts_backfill(fnd6_cogs, 60)) + 1.0), 63), subindustry), std=3.0), rank(ts_std_dev(returns, 20))), subindustry), hump=0.008)"),
    ("D0_FND_P394_DEBT_EFF", "ts_target_tvr_decay(group_neutralize(vector_neut(winsorize(group_rank(ts_zscore((ts_backfill(fnd6_che, 60) - ts_backfill(fnd6_dltt, 60)) / (abs(ts_backfill(fnd6_at, 60)) + 1.0), 120), industry), std=3.0), rank(log(cap + 1.0))), industry), lambda_min=0, lambda_max=1, target_tvr=0.12)"),
    ("D0_FND_ROA_PP", "group_rank(vector_neut(ts_backfill(fnd6_ebitda, 60) / (abs(ts_backfill(fnd6_at, 60)) + 1.0), returns), subindustry)"),
    ("D0_FND_ROE_GAUSS", "hump(group_neutralize(quantile(group_rank(ts_zscore(ts_backfill(fnd6_ni, 60) / (abs(ts_backfill(fnd6_ceq, 60)) + 1.0), 63), industry), driver=gaussian, sigma=1.0), subindustry), hump=0.003)"),
    ("D0_FND_ACCRUAL_VNEUT", "ts_target_tvr_decay(group_neutralize(vector_neut(winsorize(group_rank((ts_backfill(cashflow_op, 60) - ts_backfill(fnd6_ni, 60)) / (abs(ts_backfill(fnd6_at, 60)) + 1.0), subindustry), std=3.0), rank(cap)), industry), lambda_min=0, lambda_max=1, target_tvr=0.12)"),
)

_SCARCE_PRIORITY_DATASETS: frozenset[str] = frozenset({
    "option8", "option9", "news12", "news18", "socialmedia12",
    "shortinterest2", "shortinterest3", "model51", "model77", "model110", "other455",
})

SCARCE_DATASET_TEMPLATES: dict[str, tuple[tuple[str, str], ...]] = {
    "option8": (
        ("SC_OPT8_IV_HV", "hump(group_neutralize(vector_neut(winsorize(group_rank(ts_backfill(implied_volatility_call_120, 60) - ts_backfill(historical_volatility_120, 60), subindustry), std=3.0), rank(returns)), industry), hump=0.002)"),
        ("SC_OPT8_TERM", "ts_target_tvr_decay(group_neutralize(vector_neut(winsorize(group_rank(ts_backfill(implied_volatility_call_20, 60) - ts_backfill(implied_volatility_call_180, 60), industry), std=3.0), rank(cap)), industry), lambda_min=0, lambda_max=1, target_tvr=0.14)"),
    ),
    "option9": (
        ("SC_OPT9_PCR_SKEW", "hump(group_neutralize(vector_neut(winsorize(group_rank(ts_backfill(pcr_oi_30, 60) - ts_backfill(pcr_oi_180, 60), subindustry), std=3.0), rank(returns)), industry), hump=0.002)"),
        ("SC_OPT9_BE_RATIO", "ts_target_tvr_decay(group_neutralize(winsorize(group_rank(ts_zscore(ts_backfill(call_breakeven_30, 60) - ts_backfill(put_breakeven_10, 60), 63), industry), std=3.0), industry), lambda_min=0, lambda_max=1, target_tvr=0.14)"),
    ),
    "news12": (
        ("SC_NWS12_VEC_SENT", "hump(group_neutralize(vector_neut(winsorize(group_rank(ts_backfill(vec_sum(nws12_prez_4l), 60), subindustry), std=3.0), rank(returns)), industry), hump=0.002)"),
        ("SC_NWS12_TICKS_VOL", "ts_target_tvr_decay(group_neutralize(vector_neut(winsorize(group_rank(ts_zscore(ts_backfill(news_tot_ticks, 60), 40), industry), std=3.0), rank(volume)), industry), lambda_min=0, lambda_max=1, target_tvr=0.14)"),
    ),
    "news18": (
        ("SC_NWS18_VEC_ESS", "hump(group_neutralize(vector_neut(winsorize(group_rank(ts_backfill(vec_sum(composite_sentiment_score_2), 60), subindustry), std=3.0), rank(returns)), industry), hump=0.002)"),
        ("SC_NWS18_RP_CSS", "ts_target_tvr_decay(group_neutralize(vector_neut(winsorize(group_rank(ts_zscore(ts_backfill(rp_css_earnings, 60), 40), subindustry), std=3.0), rank(cap)), subindustry), lambda_min=0, lambda_max=1, target_tvr=0.14)"),
    ),
    "socialmedia12": (
        ("SC_SCL12_VEC_SENT", "hump(group_neutralize(vector_neut(winsorize(group_rank(ts_backfill(vec_sum(scl12_sentvec), 60), subindustry), std=3.0), rank(returns)), industry), hump=0.002)"),
        ("SC_SCL12_BUZZ_DISP", "ts_target_tvr_decay(group_neutralize(vector_neut(winsorize(group_rank(ts_zscore(ts_backfill(scl12_sentiment, 60) / (abs(ts_backfill(scl12_buzz, 60)) + 1.0), 40), industry), std=3.0), rank(returns)), industry), lambda_min=0, lambda_max=1, target_tvr=0.14)"),
    ),
    "shortinterest2": (
        ("SC_SI2_DTC_ORTH", "hump(group_neutralize(vector_neut(winsorize(group_rank(-ts_zscore(ts_backfill(days_to_cover, 60), 63), subindustry), std=3.0), rank(cap)), subindustry), hump=0.002)"),
        ("SC_SI2_FEE_RATE", "ts_target_tvr_decay(group_neutralize(vector_neut(winsorize(group_rank(-ts_backfill(short_fee_rate, 60), industry), std=3.0), rank(returns)), industry), lambda_min=0, lambda_max=1, target_tvr=0.14)"),
    ),
    "shortinterest3": (
        ("SC_SI3_UTIL_ORTH", "hump(group_neutralize(vector_neut(winsorize(group_rank(-ts_zscore(ts_backfill(loan_utilization_ratio, 60), 63), subindustry), std=3.0), rank(cap)), subindustry), hump=0.002)"),
        ("SC_SI3_BORROW_SCORE", "ts_target_tvr_decay(group_neutralize(vector_neut(winsorize(group_rank(-ts_zscore(ts_backfill(borrow_activity_score, 60), 63), industry), std=3.0), rank(returns)), industry), lambda_min=0, lambda_max=1, target_tvr=0.14)"),
    ),
    "model51": (
        ("SC_MDL51_IDIO_BETA", "hump(group_neutralize(vector_neut(winsorize(group_rank(ts_backfill(unsystematic_risk_last_90_days, 60) / (ts_backfill(systematic_risk_last_90_days, 60) + 0.0001), subindustry), std=3.0), rank(returns)), subindustry), hump=0.002)"),
        ("SC_MDL51_CORR_TERM", "ts_target_tvr_decay(group_neutralize(winsorize(group_rank(ts_backfill(beta_last_30_days_spy, 60) - ts_backfill(beta_last_360_days_spy, 60), industry), std=3.0), industry), lambda_min=0, lambda_max=1, target_tvr=0.14)"),
    ),
    "model77": (
        ("SC_MDL77_TWCF_SUE", "hump(group_neutralize(vector_neut(winsorize(group_rank(ts_backfill(time_weighted_cash_flow_to_price, 60), subindustry), std=3.0), rank(cap)), subindustry), hump=0.002)"),
        ("SC_MDL77_GOV_SUE", "ts_target_tvr_decay(group_neutralize(vector_neut(winsorize(group_rank(ts_zscore(ts_backfill(standardized_unexpected_earnings_2, 60), 63), industry), std=3.0), rank(returns)), industry), lambda_min=0, lambda_max=1, target_tvr=0.14)"),
    ),
    "model110": (
        ("SC_MDL110_QUAL_VAL", "hump(group_neutralize(vector_neut(winsorize(group_rank(ts_backfill(mdl110_quality, 60) + ts_backfill(mdl110_value, 60), subindustry), std=3.0), rank(returns)), subindustry), hump=0.002)"),
        ("SC_MDL110_ANL_TREE", "ts_target_tvr_decay(group_neutralize(vector_neut(winsorize(group_rank(ts_zscore(ts_backfill(mdl110_analyst_sentiment, 60), 40), industry), std=3.0), rank(cap)), industry), lambda_min=0, lambda_max=1, target_tvr=0.14)"),
    ),
    "other455": (
        ("SC_OTH455_N2V_CLUSTER", "group_neutralize(ts_decay_linear(vector_neut(winsorize(rank(returns), std=3.0), rank(cap)), 6), densify(ts_backfill(oth455_relation_n2v_p10_q200_w1_kmeans_cluster_10, 60)))"),
        ("SC_OTH455_PCA_FACT1", "hump(group_neutralize(vector_neut(winsorize(group_rank(ts_zscore(ts_backfill(oth455_relation_n2v_p10_q200_w1_pca_fact1_value, 60), 63), subindustry), std=3.0), rank(returns)), industry), hump=0.002)"),
    ),
}


SINGLE_FIELD_ARCHETYPES: tuple[tuple[str, Callable[[str, str, int, str], tuple[str, int]]], ...] = (
    ("A01_grp_rank_lvl", _arch_group_rank_level),
    ("A02_ind_zscore", _arch_industry_zscore_mom),
    ("A03_long_ts_rank", _arch_long_ts_rank),
    ("A04_yoy_delta_scale", _arch_yoy_delta_scale),
    ("A05_tanh_z_decay", _arch_tanh_zscore_decay),
    ("A06_vol_trade_when", _arch_vol_regime_trade_when),
    ("A07_ts_skewness", _arch_skewness_moment),
    ("A08_signed_pow", _arch_signed_power_nl),
    ("A09_liq_dual_decay", _arch_liq_tiered_dual_decay),
    ("A10_cap_ratio_rank", _arch_cap_norm_ratio),
    ("A11_ret_orthog_reg", _arch_ret_orthog_resid),
    ("A12_av_diff_hump", _arch_av_diff_hump),
    ("A13_liq_bucket_neut", _arch_liq_bucket_neutralize),
    ("A14_size_bucket_neut", _arch_size_bucket_neutralize),
    ("A15_quantile_gauss_decay", _arch_quantile_gauss_decay),
    ("A16_trade_when_vol_gate", _arch_trade_when_vol_gate),
    ("A17_hump_double_neut", _arch_hump_double_neut),
    ("A18_sector_country_rank", _arch_sector_country_rank),
    ("A19_quantile_gauss_hump", _arch_quantile_gauss_hump),
    ("A20_trade_when_liq_gauss", _arch_trade_when_liq_gauss),
    ("A21_target_tvr_orthog", _arch_target_tvr_orthog),
    ("A22_vneut_trunc_hump", _arch_vneut_trunc_hump),
    ("A23_tail_gauss_neut", _arch_tail_gauss_neut),
    ("A24_tail_orthog_vneut", _arch_tail_orthog_vneut),
    ("A25_vec_tail_dispersion", _arch_vec_tail_dispersion),
    ("A26_vec_sum_orth", _arch_vec_sum_orth),
)

BLUE_OCEAN_UNIVERSAL_SEEDS: tuple[tuple[str, str], ...] = (
    ("BO01_rev_vol_liq", "ts_decay_linear(-group_neutralize(winsorize(ts_zscore(returns, 20), std=3), subindustry) * (1 - rank(ts_std_dev(returns, 20))), 6)"),
    ("BO02_vwap_close_mr", "hump(group_neutralize(ts_decay_linear(rank((vwap - close) / (high - low + 0.0001)), 8), industry), hump=0.001)"),
    ("BO03_vol_surge_rev", "group_neutralize(ts_decay_linear(-rank(ts_delta(close, 5) / (close + 0.0001)) * rank(volume / (ts_mean(volume, 20) + 1.0)), 6), subindustry)"),
    ("BO04_skew_mom", "winsorize(group_rank(-ts_skewness(returns, 60), industry), std=3)"),
    ("BO05_corr_pv_decay", "ts_decay_linear(-group_neutralize(ts_corr(rank(close), rank(volume), 20), subindustry), 6)"),
    ("BO06_amihud_illig", "group_rank(ts_decay_linear(-ts_mean(abs(returns) / (volume * close + 1.0), 20), 6), industry)"),
    ("BO07_hl_range_comp", "group_neutralize(ts_decay_linear(-ts_zscore((high - low) / (close + 0.0001), 60), 6), subindustry)"),
    ("BO08_open_close_gap", "hump(group_neutralize(ts_decay_linear(-rank((open - ts_delay(close, 1)) / (ts_delay(close, 1) + 0.0001)), 8), industry), hump=0.001)"),
    ("BO09_ret_vol_ratio", "winsorize(group_rank(ts_decay_linear(ts_mean(returns, 60) / (ts_std_dev(returns, 60) + 0.0001), 6), subindustry), std=3)"),
    ("BO10_turnover_orth", "group_neutralize(ts_regression(winsorize(rank(-ts_delta(close, 10) / (close + 0.0001)), std=3.5), rank(volume * close), 60, lag=0, rettype=0), industry)"),
    ("BO11_high_cap_tvr18", "ts_target_tvr_decay(signed_power(group_zscore(ts_scale(high / (cap + 1.0), 120), industry), 0.5), lambda_min=0, lambda_max=1, target_tvr=0.18)"),
    ("BO12_vwap_cap_hyb", "ts_target_tvr_decay(group_neutralize(0.65 * rank(group_mean(ts_sum((close - vwap) / (vwap + 0.001), 3), 1, subindustry) - ts_sum((close - vwap) / (vwap + 0.001), 3)) + 0.35 * rank(ts_scale(high / (cap + 1.0), 120)), sector), lambda_min=0, lambda_max=1, target_tvr=0.14)"),
)


HYBRID_PV_ANCHORS: tuple[tuple[str, str], ...] = (
    ("vwap_mr", "group_mean(ts_sum((close - vwap) / (vwap + 0.001), 3), 1, subindustry) - ts_sum((close - vwap) / (vwap + 0.001), 3)"),
    ("high_cap", "signed_power(group_zscore(ts_scale(high / (cap + 1.0), 120), industry), 0.5)"),
    ("ohlc_mr", "-ts_decay_linear((close - open) / (high - low + 0.001), 5)"),
    ("vol_rev", "-ts_decay_linear(rank(returns) * rank(volume / (adv20 + 1.0)), 6)"),
    ("gap_amihud", "-ts_mean(abs(returns) / (volume * close + 1.0), 20)"),
    ("idio_skew", "-ts_skewness(returns, 60)"),
    ("dvol_shock", "-ts_corr(rank(close), rank(volume), 20)"),
    ("range_eff", "(close - ts_delay(close, 5)) / (ts_sum(abs(close - ts_delay(close, 1)), 5) + 0.0001)"),
)


def build_hybrid_pv_nonpv_expr(
    raw_nonpv: str,
    *,
    pv_idx: int = 0,
    grp: str = "sector",
    win: int = 126,
    target_tvr: float = 0.14,
) -> tuple[str, int]:
    """Build orthogonal non-PV dominant hybrid or vector-neutralized PV/non-PV expression."""
    _, pv_anchor = HYBRID_PV_ANCHORS[int(pv_idx) % len(HYBRID_PV_ANCHORS)]
    f_nonpv = wrap_field_safe(raw_nonpv, vec_op="vec_avg", backfill=20)
    npv_sig = f"ts_zscore({f_nonpv}, {int(win)})" if (int(win) >= 100) else f"ts_rank({f_nonpv}, {int(win)})"
    mode_sel = int(pv_idx) % 3
    if mode_sel == 0:
        core = f"vector_neut(winsorize(rank({npv_sig}), std=3.5), rank({pv_anchor}))"
    elif mode_sel == 1:
        core = f"0.65 * rank({npv_sig}) + 0.35 * rank({pv_anchor})"
    else:
        core = f"rank({npv_sig}) - 0.35 * rank({pv_anchor})"
    expr = (
        f"ts_target_tvr_decay(group_neutralize({core}, {grp}), lambda_min=0, lambda_max=1, target_tvr={target_tvr:.2f})"
    )
    return expr, 0


def build_pairwise_synergy_expr(raw_x: str, raw_y: str, *, grp: str = "industry", variant: int = 0) -> tuple[str, int]:
    """Build 14 diverse P345-orthogonalized 2-field economic & statistical synergy formulas (all vector_neut guarded)."""
    fx = wrap_field_safe(raw_x, vec_op="vec_avg", backfill=20)
    fy = wrap_field_safe(raw_y, vec_op="vec_avg", backfill=20)
    v = int(variant) % 14
    if v == 0:
        return f"hump(group_rank(vector_neut(winsorize(rank(ts_zscore({fx}, 63)), std=3.5), rank({fy})), {grp}), hump=0.002)", 4
    if v == 1:
        return f"hump(group_rank(vector_neut(vector_neut(winsorize(rank(ts_rank({fx} / (abs({fy}) + 0.0001), 63)), std=3.5), rank(ts_mean(returns, 20))), rank(ts_std_dev(returns, 20))), {grp}), hump=0.002)", 4
    if v == 2:
        return f"hump(group_neutralize(vector_neut(rank(ts_zscore({fx}, 20)) - rank(ts_zscore({fy}, 63)), rank(log(cap + 1.0))), {grp}), hump=0.002)", 4
    if v == 3:
        return f"hump(group_rank(vector_neut(winsorize(ts_delta({fx}, 20) / (ts_std_dev({fx}, 63) + 0.0001) - ts_rank({fy}, 63), std=3.5), rank(ts_mean(returns, 20))), {grp}), hump=0.002)", 4
    if v == 4:
        return f"ts_decay_linear(group_neutralize(vector_neut(-ts_corr(rank({fx}), rank({fy}), 20), rank(adv20)), {grp}), 6)", 4
    if v == 5:
        return f"trade_when(greater(ts_rank({fy}, 63), 0.45), group_rank(vector_neut(winsorize(rank(ts_zscore({fx}, 40)), std=3.5), rank(returns)), {grp}), -1)", 4
    if v == 6:
        return f"hump(group_neutralize(vector_neut(signed_power(rank({fx}) - 0.5, 2) * sign(ts_delta({fy}, 20)), rank(ts_std_dev(returns, 20))), {grp}), hump=0.002)", 4
    if v == 7:
        return f"hump(group_rank(vector_neut(vector_neut(winsorize(rank({fx}), std=3.5), rank({fy})), rank(log(cap + 1.0))), {grp}), hump=0.002)", 4
    if v == 8:
        return f"ts_decay_linear(group_rank(vector_neut((ts_av_diff({fx}, 40) / (ts_std_dev({fx}, 40) + 0.0001)) - ts_zscore({fy}, 40), rank(returns)), {grp}), 6)", 4
    if v == 9:
        return f"ts_target_tvr_decay(group_neutralize(vector_neut(rank(ts_zscore({fx}, 40)) - 0.6 * rank(ts_delta({fy}, 20)), rank(ts_mean(returns, 20))), {grp}), lambda_min=0, lambda_max=1, target_tvr=0.16)", 0
    if v == 10:
        return f"hump(quantile(group_rank(vector_neut(ts_rank({fx}, 63) + ts_rank({fy}, 20), rank(adv20)), {grp}), driver=gaussian, sigma=1.0), hump=0.002)", 4
    if v == 11:
        return f"hump(group_neutralize(vector_neut(if_else(greater(ts_rank(ts_std_dev(returns, 20), 63), 0.5), rank({fx}), rank({fy})), rank(log(cap + 1.0))), {grp}), hump=0.002)", 4
    if v == 12:
        return f"hump(group_rank(vector_neut(vector_neut(ts_rank({fx}, 126), ts_rank(close / (ts_delay(close, 20) + 0.0001), 63)), rank(ts_std_dev(returns, 20))), {grp}), hump=0.002)", 4
    return f"ts_decay_linear(group_neutralize(vector_neut(vector_neut(rank({fx}) - rank({fy}), rank(returns)), rank(adv20)), {grp}), 6)", 4


def _expr_tokens(expr: str) -> frozenset[str]:
    return frozenset(t.lower() for t in _TOKEN_RE.findall(expr) if len(t) >= 2)


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a | b))


def _canonical_hash(
    region: str,
    universe: str,
    delay: int,
    neut: str,
    decay: int,
    expr: str,
    mode: str = "QUICK",
    nan_handling: str = "ON",
) -> str:
    norm = " ".join(str(expr or "").strip().split())
    key = f"{region.upper()}|{universe.upper()}|{int(delay)}|{neut.upper()}|{int(decay)}|{mode.upper()}|{nan_handling.upper()}|{norm}"
    return hashlib.sha256(key.encode("utf-8", errors="ignore")).hexdigest()[:28]


def _lint_ok(expr: str, settings: Mapping[str, Any]) -> bool:
    _ok_pf, _, _ = _P246Screener.check_expression(expr)
    if not _ok_pf:
        return False
    if not expr or expr.count("(") != expr.count(")"):
        return False
    for fn in _FUNC_RE.findall(expr):
        if fn.lower() not in GOLD_OPERATORS:
            return False
    try:
        from worldquant_brain.fastexpr_linter import lint_fastexpr
        res = lint_fastexpr(expr, settings, consultant_mode=True)
        return bool(res.get("ok", False))
    except Exception:
        return True


def _sanitize_settings(
    region: str,
    *,
    universe: str | None = None,
    neut: str | None = None,
    decay: int = 4,
    quick_mode: bool = True,
    delay: int = 1,
    dataset_id: str = "",
    nan_handling: str | None = None,
) -> dict[str, Any]:
    reg_u = str(region or "USA").strip().upper()
    cfg = REGION_CONFIGS.get(reg_u, REGION_CONFIGS["USA"])
    eff_neut = str(neut or cfg["neuts"][0]).strip().upper()
    if reg_u == "CHN" and eff_neut in ("COUNTRY", "STATISTICAL"):
        eff_neut = "SECTOR"
    eff_nan = str(nan_handling or _default_nan_handling(dataset_id)).strip().upper()
    if eff_nan not in ("ON", "OFF"):
        eff_nan = "ON"
    eff_delay = 0 if _safe_p634_int(delay, 1) == 0 else 1
    eff_decay = max(0, min(20, _safe_p634_int(decay, 4)))
    fb_w = load_feedback_failure_weights()
    default_trunc = 0.05 if (eff_delay == 0 or float(fb_w.get("corr_pressure", 0.0)) >= 0.25 or _safe_p634_int((fb_w.get("counts") or {}).get("CONCENTRATED_WEIGHT"), 0) > 0) else 0.08
    sett: dict[str, Any] = {
        "instrumentType": "EQUITY",
        "region": reg_u,
        "universe": str(universe or cfg["universe"]).strip().upper(),
        "delay": eff_delay,
        "decay": eff_decay,
        "neutralization": eff_neut,
        "truncation": default_trunc,
        "pasteurization": "ON",
        "unitHandling": "VERIFY",
        "nanHandling": eff_nan,
        "maxTrade": cfg["maxTrade"],
        "language": "FASTEXPR",
        "visualization": False,
        "simulationMode": "QUICK" if quick_mode else "FULL",
    }
    try:
        from worldquant_brain.consultant_rules import sanitize_regional_sim_settings
        sett = sanitize_regional_sim_settings(sett, consultant_mode=True, quick_mode=quick_mode)
    except Exception as _silent_exc:
        _logger.debug("Suppressed %s at alpha_factory_v2.py:830: %s", type(_silent_exc).__name__, _silent_exc)
    sett["nanHandling"] = eff_nan
    sett["simulationMode"] = "QUICK" if quick_mode else "FULL"
    if not quick_mode:
        sett["testPeriod"] = "P0Y0M"
        sett.pop("test_period", None)
    return sett


def _settings_homogeneity_sig(sett: Mapping[str, Any]) -> tuple[str, str, int, str, int, str, str]:
    return (
        str(sett.get("region") or "USA").upper(),
        str(sett.get("universe") or "").upper(),
        0 if _safe_p634_int(sett.get("delay", 1), 1) == 0 else 1,
        str(sett.get("neutralization") or "SUBINDUSTRY").upper(),
        max(0, min(20, _safe_p634_int(sett.get("decay", 4), 4))),
        str(sett.get("nanHandling") or "ON").upper(),
        str(sett.get("simulationMode") or "QUICK").upper(),
    )


class AlphaFactoryV2:
    """Closed-loop homogeneous 10/10 Multi-Sim Alpha Factory (P169_r3)."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        batch_size: int = 10,
        target_usable_per_day: int = 1000,
        min_full_coalesce: int = 8,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.batch_size = max(2, min(10, int(batch_size)))
        self.target_usable_per_day = max(10, int(target_usable_per_day))
        self.min_full_coalesce = max(2, min(self.batch_size, int(min_full_coalesce)))
        self._dispatch_counter = 0
        self._full_flush_counter = 0
        self._region_cursor = 0
        self._session_start_ts = time.monotonic()
        self._tried_hashes: set[str] = set()
        self._quarantined_fields: set[tuple[str, str]] = set()
        self._quarantined_datasets: dict[tuple[str, str], float] = {}
        self._ds_fail_streak: dict[tuple[str, str], int] = defaultdict(int)
        self._accepted_tokens_by_region: dict[str, list[frozenset[str]]] = defaultdict(list)
        self._strong_fields_by_region: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
        self._region_pop_counts: dict[str, int] = defaultdict(int)
        self._last_seed_est_date: str = ""
        self.max_surrogate_corr_risk: float = 0.88
        self._surrogate_model_dir: str | Path | None = None
        self.metrics: dict[str, Any] = {
            "dispatched_batches": 0,
            "dispatched_sims": 0,
            "completed_sims": 0,
            "failed_sims": 0,
            "rate_limited_released": 0,
            "datasets_quarantined": 0,
            "quick_passed": 0,
            "full_promoted": 0,
            "usable_alphas": 0,
            "stage2_enqueued": 0,
            "pairwise_enqueued": 0,
            "healer_enqueued": 0,
            "fast_start_seeded": 0,
            "lint_rejected": 0,
            "diversity_skipped": 0,
            "surrogate_corr_rejected": 0,
            "mode": "BALANCED_50_35_15",
        }
        self._init_db()
        self._load_state_from_db()
        from worldquant_brain.corr_immune import CorrImmuneTracker, purge_stale_corr_clones
        self._corr_immune = CorrImmuneTracker(self.db_path)
        purge_stale_corr_clones(self.db_path)

    @contextmanager
    def _connect(self) -> Any:
        conn = sqlite3.connect(str(self.db_path), timeout=20.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout=15000")
            try:
                conn.execute("PRAGMA journal_mode=WAL")
            except Exception as _silent_exc:
                _logger.debug("Suppressed %s at alpha_factory_v2.py:909: %s", type(_silent_exc).__name__, _silent_exc)
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS afv2_tried (
                    sim_hash TEXT PRIMARY KEY,
                    region TEXT NOT NULL,
                    dataset_id TEXT,
                    archetype TEXT,
                    stage TEXT,
                    expression TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS afv2_bandit_arms (
                    arm_key TEXT PRIMARY KEY,
                    region TEXT NOT NULL,
                    dataset_id TEXT NOT NULL,
                    archetype TEXT NOT NULL,
                    pulls INTEGER DEFAULT 0,
                    hits INTEGER DEFAULT 0,
                    usable INTEGER DEFAULT 0,
                    reward_sum REAL DEFAULT 0.0,
                    pruned_until REAL DEFAULT 0.0,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS afv2_strong_fields (
                    region TEXT NOT NULL,
                    dataset_id TEXT NOT NULL,
                    field_name TEXT NOT NULL,
                    best_sharpe REAL DEFAULT 0.0,
                    best_fitness REAL DEFAULT 0.0,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (region, field_name)
                );
                CREATE TABLE IF NOT EXISTS afv2_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sim_hash TEXT UNIQUE NOT NULL,
                    queue_type TEXT NOT NULL,
                    region TEXT NOT NULL,
                    universe TEXT NOT NULL,
                    delay INTEGER NOT NULL DEFAULT 1,
                    sim_mode TEXT NOT NULL DEFAULT 'QUICK',
                    priority REAL NOT NULL DEFAULT 0.0,
                    dataset_id TEXT,
                    archetype TEXT,
                    expression TEXT NOT NULL,
                    settings_json TEXT NOT NULL,
                    source_alpha_id TEXT DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_afv2_q_bucket
                    ON afv2_queue(status, queue_type, region, universe, delay, sim_mode, priority DESC);
                CREATE TABLE IF NOT EXISTS afv2_quarantine (
                    field_name TEXT PRIMARY KEY,
                    reason TEXT,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.commit()

    def _load_state_from_db(self) -> None:
        now_ts = time.time()
        with self._connect() as conn:
            for r in conn.execute("SELECT sim_hash FROM afv2_tried").fetchall():
                self._tried_hashes.add(str(r[0]))
            for r in conn.execute("SELECT field_name, reason FROM afv2_quarantine").fetchall():
                fname = str(r[0])
                if fname.startswith("ds:"):
                    parts = fname.split(":", 2)
                    if len(parts) == 3:
                        try:
                            exp_ts = float(r[1] or 0.0)
                        except Exception:
                            exp_ts = 0.0
                        if exp_ts > now_ts:
                            self._quarantined_datasets[(parts[1].upper(), parts[2])] = exp_ts
                elif fname.startswith("fld:"):
                    parts = fname.split(":", 2)
                    if len(parts) == 3 and parts[2]:
                        self._quarantined_fields.add((parts[1].upper(), parts[2].lower()))
                else:
                    pass
            for r in conn.execute(
                "SELECT region, dataset_id, field_name, best_sharpe FROM afv2_strong_fields ORDER BY best_sharpe DESC"
            ).fetchall():
                self._strong_fields_by_region[str(r[0]).upper()].append((str(r[2]), str(r[1]), float(r[3] or 0.0)))
            try:
                tbls = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "alphas" in tbls:
                    for r in conn.execute("SELECT region, expression FROM alphas WHERE expression IS NOT NULL ORDER BY id DESC LIMIT 3000").fetchall():
                        reg = str(r[0] or "USA").upper()
                        self._accepted_tokens_by_region[reg].append(_expr_tokens(str(r[1])))
            except Exception as _silent_exc:
                _logger.debug("Suppressed %s at alpha_factory_v2.py:1010: %s", type(_silent_exc).__name__, _silent_exc)

    def _is_dataset_quarantined(self, region: str, dataset_id: str) -> bool:
        ds_l = str(dataset_id or "").strip().lower()
        if ds_l in {"", "unknown", "ai_tuned_pool", "corr_rescue", "near_miss", "afv2_blue_ocean_pv", "manual", "stage2"}:
            return False
        if not os.getenv("PYTEST_CURRENT_TEST"):
            try:
                _cb_blocked, _ = _p246_circuit_breaker().is_blocked(region, dataset_id)
                if _cb_blocked:
                    return True
            except Exception as _silent_exc:
                _logger.debug("Suppressed %s at alpha_factory_v2.py:1022: %s", type(_silent_exc).__name__, _silent_exc)
        key = (str(region or "USA").upper(), str(dataset_id or ""))
        exp = self._quarantined_datasets.get(key)
        if exp is None:
            return False
        if time.time() >= exp:
            self._quarantined_datasets.pop(key, None)
            return False
        return True

    def _quarantine_dataset(self, conn: sqlite3.Connection, region: str, dataset_id: str, hours: float = 6.0) -> None:
        reg_u = str(region or "USA").upper()
        ds = str(dataset_id or "").strip()
        if (
            not ds
            or ds.lower() in {"unknown", "ai_tuned_pool", "corr_rescue", "near_miss", "afv2_blue_ocean_pv", "manual", "stage2"}
            or _is_pure_pv_dataset(ds)
        ):
            return
        exp_ts = time.time() + float(hours) * 3600.0
        self._quarantined_datasets[(reg_u, ds)] = exp_ts
        self.metrics["datasets_quarantined"] += 1
        conn.execute(
            "INSERT OR REPLACE INTO afv2_quarantine (field_name, reason, created_at) VALUES (?, ?, ?)",
            (f"ds:{reg_u}:{ds}", str(exp_ts), datetime.now(timezone.utc).isoformat()),
        )
        _logger.warning("[AFV2_QUARANTINE] Quarantined dataset (%s, %s) for %.1fh after repeated whole-batch failures", reg_u, ds, hours)

    def _passes_diversity_guard(self, region: str, expr: str) -> bool:
        toks = _expr_tokens(expr)
        reg_u = region.upper()
        for existing in self._accepted_tokens_by_region.get(reg_u, ())[-400:]:
            if _jaccard(toks, existing) > 0.72:
                self.metrics["diversity_skipped"] += 1
                return False
        for other_reg, other_list in self._accepted_tokens_by_region.items():
            if other_reg == reg_u:
                continue
            for existing in other_list[-120:]:
                if _jaccard(toks, existing) > 0.80:
                    self.metrics["diversity_skipped"] += 1
                    return False
        return True

    def _enqueue_item(
        self,
        conn: sqlite3.Connection,
        *,
        queue_type: str,
        expr: str,
        settings: Mapping[str, Any],
        priority: float,
        dataset_id: str = "",
        archetype: str = "",
        source_alpha_id: str = "",
        skip_diversity: bool = False,
        skip_surrogate: bool = False,
    ) -> bool:
        reg = str(settings.get("region") or "USA").upper()
        univ = str(settings.get("universe") or REGION_CONFIGS.get(reg, REGION_CONFIGS["USA"])["universe"]).upper()
        delay = int(settings.get("delay", 1) if settings.get("delay") is not None else 1)
        neut = str(settings.get("neutralization") or "SUBINDUSTRY").upper()
        decay = int(settings.get("decay", 4) if settings.get("decay") is not None else 4)
        nan_h = str(settings.get("nanHandling") or _default_nan_handling(dataset_id)).upper()
        mode = str(settings.get("simulationMode") or "QUICK").upper()
        expr_clean = str(expr or "").strip()
        if has_nested_turnover_wrapper(expr_clean):
            self.metrics["lint_rejected"] += 1
            return False
        sh = _canonical_hash(reg, univ, delay, neut, decay, expr_clean, mode, nan_h)
        if sh in self._tried_hashes:
            return False
        if not _lint_ok(expr_clean, settings):
            self.metrics["lint_rejected"] += 1
            return False
        if not skip_diversity and not self._passes_diversity_guard(reg, expr_clean):
            return False
        if not skip_diversity and str(queue_type).upper() != "FULL_PROMOTE":
            try:
                _cfb = getattr(self, "_crowded_factor_bank", None)
                if _cfb is None:
                    from worldquant_brain.crowded_factor_bank import CrowdedFactorBank
                    _vault_json = Path(__file__).resolve().parents[1] / "data_persistence" / "qualified_alpha_formulas_vault.json"
                    _cfb = CrowdedFactorBank(vault_path=_vault_json if _vault_json.is_file() else None)
                    self._crowded_factor_bank = _cfb
                _ce = _cfb.evaluate_crowding(expr_clean, region=reg)
                if _ce.get("is_crowded"):
                    _ortho_expr = str(_ce.get("auto_orthogonalized_expr") or "").strip()
                    if _ortho_expr and _ortho_expr != expr_clean and not has_nested_turnover_wrapper(_ortho_expr) and _lint_ok(_ortho_expr, settings):
                        _ortho_sh = _canonical_hash(reg, univ, delay, neut, decay, _ortho_expr, mode, nan_h)
                        if _ortho_sh not in self._tried_hashes:
                            expr_clean = _ortho_expr
                            sh = _ortho_sh
                            self.metrics["crowded_auto_orthogonalized"] = int(self.metrics.get("crowded_auto_orthogonalized", 0)) + 1
            except Exception as _cfb_exc:
                _logger.debug("CrowdedFactorBank check skipped: %s", _cfb_exc)
        eff_priority = float(priority)
        if not skip_surrogate and float(self.max_surrogate_corr_risk or 0.0) > 0.0:
            try:
                from worldquant_brain.local_alpha_prescreener import (
                    resolve_effective_corr_threshold,
                    score_alpha_with_surrogate,
                )
                _sc = score_alpha_with_surrogate(
                    expr_clean,
                    region=reg,
                    dataset_id=dataset_id or "afv2",
                    delay=delay,
                    model_dir=self._surrogate_model_dir,
                )
                if _sc.get("surrogate_active"):
                    _s_pass = float(_sc.get("pass_prob") or 0.5)
                    _s_corr = float(_sc.get("corr_risk_prob") or 0.0)
                    _base_thr = resolve_effective_corr_threshold(float(self.max_surrogate_corr_risk), _sc)
                    _is_full_promote = str(queue_type).upper() == "FULL_PROMOTE"
                    _eff_cap = max(0.88, min(0.95, _base_thr + 0.06)) if _is_full_promote else _base_thr
                    if (not _is_full_promote) and _s_corr >= _eff_cap:
                        self.metrics["surrogate_corr_rejected"] = int(self.metrics.get("surrogate_corr_rejected", 0)) + 1
                        return False
                    if _is_full_promote and _s_corr >= 0.94:
                        eff_priority -= 1.0
                    if _s_pass >= 0.35:
                        eff_priority += 3.0
                    elif _s_pass >= 0.20:
                        eff_priority += 1.5
                    if _s_corr >= 0.70:
                        eff_priority -= 2.0
            except Exception as _sur_exc:
                _logger.debug("AFV2 surrogate scoring skipped: %s", _sur_exc)
        now_iso = datetime.now(timezone.utc).isoformat()
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO afv2_queue
            (sim_hash, queue_type, region, universe, delay, sim_mode, priority, dataset_id, archetype, expression, settings_json, source_alpha_id, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)
            """,
            (
                sh, queue_type, reg, univ, delay, mode, eff_priority,
                dataset_id, archetype, expr_clean, json.dumps(dict(settings), sort_keys=True),
                str(source_alpha_id or ""), now_iso,
            ),
        )
        return cur.rowcount > 0

    def seed_daily_fast_start(self, vault_json_path: str | Path | None = None) -> int:
        """
        Once per EST day, enqueue 100% homogeneous 10/10 FULL batches in 0-submitted Blue-Ocean
        regions (JPN, ASI, GLB, DEU, AMR, CHN) + top CONSULTANT_RESERVE decay/turnover rescues
        so daily 4/4 Regular submission quota fills quickly and reliably.
        """
        est_today = (datetime.now(timezone.utc) - timedelta(hours=5)).strftime("%Y-%m-%d")
        if self._last_seed_est_date == est_today:
            try:
                with self._connect() as _qconn:
                    _pending_resc = int((_qconn.execute("SELECT COUNT(*) FROM afv2_queue WHERE status = 'PENDING' AND queue_type IN ('FULL_PROMOTE', 'HEALER')").fetchone() or [0])[0])
                    if _pending_resc == 0:
                        _extra = self._seed_corr_and_near_miss_rescues(_qconn, max_seed=16)
                        if _extra > 0:
                            _qconn.commit()
                            return _extra
            except Exception as _q_exc:
                _logger.debug("AFV2 periodic rescue seed check skipped: %s", _q_exc)
            return 0
        self._last_seed_est_date = est_today
        added = 0

        with self._connect() as conn:
            blue_ocean_targets = [
                ("EUR", "COUNTRY", 4, 134.0),
                ("GBR", "SUBINDUSTRY", 4, 133.0),
                ("IND", "SUBINDUSTRY", 4, 132.0),
                ("ASI", "COUNTRY", 4, 131.0),
                ("GLB", "COUNTRY", 4, 130.0),
                ("JPN", "SUBINDUSTRY", 4, 128.0),
                ("DEU", "INDUSTRY", 4, 124.0),
                *( [("AMR", "COUNTRY", 4, 122.0)] if os.getenv("BRAIN_SKIP_AMR_400", "1").strip().lower() in ("0", "false", "no", "off") else [] ),
                *( [("CHN", "SECTOR", 4, 120.0)] if os.getenv("BRAIN_ALLOW_CHN_EXPLORE", "0").strip() in ("1", "true", "TRUE") else [] ),
            ]
            for reg, neut, dec, base_prio in blue_ocean_targets:
                sett = _sanitize_settings(
                    reg,
                    neut=neut,
                    decay=dec,
                    quick_mode=False,
                    delay=1,
                    dataset_id="afv2_blue_ocean_pv",
                    nan_handling="OFF",
                )
                for idx, (tag, raw_expr) in enumerate(BLUE_OCEAN_UNIVERSAL_SEEDS):
                    expr = _wrap_chn_limit_guard(raw_expr, reg) if reg == "CHN" else raw_expr
                    if self._enqueue_item(
                        conn,
                        queue_type="FULL_PROMOTE",
                        expr=expr,
                        settings=sett,
                        priority=base_prio - idx * 0.05,
                        dataset_id="afv2_blue_ocean_pv",
                        archetype=tag,
                        skip_diversity=True,
                    ):
                        added += 1
                        conn.commit()

            if is_usa_d0_priority_window():
                d0_pv_sett = _sanitize_settings(
                    "USA",
                    neut="SUBINDUSTRY",
                    decay=4,
                    quick_mode=False,
                    delay=0,
                    dataset_id="pv1",
                    nan_handling="ON",
                )
                for d0_i, (d0_tag, d0_expr) in enumerate(USA_D0_PV_TEMPLATES):
                    if _lint_ok(d0_expr, d0_pv_sett) and self._enqueue_item(
                        conn,
                        queue_type="FULL_PROMOTE",
                        expr=d0_expr,
                        settings=d0_pv_sett,
                        priority=133.5 - d0_i * 0.05,
                        dataset_id="pv1",
                        archetype=d0_tag,
                        skip_diversity=True,
                    ):
                        added += 1
                        conn.commit()
                d0_fnd_sett = _sanitize_settings(
                    "USA",
                    neut="SUBINDUSTRY",
                    decay=4,
                    quick_mode=False,
                    delay=0,
                    dataset_id="fundamental6",
                    nan_handling="ON",
                )
                fnd_idx = 0
                for d0_tag, d0_expr in USA_D0_FUND_TEMPLATES:
                    if "{x}" in d0_expr:
                        continue
                    if _lint_ok(d0_expr, d0_fnd_sett) and self._enqueue_item(
                        conn,
                        queue_type="FULL_PROMOTE",
                        expr=d0_expr,
                        settings=d0_fnd_sett,
                        priority=133.2 - fnd_idx * 0.05,
                        dataset_id="fundamental6",
                        archetype=d0_tag,
                        skip_diversity=True,
                    ):
                        added += 1
                        fnd_idx += 1
                        conn.commit()

            cand_paths: list[Path] = []
            if vault_json_path:
                cand_paths.append(Path(vault_json_path))
            cand_paths.append(self.db_path.parent / "qualified_alpha_formulas_vault.json")
            cand_paths.append(Path(__file__).resolve().parents[1] / "data_persistence" / "qualified_alpha_formulas_vault.json")
            _fs_fidx = None
            _reserve_prepared: list[dict[str, Any]] = []
            try:
                from worldquant_brain.corr_immune import (
                    is_expression_region_compatible as _fs_reg_compat,
                    load_region_field_index as _fs_load_fidx,
                )
                _fs_fidx = _fs_load_fidx(db_path=self.db_path) if not os.getenv("PYTEST_CURRENT_TEST") else None
            except Exception as _fidx_exc:
                _logger.debug("AFV2 fast-start field index load skipped: %s", _fidx_exc)
                _fs_fidx = None
            for vp in cand_paths:
                if vp.exists():
                    try:
                        vdata = json.loads(vp.read_text(encoding="utf-8"))
                        reserves = vdata.get("consultant_reserve") or []
                        reserves = sorted(reserves, key=lambda x: float(x.get("sharpe") or 0.0), reverse=True)
                        rescued = 0
                        for item in reserves[:40]:
                            if rescued >= 15:
                                break
                            r_expr = str(item.get("expression") or "").strip()
                            r_sett = item.get("settings") if isinstance(item.get("settings"), dict) else {}
                            r_reg = str(item.get("region") or r_sett.get("region") or "USA").strip().upper() or "USA"
                            if r_reg not in REGION_CONFIGS or (r_reg == "CHN" and os.getenv("BRAIN_ALLOW_CHN_EXPLORE", "0").strip() not in ("1", "true", "TRUE")):
                                continue
                            r_id = str(item.get("alpha_id") or "")
                            r_sh = float(item.get("sharpe") or 0.0)
                            r_tv = float(item.get("turnover") or 0.0)
                            if not r_expr or r_sh < 1.50:
                                continue
                            if _fs_fidx is not None and not _fs_reg_compat(r_reg, r_expr, _fs_fidx)[0]:
                                continue
                            if r_tv > 0.25 and not contains_turnover_wrapper(r_expr):
                                healed_expr = (
                                    f"hump({r_expr}, hump=0.005)"
                                    if "ts_decay_linear(" in r_expr.lower()
                                    else f"ts_decay_linear({r_expr}, 6)"
                                )
                            else:
                                healed_expr = r_expr
                            _neuts = REGION_CONFIGS[r_reg]["neuts"]
                            _pref_2x = [n for n in ("CROWDING", "SLOW_AND_FAST", "REVERSION_AND_MOMENTUM", "STATISTICAL") if n in _neuts]
                            _neut_ring = _pref_2x + [n for n in _neuts if n not in _pref_2x]
                            _t_neut = _neut_ring[rescued % max(1, min(4, len(_neut_ring)))]
                            if hasattr(self, "_corr_immune") and self._corr_immune.should_block_candidate(r_reg, healed_expr, is_rescue=True, neutralization=_t_neut)[0]:
                                continue
                            _r_sett = _sanitize_settings(
                                r_reg,
                                neut=_t_neut,
                                decay=(8 if r_tv > 0.25 else int(r_sett.get("decay") or 4)),
                                quick_mode=False,
                                delay=1,
                                dataset_id="reserve_rescue",
                                nan_handling="ON",
                            )
                            _reserve_prepared.append(
                                {
                                    "expr": healed_expr,
                                    "settings": _r_sett,
                                    "priority": 136.0 + min(5.0, r_sh),
                                    "source_alpha_id": r_id,
                                }
                            )
                            rescued += 1
                    except Exception as exc:
                        _logger.debug("AFV2 reserve fast-start load skipped: %s", exc)
                    break

            for _rp_item in _reserve_prepared:
                if self._enqueue_item(
                    conn,
                    queue_type="FULL_PROMOTE",
                    expr=_rp_item["expr"],
                    settings=_rp_item["settings"],
                    priority=_rp_item["priority"],
                    dataset_id="reserve_rescue",
                    archetype="RES_2X_ORTHO",
                    source_alpha_id=_rp_item["source_alpha_id"],
                    skip_diversity=True,
                ):
                    added += 1
                    conn.commit()

            conn.commit()

        if added > 0:
            self.metrics["fast_start_seeded"] += added
            _logger.info("[AFV2_FAST_START] Seeded %d homogeneous FULL Blue-Ocean & Reserve alphas for EST %s", added, est_today)
        _official_seeds = [
            ("USA", "fundamental6", "rank(ts_backfill(fnd6_fopo, 60) / (abs(ts_backfill(debt_lt, 60)) + 0.000001))", "IDEA_DEBT_SAFETY"),
            ("USA", "fundamental6", "rank(ts_delta(ts_backfill(fnd6_fopo, 60) / (abs(ts_backfill(debt_lt, 60)) + 0.000001), 63))", "IDEA_DEBT_SAFETY_DELTA"),
            ("USA", "fundamental6", "rank(ts_mean(ts_backfill(fn_oth_income_loss_fx_transaction_and_tax_translation_adj_a, 60), 252))", "IDEA_FX_APPRECIATION"),
            ("USA", "fundamental6", "rank(ts_backfill(liabilities, 60) / (abs(ts_backfill(assets, 60)) + 0.000001))", "IDEA_LEVERAGE_USA"),
            ("CHN", "fundamental6", "rank(ts_backfill(liabilities, 60) / (abs(ts_backfill(assets, 60)) + 0.000001))", "IDEA_LEVERAGE_CHN"),
            ("ASI", "fundamental6", "rank(ts_backfill(liabilities, 60) / (abs(ts_backfill(assets, 60)) + 0.000001))", "IDEA_LEVERAGE_ASI"),
        ]
        try:
            with self._connect() as _sconn:
                for _sreg, _sds, _sexpr, _sarch in _official_seeds:
                    if _sreg not in REGION_CONFIGS or (_sreg == "CHN" and os.getenv("BRAIN_ALLOW_CHN_EXPLORE", "0").strip() not in ("1", "true", "TRUE")):
                        continue
                    _ssett = _sanitize_settings(_sreg, neut="SUBINDUSTRY", decay=10, quick_mode=True, dataset_id=_sds, nan_handling="ON")
                    if self._enqueue_item(
                        _sconn,
                        queue_type="STAGE2_EXPLOIT",
                        expr=_sexpr,
                        settings=_ssett,
                        priority=65.0,
                        dataset_id=_sds,
                        archetype=_sarch,
                        skip_diversity=True,
                    ):
                        added += 1
                        _sconn.commit()
                _sconn.commit()
        except Exception as _silent_exc:
            _logger.debug("Suppressed %s at alpha_factory_v2.py:1327: %s", type(_silent_exc).__name__, _silent_exc)
        try:
            with self._connect() as _sconn:
                self._seed_corr_and_near_miss_rescues(_sconn, max_seed=16)
                _sconn.commit()
        except Exception as _resc_exc:
            _logger.debug("AFV2 corr/near-miss rescue seed skipped: %s", _resc_exc)
        return added

    def _seed_corr_and_near_miss_rescues(self, conn: sqlite3.Connection, *, max_seed: int = 16) -> int:
        """Convert high-Sharpe FAILED_CORR and near-miss Fitness candidates in SQLite into orthogonal FULL HEALER jobs."""
        now_ts = time.time()
        last_ts = float(getattr(self, "_last_corr_rescue_ts", 0.0) or 0.0)
        if last_ts > 0.0 and (now_ts - last_ts) < 900.0:
            return 0
        self._last_corr_rescue_ts = now_ts
        tbls = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "brain_candidate_pool" not in tbls:
            return 0
        b_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(brain_candidate_pool)").fetchall()}
        has_q = "qualified_alpha_archive" in tbls
        has_f = "funnel_reference_db" in tbls
        joins: list[str] = []
        sels = [
            "b.alpha_id",
            "b.expression",
            "b.sharpe",
            "b.fitness",
            "b.status",
            "b.region" if "region" in b_cols else "'' AS region",
            "b.settings_json" if "settings_json" in b_cols else "'' AS b_sett",
            "b.dataset_id" if "dataset_id" in b_cols else "'' AS dataset_id",
        ]
        if has_q:
            joins.append("LEFT JOIN qualified_alpha_archive q ON q.alpha_id = b.alpha_id")
            sels.append("COALESCE(q.settings_json, '') AS q_sett")
        else:
            sels.append("'' AS q_sett")
        if has_f:
            joins.append("LEFT JOIN funnel_reference_db f ON f.alpha_id = b.alpha_id")
            sels.append("COALESCE(f.settings_json, '') AS f_sett")
        else:
            sels.append("'' AS f_sett")

        _p358_nm_tag = "P358_NEARMISS_SHARPE_BOOST_RESCUE"
        _ = _p358_nm_tag
        nm_rows = conn.execute(
            f"SELECT {', '.join(sels)} FROM brain_candidate_pool b {' '.join(joins)} "
            "WHERE UPPER(b.status) IN ('PENDING', 'CONSULTANT_RESERVE', 'STALE_PENDING_REVIEW') "
            "  AND b.sharpe >= 1.48 AND b.fitness >= 0.85 "
            "ORDER BY CASE WHEN b.sharpe < 1.62 THEN 0 ELSE 1 END, b.sharpe DESC LIMIT 24"
        ).fetchall()
        fc_rows = conn.execute(
            f"SELECT {', '.join(sels)} FROM brain_candidate_pool b {' '.join(joins)} "
            "WHERE (UPPER(b.status) = 'FAILED_CORR' AND b.sharpe >= 1.80 AND b.fitness >= 1.15) "
            "   OR (UPPER(b.status) = 'FAILED_CHECKS' AND b.sharpe >= 1.75 AND b.fitness >= 1.15 AND LENGTH(b.expression) <= 250) "
            "ORDER BY b.sharpe DESC LIMIT 32"
        ).fetchall()
        _seen_ids: set[str] = set()
        rows = []
        for _row in list(nm_rows) + list(fc_rows):
            _rid = str(_row[0] or "")
            if _rid and _rid in _seen_ids:
                continue
            if _rid:
                _seen_ids.add(_rid)
            rows.append(_row)
        seeded = 0
        core_retry_counts: dict[tuple[str, str], int] = {}
        _blue_transplant_regs = ("GBR", "EUR", "IND", "ASI", "GLB")
        from worldquant_brain.corr_immune import (
            core_signal_signature,
            extract_data_fields,
            is_expression_region_compatible,
            load_region_field_index,
        )
        _resc_field_index = load_region_field_index(db_path=self.db_path)
        for r in rows:
            if seeded >= max_seed:
                break
            aid = str(r[0] or "")
            expr = str(r[1] or "").strip()
            sh = float(r[2] or 0.0)
            st = str(r[4] or "").upper()
            if not expr or len(expr) > 260 or len(_FUNC_RE.findall(expr)) >= 28:
                continue
            sett_obj: dict[str, Any] = {}
            for raw_sj in (r[6], r[8], r[9]):
                if isinstance(raw_sj, str) and raw_sj.strip():
                    try:
                        p = json.loads(raw_sj)
                        if isinstance(p, dict) and p:
                            sett_obj = p
                            break
                    except Exception as _silent_exc:
                        _logger.debug("Suppressed %s at alpha_factory_v2.py:1422: %s", type(_silent_exc).__name__, _silent_exc)
            reg = str(r[5] or sett_obj.get("region") or "USA").strip().upper() or "USA"
            if reg not in REGION_CONFIGS or reg in ("KOR", "TWN", "HKG"):
                continue
            csig = core_signal_signature(expr)
            if csig and core_retry_counts.get((reg, csig), 0) >= 2:
                continue
            ds_val = str(r[7] or sett_obj.get("dataset_id") or "corr_rescue")
            cfg = REGION_CONFIGS[reg]
            cur_neut = str(sett_obj.get("neutralization") or "SUBINDUSTRY").upper()

            if st in ("FAILED_CORR", "FAILED_CHECKS", "STALE_PENDING_REVIEW"):
                alt_neuts = [n for n in ("CROWDING", "STATISTICAL", "SLOW_AND_FAST", "REVERSION_AND_MOMENTUM", "FAST") if n in cfg["neuts"] and n != cur_neut]
                cands: list[tuple[str, str, dict[str, Any]]] = []
                if alt_neuts:
                    s_2x = _sanitize_settings(reg, neut=alt_neuts[0], decay=6, quick_mode=False, dataset_id=ds_val, nan_handling="ON")
                    s_2x["truncation"] = 0.05
                    blocked_2x, _ = self._corr_immune.should_block_candidate(reg, expr, is_rescue=True, neutralization=alt_neuts[0])
                    if not blocked_2x:
                        cands.append((expr, f"DB_CORR_2X_{alt_neuts[0]}", s_2x))
                if "vector_neut(" not in expr.lower():
                    expr_fields = set(extract_data_fields(expr))
                    peers = [
                        (pf, pds) for pf, pds, _ in self._strong_fields_by_region.get(reg, [])
                        if pds != ds_val and pf.lower().replace("vec:", "") not in expr_fields
                    ]
                    if peers:
                        peer_expr = wrap_field_safe(peers[0][0], vec_op="vec_avg", backfill=60)
                    else:
                        peer_expr = "rank(log(cap + 1.0))"
                    _vn_op_cnt = len(_FUNC_RE.findall(expr))
                    if _vn_op_cnt <= 5 and len(expr_fields) <= 2:
                        v_expr = f"hump(vector_neut({expr}, {peer_expr}), hump=0.002)"
                    else:
                        v_core = f"group_neutralize(vector_neut(winsorize(rank({expr}), std=3.5), {peer_expr}), industry)"
                        v_expr = v_core if contains_turnover_wrapper(v_core) else f"ts_target_tvr_decay({v_core}, lambda_min=0, lambda_max=1, target_tvr=0.16)"
                    s_vn = _sanitize_settings(reg, neut=alt_neuts[0] if alt_neuts else cfg["neuts"][0], decay=4, quick_mode=False, dataset_id=ds_val, nan_handling="ON")
                    s_vn["truncation"] = 0.05
                    cands.append((v_expr, "DB_CORR_VNEUT_ORTHOG", s_vn))
                if reg == "USA" and len(_FUNC_RE.findall(expr)) <= 8 and ds_val in ("pv1", "fundamental6", "model240", "model176", "corr_rescue"):
                    _t_reg = _blue_transplant_regs[seeded % len(_blue_transplant_regs)]
                    _t_cfg = REGION_CONFIGS[_t_reg]
                    _t_sett = _sanitize_settings(_t_reg, neut=_t_cfg["neuts"][0], decay=6, quick_mode=False, dataset_id=ds_val, nan_handling="ON")
                    _t_sett["truncation"] = 0.05
                    cands.append((expr, f"BLUE_TRANSPLANT_{_t_reg}", _t_sett))
                for c_expr, c_arch, c_sett in cands:
                    if len(_FUNC_RE.findall(c_expr)) > 58:
                        continue
                    _c_reg = str(c_sett.get("region") or reg).upper()
                    _c_expr_fields = {f.lower() for f in extract_data_fields(c_expr)}
                    if any((_c_reg, cf) in self._quarantined_fields or ("ALL", cf) in self._quarantined_fields for cf in _c_expr_fields):
                        continue
                    if not is_expression_region_compatible(_c_reg, c_expr, _resc_field_index)[0]:
                        continue
                    if self._enqueue_item(
                        conn,
                        queue_type="HEALER",
                        expr=c_expr,
                        settings=c_sett,
                        priority=140.0 + min(5.0, sh),
                        dataset_id=ds_val,
                        archetype=c_arch,
                        source_alpha_id=aid,
                        skip_diversity=True,
                    ):
                        seeded += 1
                        conn.commit()
                        if csig:
                            core_retry_counts[(reg, csig)] = core_retry_counts.get((reg, csig), 0) + 1
                        self.metrics["healer_enqueued"] += 1
            else:
                alt_nm = [n for n in ("CROWDING", "FAST", "SLOW_AND_FAST", "REVERSION_AND_MOMENTUM", "STATISTICAL") if n in cfg["neuts"] and n != cur_neut]
                nm_neut = alt_nm[0] if alt_nm else cfg["neuts"][0]
                blocked_nm, _ = self._corr_immune.should_block_candidate(reg, expr, is_rescue=True, neutralization=nm_neut)
                if blocked_nm:
                    continue
                nm_variants: list[tuple[str, str, dict[str, Any], float]] = []
                s_sh = _sanitize_settings(reg, neut=nm_neut, decay=2, quick_mode=False, dataset_id=ds_val, nan_handling="ON")
                s_sh["truncation"] = 0.08
                sh_expr = expr if contains_turnover_wrapper(expr) else f"signed_power(rank({expr}), 1.30)"
                nm_variants.append((sh_expr, "DB_NEARMISS_SHARPE_BOOST", s_sh, 148.0 + min(5.0, sh)))
                s_fit = _sanitize_settings(reg, neut=cfg["neuts"][0], decay=6, quick_mode=False, dataset_id=ds_val, nan_handling="ON")
                s_fit["truncation"] = 0.05
                f_expr = expr if contains_turnover_wrapper(expr) else f"ts_decay_linear(hump(signed_power(rank({expr}), 1.25), hump=0.002), 6)"
                nm_variants.append((f_expr, "DB_NEARMISS_FIT", s_fit, 144.0 + min(5.0, sh)))
                for nm_expr, nm_arch, nm_sett, nm_prio in nm_variants:
                    if seeded >= max_seed:
                        break
                    if len(_FUNC_RE.findall(nm_expr)) <= 58 and self._enqueue_item(
                        conn,
                        queue_type="HEALER",
                        expr=nm_expr,
                        settings=nm_sett,
                        priority=nm_prio,
                        dataset_id=ds_val,
                        archetype=nm_arch,
                        source_alpha_id=aid,
                        skip_diversity=True,
                    ):
                        seeded += 1
                        conn.commit()
                        if csig:
                            core_retry_counts[(reg, csig)] = core_retry_counts.get((reg, csig), 0) + 1
                        self.metrics["healer_enqueued"] += 1
        return seeded

    def _pop_homogeneous_queue_batch(
        self,
        queue_types: Sequence[str],
        *,
        batch_size: int | None = None,
        min_bucket_size: int = 1,
    ) -> list[dict[str, Any]]:
        """
        Pop up to batch_size items sharing 100% IDENTICAL Multi-Sim settings:
        (region, universe, delay, neutralization, decay, nanHandling, simulationMode).
        """
        lim = int(batch_size or self.batch_size)
        if not queue_types:
            return []
        active_regs = tuple(get_active_regions())
        if not active_regs:
            return []
        placeholders = ",".join("?" for _ in queue_types)
        reg_placeholders = ",".join("?" for _ in active_regs)
        with self._connect() as conn:
            conn.execute(
                f"UPDATE afv2_queue SET status = 'SKIPPED_LOCKED' WHERE status = 'PENDING' AND UPPER(region) NOT IN ({reg_placeholders})",
                active_regs,
            )
            rows = conn.execute(
                f"""
                SELECT id, sim_hash, queue_type, region, universe, delay, sim_mode, priority,
                       dataset_id, archetype, expression, settings_json, source_alpha_id
                FROM afv2_queue
                WHERE status = 'PENDING' AND queue_type IN ({placeholders}) AND UPPER(region) IN ({reg_placeholders})
                ORDER BY (CASE queue_type WHEN 'FULL_PROMOTE' THEN 0 WHEN 'PAIRWISE' THEN 1 WHEN 'STAGE2_EXPLOIT' THEN 2 ELSE 3 END) ASC,
                         priority DESC, id ASC
                LIMIT 400
                """,
                (*queue_types, *active_regs),
            ).fetchall()
            if not rows:
                return []

            from worldquant_brain.corr_immune import (
                extract_data_fields as _pop_extract_fields,
                is_expression_region_compatible as _pop_region_compat,
                load_region_field_index as _pop_load_field_index,
            )
            for _qr in conn.execute("SELECT field_name FROM afv2_quarantine WHERE field_name LIKE 'fld:%'").fetchall():
                _qp = str(_qr[0] or "").split(":", 2)
                if len(_qp) == 3 and _qp[2]:
                    self._quarantined_fields.add((_qp[1].upper(), _qp[2].lower()))
            _pop_fidx = _pop_load_field_index(db_path=self.db_path) if not os.getenv("PYTEST_CURRENT_TEST") else None
            buckets: dict[tuple[str, str, int, str, int, str, str], list[sqlite3.Row]] = defaultdict(list)
            _bad_q_ids: list[int] = []
            _bad_reg_ids: list[int] = []
            _bad_poison_ids: list[int] = []
            for r in rows:
                _r_reg = str(r["region"] or "USA").strip().upper()
                _r_expr = str(r["expression"] or "")
                _r_expr_l = _r_expr.lower()
                _r_dly = int(r["delay"] if r["delay"] is not None else 1)
                if _r_reg == "USA" and _r_dly == 0 and ("fnd110_" in _r_expr_l or "fundamental110" in _r_expr_l):
                    _bad_poison_ids.append(int(r["id"]))
                    continue
                _r_flds = {f.lower() for f in _pop_extract_fields(_r_expr)}
                if any((_r_reg, rf) in self._quarantined_fields or ("ALL", rf) in self._quarantined_fields for rf in _r_flds):
                    _bad_q_ids.append(int(r["id"]))
                    continue
                if _pop_fidx is not None and not _pop_region_compat(_r_reg, _r_expr, _pop_fidx)[0]:
                    _bad_reg_ids.append(int(r["id"]))
                    continue
                try:
                    sett = json.loads(r["settings_json"])
                except Exception:
                    sett = _sanitize_settings(r["region"], quick_mode=(r["queue_type"] not in ("FULL_PROMOTE", "HEALER")), dataset_id=str(r["dataset_id"] or ""))
                sig = _settings_homogeneity_sig(sett)
                buckets[sig].append(r)
            if _bad_poison_ids:
                conn.execute(f"UPDATE afv2_queue SET status = 'SKIPPED_POISON' WHERE id IN ({','.join('?' for _ in _bad_poison_ids)})", _bad_poison_ids)
            if _bad_q_ids:
                conn.execute(f"UPDATE afv2_queue SET status = 'SKIPPED_QUARANTINED' WHERE id IN ({','.join('?' for _ in _bad_q_ids)})", _bad_q_ids)
            if _bad_reg_ids:
                conn.execute(f"UPDATE afv2_queue SET status = 'SKIPPED_BAD_REGION_FIELD' WHERE id IN ({','.join('?' for _ in _bad_reg_ids)})", _bad_reg_ids)
            if _bad_poison_ids or _bad_q_ids or _bad_reg_ids:
                conn.commit()

            from worldquant_brain.corr_immune import core_signal_signature as _pop_core_sig
            eligible = [(sig, rlist) for sig, rlist in buckets.items() if len(rlist) >= int(min_bucket_size)]
            if not eligible:
                return []

            blue_ocean = {"JPN", "ASI", "CHN", "GLB", "DEU", "AMR"}
            best_sig, best_rows = min(
                eligible,
                key=lambda item: (
                    0 if max(float(x["priority"]) for x in item[1]) >= 200.0 else 1,
                    0 if len(item[1]) >= lim else 1,
                    self._region_pop_counts.get(item[0][0], 0) + (-3 if item[0][0] in blue_ocean else 0),
                    -max(float(x["priority"]) for x in item[1]),
                ),
            )
            chosen: list[sqlite3.Row] = []
            _pop_core_cnt: dict[str, int] = {}
            for _br in best_rows:
                _br_cs = _pop_core_sig(str(_br["expression"] or ""))
                _br_cap = 1 if str(_br["queue_type"] or "").upper() in ("FULL_PROMOTE", "PAIRWISE") else 2
                if _br_cs and _pop_core_cnt.get(_br_cs, 0) >= _br_cap:
                    continue
                if _br_cs:
                    _pop_core_cnt[_br_cs] = _pop_core_cnt.get(_br_cs, 0) + 1
                chosen.append(_br)
                if len(chosen) >= lim:
                    break
            if not chosen:
                chosen = best_rows[:lim]
            self._region_pop_counts[best_sig[0]] += 1
            ids = [int(r["id"]) for r in chosen]
            conn.execute(f"UPDATE afv2_queue SET status = 'DISPATCHED' WHERE id IN ({','.join('?' for _ in ids)})", ids)
            now_iso = datetime.now(timezone.utc).isoformat()
            conn.executemany(
                "INSERT OR IGNORE INTO afv2_tried (sim_hash, region, dataset_id, archetype, stage, expression, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                [(r["sim_hash"], r["region"], r["dataset_id"], r["archetype"], r["queue_type"], r["expression"], now_iso) for r in chosen],
            )
            conn.commit()

        out: list[dict[str, Any]] = []
        for r in chosen:
            try:
                sett = json.loads(r["settings_json"])
            except Exception:
                sett = _sanitize_settings(r["region"], quick_mode=(r["queue_type"] not in ("FULL_PROMOTE", "HEALER")), dataset_id=str(r["dataset_id"] or ""))
            is_full_mode = str(sett.get("simulationMode") or "").upper() == "FULL" or r["queue_type"] in ("FULL_PROMOTE", "HEALER")
            if is_full_mode:
                sett["simulationMode"] = "FULL"
                sett["testPeriod"] = "P0Y0M"
                sett.pop("test_period", None)
            stage_label = "STAGE2_FULL_PROMOTE" if is_full_mode else "STAGE1"
            out.append(
                {
                    "expression": r["expression"],
                    "settings": sett,
                    "stage": stage_label,
                    "dataset_id": r["dataset_id"] or f"afv2_{r['queue_type'].lower()}",
                    "archetype": r["archetype"],
                    "source_quick_alpha_id": r["source_alpha_id"] or "",
                    "_afv2_queue_type": r["queue_type"],
                    "_afv2_sim_hash": r["sim_hash"],
                    "_afv2_managed": True,
                }
            )
        return out

    def _ucb_rank_datasets(
        self,
        conn: sqlite3.Connection,
        region: str,
        dataset_ids: Sequence[str],
        *,
        valid_ds_fields: Mapping[str, Sequence[str]] | None = None,
        delay: int = 1,
    ) -> list[str]:
        """Rank non-quarantined datasets for `region` combining reliability tier + UCB1 bandit score."""
        now_ts = time.time()
        stats_map: dict[str, tuple[int, float, int, int, float]] = defaultdict(lambda: (0, 0.0, 0, 0, 0.0))
        total_pulls = 1
        for r in conn.execute(
            "SELECT dataset_id, SUM(pulls) AS p, SUM(reward_sum) AS rs, SUM(hits) AS h, SUM(usable) AS u, MAX(pruned_until) AS pu "
            "FROM afv2_bandit_arms WHERE region = ? GROUP BY dataset_id",
            (region.upper(),),
        ).fetchall():
            ds = str(r["dataset_id"])
            p = int(r["p"] or 0)
            rs = float(r["rs"] or 0.0)
            h = int(r["h"] or 0)
            u = int(r["u"] or 0)
            pu = float(r["pu"] or 0.0)
            total_pulls += p
            stats_map[ds] = (p, rs, h, u, pu)

        missing_pyramid_cats: set[str] = set()
        dp_dir = Path(__file__).resolve().parents[1] / "data_persistence"
        reg_u_target = region.upper()
        for pyr_file in ("brain_pending_status.json", "consultant_pyramid_and_superalpha_plan.json"):
            try:
                _pyr_path = dp_dir / pyr_file
                if not _pyr_path.exists():
                    continue
                _pyr_obj = json.loads(_pyr_path.read_text(encoding="utf-8", errors="ignore"))
                for _mt in ((_pyr_obj.get("pyramid_coverage") or {}).get("missing_targets") or []):
                    if isinstance(_mt, Mapping):
                        if str(_mt.get("region") or "").strip().upper() == reg_u_target and int(_mt.get("deficit") or 1) > 0:
                            _c = str(_mt.get("category") or "").strip().lower()
                            if _c:
                                missing_pyramid_cats.add(_c)
                    else:
                        _mt_s = str(_mt or "").strip()
                        if _mt_s.upper().startswith(f"{reg_u_target}:"):
                            _cat_part = _mt_s.split(":", 1)[1].strip().lower()
                            if _cat_part:
                                missing_pyramid_cats.add(_cat_part)
            except Exception as _silent_exc:
                _logger.debug("Suppressed %s at alpha_factory_v2.py:1711: %s", type(_silent_exc).__name__, _silent_exc)
        cat_submitted: dict[str, int] = defaultdict(int)
        reg_submitted_total = 0
        try:
            tbls = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "brain_candidate_pool" in tbls:
                cols = {r[1] for r in conn.execute("PRAGMA table_info(brain_candidate_pool)").fetchall()}
                if "region" in cols and "dataset_id" in cols:
                    for row in conn.execute(
                        "SELECT dataset_id FROM brain_candidate_pool WHERE UPPER(COALESCE(status,'')) = 'SUBMITTED' AND UPPER(COALESCE(region,'USA')) = ?",
                        (reg_u_target,),
                    ).fetchall():
                        cat_submitted[_infer_dataset_category(str(row[0] or ""))] += 1
                        reg_submitted_total += 1
            if "brain_daily_submissions" in tbls:
                for row in conn.execute(
                    "SELECT pyramid_category FROM brain_daily_submissions WHERE UPPER(COALESCE(region,'USA')) = ?",
                    (reg_u_target,),
                ).fetchall():
                    _pcat = str(row[0] or "").strip().lower() or "other"
                    cat_submitted[_pcat] = max(cat_submitted[_pcat], 1)
                    reg_submitted_total += 1
        except Exception as _silent_exc:
            _logger.debug("Suppressed %s at alpha_factory_v2.py:1734: %s", type(_silent_exc).__name__, _silent_exc)

        osmosis_target_reg = reg_u_target in ("EUR", "GBR", "IND", "ASI", "GLB", "USA")
        active_scored: list[tuple[int, float, str]] = []
        pruned_scored: list[tuple[int, float, str]] = []
        for ds in dataset_ids:
            if self._is_dataset_quarantined(region, ds):
                continue
            tier = _dataset_priority_tier(ds, region=reg_u_target, delay=delay)
            p, rs, h, u, pu = stats_map.get(ds, (0, 0.0, 0, 0, 0.0))
            if p == 0:
                score = 1.90 + random.random() * 0.20
            else:
                hit_rate = h / float(max(1, p))
                usable_rate = u / float(max(1, p))
                usable_bonus = min(5.0, usable_rate * 10.0) + min(3.5, math.sqrt(float(u)) * 0.75)
                hit_exploit = (min(3.5, 4.0 * hit_rate) + min(1.5, 0.25 * math.sqrt(float(h)))) if h >= 2 else 0.0
                score = (rs / float(p)) + (2.5 * hit_rate) + hit_exploit + usable_bonus + 1.0 * math.sqrt(math.log(float(total_pulls + 1)) / float(p))
            is_dead_ds = (
                (p >= 8 and h == 0 and rs <= 0.0)
                or (p >= 12 and h == 0)
                or (p >= 35 and (h / float(p)) < 0.04 and u == 0)
                or (p >= 60 and (h / float(p)) < 0.06 and (u / float(p)) < 0.015)
                or (pu > now_ts and h == 0)
            )
            if is_dead_ds:
                tier = max(tier, 5)
                score -= 10.0
            cat = _infer_dataset_category(ds)
            if not is_dead_ds and p < 12 and cat in ("model", "fundamental", "risk"):
                score += 0.60
            if not is_dead_ds and p < 8 and str(ds or "").strip().lower() in _SCARCE_PRIORITY_DATASETS:
                score += 1.15
            sub_cnt = cat_submitted.get(cat, 0)
            if sub_cnt == 2:
                score += 3.50
            elif sub_cnt == 1:
                score += 2.50
            elif sub_cnt == 0:
                score += 0.85
            if cat in missing_pyramid_cats:
                score += 1.50 + (0.75 if osmosis_target_reg else 0.0)
            if osmosis_target_reg and 0 < reg_submitted_total < 10 and cat != "pv":
                score += 1.25
            if valid_ds_fields and ds in valid_ds_fields and hasattr(self, "_corr_immune"):
                score -= self._corr_immune.dataset_corr_penalty(reg_u_target, valid_ds_fields[ds])
            if not is_dead_ds:
                try:
                    from worldquant_brain.catalog_value_prior import get_dataset_value_meta as _get_vm_b
                    _vm_b = _get_vm_b(reg_u_target, delay, ds)
                    if isinstance(_vm_b, dict):
                        _vs_b = float(_vm_b.get("value_score") or 0.0)
                        _apf_b = float(_vm_b.get("alphas_per_field") or 0.0)
                        if _vs_b >= 4.0 or _apf_b < 20.0:
                            score += 0.45 * max(0.0, _vs_b - 2.0) + 0.35 * max(0.0, 3.0 - math.log1p(max(0.0, _apf_b)))
                        if _vs_b <= 2.0 and _apf_b > 50.0:
                            score -= 0.60
                except Exception as _vmb_exc:
                    _logger.debug("dataset bandit value prior skipped: %s", _vmb_exc)
            if is_dead_ds:
                pruned_scored.append((tier, -score, ds))
            else:
                active_scored.append((tier, -score, ds))
        active_scored.sort()
        pruned_scored.sort()
        chosen_scored = active_scored if active_scored else pruned_scored
        return [ds for _, _, ds in chosen_scored]

    def _rotate_weighted_neuts(self, reg_u: str, neuts: Sequence[str], fb_w: Mapping[str, Any]) -> str:
        pool = list(neuts)
        if float(fb_w.get("corr_pressure", 0.0)) >= 0.20:
            pref_2x = [n for n in ("REVERSION_AND_MOMENTUM", "SLOW_AND_FAST", "CROWDING", "FAST", "STATISTICAL", "COUNTRY", "SUBINDUSTRY", "INDUSTRY") if n in pool]
            if pref_2x:
                pool = pref_2x + [n for n in pool if n not in pref_2x]
        return pool[self._dispatch_counter % len(pool)]

    def _build_stage1_discovery_batch(
        self,
        region: str,
        datasets_fields: Mapping[str, Sequence[str]],
        batch_size: int | None = None,
        *,
        forced_neut: str | None = None,
        forced_decay: int | None = None,
        forced_nan: str | None = None,
        forced_delay: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Build a 100% HOMOGENEOUS, dataset-isolated (<=2 datasets), lint-clean Stage-1 QUICK batch.
        Every item in the returned batch has IDENTICAL (region, universe, delay, neutralization,
        decay, nanHandling, maxTrade, simulationMode="QUICK").
        """
        lim = int(batch_size or self.batch_size)
        reg_u = str(region or "USA").upper()
        if not os.getenv("PYTEST_CURRENT_TEST") and forced_neut is None:
            _stage1_cap = max(3, min(10, int(os.getenv("BRAIN_STAGE1_BATCH_SIZE", "10") or "10")))
            lim = min(lim, _stage1_cap)
        if reg_u in ("GLB", "JPN", "ASI", "EUR") and forced_neut is None:
            _p356_tag = "P356_GLB_HEAVY_CAP_AND_RISK_NEUT"
            _heavy_cap = max(2, min(10, int(os.getenv("BRAIN_HEAVY_REGION_BATCH_SIZE", "6") or "6")))
            if reg_u == "GLB":
                _glb_cap = max(2, min(_heavy_cap, int(os.getenv("BRAIN_GLB_BATCH_SIZE", "4") or "4")))
                lim = min(lim, _glb_cap)
            else:
                lim = min(lim, _heavy_cap)
            _ = _p356_tag
        cfg = REGION_CONFIGS.get(reg_u, REGION_CONFIGS["USA"])
        fb_w = load_feedback_failure_weights()
        _hot_corr_fields = {str(x).lower() for x in (fb_w.get("hot_corr_fields") or [])}
        valid_ds = {}
        for ds, fields in (datasets_fields or {}).items():
            if str(ds or "").strip().lower().startswith("univ"):
                continue
            if self._is_dataset_quarantined(reg_u, ds):
                continue
            _base_fl = [
                f for f in fields
                if is_usable_numeric_field(f) and (reg_u, f.lower().replace("vec:", "")) not in self._quarantined_fields
            ]
            if not _base_fl:
                continue
            _cool_fl = [f for f in _base_fl if f.lower().replace("vec:", "") not in _hot_corr_fields]
            valid_ds[ds] = _cool_fl if _cool_fl else _base_fl
        valid_ds = {ds: fl for ds, fl in valid_ds.items() if fl}
        if not valid_ds:
            return []

        batch_neut = forced_neut or self._rotate_weighted_neuts(reg_u, cfg["neuts"], fb_w)
        batch_decay = int(forced_decay) if forced_decay is not None else (6, 4, 8, 2)[self._dispatch_counter % 4]

        batch: list[dict[str, Any]] = []
        tried_insert: list[tuple[str, str, str, str, str, str, str]] = []
        now_iso = datetime.now(timezone.utc).isoformat()
        used_pairs: set[tuple[str, str]] = set()

        with self._connect() as conn:
            ranked_ds = self._ucb_rank_datasets(conn, reg_u, list(valid_ds.keys()), valid_ds_fields=valid_ds)
            if not ranked_ds:
                return []

            primary_ds = ranked_ds[0]
            if (
                primary_ds in {"fundamental90", "fundamental110", "fundamental109", "analyst10", "model28", "model313"}
                and not os.getenv("PYTEST_CURRENT_TEST")
                and forced_neut is None
            ):
                lim = min(lim, 4)
            batch_nan = forced_nan or _default_nan_handling(primary_ds)
            _primary_cat = _infer_dataset_category(primary_ds)
            chosen_datasets = [primary_ds]
            for ds_cand in ranked_ds[1:]:
                if len(chosen_datasets) >= 3:
                    break
                if _default_nan_handling(ds_cand) == batch_nan and _dataset_priority_tier(ds_cand) <= 2 and _infer_dataset_category(ds_cand) != _primary_cat:
                    chosen_datasets.append(ds_cand)
            if len(chosen_datasets) < 3:
                for ds_cand in ranked_ds[1:]:
                    if len(chosen_datasets) >= 3:
                        break
                    if ds_cand not in chosen_datasets and _default_nan_handling(ds_cand) == batch_nan and _dataset_priority_tier(ds_cand) <= 2:
                        chosen_datasets.append(ds_cand)

            _d0_ready = is_usa_d0_priority_window()
            _d0_deficit = _usa_d0_deficit_active()
            if forced_delay is not None:
                batch_delay = int(forced_delay)
            elif reg_u == "USA" and (_primary_cat in ("pv", "fundamental", "option") or _d0_ready):
                _has_d0_ds = any(_infer_dataset_category(d) in ("pv", "fundamental", "option") for d in ranked_ds)
                if _has_d0_ds and _d0_ready and _d0_deficit:
                    batch_delay = 0 if (self._dispatch_counter % 4 != 3) else 1
                else:
                    d0_mod = 2 if _d0_ready else 4
                    batch_delay = 0 if (self._dispatch_counter % d0_mod == 0 and _has_d0_ds) else 1
            else:
                batch_delay = 1
            if batch_delay == 0:
                if reg_u == "USA" and forced_decay is None:
                    batch_decay = (0, 2, 3, 4)[self._dispatch_counter % 4]
                chosen_datasets = [
                    ds_c for ds_c in chosen_datasets
                    if _infer_dataset_category(ds_c) in ("pv", "fundamental", "option")
                ] or [ds_c for ds_c in ranked_ds if _infer_dataset_category(ds_c) in ("pv", "fundamental", "option")][:3] or [primary_ds]
            batch_sett = _sanitize_settings(
                reg_u,
                neut=batch_neut,
                decay=batch_decay,
                quick_mode=True,
                delay=batch_delay,
                dataset_id=primary_ds,
                nan_handling=batch_nan,
            )

            archs = list(POWER_POOL_ORTHO_ARCHETYPES) + list(SINGLE_FIELD_ARCHETYPES)
            random.shuffle(archs)
            if reg_u in ("GBR", "EUR", "IND", "ASI", "GLB", "USA") and (self._dispatch_counter % 2 == 0):
                _pp_ids = {p_id for p_id, _ in POWER_POOL_ORTHO_ARCHETYPES}
                archs.sort(key=lambda item: (0 if str(item[0]) in _pp_ids else 1))
            elif float(fb_w.get("corr_pressure", 0.0)) >= 0.25:
                _ortho_ids = {
                    "A22_vneut_trunc_hump",
                    "A21_target_tvr_orthog",
                    "A11_ret_orthog_reg",
                    "A17_hump_double_neut",
                    "A19_quantile_gauss_hump",
                    "A16_trade_when_vol_gate",
                }
                archs.sort(key=lambda item: (0 if str(item[0]) in _ortho_ids else 1))
            _compact_ids = {
                "A01_grp_rank_lvl",
                "A02_ind_zscore",
                "A03_long_ts_rank",
                "A07_ts_skewness",
                "A08_signed_pow",
                "A13_liq_bucket_neut",
                "A15_quantile_gauss_decay",
                "A19_quantile_gauss_hump",
                "A22_vneut_trunc_hump",
            }
            if reg_u == "ASI" and (self._dispatch_counter % 3 != 0):
                archs.sort(key=lambda item: (0 if str(item[0]) in _compact_ids else 1))
            if reg_u == "USA" and batch_delay == 0 and len(batch) < lim:
                d0_cands: list[tuple[str, str, str]] = []
                d0_fields = [
                    wrap_field_safe(rf, vec_op="vec_avg", backfill=60)
                    for ds_d0 in chosen_datasets
                    if _infer_dataset_category(ds_d0) == "fundamental"
                    for rf in (valid_ds.get(ds_d0) or [])[:6]
                ]
                _pv_ds = next((ds_c for ds_c in chosen_datasets if _infer_dataset_category(ds_c) == "pv"), "pv1")
                _fund_ds = next((ds_c for ds_c in chosen_datasets if _infer_dataset_category(ds_c) == "fundamental"), "fundamental6")
                _pv_cands = [(tid, tmpl, _pv_ds) for tid, tmpl in USA_D0_PV_TEMPLATES]
                _fund_cands: list[tuple[str, str, str]] = []
                for tid, tmpl in USA_D0_FUND_TEMPLATES:
                    if "{x}" in tmpl:
                        for fx in d0_fields[:4]:
                            _fund_cands.append((tid, tmpl.format(x=fx), _fund_ds))
                    else:
                        _fund_cands.append((tid, tmpl, _fund_ds))
                for _idx in range(max(len(_pv_cands), len(_fund_cands))):
                    if _idx < len(_pv_cands):
                        d0_cands.append(_pv_cands[_idx])
                    if _idx < len(_fund_cands):
                        d0_cands.append(_fund_cands[_idx])
                for d0_arch, d0_expr, d0_ds in d0_cands:
                    if len(batch) >= lim:
                        break
                    d0_sh = _canonical_hash(
                        reg_u,
                        batch_sett["universe"],
                        0,
                        batch_sett["neutralization"],
                        batch_sett["decay"],
                        d0_expr,
                        "QUICK",
                        batch_sett["nanHandling"],
                    )
                    if d0_sh in self._tried_hashes or not _lint_ok(d0_expr, batch_sett) or not self._passes_diversity_guard(reg_u, d0_expr):
                        continue
                    if hasattr(self, "_corr_immune") and self._corr_immune.should_block_candidate(reg_u, d0_expr, is_rescue=False, neutralization=batch_sett["neutralization"])[0]:
                        continue
                    self._tried_hashes.add(d0_sh)
                    tried_insert.append((d0_sh, reg_u, d0_ds, d0_arch, "STAGE1", d0_expr, now_iso))
                    batch.append(
                        {
                            "expression": d0_expr,
                            "settings": dict(batch_sett),
                            "stage": "STAGE1",
                            "dataset_id": d0_ds,
                            "archetype": d0_arch,
                            "_primary_field": "",
                            "_afv2_queue_type": "STAGE1_DISCOVERY",
                            "_afv2_sim_hash": d0_sh,
                            "_afv2_managed": True,
                        }
                    )
            if batch_delay == 1 and len(batch) < lim:
                kb_seeds = load_kb_runtime_seeds(limit=80)
                if kb_seeds:
                    _reg_all_fields = {
                        str(f).lower().replace("vec:", "").strip()
                        for fl in valid_ds.values()
                        for f in (fl or ())
                    } | {
                        "close", "open", "high", "low", "volume", "vwap", "returns",
                        "cap", "adv20", "sharesout", "sector", "industry",
                        "subindustry", "market", "country", "exchange", "currency",
                    }
                    kb_pick = list(kb_seeds)
                    random.shuffle(kb_pick)
                    kb_added = 0
                    for kb_item in kb_pick[:24]:
                        if len(batch) >= lim or kb_added >= 1:
                            break
                        _kb_reg = str(kb_item.get("region") or "").strip().upper()
                        if _kb_reg and _kb_reg != reg_u:
                            continue
                        raw_kbe = str(kb_item.get("expression") or "").strip()
                        if not raw_kbe:
                            continue
                        kbe = (
                            raw_kbe
                            if ("vector_neut(" in raw_kbe.lower() or "ts_regression(" in raw_kbe.lower() or len(_FUNC_RE.findall(raw_kbe)) > 10)
                            else f"hump(group_neutralize(vector_neut(winsorize(rank({raw_kbe}), std=3.5), rank(returns)), subindustry), hump=0.002)"
                        )
                        if reg_u == "CHN":
                            kbe = _wrap_chn_limit_guard(kbe, reg_u)
                        from worldquant_brain.corr_immune import extract_data_fields as _af_extract_fields
                        _kbe_fields = {f.lower() for f in _af_extract_fields(kbe)}
                        if not _kbe_fields or any((reg_u, kf) in self._quarantined_fields or ("ALL", kf) in self._quarantined_fields for kf in _kbe_fields):
                            continue
                        if any(kf not in _reg_all_fields for kf in _kbe_fields):
                            continue
                        kbe_sh = _canonical_hash(
                            reg_u,
                            batch_sett["universe"],
                            int(batch_sett.get("delay", batch_delay)),
                            batch_sett["neutralization"],
                            batch_sett["decay"],
                            kbe,
                            "QUICK",
                            batch_sett["nanHandling"],
                        )
                        if kbe_sh in self._tried_hashes or not _lint_ok(kbe, batch_sett) or not self._passes_diversity_guard(reg_u, kbe):
                            continue
                        if hasattr(self, "_corr_immune") and self._corr_immune.should_block_candidate(reg_u, kbe, is_rescue=False, neutralization=batch_sett["neutralization"])[0]:
                            continue
                        self._tried_hashes.add(kbe_sh)
                        tried_insert.append((kbe_sh, reg_u, primary_ds, "KB_RUNTIME_SEED", "STAGE1", kbe, now_iso))
                        _kb_base_skip = {
                            "close", "open", "high", "low", "volume", "vwap", "returns",
                            "cap", "adv20", "sharesout", "sector", "industry",
                            "subindustry", "market", "country", "exchange", "currency",
                        }
                        _kb_nonbase = sorted(kf for kf in _kbe_fields if kf not in _kb_base_skip)
                        batch.append(
                            {
                                "expression": kbe,
                                "settings": dict(batch_sett),
                                "stage": "STAGE1",
                                "dataset_id": primary_ds,
                                "archetype": "KB_RUNTIME_SEED",
                                "_primary_field": (_kb_nonbase[0] if _kb_nonbase else ""),
                                "_afv2_queue_type": "STAGE1_DISCOVERY",
                                "_afv2_sim_hash": kbe_sh,
                                "_afv2_managed": True,
                            }
                        )
                        kb_added += 1
            if len(chosen_datasets) >= 2 or valid_ds:
                _pair_combos: list[tuple[str, str]] = []
                if len(chosen_datasets) >= 3:
                    _pair_combos = [
                        (chosen_datasets[0], chosen_datasets[1]),
                        (chosen_datasets[0], chosen_datasets[2]),
                        (chosen_datasets[1], chosen_datasets[2]),
                    ]
                elif len(chosen_datasets) >= 2:
                    _pair_combos = [(chosen_datasets[0], chosen_datasets[1])]
                else:
                    _pair_combos = [(chosen_datasets[0], "pv1")]
                pw_target = min(lim - 1, max(6, int(round(lim * 0.7)))) if lim >= 4 else lim
                pw_added = 0
                for combo_idx, (ds_a, ds_b) in enumerate(_pair_combos):
                    if pw_added >= pw_target or len(batch) >= lim:
                        break
                    _pair_key = _combine_dataset_pair(ds_a, ds_b)
                    _pair_arm = conn.execute(
                        "SELECT SUM(pulls), SUM(hits) FROM afv2_bandit_arms WHERE region = ? AND dataset_id = ?",
                        (reg_u, _pair_key),
                    ).fetchone()
                    if _pair_arm and int(_pair_arm[0] or 0) >= 12 and int(_pair_arm[1] or 0) == 0:
                        if ds_b != "pv1":
                            ds_b = "pv1"
                        else:
                            continue
                    f_a_list = list(valid_ds.get(ds_a) or [])
                    f_b_raw = valid_ds.get(ds_b) or (["close", "vwap", "volume", "returns", "cap"] if ds_b == "pv1" else [])
                    f_b_list = list(f_b_raw)
                    random.shuffle(f_a_list)
                    random.shuffle(f_b_list)
                    per_combo_cap = min(max(2, (pw_target - pw_added)), len(f_a_list), len(f_b_list))
                    for p_idx in range(per_combo_cap):
                        if pw_added >= pw_target or len(batch) >= lim:
                            break
                        fa = f_a_list[p_idx]
                        fb = f_b_list[p_idx]
                        if fa == fb:
                            continue
                        p_grp = "country" if (reg_u in ("EUR", "ASI", "GLB") and (p_idx + combo_idx) % 2 == 0) else "industry"
                        _g_slot = (p_idx + combo_idx + self._dispatch_counter) % 4
                        _g_var = p_idx + combo_idx * 7 + self._dispatch_counter * 11
                        if _g_slot in (0, 2):
                            p_expr, _, p_arch = synthesize_power_pool_pairwise(fa, fb, region=reg_u, grp=p_grp, variant=_g_var)
                        elif _g_slot == 1:
                            p_expr, _, p_arch = synthesize_regular_grammar(fa, fb, region=reg_u, variant=_g_var)
                        else:
                            p_expr, _ = build_pairwise_synergy_expr(fa, fb, grp=p_grp, variant=p_idx + combo_idx * 3 + self._dispatch_counter)
                            p_arch = "S1_CROSS_DS"
                        if reg_u == "CHN":
                            p_expr = _wrap_chn_limit_guard(p_expr, reg_u)
                        p_sh = _canonical_hash(
                            reg_u,
                            batch_sett["universe"],
                            int(batch_sett.get("delay", batch_delay)),
                            batch_sett["neutralization"],
                            batch_sett["decay"],
                            p_expr,
                            "QUICK",
                            batch_sett["nanHandling"],
                        )
                        if p_sh in self._tried_hashes or not _lint_ok(p_expr, batch_sett) or not self._passes_diversity_guard(reg_u, p_expr):
                            continue
                        if hasattr(self, "_corr_immune") and self._corr_immune.should_block_candidate(reg_u, p_expr, is_rescue=False)[0]:
                            continue
                        self._tried_hashes.add(p_sh)
                        ds_pair_tag = _combine_dataset_pair(ds_a, ds_b)
                        tried_insert.append((p_sh, reg_u, ds_pair_tag, "S1_CROSS_DS", "STAGE1", p_expr, now_iso))
                        batch.append(
                            {
                                "expression": p_expr,
                                "settings": dict(batch_sett),
                                "stage": "STAGE1",
                                "dataset_id": ds_pair_tag,
                                "archetype": "S1_CROSS_DS",
                                "probe": p_arch,
                                "_primary_field": fa,
                                "_afv2_queue_type": "STAGE1_DISCOVERY",
                                "_afv2_sim_hash": p_sh,
                                "_afv2_managed": True,
                            }
                        )
                        pw_added += 1
            if batch_delay == 1 and forced_neut is None and len(batch) < lim:
                nonpv_cands: list[tuple[str, str]] = []
                for ds_npv in chosen_datasets:
                    if _infer_dataset_category(ds_npv) != "pv":
                        for rf in (valid_ds.get(ds_npv) or []):
                            nonpv_cands.append((ds_npv, rf))
                if not nonpv_cands:
                    for ds_npv in ranked_ds:
                        if _infer_dataset_category(ds_npv) != "pv":
                            for rf in (valid_ds.get(ds_npv) or [])[:8]:
                                nonpv_cands.append((ds_npv, rf))
                            if len(nonpv_cands) >= 12:
                                break
                if nonpv_cands:
                    random.shuffle(nonpv_cands)
                    hyb_cap = 1 if pw_added >= 7 else min(2, max(1, lim // 3))
                    hyb_added = 0
                    for h_idx, (h_ds, h_field) in enumerate(nonpv_cands):
                        if len(batch) >= lim or hyb_added >= hyb_cap:
                            break
                        h_grp = "country" if (reg_u in ("EUR", "GLB") and h_idx % 2 == 1) else "sector"
                        h_win = (63, 126, 252)[(h_idx + self._dispatch_counter) % 3]
                        _safe_pv_idx = 1 + ((h_idx + self._dispatch_counter) % max(1, len(HYBRID_PV_ANCHORS) - 1))
                        h_expr, _ = build_hybrid_pv_nonpv_expr(
                            h_field,
                            pv_idx=_safe_pv_idx,
                            grp=h_grp,
                            win=h_win,
                            target_tvr=0.14,
                        )
                        if reg_u == "CHN":
                            h_expr = _wrap_chn_limit_guard(h_expr, reg_u)
                        h_sh = _canonical_hash(
                            reg_u,
                            batch_sett["universe"],
                            int(batch_sett.get("delay", batch_delay)),
                            batch_sett["neutralization"],
                            batch_sett["decay"],
                            h_expr,
                            "QUICK",
                            batch_sett["nanHandling"],
                        )
                        if h_sh in self._tried_hashes or not _lint_ok(h_expr, batch_sett) or not self._passes_diversity_guard(reg_u, h_expr):
                            continue
                        if hasattr(self, "_corr_immune") and self._corr_immune.should_block_candidate(reg_u, h_expr, is_rescue=False)[0]:
                            continue
                        self._tried_hashes.add(h_sh)
                        tried_insert.append((h_sh, reg_u, h_ds, "S1_HYBRID_065_035", "STAGE1", h_expr, now_iso))
                        batch.append(
                            {
                                "expression": h_expr,
                                "settings": dict(batch_sett),
                                "stage": "STAGE1",
                                "dataset_id": h_ds,
                                "archetype": "S1_HYBRID_065_035",
                                "_primary_field": h_field,
                                "_afv2_queue_type": "STAGE1_DISCOVERY",
                                "_afv2_sim_hash": h_sh,
                                "_afv2_managed": True,
                            }
                        )
                        hyb_added += 1
            if batch_delay == 1 and len(batch) < lim:
                try:
                    from worldquant_brain.gp_alpha_synthesizer import synthesize_gp_candidates as _p352_synth_gp
                    _gp_target = max(1, min(3, lim - len(batch)))
                    _gp_cands = _p352_synth_gp(
                        conn,
                        region=reg_u,
                        datasets_fields=valid_ds,
                        count=_gp_target * 2,
                        max_ops=8,
                    )
                    _gp_added = 0
                    for _gp_expr, _gp_ds, _gp_tag in _gp_cands:
                        if len(batch) >= lim or _gp_added >= _gp_target:
                            break
                        if reg_u == "CHN":
                            _gp_expr = _wrap_chn_limit_guard(_gp_expr, reg_u)
                        _gp_sh = _canonical_hash(
                            reg_u,
                            batch_sett["universe"],
                            int(batch_sett.get("delay", batch_delay)),
                            batch_sett["neutralization"],
                            batch_sett["decay"],
                            _gp_expr,
                            "QUICK",
                            batch_sett["nanHandling"],
                        )
                        if _gp_sh in self._tried_hashes or not _lint_ok(_gp_expr, batch_sett) or not self._passes_diversity_guard(reg_u, _gp_expr):
                            continue
                        if hasattr(self, "_corr_immune") and self._corr_immune.should_block_candidate(reg_u, _gp_expr, is_rescue=False, neutralization=batch_sett["neutralization"])[0]:
                            continue
                        self._tried_hashes.add(_gp_sh)
                        tried_insert.append((_gp_sh, reg_u, _gp_ds, _gp_tag, "STAGE1", _gp_expr, now_iso))
                        batch.append(
                            {
                                "expression": _gp_expr,
                                "settings": dict(batch_sett),
                                "stage": "STAGE1",
                                "dataset_id": _gp_ds,
                                "archetype": _gp_tag,
                                "_primary_field": "",
                                "_afv2_queue_type": "STAGE1_DISCOVERY",
                                "_afv2_sim_hash": _gp_sh,
                                "_afv2_managed": True,
                            }
                        )
                        _gp_added += 1
                except Exception as _silent_exc:
                    _logger.debug("Suppressed %s at alpha_factory_v2.py:2254: %s", type(_silent_exc).__name__, _silent_exc)
            arch_batch_counts: dict[str, int] = defaultdict(int)
            max_per_arch = max(2, min(3, lim // 3))
            if batch_delay == 1 and len(batch) < lim:
                for ds_sc in chosen_datasets:
                    if len(batch) >= lim:
                        break
                    sc_key = str(ds_sc or "").strip().lower()
                    sc_list = SCARCE_DATASET_TEMPLATES.get(sc_key) or ()
                    sc_valid_set = {str(f).lower().replace("vec:", "").strip() for f in (valid_ds.get(ds_sc) or ())}
                    sc_added = 0
                    for sc_arch, sc_expr_raw in sc_list:
                        if len(batch) >= lim or sc_added >= 2:
                            break
                        sc_expr = _wrap_chn_limit_guard(sc_expr_raw, reg_u) if reg_u == "CHN" else sc_expr_raw
                        from worldquant_brain.corr_immune import extract_data_fields as _sc_ext
                        sc_flds = {f.lower() for f in _sc_ext(sc_expr)}
                        sc_nonbase = sc_flds - {"close", "open", "high", "low", "volume", "vwap", "returns", "cap", "adv20", "sharesout", "sector", "industry", "subindustry", "market", "country", "exchange", "currency"}
                        if sc_valid_set and sc_nonbase and any(sf not in sc_valid_set for sf in sc_nonbase):
                            continue
                        sc_sh = _canonical_hash(
                            reg_u,
                            batch_sett["universe"],
                            int(batch_sett.get("delay", batch_delay)),
                            batch_sett["neutralization"],
                            batch_sett["decay"],
                            sc_expr,
                            "QUICK",
                            batch_sett["nanHandling"],
                        )
                        if sc_sh in self._tried_hashes or not _lint_ok(sc_expr, batch_sett) or not self._passes_diversity_guard(reg_u, sc_expr):
                            continue
                        if hasattr(self, "_corr_immune") and self._corr_immune.should_block_candidate(reg_u, sc_expr, is_rescue=False, neutralization=batch_sett["neutralization"])[0]:
                            continue
                        self._tried_hashes.add(sc_sh)
                        tried_insert.append((sc_sh, reg_u, ds_sc, sc_arch, "STAGE1", sc_expr, now_iso))
                        batch.append(
                            {
                                "expression": sc_expr,
                                "settings": dict(batch_sett),
                                "stage": "STAGE1",
                                "dataset_id": ds_sc,
                                "archetype": sc_arch,
                                "_primary_field": (sorted(sc_nonbase)[0] if sc_nonbase else ""),
                                "_afv2_queue_type": "STAGE1_DISCOVERY",
                                "_afv2_sim_hash": sc_sh,
                                "_afv2_managed": True,
                            }
                        )
                        sc_added += 1
            for ds_id in chosen_datasets:
                if len(batch) >= lim:
                    break
                fields = list(valid_ds.get(ds_id) or [])
                matrix_f = [f for f in fields if not str(f).lower().startswith("vec:")]
                vec_f = [f for f in fields if str(f).lower().startswith("vec:")]
                random.shuffle(matrix_f)
                random.shuffle(vec_f)
                fields = matrix_f + vec_f
                for f_idx, raw_f in enumerate(fields):
                    if len(batch) >= lim:
                        break
                    _sf_grp = "country" if (reg_u in ("EUR", "ASI", "GLB") and (f_idx % 3 == 0)) else "industry"
                    _gram_cands = [
                        synthesize_power_pool_single(raw_f, region=reg_u, grp=_sf_grp, variant=f_idx + self._dispatch_counter * 5),
                        synthesize_regular_grammar(raw_f, region=reg_u, variant=f_idx * 13 + self._dispatch_counter * 7),
                    ]
                    for g_expr, _, g_arch in _gram_cands:
                        if len(batch) >= lim:
                            break
                        if arch_batch_counts[g_arch] >= max_per_arch or (raw_f, g_arch) in used_pairs:
                            continue
                        if reg_u == "CHN":
                            g_expr = _wrap_chn_limit_guard(g_expr, reg_u)
                        g_sh = _canonical_hash(
                            reg_u,
                            batch_sett["universe"],
                            int(batch_sett.get("delay", batch_delay)),
                            batch_sett["neutralization"],
                            batch_sett["decay"],
                            g_expr,
                            "QUICK",
                            batch_sett["nanHandling"],
                        )
                        if g_sh in self._tried_hashes or not _lint_ok(g_expr, batch_sett) or not self._passes_diversity_guard(reg_u, g_expr):
                            continue
                        if hasattr(self, "_corr_immune") and self._corr_immune.should_block_candidate(reg_u, g_expr, is_rescue=False, neutralization=batch_sett["neutralization"])[0]:
                            continue
                        self._tried_hashes.add(g_sh)
                        used_pairs.add((raw_f, g_arch))
                        arch_batch_counts[g_arch] += 1
                        tried_insert.append((g_sh, reg_u, ds_id, g_arch, "STAGE1", g_expr, now_iso))
                        batch.append(
                            {
                                "expression": g_expr,
                                "settings": dict(batch_sett),
                                "stage": "STAGE1",
                                "dataset_id": ds_id,
                                "archetype": g_arch,
                                "_primary_field": raw_f,
                                "_afv2_queue_type": "STAGE1_DISCOVERY",
                                "_afv2_sim_hash": g_sh,
                                "_afv2_managed": True,
                            }
                        )
                    for arch_id, arch_fn in archs:
                        if len(batch) >= lim:
                            break
                        if arch_batch_counts[arch_id] >= max_per_arch:
                            continue
                        if (raw_f, arch_id) in used_pairs:
                            continue
                        grp = "country" if (reg_u in ("EUR", "ASI", "GLB") and (f_idx % 3 == 0)) else ("subindustry" if (f_idx % 2 == 0) else "industry")
                        win = random.choice((20, 40, 63) if float(fb_w.get("robust_pressure", 0.0)) >= 0.20 else (20, 40, 63, 120))
                        vec_op = random.choice(("vec_avg", "vec_sum", "vec_avg", "vec_stddev"))
                        wrapped_f = wrap_field_safe(raw_f, vec_op=vec_op, backfill=60)
                        expr, _sugg_dec = arch_fn(wrapped_f, grp, win, reg_u)
                        if reg_u == "CHN":
                            expr = _wrap_chn_limit_guard(expr, reg_u)
                        sh = _canonical_hash(
                            reg_u,
                            batch_sett["universe"],
                            int(batch_sett.get("delay", batch_delay)),
                            batch_sett["neutralization"],
                            batch_sett["decay"],
                            expr,
                            "QUICK",
                            batch_sett["nanHandling"],
                        )
                        if sh in self._tried_hashes:
                            continue
                        if not _lint_ok(expr, batch_sett):
                            self.metrics["lint_rejected"] += 1
                            continue
                        if not self._passes_diversity_guard(reg_u, expr):
                            continue
                        if hasattr(self, "_corr_immune") and self._corr_immune.should_block_candidate(reg_u, expr, is_rescue=False, neutralization=batch_sett["neutralization"])[0]:
                            continue
                        self._tried_hashes.add(sh)
                        used_pairs.add((raw_f, arch_id))
                        arch_batch_counts[arch_id] += 1
                        tried_insert.append((sh, reg_u, ds_id, arch_id, "STAGE1", expr, now_iso))
                        batch.append(
                            {
                                "expression": expr,
                                "settings": dict(batch_sett),
                                "stage": "STAGE1",
                                "dataset_id": ds_id,
                                "archetype": arch_id,
                                "_primary_field": raw_f,
                                "_afv2_queue_type": "STAGE1_DISCOVERY",
                                "_afv2_sim_hash": sh,
                                "_afv2_managed": True,
                            }
                        )
                        break

            if len(batch) < lim:
                _overflow_ds = [
                    ds_c for ds_c in ranked_ds
                    if ds_c not in chosen_datasets
                    and _default_nan_handling(ds_c) == batch_nan
                    and (batch_delay != 0 or _infer_dataset_category(ds_c) in ("pv", "fundamental", "option"))
                ]
                _ov_max_arch = max(3, lim // 2)
                for ds_id in _overflow_ds:
                    if len(batch) >= lim:
                        break
                    fields = list(valid_ds.get(ds_id) or [])
                    random.shuffle(fields)
                    for f_idx, raw_f in enumerate(fields):
                        if len(batch) >= lim:
                            break
                        for arch_id, arch_fn in archs:
                            if len(batch) >= lim:
                                break
                            if arch_batch_counts[arch_id] >= _ov_max_arch:
                                continue
                            if (raw_f, arch_id) in used_pairs:
                                continue
                            grp = "country" if (reg_u in ("EUR", "ASI", "GLB") and (f_idx % 3 == 0)) else ("subindustry" if (f_idx % 2 == 0) else "industry")
                            win = random.choice((20, 40, 63) if float(fb_w.get("robust_pressure", 0.0)) >= 0.20 else (20, 40, 63, 120))
                            vec_op = random.choice(("vec_avg", "vec_sum", "vec_avg", "vec_stddev"))
                            wrapped_f = wrap_field_safe(raw_f, vec_op=vec_op, backfill=60)
                            expr, _sugg_dec = arch_fn(wrapped_f, grp, win, reg_u)
                            if reg_u == "CHN":
                                expr = _wrap_chn_limit_guard(expr, reg_u)
                            sh = _canonical_hash(
                                reg_u,
                                batch_sett["universe"],
                                int(batch_sett.get("delay", batch_delay)),
                                batch_sett["neutralization"],
                                batch_sett["decay"],
                                expr,
                                "QUICK",
                                batch_sett["nanHandling"],
                            )
                            if sh in self._tried_hashes:
                                continue
                            if not _lint_ok(expr, batch_sett):
                                self.metrics["lint_rejected"] += 1
                                continue
                            if not self._passes_diversity_guard(reg_u, expr):
                                continue
                            if hasattr(self, "_corr_immune") and self._corr_immune.should_block_candidate(reg_u, expr, is_rescue=False, neutralization=batch_sett["neutralization"])[0]:
                                continue
                            self._tried_hashes.add(sh)
                            used_pairs.add((raw_f, arch_id))
                            arch_batch_counts[arch_id] += 1
                            tried_insert.append((sh, reg_u, ds_id, arch_id, "STAGE1", expr, now_iso))
                            batch.append(
                                {
                                    "expression": expr,
                                    "settings": dict(batch_sett),
                                    "stage": "STAGE1",
                                    "dataset_id": ds_id,
                                    "archetype": arch_id,
                                    "_primary_field": raw_f,
                                    "_afv2_queue_type": "STAGE1_DISCOVERY",
                                    "_afv2_sim_hash": sh,
                                    "_afv2_managed": True,
                                }
                            )
                            break

            if tried_insert:
                conn.executemany(
                    "INSERT OR IGNORE INTO afv2_tried (sim_hash, region, dataset_id, archetype, stage, expression, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    tried_insert,
                )
                conn.commit()
        return batch

    def _top_up_quick_batch(
        self,
        batch: list[dict[str, Any]],
        region_datasets_fields: Mapping[str, Mapping[str, Sequence[str]]],
        lim: int,
    ) -> list[dict[str, Any]]:
        """Auto-top-up any partial QUICK batch to 10/10 with 100% IDENTICAL settings."""
        if not batch or len(batch) >= lim:
            return batch
        s0 = batch[0].get("settings") or {}
        if str(s0.get("simulationMode") or "").upper() != "QUICK":
            return batch
        anchor_sig = _settings_homogeneity_sig(s0)
        reg = anchor_sig[0]
        ds_map = region_datasets_fields.get(reg)
        if not ds_map:
            return batch
        need = lim - len(batch)
        existing_exprs = {str(x.get("expression") or "").strip() for x in batch if isinstance(x, Mapping)}
        extra = self._build_stage1_discovery_batch(
            reg,
            ds_map,
            batch_size=min(10, need * 2),
            forced_neut=anchor_sig[3],
            forced_decay=anchor_sig[4],
            forced_nan=anchor_sig[5],
            forced_delay=anchor_sig[2],
        )
        for it in extra:
            if len(batch) >= lim:
                break
            expr_s = str(it.get("expression") or "").strip()
            if not expr_s or expr_s in existing_exprs:
                continue
            if _settings_homogeneity_sig(it.get("settings") or {}) == anchor_sig:
                batch.append(it)
                existing_exprs.add(expr_s)
        return batch

    def _top_up_full_batch(
        self,
        full_b: list[dict[str, Any]],
        region_datasets_fields: Mapping[str, Mapping[str, Sequence[str]]],
        lim: int,
    ) -> list[dict[str, Any]]:
        """P246_FULL10_PACKING: Pad partial FULL Multi-Sim batches up to 10/10 with 100% homogeneous compact Power Pool candidates."""
        if not full_b or len(full_b) >= lim:
            return full_b
        ref_sett = dict(full_b[0].get("settings") or {})
        reg_u = str(ref_sett.get("region") or "USA").upper()
        ds_fields = region_datasets_fields.get(reg_u) or {}
        if not ds_fields:
            return full_b
        need = lim - len(full_b)
        padded = list(full_b)
        existing_exprs = {str(x.get("expression") or "").strip() for x in padded}
        try:
            ref_u = str(ref_sett.get("universe") or "").upper()
            ref_d = int(ref_sett.get("delay", 1) if ref_sett.get("delay") is not None else 1)
            ref_n = str(ref_sett.get("neutralization") or "").upper()
            ref_dec = int(ref_sett.get("decay", 4) or 4)
            ref_nan = str(ref_sett.get("nanHandling") or "ON").upper()
            pop_ids: list[int] = []
            with self._connect() as conn:
                q_rows = conn.execute(
                    "SELECT id, queue_type, dataset_id, archetype, expression, settings_json, source_alpha_id, sim_hash "
                    "FROM afv2_queue WHERE status='PENDING' AND queue_type IN ('STAGE2_EXPLOIT','PAIRWISE') "
                    "AND region=? AND delay=? ORDER BY priority DESC, id ASC LIMIT 24",
                    (reg_u, ref_d),
                ).fetchall()
                for qr in q_rows:
                    if len(padded) >= lim:
                        break
                    q_expr = str(qr["expression"] or "").strip()
                    if not q_expr or q_expr in existing_exprs:
                        continue
                    try:
                        q_sett = json.loads(str(qr["settings_json"] or "{}"))
                    except Exception:
                        q_sett = {}
                    if (
                        str(q_sett.get("universe") or "").upper() != ref_u
                        or str(q_sett.get("neutralization") or "").upper() != ref_n
                        or int(q_sett.get("decay", 4) or 4) != ref_dec
                        or str(q_sett.get("nanHandling") or "ON").upper() != ref_nan
                    ):
                        continue
                    c_copy = {
                        "expression": q_expr,
                        "settings": dict(ref_sett),
                        "stage": "STAGE2_FULL_PROMOTE",
                        "dataset_id": str(qr["dataset_id"] or ""),
                        "archetype": str(qr["archetype"] or ""),
                        "source_alpha_id": str(qr["source_alpha_id"] or ""),
                        "_afv2_queue_id": int(qr["id"]),
                        "_afv2_queue_type": str(qr["queue_type"]),
                        "_afv2_sim_hash": str(qr["sim_hash"] or ""),
                        "_afv2_managed": True,
                    }
                    padded.append(c_copy)
                    existing_exprs.add(q_expr)
                    pop_ids.append(int(qr["id"]))
                if pop_ids:
                    conn.execute(
                        "UPDATE afv2_queue SET status='DISPATCHED' WHERE id IN (" + ",".join("?" for _ in pop_ids) + ")",
                        tuple(pop_ids),
                    )
                    conn.commit()
        except Exception as _silent_exc:
            _logger.debug("Suppressed %s at alpha_factory_v2.py:2591: %s", type(_silent_exc).__name__, _silent_exc)
        if len(padded) >= lim:
            return padded
        need = lim - len(padded)
        pad_quick = self._build_stage1_discovery_batch(
            reg_u,
            ds_fields,
            batch_size=need * 2,
            forced_neut=str(ref_sett.get("neutralization") or "SUBINDUSTRY"),
            forced_decay=int(ref_sett.get("decay", 4) or 4),
            forced_nan=str(ref_sett.get("nanHandling") or "ON"),
            forced_delay=int(ref_sett.get("delay", 1) if ref_sett.get("delay") is not None else 1),
        )
        for cand in pad_quick:
            if len(padded) >= lim:
                break
            c_expr = str(cand.get("expression") or "").strip()
            if not c_expr or c_expr in existing_exprs:
                continue
            ok_scr, _, _ = _P246Screener.check_expression(c_expr, require_power_pool=False)
            if not ok_scr:
                continue
            c_copy = dict(cand)
            c_sett = dict(ref_sett)
            c_sett["simulationMode"] = "FULL"
            c_sett["testPeriod"] = "P0Y0M"
            c_sett.pop("test_period", None)
            c_copy["settings"] = c_sett
            c_copy["stage"] = "STAGE2_FULL_PROMOTE"
            padded.append(c_copy)
            existing_exprs.add(c_expr)
        return padded

    def has_pending_full_promote(self) -> bool:
        active_regs = tuple(get_active_regions())
        if not active_regs:
            return False
        placeholders = ",".join("?" for _ in active_regs)
        try:
            with self._connect() as conn:
                row = conn.execute(
                    f"SELECT 1 FROM afv2_queue WHERE status = 'PENDING' AND queue_type = 'FULL_PROMOTE' AND priority >= 100.0 AND UPPER(region) IN ({placeholders}) LIMIT 1",
                    active_regs,
                ).fetchone()
                return row is not None
        except Exception:
            return False

    def next_batch(
        self,
        region_datasets_fields: Mapping[str, Mapping[str, Sequence[str]]],
        *,
        batch_size: int | None = None,
        flush_partial_full: bool = False,
        allow_full: bool = True,
    ) -> list[dict[str, Any]]:
        """
        Emit a 100% homogeneous Multi-Sim batch:
          0. Daily Fast-Start Seed Check (1x per EST day -> Blue-Ocean + Reserve FULL batches)
          1. Coalesced homogeneous FULL batch (`FULL_PROMOTE` + `HEALER`)
          2. High-yield PAIRWISE + STAGE2_EXPLOIT slots (topped up to 10/10 with exact same settings)
          3. Blue-Ocean weighted Stage-1 Multi-Region Discovery (<=2 datasets/batch, 100% homogeneous)
        """
        lim = int(batch_size or self.batch_size)
        if not os.getenv("PYTEST_CURRENT_TEST"):
            lim = min(lim, max(4, min(10, int(os.getenv("BRAIN_MULTI_SIM_SAFE_BATCH_SIZE", "10") or 10))))
        full_lim = min(lim, max(4, min(10, int(os.getenv("BRAIN_FULL_SIM_SAFE_BATCH_SIZE", "6") or 6))))
        self._dispatch_counter += 1
        self._full_flush_counter += 1

        self.seed_daily_fast_start()

        full_min = 1
        _has_stage1_winner = bool(allow_full) and self.has_pending_full_promote()
        _force_stage1_turn = (not allow_full) or ((not flush_partial_full) and (not _has_stage1_winner) and (self._dispatch_counter % 4 == 0))
        _full_q_types = ("FULL_PROMOTE",) if ((not flush_partial_full) and (self._dispatch_counter % 4 == 0) and _has_stage1_winner) else ("FULL_PROMOTE", "HEALER")
        full_b = (
            []
            if _force_stage1_turn
            else self._pop_homogeneous_queue_batch(_full_q_types, batch_size=full_lim, min_bucket_size=full_min)
        )
        if full_b:
            full_b = self._top_up_full_batch(full_b, region_datasets_fields, full_lim)
            self._full_flush_counter = 0
            self.metrics["dispatched_batches"] += 1
            self.metrics["dispatched_sims"] += len(full_b)
            return full_b

        turbo_exploit = self.metrics["mode"] == "TURBO_EXPLOIT_30_55_15"
        slot = self._dispatch_counter % 10
        exploit_slots = {1, 2, 3, 4, 6, 7, 8, 9} if not turbo_exploit else set(range(10))

        if slot in exploit_slots:
            exp_b = self._pop_homogeneous_queue_batch(("PAIRWISE", "STAGE2_EXPLOIT"), batch_size=lim, min_bucket_size=min(6, lim))
            if not exp_b:
                exp_b = self._pop_homogeneous_queue_batch(("PAIRWISE", "STAGE2_EXPLOIT"), batch_size=lim, min_bucket_size=2)
            if not exp_b:
                exp_b = self._pop_homogeneous_queue_batch(("PAIRWISE", "STAGE2_EXPLOIT"), batch_size=lim, min_bucket_size=1)
            if exp_b:
                exp_b = self._top_up_quick_batch(exp_b, region_datasets_fields, lim)
                self.metrics["dispatched_batches"] += 1
                self.metrics["dispatched_sims"] += len(exp_b)
                return exp_b

        base_ring = [r for r in get_weighted_region_ring() if r in region_datasets_fields and region_datasets_fields[r]]
        if not base_ring:
            base_ring = [r for r, dm in region_datasets_fields.items() if dm]
        if not hasattr(self, "_adaptive_scheduler"):
            self._adaptive_scheduler = AdaptivePyramidFeedbackScheduler(db_path=self.db_path)
        ring = self._adaptive_scheduler.build_weighted_ring(base_ring) if base_ring else base_ring
        if (
            "USA" in region_datasets_fields
            and region_datasets_fields["USA"]
            and is_usa_d0_priority_window()
            and (self._dispatch_counter % 5 == 0)
        ):
            d0_b = self.build_usa_d0_batch(region_datasets_fields["USA"], batch_size=lim)
            if d0_b:
                self.metrics["dispatched_batches"] += 1
                self.metrics["dispatched_sims"] += len(d0_b)
                return d0_b
        for offset in range(len(ring)):
            reg = ring[(self._region_cursor + offset) % len(ring)]
            _rmeta = (self._adaptive_scheduler.refresh(regions=ring).get("region_scores") or {}).get(reg) or {}
            if bool(_rmeta.get("cooled_down")) and not bool(_rmeta.get("d0_exempt_from_cooldown")):
                continue
            b = self._build_stage1_discovery_batch(reg, region_datasets_fields[reg], batch_size=lim)
            if b:
                self._region_cursor = (self._region_cursor + offset + 1) % len(ring)
                self.metrics["dispatched_batches"] += 1
                self.metrics["dispatched_sims"] += len(b)
                return b

        _fb_q_types = ("FULL_PROMOTE", "HEALER", "PAIRWISE", "STAGE2_EXPLOIT") if allow_full else ("PAIRWISE", "STAGE2_EXPLOIT")
        _fb_lim = full_lim if allow_full else lim
        fb = self._pop_homogeneous_queue_batch(_fb_q_types, batch_size=_fb_lim, min_bucket_size=1)
        if fb:
            _fb_mode = str((fb[0].get("settings") or {}).get("simulationMode") or "").upper()
            if _fb_mode == "FULL":
                fb = self._top_up_full_batch(fb[:full_lim], region_datasets_fields, full_lim)
            else:
                fb = self._top_up_quick_batch(fb, region_datasets_fields, lim)
            self.metrics["dispatched_batches"] += 1
            self.metrics["dispatched_sims"] += len(fb)
        return fb

    def build_usa_d0_batch(
        self,
        datasets_fields: Mapping[str, Sequence[str]],
        *,
        batch_size: int | None = None,
    ) -> list[dict[str, Any]]:
        """Build a dedicated homogeneous USA TOP3000 delay=0 (pv + fundamental + option) Stage-1 batch."""
        lim = int(batch_size or self.batch_size)
        d0_map: dict[str, Sequence[str]] = {
            str(ds): list(flds)
            for ds, flds in (datasets_fields or {}).items()
            if _infer_dataset_category(ds) in ("pv", "fundamental", "option") and flds
        }
        if not d0_map:
            d0_map = {"pv1": ["close", "open", "high", "low", "volume", "vwap", "returns", "cap", "adv20"]}
        base_batch = self._build_stage1_discovery_batch(
            "USA",
            d0_map,
            batch_size=lim,
            forced_delay=0,
        )
        try:
            from worldquant_brain.d0_and_ast_engine import generate_usa_d0_candidates

            engine_cands = generate_usa_d0_candidates(limit=36)
            existing_exprs = {str(it.get("expression") or "").strip() for it in base_batch if isinstance(it, Mapping)}
            neut_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for cand in engine_cands:
                expr = str(cand.get("expression") or "").strip()
                if not expr or expr in existing_exprs:
                    continue
                sett = dict(cand.get("settings") or {})
                sett["region"] = "USA"
                sett["delay"] = 0
                sett.setdefault("universe", "TOP3000")
                sett["simulationMode"] = "QUICK"
                neut_u = str(sett.get("neutralization") or "SUBINDUSTRY").strip().upper() or "SUBINDUSTRY"
                try:
                    dec_i = int(sett.get("decay") if sett.get("decay") is not None else 4)
                except (TypeError, ValueError):
                    dec_i = 4
                sett["neutralization"] = neut_u
                sett["decay"] = dec_i
                if not _lint_ok(expr, sett):
                    continue
                if not self._passes_diversity_guard("USA", expr):
                    continue
                if hasattr(self, "_corr_immune") and self._corr_immune.should_block_candidate(
                    "USA",
                    expr,
                    is_rescue=False,
                    neutralization=neut_u,
                )[0]:
                    continue
                existing_exprs.add(expr)
                neut_buckets[neut_u].append({
                    "expression": expr,
                    "settings": sett,
                    "dataset_id": str(cand.get("dataset_id") or f"{cand.get('theme', 'pv')}_d0"),
                    "stage": "STAGE1",
                    "archetype": f"USA_D0_{str(cand.get('theme') or 'pv').upper()}",
                    "_afv2_managed": True,
                    "_d0_engine": True,
                })
            if neut_buckets:
                anchor_neut, merged = max(
                    neut_buckets.items(),
                    key=lambda kv: (len({x.get("archetype") for x in kv[1]}), len(kv[1])),
                )
                from collections import Counter as _DecCounter
                dec_counts = _DecCounter(int((x.get("settings") or {}).get("decay") or 4) for x in merged)
                anchor_dec = dec_counts.most_common(1)[0][0]
                merged = list(merged[:lim])
                for x in merged:
                    x["settings"]["neutralization"] = anchor_neut
                    x["settings"]["decay"] = anchor_dec
                if len(merged) < lim:
                    for it in base_batch:
                        if len(merged) >= lim:
                            break
                        it_copy = dict(it)
                        it_s = dict(it_copy.get("settings") or {})
                        it_s["region"] = "USA"
                        it_s["delay"] = 0
                        it_s["neutralization"] = anchor_neut
                        it_s["decay"] = anchor_dec
                        it_copy["settings"] = it_s
                        merged.append(it_copy)
                return merged[:lim]
        except Exception as _d0_exc:
            _logger.debug("USA D0 engine candidate merge skipped: %s", _d0_exc)
        return base_batch

    def ingest_results(self, results: Iterable[Mapping[str, Any]]) -> dict[str, int]:
        """Process completed simulation results, quarantine broken datasets, release 429 hashes, and promote winners."""
        res_list = list(results)
        summary = {"completed": 0, "failed": 0, "usable": 0, "promoted_full": 0, "stage2_enqueued": 0, "pairwise_enqueued": 0, "healer_enqueued": 0}
        now_iso = datetime.now(timezone.utc).isoformat()
        now_ts = time.time()

        ds_batch_counts: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])

        with self._connect() as conn:
            for r in res_list:
                expr = str(r.get("expression") or "").strip()
                sett = dict(r.get("settings") or {})
                reg = str(sett.get("region") or "USA").upper()
                cfg = REGION_CONFIGS.get(reg, REGION_CONFIGS["USA"])
                ds_id = str(r.get("dataset_id") or "unknown")
                arch_id = str(r.get("archetype") or "A00_ext")
                _stage_u = str(r.get("stage") or "").upper()
                _tp_u = str(sett.get("testPeriod") or "").strip().upper()
                _inferred_quick = (_stage_u == "STAGE1") or ("QUICK" in _stage_u) or (_tp_u not in ("", "P0Y0M", "P0Y"))
                mode = str(sett.get("simulationMode") or ("QUICK" if _inferred_quick else "FULL")).upper()
                alpha_id = str(r.get("alpha_id") or "")
                status_u = str(r.get("status") or "").upper()
                err_s = str(r.get("error") or "")
                err_u = err_s.upper()
                is_429 = (status_u == "RATE_LIMITED") or ("429" in err_s) or ("CONCURRENT_SIMULATION" in err_u) or ("TOO MANY REQUESTS" in err_u)
                is_timeout_requeue = (status_u == "TIMEOUT") or ("MULTI_SIM_TIMEOUT" in err_u)
                is_quota_or_auth = (status_u in ("AUTH_FAILED", "DAILY_LIMIT")) or any(
                    _tk in err_u for _tk in ("DAILY_SIM_LIMIT", "SIMULATION_LIMIT_EXCEEDED", "DAILY_LIMIT", "401", "UNAUTHORIZED", "AUTH")
                )

                if not r.get("success") or r.get("sharpe") is None:
                    self.metrics["failed_sims"] += 1
                    summary["failed"] += 1
                    if is_429 or is_timeout_requeue or is_quota_or_auth:
                        sh = str(r.get("_afv2_sim_hash") or "")
                        if not sh:
                            sh = _canonical_hash(
                                reg,
                                str(sett.get("universe") or cfg["universe"]),
                                int(sett["delay"] if sett.get("delay") is not None else 1),
                                str(sett.get("neutralization") or cfg["neuts"][0]),
                                int(sett["decay"] if sett.get("decay") is not None else 4),
                                expr,
                                mode,
                                str(sett.get("nanHandling") or _default_nan_handling(ds_id)),
                            )
                        self._tried_hashes.discard(sh)
                        conn.execute("DELETE FROM afv2_tried WHERE sim_hash = ?", (sh,))
                        conn.execute("UPDATE afv2_queue SET status = 'PENDING' WHERE sim_hash = ? AND status = 'DISPATCHED'", (sh,))
                        if is_429:
                            self.metrics["rate_limited_released"] += 1
                        continue

                    ds_batch_counts[(reg, ds_id)][1] += 1
                    m_unk = re.search(r'unknown variable\s+"([A-Za-z_][A-Za-z0-9_]*)"', err_s, re.I)
                    if m_unk:
                        bad_f = m_unk.group(1).lower()
                        self._quarantined_fields.add((reg, bad_f))
                        conn.execute(
                            "INSERT OR IGNORE INTO afv2_quarantine VALUES (?, 'unknown_variable', ?)",
                            (f"fld:{reg}:{bad_f}", now_iso),
                        )
                    continue

                ds_batch_counts[(reg, ds_id)][0] += 1
                self._ds_fail_streak[(reg, ds_id)] = 0
                self.metrics["completed_sims"] += 1
                summary["completed"] += 1
                sh = float(r.get("sharpe") or 0.0)
                fit = float(r.get("fitness") or 0.0)
                to_raw = float(r.get("turnover") or 0.0)
                to = to_raw / 100.0 if 2.0 < to_raw <= 100.0 else to_raw
                mg = float(r.get("margin") or 0.0)
                failed_chks = r.get("failed_checks") or ()
                checks_ok = bool(r.get("checks_passed", len(failed_chks) == 0))
                if "corr_passed" in r:
                    corr_ok = bool(r.get("corr_passed"))
                else:
                    corr_ok = not any("CORR" in str(c).upper() for c in failed_chks)

                arm_key = f"{reg}|{ds_id}|{arch_id}"
                is_hit = (sh >= 1.20 and fit >= 0.68)
                is_usable_full = (
                    mode == "FULL"
                    and checks_ok
                    and corr_ok
                    and sh >= (2.08 if reg == "CHN" else 1.58)
                    and fit >= 1.00
                    and (0.01 <= to <= cfg["max_to"])
                )
                reward = 3.0 if is_usable_full else (1.5 if (sh >= 1.50 and fit >= 0.90) else (0.75 if is_hit else 0.0))
                row = conn.execute("SELECT pulls, hits, usable, reward_sum FROM afv2_bandit_arms WHERE arm_key = ?", (arm_key,)).fetchone()
                is_bandit_usable = is_usable_full or (mode == "QUICK" and sh >= 1.55 and fit >= 0.95)
                if row:
                    pulls = int(row["pulls"]) + 1
                    hits = int(row["hits"]) + (1 if is_hit else 0)
                    us = int(row["usable"]) + (1 if is_bandit_usable else 0)
                    rsum = float(row["reward_sum"]) + reward
                    pruned_until = (now_ts + 7 * 86400.0) if (pulls >= 16 and hits == 0) else 0.0
                    conn.execute(
                        "UPDATE afv2_bandit_arms SET pulls=?, hits=?, usable=?, reward_sum=?, pruned_until=?, updated_at=? WHERE arm_key=?",
                        (pulls, hits, us, rsum, pruned_until, now_iso, arm_key),
                    )
                else:
                    conn.execute(
                        "INSERT INTO afv2_bandit_arms VALUES (?, ?, ?, ?, 1, ?, ?, ?, 0.0, ?)",
                        (arm_key, reg, ds_id, arch_id, 1 if is_hit else 0, 1 if is_bandit_usable else 0, reward, now_iso),
                    )

                prim_field = str(r.get("_primary_field") or "").strip()
                _pf_low = prim_field.lower()
                _pf_valid = (
                    bool(prim_field)
                    and is_usable_numeric_field(prim_field)
                    and not _pf_low.startswith(("kb_", "v78_", "d0_", "s1_", "s2_", "bo_", "idea_"))
                    and "_mega_" not in _pf_low
                    and "_integration" not in _pf_low
                )
                if _pf_valid and sh >= 1.20 and fit >= 0.68:
                    conn.execute(
                        """
                        INSERT INTO afv2_strong_fields (region, dataset_id, field_name, best_sharpe, best_fitness, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(region, field_name) DO UPDATE SET
                            best_sharpe = MAX(best_sharpe, excluded.best_sharpe),
                            best_fitness = MAX(best_fitness, excluded.best_fitness),
                            updated_at = excluded.updated_at
                        """,
                        (reg, ds_id, prim_field, sh, fit, now_iso),
                    )
                    peers = [p for p in self._strong_fields_by_region[reg] if p[0] != prim_field]
                    peers.sort(key=lambda p: (0 if p[1] != ds_id else 1, -p[2]))
                    if not any(p[0] == prim_field for p in self._strong_fields_by_region[reg]):
                        self._strong_fields_by_region[reg].append((prim_field, ds_id, abs(sh)))
                    p_sett = _sanitize_settings(reg, neut=cfg["neuts"][0], decay=4, quick_mode=True, dataset_id=ds_id, nan_handling="ON")
                    for peer_idx, (peer_f, peer_ds, peer_sh) in enumerate(peers[:3]):
                        _pw_mode = peer_idx % 3
                        if _pw_mode == 0:
                            p_expr, _p_dec, _p_arch = synthesize_power_pool_pairwise(prim_field, peer_f, region=reg, grp="industry", variant=peer_idx + len(peers))
                        elif _pw_mode == 1:
                            p_expr, _p_dec, _p_arch = synthesize_regular_grammar(prim_field, peer_f, region=reg, variant=peer_idx * 19 + int(abs(sh) * 10))
                        else:
                            p_expr, _p_dec = build_pairwise_synergy_expr(prim_field, peer_f, grp="industry", variant=peer_idx)
                            _p_arch = "PAIRWISE_SYN"
                        if self._enqueue_item(
                            conn,
                            queue_type="PAIRWISE",
                            expr=p_expr,
                            settings=p_sett,
                            priority=max(abs(sh), peer_sh) + 0.8,
                            dataset_id=_combine_dataset_pair(ds_id, peer_ds),
                            archetype=_p_arch,
                        ):
                            self.metrics["pairwise_enqueued"] += 1
                            summary["pairwise_enqueued"] += 1

                if is_usable_full:
                    self.metrics["usable_alphas"] += 1
                    summary["usable"] += 1
                    self._accepted_tokens_by_region[reg].append(_expr_tokens(expr))
                    continue

                _dly_cur = int(sett.get("delay") if sett.get("delay") is not None else 1)
                _p210_pp_theme_promote = False
                if mode == "QUICK" and sh >= 1.15 and fit >= 0.50 and (0.01 <= to <= 0.70):
                    try:
                        from worldquant_brain.consultant_rules import (
                            ACTIVE_POWER_POOL_THEMES as _AFV2_PP_THEMES,
                            tag_special_alpha_programs as _afv2_tag_pp,
                        )
                        if (reg, _dly_cur) in _AFV2_PP_THEMES:
                            if sh >= 1.25 and fit >= 0.75 and to <= min(0.55, cfg["max_to"]):
                                _p210_pp_theme_promote = True
                            elif _afv2_tag_pp(expr, sharpe=sh, region=reg, turnover=to, delay=_dly_cur).get("power_pool_eligible"):
                                _p210_pp_theme_promote = True
                    except Exception:
                        _p210_pp_theme_promote = False
                quick_sh_min = (
                    2.35 if (_dly_cur == 0 and not _p210_pp_theme_promote)
                    else (1.70 if reg == "CHN" else float(os.getenv("BRAIN_QUICK_PROMOTE_SHARPE", "1.42") or "1.42"))
                )
                quick_fit_min = (
                    1.25 if (_dly_cur == 0 and not _p210_pp_theme_promote)
                    else float(os.getenv("BRAIN_QUICK_PROMOTE_FITNESS", "0.82") or "0.82")
                )
                _chk_quick_u = " ".join(str(c).upper() for c in failed_chks)
                _ladder_weak_quick = (
                    any(tok in _chk_quick_u for tok in ("IS_LADDER_SHARPE", "LOW_2Y_SHARPE", "LOW_ROBUST_UNIVERSE_SHARPE", "LOW_SUB_UNIVERSE_SHARPE"))
                    and (sh < 1.80 or fit < 1.05)
                )
                if mode == "QUICK" and (not _P246Screener.has_fatal_quick_check(failed_chks)) and (not _ladder_weak_quick) and ((sh >= quick_sh_min and fit >= quick_fit_min and (0.01 <= to <= cfg["max_to"])) or _p210_pp_theme_promote):
                    self.metrics["quick_passed"] += 1
                    _promo_expr = expr
                    _promo_decay = int(sett.get("decay", 4) or 4)
                    if reg == "IND" and to > 0.36 and (not contains_turnover_wrapper(_promo_expr)) and ("ts_decay_linear(" not in _promo_expr.lower()):
                        _promo_expr = f"ts_decay_linear({_promo_expr}, 8)"
                        _promo_decay = max(_promo_decay, 8)
                    full_sett = _sanitize_settings(
                        reg,
                        universe=sett.get("universe"),
                        neut=sett.get("neutralization"),
                        decay=_promo_decay,
                        quick_mode=False,
                        delay=_dly_cur,
                        dataset_id=ds_id,
                        nan_handling=sett.get("nanHandling"),
                    )
                    _comp_boost = 0.0
                    if reg == "CHN" and mg >= 0.0020 and to <= 0.25:
                        _comp_boost = 25.0
                    elif reg == "ASI" and mg >= 0.0016 and to <= 0.25:
                        _comp_boost = 20.0
                    if self._enqueue_item(
                        conn,
                        queue_type="FULL_PROMOTE",
                        expr=_promo_expr,
                        settings=full_sett,
                        priority=200.0 + sh + _comp_boost,
                        dataset_id=ds_id,
                        archetype=arch_id,
                        source_alpha_id=alpha_id,
                        skip_diversity=True,
                    ):
                        self.metrics["full_promoted"] += 1
                        summary["promoted_full"] += 1
                    if _dly_cur >= 1 and sh >= 1.55 and fit >= 0.95 and ("vector_neut(" not in _promo_expr.lower()):
                        _alt_n_cands = [n for n in ("REVERSION_AND_MOMENTUM", "SLOW_AND_FAST", "CROWDING", "FAST", "STATISTICAL") if n in cfg["neuts"] and n != full_sett["neutralization"]]
                        _comp_neut = _alt_n_cands[0] if _alt_n_cands else full_sett["neutralization"]
                        _comp_sett = _sanitize_settings(
                            reg,
                            universe=sett.get("universe"),
                            neut=_comp_neut,
                            decay=max(_promo_decay, 6),
                            quick_mode=False,
                            delay=_dly_cur,
                            dataset_id=ds_id,
                            nan_handling=sett.get("nanHandling"),
                        )
                        _comp_sett["truncation"] = 0.05
                        _comp_expr = f"group_neutralize(vector_neut(winsorize(rank({_promo_expr}), std=3.5), rank(returns)), subindustry)"
                        if reg == "CHN":
                            _comp_expr = _wrap_chn_limit_guard(_comp_expr, reg)
                        _comp_blocked = hasattr(self, "_corr_immune") and self._corr_immune.should_block_candidate(reg, _comp_expr, is_rescue=True, neutralization=_comp_neut)[0]
                        if (not _comp_blocked) and len(_FUNC_RE.findall(_comp_expr)) <= 56 and self._enqueue_item(
                            conn,
                            queue_type="FULL_PROMOTE",
                            expr=_comp_expr,
                            settings=_comp_sett,
                            priority=198.0 + sh + _comp_boost,
                            dataset_id=ds_id,
                            archetype=f"{arch_id}_ORTHO_COMP",
                            source_alpha_id=alpha_id,
                            skip_diversity=True,
                        ):
                            self.metrics["full_promoted"] += 1
                            summary["promoted_full"] += 1
                    try:
                        from worldquant_brain.gp_alpha_synthesizer import (
                            build_cross_region_port_specs as _p352_port_specs,
                            record_gp_elite as _p352_rec_elite,
                        )
                        _p352_rec_elite(
                            conn,
                            region=reg,
                            dataset_id=ds_id,
                            expression=_promo_expr,
                            sharpe=sh,
                            fitness=fit,
                            prod_corr=None,
                        )
                        if sh >= 1.65 and fit >= 1.00 and not str(arch_id).startswith("XPORT_"):
                            _ports = _p352_port_specs(
                                source_region=reg,
                                expression=_promo_expr,
                                dataset_id=ds_id,
                                region_catalog=None,
                                active_regions=get_active_regions(),
                                max_ports=3,
                            )
                            from worldquant_brain.gp_alpha_synthesizer import (
                                apply_survey_regional_guardrails as _p353_guardrails,
                            )
                            for _pt in _ports:
                                _pt_reg = _pt["region"]
                                _pt_sett = _sanitize_settings(
                                    _pt_reg,
                                    neut=_pt["neutralization"],
                                    decay=max(_promo_decay, int(_pt.get("decay", 4))),
                                    quick_mode=True,
                                    delay=1,
                                    dataset_id=ds_id,
                                    nan_handling=sett.get("nanHandling"),
                                )
                                _pt_sett = _p353_guardrails(_pt_reg, _pt_sett)
                                self._enqueue_item(
                                    conn,
                                    queue_type="STAGE2_EXPLOIT",
                                    expr=_pt["expression"],
                                    settings=_pt_sett,
                                    priority=92.0 + sh,
                                    dataset_id=ds_id,
                                    archetype=_pt["archetype"],
                                    source_alpha_id=alpha_id,
                                    skip_diversity=True,
                                )
                    except Exception as _silent_exc:
                        _logger.debug("Suppressed %s at alpha_factory_v2.py:3039: %s", type(_silent_exc).__name__, _silent_exc)

                _is_already_s2 = str(arch_id).startswith(("S2_", "HEAL_")) or expr.count("group_") >= 3 or len(expr) > 220 or len(_FUNC_RE.findall(expr)) >= 24
                if abs(sh) >= 1.38 and abs(fit) >= 0.70 and mode == "QUICK" and not _is_already_s2:
                    eff_expr = expr
                    if sh < 0:
                        if cfg["no_sign_flip"]:
                            continue
                        eff_expr = expr[2:-1].strip() if (expr.startswith("-(") and expr.endswith(")")) else (expr[1:].strip() if expr.startswith("-") else f"-({expr})")
                    _s2_blocked, _ = self._corr_immune.should_block_candidate(reg, eff_expr, is_rescue=True, neutralization=str(sett.get("neutralization") or cfg["neuts"][0]))
                    base_dec = int(sett.get("decay", 4) or 4)
                    base_dly = int(sett.get("delay") if sett.get("delay") is not None else 1)
                    s2_sett = _sanitize_settings(
                        reg,
                        neut=str(sett.get("neutralization") or cfg["neuts"][0]),
                        decay=base_dec,
                        quick_mode=True,
                        delay=base_dly,
                        dataset_id=ds_id,
                        nan_handling=sett.get("nanHandling"),
                    )
                    if sh < 0:
                        variants: list[tuple[str, str]] = [
                            (eff_expr, "S2_FLIP_VERIFY"),
                            (f"ts_decay_linear({eff_expr}, 6)", "S2_FLIP_SMOOTH6"),
                        ]
                    else:
                        _has_tvr_wrap = contains_turnover_wrapper(eff_expr)
                        _vneut_cnt = eff_expr.lower().count("vector_neut(")
                        _fb_s2 = load_feedback_failure_weights()
                        _high_corr_p = float(_fb_s2.get("corr_pressure", 0.0)) >= 0.25
                        variants = []
                        if not _s2_blocked and (not _high_corr_p or _vneut_cnt >= 1):
                            if not _has_tvr_wrap:
                                variants.append((f"ts_target_tvr_decay({eff_expr}, lambda_min=0, lambda_max=1, target_tvr=0.14)", "S2_FIT_TVR14"))
                            else:
                                variants.append((f"ts_decay_linear({eff_expr}, 8)", "S2_SMOOTH8"))
                        if _vneut_cnt < 2:
                            _vn_2f_mv = f"hump(group_rank(vector_neut(vector_neut(winsorize(rank({eff_expr}), std=3.5), rank(ts_mean(returns, 20))), rank(ts_std_dev(returns, 20))), subindustry), hump=0.002)"
                            variants.append((_vn_2f_mv, "S2_ORTHO_2F_MV"))
                            if abs(sh) >= 1.45:
                                _vn_2f_sc = f"hump(group_rank(vector_neut(vector_neut(winsorize(rank({eff_expr}), std=3.5), rank(log(cap + 1.0))), rank(adv20)), subindustry), hump=0.002)"
                                variants.append((_vn_2f_sc, "S2_ORTHO_2F_SC"))
                    _need_ladder_heal = any(
                        tok in " ".join(str(fc).upper() for fc in failed_chks)
                        for tok in ("IS_LADDER_SHARPE", "LOW_2Y_SHARPE", "LOW_ROBUST_UNIVERSE")
                    )
                    if _need_ladder_heal and not _s2_blocked and abs(sh) >= 1.55 and abs(fit) >= 0.90:
                        if not contains_turnover_wrapper(eff_expr):
                            variants.append((f"ts_decay_linear({eff_expr}, 6)", "S2_LADDER_DECAY6"))
                        variants.append((f"ts_mean({eff_expr}, 8)", "S2_LADDER_MEAN8"))
                        variants.append((f"winsorize(group_rank({eff_expr}, sector), std=2.5)", "S2_ROBUST_SEC"))
                    _fcs_upper = " ".join(str(fc).upper() for fc in failed_chks)
                    _need_conc_heal = any(
                        tok in _fcs_upper
                        for tok in ("CONCENTRATED_WEIGHT", "LOW_SUB_UNIVERSE")
                    )
                    if _need_conc_heal and not _s2_blocked and abs(sh) >= 1.50 and abs(fit) >= 0.85:
                        _conc_sett = dict(s2_sett)
                        _conc_sett["truncation"] = 0.03
                        for _cw_e, _cw_t in (
                            (f"quantile(winsorize(rank({eff_expr}), std=2.5), driver=gaussian, sigma=1.0)", "S2_CONC_GAUSS"),
                            (f"winsorize(group_rank({eff_expr}, industry), std=2.5)", "S2_CONC_IND"),
                        ):
                            _cw_expr = _wrap_chn_limit_guard(_cw_e, reg) if reg == "CHN" else _cw_e
                            if len(_FUNC_RE.findall(_cw_expr)) <= 58 and self._enqueue_item(
                                conn,
                                queue_type="STAGE2_EXPLOIT",
                                expr=_cw_expr,
                                settings=_conc_sett,
                                priority=abs(sh) + 0.45,
                                dataset_id=ds_id,
                                archetype=_cw_t,
                            ):
                                self.metrics["stage2_enqueued"] += 1
                                summary["stage2_enqueued"] += 1
                        _cur_conc_n = str(_conc_sett.get("neutralization") or "").upper()
                        if _cur_conc_n in ("STATISTICAL", "SECTOR"):
                            _alt_cn = "SUBINDUSTRY" if _cur_conc_n == "STATISTICAL" else "INDUSTRY"
                            if _alt_cn in cfg["neuts"]:
                                _cw_alt_sett = _sanitize_settings(
                                    reg,
                                    neut=_alt_cn,
                                    decay=int(_conc_sett.get("decay") or base_dec),
                                    quick_mode=True,
                                    delay=base_dly,
                                    dataset_id=ds_id,
                                    nan_handling=sett.get("nanHandling"),
                                )
                                _cw_alt_sett["truncation"] = 0.025
                                _cw_alt_e = f"winsorize(group_rank({eff_expr}, industry), std=2.5)"
                                if reg == "CHN":
                                    _cw_alt_e = _wrap_chn_limit_guard(_cw_alt_e, reg)
                                if len(_FUNC_RE.findall(_cw_alt_e)) <= 58 and self._enqueue_item(
                                    conn,
                                    queue_type="STAGE2_EXPLOIT",
                                    expr=_cw_alt_e,
                                    settings=_cw_alt_sett,
                                    priority=abs(sh) + 0.48,
                                    dataset_id=ds_id,
                                    archetype="S2_CONC_SECT",
                                ):
                                    self.metrics["stage2_enqueued"] += 1
                                    summary["stage2_enqueued"] += 1
                    _need_margin_heal = (
                        (reg == "CHN" and mg < 0.0020)
                        or (reg == "ASI" and mg < 0.0016)
                        or to > 0.30
                    )
                    if _need_margin_heal and not _s2_blocked:
                        if not contains_turnover_wrapper(eff_expr):
                            variants.append((f"ts_decay_linear(hump({eff_expr}, hump=0.003), 12)", "S2_MARGIN_HUMP12"))
                        else:
                            variants.append((f"ts_mean({eff_expr}, 20)", "S2_MARGIN_MEAN20"))
                        s2_sett = _sanitize_settings(
                            reg,
                            neut=str(sett.get("neutralization") or cfg["neuts"][0]),
                            decay=max(base_dec, 10),
                            quick_mode=True,
                            delay=base_dly,
                            dataset_id=ds_id,
                            nan_handling=sett.get("nanHandling"),
                        )
                    for v_expr, v_tag in variants:
                        if len(_FUNC_RE.findall(v_expr)) > 58:
                            continue
                        if self._enqueue_item(
                            conn,
                            queue_type="STAGE2_EXPLOIT",
                            expr=v_expr,
                            settings=s2_sett,
                            priority=abs(sh) + (0.35 if abs(sh) >= 1.50 else 0.0),
                            dataset_id=ds_id,
                            archetype=v_tag,
                        ):
                            self.metrics["stage2_enqueued"] += 1
                            summary["stage2_enqueued"] += 1
                    if abs(sh) >= 1.45:
                        _orth_neuts = [
                            n for n in ("CROWDING", "STATISTICAL", "REVERSION_AND_MOMENTUM", "SLOW_AND_FAST", "FAST")
                            if n in cfg["neuts"] and n != s2_sett.get("neutralization")
                        ]
                        if _orth_neuts and not self._corr_immune.should_block_candidate(reg, eff_expr, is_rescue=True, neutralization=_orth_neuts[0])[0]:
                            _s2_orth_sett = _sanitize_settings(
                                reg,
                                neut=_orth_neuts[0],
                                decay=int(s2_sett["decay"] if s2_sett.get("decay") is not None else base_dec),
                                quick_mode=True,
                                delay=base_dly,
                                dataset_id=ds_id,
                                nan_handling=sett.get("nanHandling"),
                            )
                            if self._enqueue_item(
                                conn,
                                queue_type="STAGE2_EXPLOIT",
                                expr=eff_expr,
                                settings=_s2_orth_sett,
                                priority=abs(sh) + 0.40,
                                dataset_id=ds_id,
                                archetype=f"S2_2X_{_orth_neuts[0]}",
                            ):
                                self.metrics["stage2_enqueued"] += 1
                                summary["stage2_enqueued"] += 1

                _already_healed_full = (
                    str(arch_id).startswith("HEAL_")
                    or len(expr) > 260
                    or len(_FUNC_RE.findall(expr)) >= 30
                )
                if mode == "FULL" and not is_usable_full and sh >= 1.40 and not _already_healed_full:
                    _heal_dly = int(sett.get("delay") if sett.get("delay") is not None else 1)
                    heal_sett = _sanitize_settings(
                        reg,
                        neut=str(sett.get("neutralization") or cfg["neuts"][0]),
                        decay=4,
                        quick_mode=False,
                        delay=_heal_dly,
                        dataset_id=ds_id,
                        nan_handling=sett.get("nanHandling"),
                    )
                    heal_list: list[tuple[str, str, dict[str, Any] | None]] = []
                    _chk_u = " ".join(str(c).upper() for c in failed_chks)
                    if not corr_ok or "CORR" in _chk_u:
                        _alt_neuts = [
                            n for n in ("CROWDING", "STATISTICAL", "FAST", "SLOW_AND_FAST", "REVERSION_AND_MOMENTUM")
                            if n in cfg["neuts"] and n != heal_sett.get("neutralization")
                        ]
                        if _alt_neuts and not self._corr_immune.should_block_candidate(reg, expr, is_rescue=True, neutralization=_alt_neuts[0])[0]:
                            _s_2x = _sanitize_settings(reg, neut=_alt_neuts[0], decay=4, quick_mode=False, delay=_heal_dly, dataset_id=ds_id, nan_handling=sett.get("nanHandling"))
                            heal_list.append((expr, f"HEAL_2X_{_alt_neuts[0]}", _s_2x))
                        if expr.lower().count("vector_neut(") < 2:
                            _vn_orth = f"hump(group_rank(vector_neut(vector_neut(winsorize(rank({expr}), std=3.5), rank(ts_mean(returns, 20))), rank(ts_std_dev(returns, 20))), subindustry), hump=0.002)"
                            _cap_orth = f"hump(group_rank(vector_neut(vector_neut(winsorize(rank({expr}), std=3.5), rank(log(cap + 1.0))), rank(adv20)), subindustry), hump=0.002)"
                            if reg == "CHN":
                                _vn_orth = _wrap_chn_limit_guard(_vn_orth, reg)
                                _cap_orth = _wrap_chn_limit_guard(_cap_orth, reg)
                            heal_list.append((_vn_orth, "HEAL_CORR_2F_MV", None))
                            heal_list.append((_cap_orth, "HEAL_CORR_2F_SC", None))
                    if "CONCENTRATED_WEIGHT" in _chk_u:
                        _s_cw = dict(heal_sett)
                        _s_cw["truncation"] = 0.025
                        _cw_expr = f"winsorize(group_rank({expr}, industry), std=2.5)"
                        _cw_gauss = f"quantile(winsorize(rank({expr}), std=2.5), driver=gaussian, sigma=1.0)"
                        if reg == "CHN":
                            _cw_expr = _wrap_chn_limit_guard(_cw_expr, reg)
                            _cw_gauss = _wrap_chn_limit_guard(_cw_gauss, reg)
                        heal_list.append((_cw_expr, "HEAL_CONC_WT", _s_cw))
                        heal_list.append((_cw_gauss, "HEAL_CONC_GAUSS", _s_cw))
                    if "SUB_UNIVERSE" in _chk_u or "ROBUST_UNIVERSE" in _chk_u:
                        heal_list.append((f"group_rank({expr}, subindustry)", "HEAL_SUB_UNIV", None))
                    if corr_ok and (to > cfg["max_to"] or fit < 1.00 or "TURNOVER" in _chk_u) and not contains_turnover_wrapper(expr):
                        heal_list.extend([
                            (f"ts_target_tvr_decay({expr}, lambda_min=0, lambda_max=1, target_tvr=0.22)", "HEAL_TO_TARGET", None),
                            (f"hump(ts_decay_linear({expr}, 8), hump=0.001)", "HEAL_TO_HUMP8", None),
                        ])
                    for h_expr, h_tag, h_custom_sett in heal_list:
                        if self._enqueue_item(
                            conn,
                            queue_type="HEALER",
                            expr=h_expr,
                            settings=(h_custom_sett or heal_sett),
                            priority=50.0 + sh,
                            dataset_id=ds_id,
                            archetype=h_tag,
                        ):
                            self.metrics["healer_enqueued"] += 1
                            summary["healer_enqueued"] += 1

            for (reg_k, ds_k), (ok_c, fail_c) in ds_batch_counts.items():
                if ok_c == 0 and fail_c >= 3:
                    self._ds_fail_streak[(reg_k, ds_k)] += 1
                    _is_sparse = _dataset_priority_tier(ds_k) >= 2
                    _thresh = 1 if _is_sparse else 2
                    _q_hrs = 4.0 if _is_sparse else 6.0
                    if self._ds_fail_streak[(reg_k, ds_k)] >= _thresh:
                        self._quarantine_dataset(conn, reg_k, ds_k, hours=_q_hrs)
                        self._ds_fail_streak[(reg_k, ds_k)] = 0

            conn.commit()

        if self.metrics["completed_sims"] >= 200:
            yield_rate = self.metrics["usable_alphas"] / float(max(1, self.metrics["completed_sims"]))
            self.metrics["mode"] = "TURBO_EXPLOIT_30_55_15" if yield_rate < 0.030 else "BALANCED_50_35_15"
        return summary

    def telemetry(self) -> dict[str, Any]:
        elapsed_h = max(1e-4, (time.monotonic() - self._session_start_ts) / 3600.0)
        comp = max(1, int(self.metrics["completed_sims"]))
        return {
            **self.metrics,
            "avg_batch_fill": round(self.metrics["dispatched_sims"] / float(max(1, self.metrics["dispatched_batches"])), 2),
            "usable_yield_pct": round(100.0 * self.metrics["usable_alphas"] / float(comp), 2),
            "projected_usable_per_day": round((self.metrics["usable_alphas"] / elapsed_h) * 24.0, 1),
        }
