"""Drop-in loader for 15-minute AI-tuned BRAIN sim alphas (`ai_tuned_alphas/`).

Reads `ai_tuned_batch_*.json` files from `<project_root>/ai_tuned_alphas`,
enforces Gold-safe syntax & regional guardrails, deduplicates permanently via
SQLite (`ai_tuned_ingest_history` in `alpha_vault.db`), and returns homogeneous
`(region, universe, delay, simulationMode)` FULL-sim batches ready for
`miner_service.py` Multi-Sim dispatch.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import time
from collections import OrderedDict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from worldquant_brain.expr_kernel import (
    validate_syntax as _ek_validate_syntax,
)

_logger = logging.getLogger(__name__)

_DEFAULT_POOL_DIR = Path(__file__).resolve().parents[1] / "ai_tuned_alphas"

_MAX_TRADE_REQUIRED_REGIONS = frozenset({"ASI", "CHN", "JPN", "HKG", "KOR", "TWN"})
_LOCKED_POOL_REGIONS = frozenset({"KOR", "TWN", "HKG"})
_USA_ONLY_UNIVERSE_FLAGS = frozenset({"top200", "top500", "top1000", "top2000", "top3000", "topsp500", "minvol1m"})


def _is_region_locked(region: str) -> bool:
    if str(os.getenv("BRAIN_UNLOCK_GRANDMASTER", "false") or "").strip().lower() in ("1", "true", "yes"):
        return False
    return str(region or "").strip().upper() in _LOCKED_POOL_REGIONS


def _read_batch_json_safe(bf: Path) -> tuple[str, list[Any]] | None:
    raw: Any = None
    for attempt in range(2):
        try:
            raw = json.loads(bf.read_text(encoding="utf-8-sig"))
            break
        except (FileNotFoundError, PermissionError) as exc:
            if attempt == 0:
                time.sleep(0.15)
                continue
            _logger.debug("Skipping transient Drive-syncing AI-tuned batch %s: %s", bf.name, exc)
            return None
        except Exception as exc:
            _logger.warning("Skipping unreadable AI-tuned batch %s: %s", bf.name, exc)
            return None
    if isinstance(raw, list):
        return bf.stem, raw
    if isinstance(raw, Mapping):
        items = raw.get("candidates") if isinstance(raw.get("candidates"), list) else raw.get("alphas")
        if isinstance(items, list):
            return str(raw.get("batch_id") or bf.stem), items
    return None

_LOCKED_ABOVE_GOLD_OPS = frozenset({
    "regression_neut",
    "ts_ir",
    "ts_max",
    "ts_min",
    "clamp",
    "keep",
    "convert",
    "scale_down",
    "ts_kurtosis",
    "ts_theilsen",
    "ts_vector_neut",
    "ts_vector_proj",
    "group_sum",
})

_SCI_NOTATION_RE = re.compile(r"(?<![A-Za-z0-9_.])\d+(?:\.\d+)?[eE][+-]?\d+(?![A-Za-z0-9_])")
_UNIVERSE_UNIT_ARG_RE = re.compile(
    r"\b(?:rank|ts_rank|zscore|ts_zscore|scale|group_rank|group_zscore|group_neutralize|quantile|winsorize|signed_power|ts_delta|ts_mean)\s*\(\s*[+-]?\s*(?:top200|top500|top1000|top2000|top3000|topsp500|minvol1m|illiquid_minvol1m|in_universe)\s*(?:,|\))",
    re.IGNORECASE,
)
_OP_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_INFIX_OP_RE = re.compile(r"<=|>=|==|!=|&&|\|\||[+\-*/<>?]")
_BATCH_DATE_RE = re.compile(r"(\d{8})")
_EXHAUSTED_FILE_CACHE: dict[tuple[str, str], tuple[int, int]] = {}
_FILE_REGIONS_CACHE: dict[tuple[str, str], tuple[tuple[int, int], frozenset[str]]] = {}
_FIELD_INDEX_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_CORR_TRACKER_CACHE: dict[str, tuple[float, Any]] = {}
_PARSED_BATCH_CACHE: OrderedDict[str, tuple[tuple[int, int], str, list[tuple[str, dict[str, Any], str, int, str, str, str]]]] = OrderedDict()
_RAW_LARGE_BATCH_CACHE: dict[str, tuple[tuple[int, int], str, list[Any]]] = {}
_RAW_LARGE_BATCH_CURSOR: dict[tuple[str, str], int] = {}
_LAST_DISPATCHED_REG_BY_DB: dict[str, str] = {}
_SEEN_HASHES_CACHE: dict[str, set[str]] = {}
_SEEN_HASHES_COUNT: dict[str, int] = {}
_VAULT_CANON_NORMS_CACHE: dict[str, tuple[float, set[str]]] = {}
_QUARANTINED_FIELDS_CACHE: dict[str, tuple[float, set[tuple[str, str]]]] = {}
_REGION_NEUT_POLICY_CACHE: dict[str, tuple[frozenset[str], str]] = {}


def _get_region_neut_policy(region: str) -> tuple[frozenset[str], str]:
    reg_u = str(region or "USA").strip().upper() or "USA"
    cached = _REGION_NEUT_POLICY_CACHE.get(reg_u)
    if cached is not None:
        return cached
    try:
        from worldquant_brain.consultant_rules import get_region_profile
        _rp = get_region_profile(reg_u)
        _unsup = frozenset(str(u).strip().upper() for u in (getattr(_rp, "unsupported_neutralizations", None) or ()))
        _pref_list = getattr(_rp, "preferred_neutralizations", None)
        _pref = str(_pref_list[0]).strip().upper() if _pref_list else ""
        res = (_unsup, _pref)
        _REGION_NEUT_POLICY_CACHE[reg_u] = res
        return res
    except Exception as _rp_exc:
        _logger.debug("ai_tuned_pool region neutralization sanitize skipped: %s", _rp_exc)
        return (frozenset(), "")


def _safe_int(val: Any, default: int, *, lo: int | None = None, hi: int | None = None) -> int:
    if val is None or isinstance(val, bool):
        out = default
    else:
        try:
            out = int(val)
        except (TypeError, ValueError):
            _s = str(val).strip()
            _m = re.match(r"^[Pp](\d+)$", _s)
            if _m:
                out = int(_m.group(1))
            else:
                out = default
    if lo is not None:
        out = max(lo, out)
    if hi is not None:
        out = min(hi, out)
    return out


def _safe_float(val: Any, default: float, *, lo: float | None = None, hi: float | None = None) -> float:
    if val is None or isinstance(val, bool):
        out = default
    else:
        try:
            f = float(val)
            out = f if math.isfinite(f) else default
        except (TypeError, ValueError):
            out = default
    if lo is not None:
        out = max(lo, out)
    if hi is not None:
        out = min(hi, out)
    return out


def _normalize_expr(expr: str) -> str:
    return " ".join(str(expr or "").strip().split())


def _candidate_hash(
    region: str,
    expression: str,
    decay: int,
    neutralization: str,
    truncation: float,
    *,
    delay: int | None = None,
    universe: str | None = None,
) -> str:
    reg_c = str(region or "USA").strip().upper() or "USA"
    neut_c = str(neutralization or "SUBINDUSTRY").strip().upper() or "SUBINDUSTRY"
    dec_c = _safe_int(decay, 4, lo=0, hi=252)
    trunc_c = round(_safe_float(truncation, 0.08, lo=0.001, hi=0.5), 4)
    if delay is None and universe is None:
        payload = f"{reg_c}|{_normalize_expr(expression)}|{dec_c}|{neut_c}|{trunc_c}"
    else:
        dly_c = _safe_int(1 if delay is None else delay, 1, lo=0, hi=1)
        univ_c = str(universe or "").strip().upper()
        payload = f"{reg_c}|D{dly_c}|{univ_c}|{_normalize_expr(expression)}|{dec_c}|{neut_c}|{trunc_c}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def _is_gold_safe_expression(expression: str) -> bool:
    expr = str(expression or "").strip()
    if not expr or len(expr) < 4:
        return False
    if _SCI_NOTATION_RE.search(expr):
        return False
    if _UNIVERSE_UNIT_ARG_RE.search(expr):
        return False
    raw_ops = _OP_CALL_RE.findall(expr)
    if len(raw_ops) + len(_INFIX_OP_RE.findall(expr)) > 64:
        return False
    ops = {m.lower() for m in raw_ops}
    if ops & _LOCKED_ABOVE_GOLD_OPS:
        return False
    return _ek_validate_syntax(expr).ok


_VALUE_SORT_PYRAMID_REGIONS = frozenset({"GLB", "ASI", "JPN", "EUR", "CHN", "AMR", "IND", "GBR", "DEU"})
_VALUE_SORT_ORTHO_TOKENS = ("vector_neut(", "group_neutralize(", "ts_regression(")
_VALUE_SORT_HIGH_TRACKS = ("power_pool", "expert_gap", "7gate", "rescue")


def _compute_raw_item_value_rank(item: Any) -> tuple[int, int, float, int]:
    """Deterministic value-priority rank for sorting large AI-tuned pools highest-value first without pruning."""
    if not isinstance(item, Mapping):
        return (0, 0, 0.0, 0)
    sett = item.get("settings") if isinstance(item.get("settings"), Mapping) else {}
    reg = str(sett.get("region") or item.get("region") or "USA").strip().upper() or "USA"
    dly = _safe_int(sett.get("delay", item.get("delay")), 1, lo=0, hi=1)
    if reg == "USA" and dly == 0:
        reg_tier = 3
    elif reg in _VALUE_SORT_PYRAMID_REGIONS:
        reg_tier = 2
    else:
        reg_tier = 1
    track_blob = " ".join(
        str(item.get(k) or "")
        for k in ("track_hint", "source", "tuning_rationale", "rationale", "batch_id")
    ).lower()
    q_tier = 2 if any(m in track_blob for m in _VALUE_SORT_HIGH_TRACKS) else 1
    prio = _safe_int(item.get("priority"), 90, lo=0, hi=1000)
    ev_val = _safe_float(item.get("ev_score"), 0.0) if item.get("ev_score") is not None else 0.0
    sur_pass = _safe_float(item.get("surrogate_pass_prob"), 0.5) if item.get("surrogate_pass_prob") is not None else 0.5
    sur_corr = _safe_float(item.get("surrogate_corr_risk"), 0.0) if item.get("surrogate_corr_risk") is not None else 0.0
    expr_l = str(item.get("expression") or "").lower()
    ortho_bonus = 0.35 if any(tok in expr_l for tok in _VALUE_SORT_ORTHO_TOKENS) else 0.0
    composite = round(ev_val + (prio / 100.0) + (sur_pass - sur_corr) + ortho_bonus, 6)
    return (reg_tier, q_tier, composite, prio)


def _resolve_ai_tuned_sim_mode(
    raw_mode: str,
    item: Mapping[str, Any] | None,
    delay: int,
    batch_size: int,
) -> str:
    env_mode = str(os.getenv("BRAIN_AI_TUNED_SIM_MODE", "AUTO") or "AUTO").strip().upper()
    if env_mode in ("QUICK", "FULL"):
        return env_mode
    if raw_mode == "QUICK":
        return "QUICK"
    if delay == 0:
        return "FULL"
    if isinstance(item, Mapping):
        track = str(item.get("track_hint") or "").strip().upper()
        if track == "POWER_POOL" and batch_size <= 60:
            return "FULL"
        src = str(item.get("source") or "").strip().lower()
        rat = str(item.get("rationale") or item.get("tuning_rationale") or "").strip().lower()
        if batch_size > 60 or "cross_ds_ortho" in src or "cross_scarce_ortho" in rat or src.startswith("v3_w"):
            return "QUICK"
    elif batch_size > 60:
        return "QUICK"
    return "FULL"


def _sanitize_settings(
    raw: Mapping[str, Any] | None,
    *,
    item: Mapping[str, Any] | None = None,
    batch_size: int = 0,
) -> dict[str, Any]:
    s = dict(raw or {})
    region = str(s.get("region") or "USA").strip().upper() or "USA"
    s["region"] = region
    if not s.get("universe"):
        s["universe"] = {
            "USA": "TOP3000",
            "EUR": "TOP2500",
            "ASI": "MINVOL1M",
            "JPN": "TOP1600",
            "CHN": "TOP2000U",
            "IND": "TOP500",
            "GBR": "TOP700",
            "DEU": "TOP500",
            "GLB": "TOP3000",
            "AMR": "TOP600",
            "KOR": "TOP600",
            "TWN": "TOP500",
            "HKG": "TOP800",
        }.get(region, "TOP3000")
    s["delay"] = _safe_int(s.get("delay"), 1, lo=0, hi=1)
    s["decay"] = _safe_int(s.get("decay"), 4, lo=0, hi=252)
    if region == "USA" and s["delay"] == 0 and s["decay"] > 4:
        s["decay"] = 4
    s["truncation"] = _safe_float(s.get("truncation"), 0.08, lo=0.001, hi=0.5)
    s["neutralization"] = str(s.get("neutralization") or "SUBINDUSTRY").strip().upper()
    _pol = _REGION_NEUT_POLICY_CACHE.get(region)
    if _pol is None:
        _pol = _get_region_neut_policy(region)
    if s["neutralization"] in _pol[0] and _pol[1]:
        s["neutralization"] = _pol[1]
    if region in _MAX_TRADE_REQUIRED_REGIONS:
        s["maxTrade"] = "ON"
    else:
        s["maxTrade"] = str(s.get("maxTrade") or "OFF").strip().upper()
    s["instrumentType"] = str(s.get("instrumentType") or "EQUITY").strip().upper()
    s["language"] = "FASTEXPR"
    s["nanHandling"] = str(s.get("nanHandling") or "ON").strip().upper()
    s["pasteurization"] = str(s.get("pasteurization") or "ON").strip().upper()
    s["unitHandling"] = str(s.get("unitHandling") or "VERIFY").strip().upper()
    s["visualization"] = False
    _p423_raw_mode = str(s.get("simulationMode") or "").strip().upper()
    s["simulationMode"] = _resolve_ai_tuned_sim_mode(_p423_raw_mode, item, s["delay"], batch_size)
    return s


def _ensure_history_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS ai_tuned_ingest_history (
            candidate_hash TEXT PRIMARY KEY,
            parent_alpha_id TEXT,
            batch_id TEXT,
            expression TEXT NOT NULL,
            region TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'DISPATCHED',
            ingested_at TEXT NOT NULL
        )
        """
    )


def _extract_batch_date(name: str) -> str:
    m = _BATCH_DATE_RE.search(str(name or ""))
    return m.group(1) if m else "00000000"


_MASTER_BATCH_FILENAME = "ai_tuned_batch_master.json"
_RISK_HANDLED_2X_NEUTS: frozenset[str] = frozenset({
    "CROWDING",
    "FAST",
    "SLOW_AND_FAST",
    "REVERSION_AND_MOMENTUM",
    "STATISTICAL",
    "COUNTRY",
})
_UNCOVERED_PYRAMID_REGIONS: frozenset[str] = frozenset({
    "GLB",
    "EUR",
    "GBR",
    "ASI",
    "JPN",
    "IND",
    "CHN",
    "DEU",
    "AMR",
})
_RAW_PV_FIELDS: frozenset[str] = frozenset({
    "open",
    "high",
    "low",
    "close",
    "vwap",
    "volume",
    "returns",
    "adv20",
    "cap",
})
_SMOOTHING_OPS: frozenset[str] = frozenset({
    "ts_decay_linear",
    "ts_target_tvr_decay",
    "ts_target_tvr_hump",
    "hump",
    "ts_mean",
})


def _infer_blended_arm_tilt(region: str, delay: int, dataset_id: str, expr: str, blended_map: Mapping[str, float]) -> float:
    if not blended_map:
        return 1.0
    reg_u = str(region or "USA").strip().upper()
    dly_i = _safe_int(delay, 1, lo=0, hi=1)
    if reg_u == "USA" and dly_i == 0:
        return 1.0
    ds_l = str(dataset_id or "").lower()
    if ds_l.startswith("pv") or "_pv" in ds_l:
        cat = "pv"
    elif ds_l.startswith(("fnd", "fund")):
        cat = "fundamental"
    elif ds_l.startswith(("anl", "analyst")):
        cat = "analyst"
    elif ds_l.startswith(("mdl", "model")):
        cat = "model"
    elif ds_l.startswith("opt"):
        cat = "option"
    elif ds_l.startswith(("nws", "news", "snt")):
        cat = "news"
    else:
        cat = "other"
    _k_up = f"{reg_u}|D{dly_i}|{cat}".upper()
    raw = blended_map.get(_k_up)
    if raw is None:
        raw = blended_map.get(f"{reg_u}|D{dly_i}|{cat}")
    if raw is None:
        return 1.0
    return _safe_float(raw, 1.0, lo=0.85, hi=1.25)


def compute_eiv_priority_score(
    pass_prob: float,
    corr_prob: float,
    freshness_decay: float = 1.0,
    expert_gap_weight: float = 1.0,
) -> float:
    pp = _safe_float(pass_prob, 0.0, lo=0.0, hi=1.0)
    cp = _safe_float(corr_prob, 0.0, lo=0.0, hi=1.0)
    fd = _safe_float(freshness_decay, 1.0, lo=0.05, hi=1.5)
    egw = _safe_float(expert_gap_weight, 1.0, lo=0.25)
    return round(egw * pp * (1.0 - cp) * fd, 6)


def compute_freshness_decay(batch_date_str: str, *, half_life_days: float = 14.0, now_utc: datetime | None = None) -> float:
    ds = str(batch_date_str or "").strip()
    if len(ds) != 8 or not ds.isdigit():
        return 0.75
    try:
        dt_b = datetime.strptime(ds, "%Y%m%d").replace(tzinfo=timezone.utc)
        ref = now_utc or datetime.now(timezone.utc)
        if ref.tzinfo is None:
            ref = ref.replace(tzinfo=timezone.utc)
        else:
            ref = ref.astimezone(timezone.utc)
        age_days = max(0.0, (ref - dt_b).total_seconds() / 86400.0)
        hl = _safe_float(half_life_days, 14.0, lo=1.0)
        return round(float(math.exp(-age_days / hl)), 6)
    except Exception:
        return 0.75


def compute_candidate_ev_score(
    pass_prob: float,
    corr_risk_prob: float,
    pyramid_deficit: float = 1.0,
    region_unlock_value: float = 1.0,
) -> float:
    pp = _safe_float(pass_prob, 0.0, lo=0.0, hi=1.0)
    cp = _safe_float(corr_risk_prob, 0.0, lo=0.0, hi=1.0)
    pd_val = _safe_float(pyramid_deficit, 1.0, lo=0.25)
    ru_val = _safe_float(region_unlock_value, 1.0, lo=0.5)
    return round(pp * (1.0 - cp) * pd_val * ru_val, 6)


def _compute_anti_crowding_score(expr: str, sett: Mapping[str, Any], has_orth: bool) -> int:
    low_e = str(expr or "").lower()
    score = 0
    if "vector_neut(" in low_e:
        score += 3
    elif has_orth:
        score += 1
    neut = str(sett.get("neutralization") or "").strip().upper()
    if neut in _RISK_HANDLED_2X_NEUTS:
        score += 2
    reg = str(sett.get("region") or "").strip().upper()
    if reg in _UNCOVERED_PYRAMID_REGIONS:
        score += 1
    return score


def _apply_turnover_floor_if_raw_pv(expr: str, sett: dict[str, Any], toks: set[str]) -> None:
    from worldquant_brain.shared_constants import NON_FIELD_TOKENS

    if _safe_int(sett.get("delay"), 1, lo=0, hi=1) != 1:
        return
    if _safe_int(sett.get("decay"), 0, lo=0, hi=252) > 1:
        return
    data_toks = {str(t).lower() for t in toks} - NON_FIELD_TOKENS
    if not data_toks or not data_toks.issubset(_RAW_PV_FIELDS):
        return
    ops = {o.lower() for o in _OP_CALL_RE.findall(expr)}
    if ops & _SMOOTHING_OPS:
        return
    sett["decay"] = 4


_BATCH_FILES_CACHE: dict[str, tuple[float, list[Path]]] = {}


def _iter_batch_files(pool_dir: Path) -> list[Path]:
    if not pool_dir.exists() or not pool_dir.is_dir():
        return []
    use_cache = (not os.getenv("PYTEST_CURRENT_TEST"))
    cache_k = str(pool_dir.resolve())
    now_m = time.monotonic()
    if use_cache:
        hit = _BATCH_FILES_CACHE.get(cache_k)
        if hit is not None and (now_m - hit[0]) < 60.0:
            return list(hit[1])
    files = sorted(
        pool_dir.glob("ai_tuned_batch_*.json"),
        key=lambda p: (
            0 if p.name == _MASTER_BATCH_FILENAME else (2 if any(k in p.name.lower() for k in ("usa_d0", "usad0", "expert_gap")) else 1),
            _extract_batch_date(p.name),
            p.name,
        ),
        reverse=True,
    )
    if use_cache:
        _BATCH_FILES_CACHE[cache_k] = (now_m, list(files))
    return files



_P434_AI_TUNED_POOL_FAST_DRAIN = True
_FAST_DRAIN_CACHE: dict[str, tuple[float, bool]] = {}


def is_ai_tuned_pool_fast_drain_active(
    pool_dir: str | Path | None = None,
    *,
    min_files: int | None = None,
) -> bool:
    if str(os.getenv("BRAIN_AI_POOL_FAST_DRAIN", "1") or "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    thresh = max(1, int(min_files if min_files is not None else (os.getenv("BRAIN_AI_POOL_FAST_DRAIN_MIN_FILES", "8") or "8")))
    target_dir = Path(pool_dir) if pool_dir is not None else _DEFAULT_POOL_DIR
    cache_k = f"{target_dir.resolve()}|{thresh}"
    now_m = time.monotonic()
    if pool_dir is None and not os.getenv("PYTEST_CURRENT_TEST"):
        hit = _FAST_DRAIN_CACHE.get(cache_k)
        if hit is not None and (now_m - hit[0]) < 60.0:
            return hit[1]
    active = False
    try:
        if target_dir.exists():
            master_path = target_dir / _MASTER_BATCH_FILENAME
            if master_path.is_file() and master_path.stat().st_size >= 16384:
                active = True
            else:
                cnt = 0
                for _ in target_dir.glob("ai_tuned_batch_*.json"):
                    cnt += 1
                    if cnt >= thresh:
                        active = True
                        break
    except OSError:
        active = False
    _FAST_DRAIN_CACHE[cache_k] = (now_m, active)
    return active


def load_ai_tuned_pool_batch(
    db_path: str | Path,
    *,
    limit: int = 10,
    pool_dir: str | Path | None = None,
    exclude_regions: Sequence[str] | tuple[str, ...] | list[str] | None = None,
    exclude_region_delays: Sequence[Any] | tuple[Any, ...] | list[Any] | None = None,
    drain_oldest: bool = False,
    prefer_quick_only: bool = False,
    force_quick_d1: bool = False,
    max_surrogate_corr_risk: float = 0.88,
    surrogate_model_dir: str | Path | None = None,
    enable_pre_sim_guard: bool = True,
    pre_sim_guard: Any | None = None,
    enable_ast_pruner: bool = True,
    ast_pruner: Any | None = None,
    triage_index_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Pop up to `limit` homogeneous, deduplicated, Gold-safe AI-tuned candidates.

    Candidates are grouped by `(region, universe, delay, simulationMode)` so
    every returned item passes `miner_service.py`'s homogeneous Multi-Sim check
    without drops. Dispatched hashes are recorded in `ai_tuned_ingest_history`.
    """
    target_dir = Path(pool_dir) if pool_dir is not None else _DEFAULT_POOL_DIR
    _p426_loader_tag = "P426_AI_POOL_DRAIN_OLDEST_AND_QUICK_SLOTS"
    _ = _p426_loader_tag

    db_p = Path(db_path)
    db_p.parent.mkdir(parents=True, exist_ok=True)
    eff_limit = max(1, int(limit))

    try:
        conn = sqlite3.connect(str(db_p), timeout=5.0)
        conn.execute("PRAGMA busy_timeout=5000")
    except Exception as exc:
        _logger.debug("load_ai_tuned_pool_batch db open failed: %s", exc)
        return []

    with closing(conn):
        _ensure_history_table(conn)
        _db_cache_k = str(db_p.resolve())
        _row_cnt_now = int((conn.execute("SELECT COUNT(*) FROM ai_tuned_ingest_history").fetchone() or [0])[0])
        if _db_cache_k in _SEEN_HASHES_CACHE and _SEEN_HASHES_COUNT.get(_db_cache_k) == _row_cnt_now:
            seen_hashes = _SEEN_HASHES_CACHE[_db_cache_k]
        else:
            seen_hashes = {
                str(row[0])
                for row in conn.execute("SELECT candidate_hash FROM ai_tuned_ingest_history").fetchall()
                if row and row[0]
            }
            _SEEN_HASHES_CACHE[_db_cache_k] = seen_hashes
            _SEEN_HASHES_COUNT[_db_cache_k] = len(seen_hashes)

        _triage_turbo_allowed = (
            str(os.getenv("BRAIN_AI_TRIAGE_TURBO_ENABLED", "1") or "1").strip().lower() not in ("0", "false", "no", "off")
            and (
                (triage_index_path is not None)
                or (pool_dir is None and not os.getenv("PYTEST_CURRENT_TEST"))
            )
        )
        _triage_turbo_strict = (
            str(os.getenv("BRAIN_AI_TRIAGE_TURBO_STRICT", "1") or "1").strip().lower() not in ("0", "false", "no", "off")
            and triage_index_path is None
            and pool_dir is None
            and not os.getenv("PYTEST_CURRENT_TEST")
        )
        if _triage_turbo_allowed:
            _turbo_lock_failed = False
            try:
                from worldquant_brain.ai_tuned_triage_index import (
                    default_triage_index_path as _def_t_idx,
                    get_triage_indexed_at_epoch as _get_t_ep,
                    pop_triage_turbo_candidates as _pop_t_turbo,
                )
                _t_idx_p = Path(triage_index_path) if triage_index_path is not None else _def_t_idx()
                if _t_idx_p.is_file():
                    _has_newer_dated = False
                    if not _triage_turbo_strict:
                        _t_ep = _get_t_ep(_t_idx_p)
                        if _t_ep > 0.0:
                            for _nbf in _iter_batch_files(target_dir)[:6]:
                                if _nbf.name == _MASTER_BATCH_FILENAME:
                                    continue
                                try:
                                    if _nbf.stat().st_mtime > (_t_ep + 5.0):
                                        _has_newer_dated = True
                                        break
                                except OSError:
                                    continue
                    if not _has_newer_dated:
                        _now_cn = time.monotonic()
                        _cn_hit = _VAULT_CANON_NORMS_CACHE.get(_db_cache_k)
                        if _cn_hit is not None and (_now_cn - _cn_hit[0]) < 300.0:
                            _excl_cn = _cn_hit[1]
                        else:
                            _excl_cn = set()
                            try:
                                from worldquant_brain.ai_tuned_triage_index import _canon_norm as _cn_norm_fn
                            except Exception:
                                _cn_norm_fn = lambda s: " ".join(str(s or "").strip().split()).lower()
                            try:
                                _vtbls = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall() if r and r[0]}
                                if "funnel_reference_db" in _vtbls:
                                    for (_ve, _vsj) in conn.execute("SELECT expression, settings_json FROM funnel_reference_db ORDER BY rowid DESC LIMIT 4000").fetchall():
                                        _vn = _cn_norm_fn(str(_ve or ""))
                                        if not _vn:
                                            continue
                                        _vr = "USA"
                                        _vd = 1
                                        if _vsj:
                                            try:
                                                _vp = json.loads(str(_vsj))
                                                if isinstance(_vp, dict):
                                                    _vr = str(_vp.get("region") or "USA").strip().upper() or "USA"
                                                    _vd = int(_vp.get("delay") if _vp.get("delay") is not None else 1)
                                            except Exception:
                                                _vr, _vd = "USA", 1
                                        _excl_cn.add((_vr, _vd, _vn))
                                if "alphas" in _vtbls:
                                    for (_ae, _ar, _ad) in conn.execute("SELECT expression, COALESCE(UPPER(region),'USA'), COALESCE(delay,1) FROM alphas ORDER BY rowid DESC LIMIT 1000").fetchall():
                                        _an = _cn_norm_fn(str(_ae or ""))
                                        if _an:
                                            _excl_cn.add((str(_ar or "USA").strip().upper() or "USA", int(_ad if _ad is not None else 1), _an))
                            except Exception as _cn_exc:
                                _logger.debug("vault canon norms preload skipped: %s", _cn_exc)
                            _VAULT_CANON_NORMS_CACHE[_db_cache_k] = (_now_cn, _excl_cn)
                        _t_fidx = None
                        _t_qfields: set[tuple[str, str]] | None = None
                        _t_qdatasets: set[tuple[str, str]] = set()
                        if (not os.getenv("PYTEST_CURRENT_TEST")) or (pool_dir is None):
                            try:
                                _tfi_hit = _FIELD_INDEX_CACHE.get(_db_cache_k)
                                if _tfi_hit is not None and (_now_cn - _tfi_hit[0]) < 180.0:
                                    _t_fidx = _tfi_hit[1]
                                else:
                                    from worldquant_brain.corr_immune import load_region_field_index as _t_load_fidx
                                    _t_fidx = _t_load_fidx(db_path=db_p)
                                    _FIELD_INDEX_CACHE[_db_cache_k] = (_now_cn, _t_fidx)
                            except Exception as _tfi_exc:
                                _logger.debug("turbo field_index load skipped: %s", _tfi_exc)
                                _t_fidx = None
                            try:
                                _tq_hit = _QUARANTINED_FIELDS_CACHE.get(_db_cache_k)
                                _t_qdatasets: set[tuple[str, str]] = set()
                                if _tq_hit is not None and (_now_cn - _tq_hit[0]) < 180.0:
                                    _t_qfields = _tq_hit[1]
                                    _t_qdatasets = _tq_hit[2] if len(_tq_hit) >= 3 else set()
                                else:
                                    _t_qfields = set()
                                    _tqtbls = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall() if r and r[0]}
                                    if "afv2_quarantine" in _tqtbls:
                                        _tqcols = [str(r[1]) for r in conn.execute("PRAGMA table_info(afv2_quarantine)").fetchall() if len(r) > 1]
                                        _tqcol = next((c for c in ("field_name", "key", "quarantine_key") if c in _tqcols), None)
                                        if _tqcol:
                                            for (_tqk,) in conn.execute(f"SELECT {_tqcol} FROM afv2_quarantine WHERE {_tqcol} LIKE 'fld:%' OR {_tqcol} LIKE 'ds:%'").fetchall():
                                                _tqk_s = str(_tqk or "")
                                                _tqp = _tqk_s.split(":", 2)
                                                if _tqk_s.startswith("fld:") and len(_tqp) == 3 and _tqp[1] and _tqp[2]:
                                                    _t_qfields.add((_tqp[1].strip().upper(), _tqp[2].strip().lower()))
                                                elif _tqk_s.startswith("ds:") and len(_tqp) == 3 and _tqp[1] and _tqp[2]:
                                                    _t_qdatasets.add((_tqp[1].strip().upper(), _tqp[2].strip().lower()))
                                                elif _tqk_s.startswith("ds:") and len(_tqp) == 2 and _tqp[1]:
                                                    _t_qdatasets.add(("ALL", _tqp[1].strip().lower()))
                                    try:
                                        from worldquant_brain.underutilized_free_track import _load_empirical_dead_datasets as _load_emp_dead
                                        for _ed_item in (_load_emp_dead(db_p) or ()):
                                            if isinstance(_ed_item, tuple) and len(_ed_item) >= 3:
                                                _t_qdatasets.add((str(_ed_item[0]).strip().upper(), str(_ed_item[2]).strip().lower()))
                                            elif isinstance(_ed_item, tuple) and len(_ed_item) == 2:
                                                _t_qdatasets.add((str(_ed_item[0]).strip().upper(), str(_ed_item[1]).strip().lower()))
                                            elif isinstance(_ed_item, str) and _ed_item.strip():
                                                _t_qdatasets.add(("ALL", _ed_item.strip().lower()))
                                    except Exception as _emp_exc:
                                        _logger.debug("empirical dead datasets load skipped: %s", _emp_exc)
                                    _QUARANTINED_FIELDS_CACHE[_db_cache_k] = (_now_cn, _t_qfields, _t_qdatasets)
                            except Exception as _tq_exc:
                                _logger.debug("turbo quarantine load skipped: %s", _tq_exc)
                                _t_qfields = None
                                _t_qdatasets = set()
                        _turbo_items = _pop_t_turbo(
                            _t_idx_p,
                            seen_hashes,
                            limit=eff_limit,
                            exclude_regions=exclude_regions or (),
                            exclude_region_delays=exclude_region_delays or (),
                            exclude_canon_norms=_excl_cn,
                            field_index=_t_fidx,
                            quarantined_fields=_t_qfields,
                            quarantined_datasets=_t_qdatasets,
                            last_region=_LAST_DISPATCHED_REG_BY_DB.get(_db_cache_k, ""),
                            prefer_quick_only=prefer_quick_only,
                            force_quick_d1=force_quick_d1,
                        )
                        if _turbo_items:
                            _now_t_iso = datetime.now(timezone.utc).isoformat()
                            _claimed_turbo: list[dict[str, Any]] = []
                            _staged_turbo_hashes: list[str] = []
                            for _tb_try, _tb_wait in enumerate((0.15, 0.4, 0.8)):
                                _staged_turbo_hashes.clear()
                                try:
                                    with conn:
                                        conn.execute("BEGIN IMMEDIATE")
                                        for _tj in _turbo_items:
                                            _th1 = str(_tj.get("ai_tuned_hash") or "").strip()
                                            _th2 = str(_tj.get("ai_tuned_alt_hash") or "").strip()
                                            _treg = str((_tj.get("settings") or {}).get("region") or "USA")
                                            _tbid = str(_tj.get("ai_tuned_batch_id") or "triage_index")
                                            _cur_t = conn.execute(
                                                """
                                                INSERT OR IGNORE INTO ai_tuned_ingest_history
                                                    (candidate_hash, parent_alpha_id, batch_id, expression, region, status, ingested_at)
                                                VALUES (?, ?, ?, ?, ?, 'DISPATCHED', ?)
                                                """,
                                                (_th1, "", _tbid, _tj["expression"], _treg, _now_t_iso),
                                            )
                                            if _cur_t.rowcount == 1:
                                                if _th1:
                                                    _staged_turbo_hashes.append(_th1)
                                                if _th2 and _th2 != _th1:
                                                    conn.execute(
                                                        """
                                                        INSERT OR IGNORE INTO ai_tuned_ingest_history
                                                            (candidate_hash, parent_alpha_id, batch_id, expression, region, status, ingested_at)
                                                        VALUES (?, ?, ?, ?, ?, 'DISPATCHED', ?)
                                                        """,
                                                        (_th2, "", _tbid, _tj["expression"], _treg, _now_t_iso),
                                                    )
                                                    _staged_turbo_hashes.append(_th2)
                                                _claimed_turbo.append(_tj)
                                    seen_hashes.update(_staged_turbo_hashes)
                                    _turbo_lock_failed = False
                                    break
                                except sqlite3.OperationalError as _tlock_exc:
                                    _logger.debug("triage turbo BEGIN IMMEDIATE retry %d: %s", _tb_try + 1, _tlock_exc)
                                    _claimed_turbo.clear()
                                    _staged_turbo_hashes.clear()
                                    _turbo_lock_failed = True
                                    if _tb_try < 2:
                                        time.sleep(_tb_wait)
                            if _turbo_lock_failed:
                                return []
                            if _claimed_turbo:
                                _SEEN_HASHES_COUNT[_db_cache_k] = int((conn.execute("SELECT COUNT(*) FROM ai_tuned_ingest_history").fetchone() or [0])[0])
                                _LAST_DISPATCHED_REG_BY_DB[_db_cache_k] = str((_claimed_turbo[0].get("settings") or {}).get("region") or "")
                                return _claimed_turbo
            except sqlite3.OperationalError as _turbo_op_exc:
                _logger.debug("triage turbo sqlite locked, aborting slow fallback: %s", _turbo_op_exc)
                return []
            except Exception as _turbo_exc:
                _logger.debug("triage turbo feeder skipped: %s", _turbo_exc)

        batch_files = _iter_batch_files(target_dir)
        if not batch_files:
            return []
        if drain_oldest:
            batch_files = list(reversed(batch_files))

        from worldquant_brain.corr_immune import (
            CorrImmuneTracker,
            core_signal_signature,
            has_orthogonalization_op,
            is_expression_region_compatible,
            load_region_field_index,
        )
        from worldquant_brain.fastexpr_linter import has_nested_turnover_wrapper, lint_fastexpr
        from worldquant_brain.pre_sim_guard import get_default_pre_sim_guard

        _active_pre_sim_guard = None
        if enable_pre_sim_guard:
            if pre_sim_guard is not None:
                _active_pre_sim_guard = pre_sim_guard
            elif not os.getenv("PYTEST_CURRENT_TEST"):
                _active_pre_sim_guard = get_default_pre_sim_guard()

        _active_ast_pruner = None
        if enable_ast_pruner:
            if ast_pruner is not None:
                _active_ast_pruner = ast_pruner
            elif not os.getenv("PYTEST_CURRENT_TEST"):
                try:
                    from worldquant_brain.d0_and_ast_engine import ASTFamilyPruner

                    _pruner = ASTFamilyPruner(max_similarity=0.80)
                    _fb_p = Path(__file__).resolve().parents[1] / "data_persistence" / "failed_checks_feedback.json"
                    if _fb_p.is_file():
                        _fb_raw = json.loads(_fb_p.read_text(encoding="utf-8-sig"))
                        _f_exprs = [str(r.get("expression") or "") for r in (_fb_raw.get("recent_failures") or []) if isinstance(r, Mapping) and r.get("expression")]
                        _pruner.seed_failed(_f_exprs, prefix="FB")
                    _active_ast_pruner = _pruner
                except Exception as _ap_exc:
                    _logger.debug("ASTFamilyPruner init skipped: %s", _ap_exc)

        _db_cache_k = str(db_p.resolve())
        _now_mono = time.monotonic()
        _fi_hit = _FIELD_INDEX_CACHE.get(_db_cache_k)
        if _fi_hit is not None and (_now_mono - _fi_hit[0]) < 180.0:
            field_index = _fi_hit[1]
        else:
            field_index = load_region_field_index(db_path=db_p)
            _FIELD_INDEX_CACHE[_db_cache_k] = (_now_mono, field_index)

        _ct_hit = _CORR_TRACKER_CACHE.get(_db_cache_k)
        if _ct_hit is not None and (_now_mono - _ct_hit[0]) < 120.0:
            corr_tracker = _ct_hit[1]
        else:
            corr_tracker = CorrImmuneTracker(db_p)
            _CORR_TRACKER_CACHE[_db_cache_k] = (_now_mono, corr_tracker)
        quarantined_fields: set[tuple[str, str]] = set()
        try:
            _qtbls = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall() if r and r[0]}
            if "afv2_quarantine" in _qtbls:
                _qcols = [str(r[1]) for r in conn.execute("PRAGMA table_info(afv2_quarantine)").fetchall() if len(r) > 1]
                _qcol = next((c for c in ("field_name", "key", "quarantine_key") if c in _qcols), None)
                if _qcol:
                    for (_qk,) in conn.execute(f"SELECT {_qcol} FROM afv2_quarantine WHERE {_qcol} LIKE 'fld:%'").fetchall():
                        _parts = str(_qk or "").split(":", 2)
                        if len(_parts) == 3 and _parts[1] and _parts[2]:
                            quarantined_fields.add((_parts[1].strip().upper(), _parts[2].strip().lower()))
        except Exception as _q_exc:
            _logger.debug("afv2_quarantine load skipped: %s", _q_exc)

        _allow_tier_c = str(os.getenv("BRAIN_AI_TRIAGE_ALLOW_TIER_C", "0") or "0").strip().lower() in ("1", "true", "yes")
        _triage_map: dict[str, tuple[str, float, float]] = {}
        try:
            from worldquant_brain.ai_tuned_triage_index import load_triage_index_lookup
            _triage_map = load_triage_index_lookup(triage_index_path)
        except Exception as _tr_exc:
            _logger.debug("load_triage_index_lookup skipped: %s", _tr_exc)

        def _triage_sort_boost(raw_it: Any, batch_n_local: int) -> int:
            if not _triage_map or not isinstance(raw_it, Mapping):
                return 1
            _ex_s = str(raw_it.get("expression") or "").strip()
            if not _ex_s:
                return 0
            _st_s = _sanitize_settings(raw_it.get("settings") if isinstance(raw_it.get("settings"), Mapping) else {}, item=raw_it, batch_size=batch_n_local)
            _ch_s = _candidate_hash(_st_s["region"], _ex_s, _st_s["decay"], _st_s["neutralization"], _st_s["truncation"])
            _ti_s = _triage_map.get(_ch_s)
            if _ti_s is None:
                return 3
            if _ti_s[0] == "A":
                return 3
            if _ti_s[0] == "B":
                return 2
            if _ti_s[0] == "C":
                return 1 if _allow_tier_c else 0
            return 0

        pending: list[tuple[tuple[str, int], int, int, str, str, str, dict[str, Any]]] = []
        group_counts: dict[tuple[str, str, int, str], int] = {}
        local_seen: set[str] = set()
        seen_expr_canon: set[tuple[str, int, str]] = set()
        _stale_days_raw = os.getenv("BRAIN_AI_POOL_STALE_DAYS", "")
        if _stale_days_raw.strip():
            try:
                _stale_days = max(0, int(_stale_days_raw))
            except ValueError:
                _stale_days = 0
        elif os.getenv("PYTEST_CURRENT_TEST"):
            _stale_days = 0
        else:
            _stale_days = 30
        _stale_cutoff_ymd = (
            (datetime.now(timezone.utc) - __import__("datetime").timedelta(days=_stale_days)).strftime("%Y%m%d")
            if _stale_days > 0
            else ""
        )
        _excl_set = {str(r or "").strip().upper() for r in (exclude_regions or ()) if str(r or "").strip()}
        _excl_rd_set: set[tuple[str, int]] = set()
        for _rd_item in (exclude_region_delays or ()):
            if isinstance(_rd_item, (tuple, list)) and len(_rd_item) == 2:
                _rr = str(_rd_item[0] or "").strip().upper()
                try:
                    _dd = int(_rd_item[1])
                except (TypeError, ValueError):
                    continue
                if _rr:
                    _excl_rd_set.add((_rr, _dd))
            else:
                _s_rd = str(_rd_item or "").strip().upper()
                if "|D" in _s_rd:
                    _rp, _dp = _s_rd.split("|D", 1)
                    if _rp and _dp.isdigit():
                        _excl_rd_set.add((_rp.strip(), int(_dp)))
                elif "|" in _s_rd:
                    _rp, _dp = _s_rd.split("|", 1)
                    _dp_c = _dp.strip().lstrip("D")
                    if _rp and _dp_c.isdigit():
                        _excl_rd_set.add((_rp.strip(), int(_dp_c)))
        _apply_scan_cap = (pool_dir is None) and (not os.getenv("PYTEST_CURRENT_TEST"))
        _eur_osmo_urgent = False
        try:
            from datetime import date as _d_pl
            from zoneinfo import ZoneInfo as _zi_pl
            _eur_osmo_urgent = datetime.now(_zi_pl("America/New_York")).date() <= _d_pl(2027, 1, 3)
        except Exception:
            _eur_osmo_urgent = False
        _scan_default = "240" if _eur_osmo_urgent else "120"
        _max_scan_files = max(48, int(os.getenv("BRAIN_AI_POOL_MAX_SCAN_FILES", _scan_default) or _scan_default)) if _apply_scan_cap else len(batch_files)
        _scanned_files = 0
        _scan_t0 = time.monotonic()

        for bf_idx, bf in enumerate(batch_files):
            _bf_date = _extract_batch_date(bf.name)
            if _stale_cutoff_ymd and bf.name != "ai_tuned_batch_master.json" and _bf_date and len(_bf_date) == 8 and _bf_date.isdigit() and _bf_date < _stale_cutoff_ymd:
                continue
            _max_grp = max(group_counts.values()) if group_counts else 0
            _need_usa_d0 = ("USA" not in _excl_set) and (("USA", 0) not in _excl_rd_set)
            _usa_d0_grp = max((v for k, v in group_counts.items() if k[0] == "USA" and int(k[2]) == 0), default=0)
            if _max_grp >= eff_limit and len(pending) >= max(eff_limit * 3, 30) and ((not _need_usa_d0) or _usa_d0_grp >= eff_limit or bf_idx >= 36):
                break
            _min_stop_grp = max(eff_limit + 4, 14)
            if bf_idx >= 24 and _max_grp >= _min_stop_grp and ((not _need_usa_d0) or _usa_d0_grp >= eff_limit or bf_idx >= 36):
                break
            if pending and ((not drain_oldest and _bf_date < pending[0][0][0]) or (drain_oldest and _bf_date > pending[0][0][0])) and _max_grp >= _min_stop_grp and ((not _need_usa_d0) or _usa_d0_grp >= eff_limit or bf_idx >= 36):
                break
            if _apply_scan_cap and bf_idx >= 12:
                _elapsed_scan = time.monotonic() - _scan_t0
                if _scanned_files >= _max_scan_files:
                    break
                if _elapsed_scan >= (10.0 if pending else 14.0):
                    break
            _bf_stat_sig: tuple[int, int] | None = None
            _bf_resolve = str(bf.resolve())
            _bf_cache_k = (_db_cache_k, _bf_resolve)
            try:
                _st = bf.stat()
                _bf_stat_sig = (int(_st.st_size), int(_st.st_mtime_ns))
                if _EXHAUSTED_FILE_CACHE.get(_bf_cache_k) == _bf_stat_sig:
                    continue
                if _excl_set:
                    _rc_hit = _FILE_REGIONS_CACHE.get(_bf_cache_k)
                    if _rc_hit is not None and _rc_hit[0] == _bf_stat_sig and _rc_hit[1].issubset(_excl_set):
                        continue
            except OSError as _exc_l658:
                _logger.debug("Suppressed %s at ai_tuned_pool_loader.py:658: %s", type(_exc_l658).__name__, _exc_l658)
            _eff_date_key = ("99999999" if not _bf_date else str(99999999 - int(_bf_date)) if _bf_date.isdigit() else _bf_date) if drain_oldest else _bf_date
            fresh_tier = (_eff_date_key, max(0, 10000 - bf_idx))
            _raw_lg_hit = _RAW_LARGE_BATCH_CACHE.get(_bf_resolve) if _bf_stat_sig is not None else None
            _pc_hit = _PARSED_BATCH_CACHE.get(_bf_resolve) if _bf_stat_sig is not None else None
            _lg_source: tuple[str, list[Any]] | None = None
            if _raw_lg_hit is not None and _raw_lg_hit[0] == _bf_stat_sig:
                _lg_source = (_raw_lg_hit[1], _raw_lg_hit[2])
            elif _pc_hit is not None and _pc_hit[0] == _bf_stat_sig:
                _PARSED_BATCH_CACHE.move_to_end(_bf_resolve)
                batch_id = _pc_hit[1]
                _prepared_items = _pc_hit[2]
            else:
                _scanned_files += 1
                parsed_batch = _read_batch_json_safe(bf)
                if parsed_batch is None:
                    continue
                batch_id, raw_items = parsed_batch
                if len(raw_items) > 1500:
                    _raw_len_lg = len(raw_items)
                    if _triage_map:
                        raw_items = sorted(raw_items, key=lambda _it: (_triage_sort_boost(_it, _raw_len_lg), _compute_raw_item_value_rank(_it)), reverse=True)
                    else:
                        raw_items = sorted(raw_items, key=_compute_raw_item_value_rank, reverse=True)
                    _prev_cur = _RAW_LARGE_BATCH_CURSOR.get(_bf_cache_k)
                    if _prev_cur is None:
                        try:
                            conn.execute("CREATE TABLE IF NOT EXISTS ai_tuned_cursor (cache_key TEXT PRIMARY KEY, cursor_pos INTEGER NOT NULL, updated_at TEXT)")
                            _row_c = conn.execute("SELECT cursor_pos FROM ai_tuned_cursor WHERE cache_key = ?", (f"{_bf_cache_k[0]}|{_bf_cache_k[1]}",)).fetchone()
                            _prev_cur = int(_row_c[0]) if _row_c else 0
                        except Exception:
                            _prev_cur = 0
                    _RAW_LARGE_BATCH_CURSOR[_bf_cache_k] = max(0, min(len(raw_items) - 1, int(_prev_cur or 0)))
                    if _bf_stat_sig is not None:
                        _RAW_LARGE_BATCH_CACHE[_bf_resolve] = (_bf_stat_sig, batch_id, raw_items)
                    _lg_source = (batch_id, raw_items)
            if _lg_source is not None:
                batch_id, _lg_items = _lg_source
                _total_lg = len(_lg_items)
                if _total_lg > 0:
                    _start_cur = _RAW_LARGE_BATCH_CURSOR.get(_bf_cache_k, 0) % _total_lg
                    _scan_cap_lg = min(3000, _total_lg)
                    _stop_grp_lg = max(eff_limit * 2, 20)
                    _steps_done = 0
                    for _offset in range(_scan_cap_lg):
                        _idx_lg = (_start_cur + _offset) % _total_lg
                        _steps_done = _offset + 1
                        item = _lg_items[_idx_lg]
                        if not isinstance(item, Mapping):
                            continue
                        expr = str(item.get("expression") or "").strip()
                        if not expr:
                            continue
                        sett = _sanitize_settings(
                            item.get("settings") if isinstance(item.get("settings"), Mapping) else {},
                            item=item,
                            batch_size=_total_lg,
                        )
                        if _is_region_locked(sett["region"]):
                            continue
                        if _excl_set and sett["region"] in _excl_set:
                            continue
                        if _excl_rd_set and (sett["region"], int(sett.get("delay") if sett.get("delay") is not None else 1)) in _excl_rd_set:
                            continue
                        if not _is_gold_safe_expression(expr):
                            continue
                        if has_nested_turnover_wrapper(expr):
                            continue
                        _op_cnt = len(_OP_CALL_RE.findall(expr))
                        if _op_cnt > 28 or expr.lower().count("ts_regression(") > 1:
                            continue
                        if "ts_regression(" in expr.lower() and ("group_backfill(" in expr.lower() or _op_cnt > 18):
                            continue
                        try:
                            from worldquant_brain.expr_kernel.validator import extract_non_backfill_max_window as _ek_max_win
                            _max_nb_win = _ek_max_win(expr)
                        except Exception:
                            _max_nb_win = 0
                        if "ts_regression(" in expr.lower() and _max_nb_win >= 400:
                            continue
                        if _max_nb_win >= 600:
                            continue
                        _toks = {t.lower() for t in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b(?!\s*\()", expr)}
                        if sett["region"] != "USA" and (_toks & _USA_ONLY_UNIVERSE_FLAGS):
                            continue
                        if quarantined_fields and any((sett["region"], t) in quarantined_fields or ("ALL", t) in quarantined_fields for t in _toks):
                            continue
                        _apply_turnover_floor_if_raw_pv(expr, sett, _toks)
                        chash = _candidate_hash(
                            sett["region"],
                            expr,
                            sett["decay"],
                            sett["neutralization"],
                            sett["truncation"],
                        )
                        if chash in seen_hashes or chash in local_seen:
                            continue
                        _t_tier = "NEW"
                        if _triage_map:
                            _t_info = _triage_map.get(chash)
                            if _t_info is not None:
                                _t_tier = _t_info[0]
                                if _t_tier == "X":
                                    continue
                                if _t_tier == "C" and (not _allow_tier_c):
                                    continue
                        if not lint_fastexpr(expr, sett, consultant_mode=True).get("ok", False):
                            continue
                        compat_ok, _ = is_expression_region_compatible(sett["region"], expr, field_index)
                        if not compat_ok:
                            continue
                        blocked_corr, _ = corr_tracker.should_block_candidate(
                            sett["region"],
                            expr,
                            is_rescue=True,
                            neutralization=sett["neutralization"],
                        )
                        if blocked_corr:
                            continue
                        _pre_sim_pen = 0
                        if _active_pre_sim_guard is not None:
                            _pg = _active_pre_sim_guard.evaluate(expr, sett)
                            if not _pg.get("passed", True):
                                _logger.debug("PreSimGuard skipped %s: %s", sett.get("region"), _pg.get("reason"))
                                continue
                            _pre_sim_pen = int(_pg.get("penalty") or 0)
                        _j_reg = str(sett.get("region") or "").strip().upper()
                        _j_dly = int(sett.get("delay") if sett.get("delay") is not None else 1)
                        _j_ds = str(item.get("dataset_id") or "ai_tuned_pool")
                        _sur_pass = 0.5
                        _sur_corr = 0.0
                        _sur_active = False
                        if float(max_surrogate_corr_risk or 0.0) > 0.0:
                            try:
                                from worldquant_brain.local_alpha_prescreener import resolve_effective_corr_threshold, score_alpha_with_surrogate
                                _sc = score_alpha_with_surrogate(expr, region=_j_reg or "USA", dataset_id=_j_ds, delay=_j_dly, model_dir=surrogate_model_dir)
                                if _sc.get("surrogate_active"):
                                    _sur_active = True
                                    _sur_pass = float(_sc.get("pass_prob") or 0.5)
                                    _sur_corr = float(_sc.get("corr_risk_prob") or 0.0)
                                    if _sur_corr >= resolve_effective_corr_threshold(float(max_surrogate_corr_risk), _sc):
                                        continue
                            except Exception as _sur_exc:
                                _logger.debug("ai_tuned_pool surrogate score skipped: %s", _sur_exc)
                        if prefer_quick_only:
                            if _j_reg == "USA" and _j_dly == 0:
                                continue
                            sett["simulationMode"] = "QUICK"
                        elif drain_oldest or force_quick_d1:
                            if not (_j_reg == "USA" and _j_dly == 0):
                                sett["simulationMode"] = "QUICK"
                        prio = _safe_int(item.get("priority"), 90, lo=0, hi=1000)
                        orth_score = _compute_anti_crowding_score(expr, sett, has_orthogonalization_op(expr)) + _pre_sim_pen
                        if _sur_active:
                            if _sur_pass >= 0.35:
                                orth_score += 2
                            elif _sur_pass >= 0.20:
                                orth_score += 1
                        parent_id = str(item.get("parent_alpha_id") or "")
                        _fd_lg = compute_freshness_decay(fresh_tier[0])
                        _egw_lg = 3.0 if (_j_reg == "USA" and _j_dly == 0) else (1.8 if _j_reg in _UNCOVERED_PYRAMID_REGIONS else 1.0)
                        _ev_score = compute_eiv_priority_score(_sur_pass, _sur_corr, _fd_lg, _egw_lg)
                        _job_copy = {
                            "expression": expr,
                            "settings": sett,
                            "stage": "AI_TUNED_RESCUE" if str(sett.get("simulationMode") or "FULL").upper() == "FULL" else "AI_TUNED_QUICK",
                            "dataset_id": _j_ds,
                            "source": str(item.get("source") or "AI_TUNED_15M"),
                            "parent_alpha_id": parent_id,
                            "track_hint": str(item.get("track_hint") or "REGULAR"),
                            "tuning_rationale": str(item.get("tuning_rationale") or ""),
                            "ai_tuned_hash": chash,
                            "ai_tuned_batch_id": batch_id,
                            "surrogate_pass_prob": round(_sur_pass, 4),
                            "surrogate_corr_risk": round(_sur_corr, 4),
                            "ev_score": _ev_score,
                            "triage_tier": _t_tier,
                        }
                        local_seen.add(chash)
                        _expr_norm_k_lg = (_j_reg, _j_dly, re.sub(r"\s+", "", str(expr or "").lower()))
                        if _expr_norm_k_lg in seen_expr_canon:
                            continue
                        seen_expr_canon.add(_expr_norm_k_lg)
                        _gkey = (sett["region"], sett["universe"], sett["delay"], sett["simulationMode"])
                        group_counts[_gkey] = group_counts.get(_gkey, 0) + 1
                        pending.append((fresh_tier, prio, orth_score, batch_id, parent_id, chash, _job_copy))
                        if group_counts and max(group_counts.values()) >= _stop_grp_lg:
                            break
                    _RAW_LARGE_BATCH_CURSOR[_bf_cache_k] = (_start_cur + _steps_done) % _total_lg
                    try:
                        conn.execute("CREATE TABLE IF NOT EXISTS ai_tuned_cursor (cache_key TEXT PRIMARY KEY, cursor_pos INTEGER NOT NULL, updated_at TEXT)")
                        conn.execute(
                            "INSERT INTO ai_tuned_cursor (cache_key, cursor_pos, updated_at) VALUES (?, ?, ?) "
                            "ON CONFLICT(cache_key) DO UPDATE SET cursor_pos=excluded.cursor_pos, updated_at=excluded.updated_at",
                            (f"{_bf_cache_k[0]}|{_bf_cache_k[1]}", int(_RAW_LARGE_BATCH_CURSOR[_bf_cache_k]), datetime.now(timezone.utc).isoformat()),
                        )
                        conn.commit()
                    except Exception as _cur_w_exc:
                        _logger.debug("ai_tuned_cursor persist skipped: %s", _cur_w_exc)
                continue
            if _pc_hit is None or _pc_hit[0] != _bf_stat_sig:
                _prepared_items = []
                for item in raw_items:
                    if not isinstance(item, Mapping):
                        continue
                    expr = str(item.get("expression") or "").strip()
                    if not _is_gold_safe_expression(expr):
                        continue
                    if has_nested_turnover_wrapper(expr):
                        continue
                    _op_cnt = len(_OP_CALL_RE.findall(expr))
                    if _op_cnt > 28 or expr.lower().count("ts_regression(") > 1:
                        continue
                    if "ts_regression(" in expr.lower() and ("group_backfill(" in expr.lower() or _op_cnt > 18):
                        continue
                    try:
                        from worldquant_brain.expr_kernel.validator import extract_non_backfill_max_window as _ek_max_win2
                        _max_nb_win2 = _ek_max_win2(expr)
                    except Exception:
                        _max_nb_win2 = 0
                    if "ts_regression(" in expr.lower() and _max_nb_win2 >= 400:
                        continue
                    if _max_nb_win2 >= 600:
                        continue
                    sett = _sanitize_settings(
                        item.get("settings") if isinstance(item.get("settings"), Mapping) else {},
                        item=item,
                        batch_size=len(raw_items),
                    )
                    if _is_region_locked(sett["region"]):
                        continue
                    _toks = {t.lower() for t in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b(?!\s*\()", expr)}
                    if sett["region"] != "USA" and (_toks & _USA_ONLY_UNIVERSE_FLAGS):
                        continue
                    _apply_turnover_floor_if_raw_pv(expr, sett, _toks)
                    if not lint_fastexpr(expr, sett, consultant_mode=True).get("ok", False):
                        continue
                    chash = _candidate_hash(
                        sett["region"],
                        expr,
                        sett["decay"],
                        sett["neutralization"],
                        sett["truncation"],
                    )
                    prio = _safe_int(item.get("priority"), 90, lo=0, hi=1000)
                    orth_score = _compute_anti_crowding_score(expr, sett, has_orthogonalization_op(expr))
                    parent_id = str(item.get("parent_alpha_id") or "")
                    job_tpl = {
                        "expression": expr,
                        "settings": sett,
                        "stage": "AI_TUNED_RESCUE" if str(sett.get("simulationMode") or "FULL").upper() == "FULL" else "AI_TUNED_QUICK",
                        "dataset_id": str(item.get("dataset_id") or "ai_tuned_pool"),
                        "source": str(item.get("source") or "AI_TUNED_15M"),
                        "parent_alpha_id": parent_id,
                        "track_hint": str(item.get("track_hint") or "REGULAR"),
                        "tuning_rationale": str(item.get("tuning_rationale") or ""),
                        "ai_tuned_hash": chash,
                        "ai_tuned_batch_id": batch_id,
                    }
                    _prepared_items.append((chash, job_tpl, expr, prio, parent_id, orth_score))
                if _bf_stat_sig is not None:
                    while len(_PARSED_BATCH_CACHE) >= 256:
                        _PARSED_BATCH_CACHE.popitem(last=False)
                    _PARSED_BATCH_CACHE[_bf_resolve] = (_bf_stat_sig, batch_id, _prepared_items)

            _file_has_unseen_hash = False
            _file_unseen_regions: set[str] = set()
            for chash, job_tpl, expr, prio, parent_id, orth_score in _prepared_items:
                if chash in seen_hashes or chash in local_seen:
                    continue
                _t_tier_n = "NEW"
                if _triage_map:
                    _t_info_n = _triage_map.get(chash)
                    if _t_info_n is not None:
                        _t_tier_n = _t_info_n[0]
                        if _t_tier_n == "X":
                            continue
                        if _t_tier_n == "C" and (not _allow_tier_c):
                            continue
                sett = job_tpl["settings"]
                _file_has_unseen_hash = True
                _file_unseen_regions.add(sett["region"])
                if _excl_set and sett["region"] in _excl_set:
                    continue
                if _excl_rd_set and (sett["region"], int(sett.get("delay") if sett.get("delay") is not None else 1)) in _excl_rd_set:
                    continue
                if quarantined_fields:
                    _toks = {t.lower() for t in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b(?!\s*\()", expr)}
                    if any((sett["region"], t) in quarantined_fields or ("ALL", t) in quarantined_fields for t in _toks):
                        continue
                compat_ok, _ = is_expression_region_compatible(sett["region"], expr, field_index)
                if not compat_ok:
                    continue
                blocked_corr, _ = corr_tracker.should_block_candidate(
                    sett["region"],
                    expr,
                    is_rescue=True,
                    neutralization=sett["neutralization"],
                )
                if blocked_corr:
                    continue
                _pre_sim_pen = 0
                if _active_pre_sim_guard is not None:
                    _pg = _active_pre_sim_guard.evaluate(expr, sett)
                    if not _pg.get("passed", True):
                        _logger.debug("PreSimGuard skipped %s: %s", sett.get("region"), _pg.get("reason"))
                        continue
                    _pre_sim_pen = int(_pg.get("penalty") or 0)
                _j_reg = str(sett.get("region") or "").strip().upper()
                _j_dly = int(sett.get("delay") if sett.get("delay") is not None else 1)
                _j_ds = str(job_tpl.get("dataset_id") or "ai_tuned_pool")
                _sur_pass = 0.5
                _sur_corr = 0.0
                _sur_active = False
                if float(max_surrogate_corr_risk or 0.0) > 0.0:
                    try:
                        from worldquant_brain.local_alpha_prescreener import resolve_effective_corr_threshold, score_alpha_with_surrogate
                        _sc = score_alpha_with_surrogate(expr, region=_j_reg or "USA", dataset_id=_j_ds, delay=_j_dly, model_dir=surrogate_model_dir)
                        if _sc.get("surrogate_active"):
                            _sur_active = True
                            _sur_pass = float(_sc.get("pass_prob") or 0.5)
                            _sur_corr = float(_sc.get("corr_risk_prob") or 0.0)
                            if _sur_corr >= resolve_effective_corr_threshold(float(max_surrogate_corr_risk), _sc):
                                continue
                    except Exception as _sur_exc:
                        _logger.debug("ai_tuned_pool surrogate score skipped: %s", _sur_exc)
                _eff_orth = orth_score + _pre_sim_pen
                if _sur_active:
                    if _sur_pass >= 0.35:
                        _eff_orth += 2
                    elif _sur_pass >= 0.20:
                        _eff_orth += 1
                _job_copy = dict(job_tpl)
                _job_copy["surrogate_pass_prob"] = round(_sur_pass, 4)
                _job_copy["surrogate_corr_risk"] = round(_sur_corr, 4)
                _fd_sm = compute_freshness_decay(fresh_tier[0])
                _egw_sm = 3.0 if (_j_reg == "USA" and _j_dly == 0) else (1.8 if _j_reg in _UNCOVERED_PYRAMID_REGIONS else 1.0)
                if _j_reg == "USA" and _j_dly == 0:
                    _d0_dead_ds = {
                        "ai_news_scores", "social_sent_score", "acquisition_model", "other545", "model68",
                        "forward_beta_risk", "event_sentiment_signals", "model267", "news_sentiment_nlp", "news_sentiment_transfer",
                    }
                    _j_neut_u = str(sett.get("neutralization") or "").strip().upper()
                    if _j_neut_u in ("CROWDING", "FAST", "REVERSION_AND_MOMENTUM"):
                        _egw_sm *= 1.15
                    if _j_ds.strip().lower() in _d0_dead_ds:
                        _egw_sm *= 0.55
                _job_copy["ev_score"] = compute_eiv_priority_score(_sur_pass, _sur_corr, _fd_sm, _egw_sm)
                _job_copy["triage_tier"] = _t_tier_n
                if prefer_quick_only:
                    _js = dict(_job_copy.get("settings") or {})
                    if _j_reg == "USA" and _j_dly == 0:
                        continue
                    _js["simulationMode"] = "QUICK"
                    _job_copy["settings"] = _js
                    _job_copy["stage"] = "AI_TUNED_QUICK"
                elif drain_oldest or force_quick_d1:
                    _js = dict(_job_copy.get("settings") or {})
                    if not (_j_reg == "USA" and _j_dly == 0):
                        _js["simulationMode"] = "QUICK"
                        _job_copy["settings"] = _js
                        _job_copy["stage"] = "AI_TUNED_QUICK"
                _eff_js = _job_copy.get("settings") or sett
                local_seen.add(chash)
                _expr_norm_k = (_j_reg, _j_dly, re.sub(r"\s+", "", str(expr or "").lower()))
                if _expr_norm_k in seen_expr_canon:
                    continue
                seen_expr_canon.add(_expr_norm_k)
                _gkey = (_eff_js["region"], _eff_js["universe"], _eff_js["delay"], _eff_js["simulationMode"])
                group_counts[_gkey] = group_counts.get(_gkey, 0) + 1
                pending.append((fresh_tier, prio, _eff_orth, batch_id, parent_id, chash, _job_copy))
            if (not _file_has_unseen_hash) and _bf_stat_sig is not None:
                _EXHAUSTED_FILE_CACHE[_bf_cache_k] = _bf_stat_sig
            elif _bf_stat_sig is not None:
                _FILE_REGIONS_CACHE[_bf_cache_k] = (_bf_stat_sig, frozenset(_file_unseen_regions))

        _blended_arm_mults: dict[str, float] = {}
        try:
            from worldquant_brain.marginal_usd_allocator import load_cached_blended_marginal_multipliers
            _blended_arm_mults = load_cached_blended_marginal_multipliers(target_dir.parent)
        except Exception:
            _blended_arm_mults = {}
        for _j_idx_b, _p_tup in enumerate(pending):
            if _blended_arm_mults and isinstance(_p_tup[6], dict):
                _jb_d = _p_tup[6]
                _jb_s = _jb_d.get("settings") if isinstance(_jb_d.get("settings"), Mapping) else {}
                _jb_tilt = _infer_blended_arm_tilt(
                    str(_jb_s.get("region") or "USA"),
                    int(_jb_s.get("delay") if _jb_s.get("delay") is not None else 1),
                    str(_jb_d.get("dataset_id") or ""),
                    str(_jb_d.get("expression") or ""),
                    _blended_arm_mults,
                )
                if _jb_tilt != 1.0 and "ev_score" in _jb_d:
                    _jb_d["ev_score"] = round(float(_jb_d["ev_score"]) * _jb_tilt, 6)
        if not pending:
            return []

        def _usa_d0_expert_gap_tier(job_d: Mapping[str, Any]) -> int:
            _js_d = job_d.get("settings") if isinstance(job_d.get("settings"), Mapping) else {}
            _r_d = str(_js_d.get("region") or "").upper()
            _d_raw = _js_d.get("delay")
            _d_i = int(_d_raw) if _d_raw is not None else 1
            if _r_d != "USA" or _d_i != 0:
                return 0
            _ds_l = str(job_d.get("dataset_id") or "").lower()
            _th_l = str(job_d.get("theme") or job_d.get("category") or "").lower()
            _ex_l = str(job_d.get("expression") or "").lower()
            if any(k in _th_l for k in ("pv", "fundamental")) or any(k in _ds_l for k in ("pv", "fnd", "fund")) or any(k in _ex_l for k in ("close", "vwap", "returns", "cashflow", "assets", "ebitda", "operating_income", "sales", "equity", "debt")):
                return 2
            return 1

        def _triage_tier_rank(job_d: Mapping[str, Any]) -> int:
            _tt = str(job_d.get("triage_tier") or "NEW").upper()
            if _tt in ("A", "NEW"):
                return 2
            if _tt == "B":
                return 1
            return 0

        try:
            from worldquant_brain.catalog_value_prior import (
                compute_catalog_value_multiplier as _cvm_pl,
                get_osmosis_scope_boost as _gosb_pl,
            )
        except Exception as _cvm_imp_exc:
            _logger.debug("catalog_value_prior import skipped in pool loader: %s", _cvm_imp_exc)
            _cvm_pl = None
            _gosb_pl = None
        _osm_boost_cache: dict[tuple[str, int], float] = {}

        def _joint_emv_score(job_d: Mapping[str, Any], fresh_val: tuple[Any, ...]) -> float:
            ev_v = float(job_d.get("ev_score") or 0.0)
            _js_e = job_d.get("settings") if isinstance(job_d.get("settings"), Mapping) else {}
            _pp_ok = bool(job_d.get("power_pool_eligible") or str(job_d.get("track") or "").upper() == "POWER_POOL_PURE")
            if not _pp_ok:
                _op_n = job_d.get("operator_count")
                _fl_n = job_d.get("field_count")
                if _op_n is not None and _fl_n is not None and int(_op_n) <= 8 and int(_fl_n) <= 3:
                    _pp_ok = True
            _pp_mult = 1.45 if _pp_ok else 1.0
            _r_e = str(_js_e.get("region") or "").upper()
            if _r_e in ("CHN", "DEU", "GLB", "ASI", "JPN"):
                _sc_mult = 2.2
            elif _r_e in ("EUR", "GBR", "USA"):
                _sc_mult = 1.3
            elif _r_e == "IND":
                _sc_mult = 0.75
            else:
                _sc_mult = 1.0
            _ds_val_mult = 1.0
            if _cvm_pl is not None and _gosb_pl is not None:
                try:
                    _dly_pl = int(_js_e.get("delay") if _js_e.get("delay") is not None else 1)
                    _ob_k = (_r_e, _dly_pl)
                    _ob_v = _osm_boost_cache.get(_ob_k)
                    if _ob_v is None:
                        _ob_v = _gosb_pl(_r_e, _dly_pl)
                        _osm_boost_cache[_ob_k] = _ob_v
                    _ds_val_mult = _cvm_pl(
                        _r_e,
                        _dly_pl,
                        str(job_d.get("dataset_id") or ""),
                        str(job_d.get("expression") or ""),
                        min_mult=0.85,
                        max_mult=1.25,
                        exempt_usa_d0_penalty=True,
                    ) * _ob_v
                except Exception as _cvm_exc:
                    _logger.debug("catalog_value_prior pool loader skipped: %s", _cvm_exc)
                    _ds_val_mult = 1.0
            return round(ev_v * _pp_mult * _sc_mult * _ds_val_mult, 4)

        def _unified_priority_score(job_d: Mapping[str, Any], fresh_val: tuple[Any, ...]) -> float:
            _base_emv = _joint_emv_score(job_d, fresh_val)
            _d0_tier = _usa_d0_expert_gap_tier(job_d)
            _d0_bonus = 1.60 if _d0_tier == 2 else (1.25 if _d0_tier == 1 else 1.0)
            return round(_base_emv * _d0_bonus, 4)

        pending.sort(
            key=lambda t: (
                _unified_priority_score(t[6], t[0]),
                _triage_tier_rank(t[6]),
                t[0][0],
                t[1],
                round(1.0 - float(t[6].get("surrogate_corr_risk") or 0.0), 4),
                t[2],
                t[0][1],
                t[3],
            ),
            reverse=True,
        )
        _top_date = pending[0][0][0]
        _sig_stats: dict[tuple[str, str, int, str], dict[str, Any]] = {}
        _sig_core_counts: dict[tuple[str, str, int, str], dict[str, int]] = {}
        for _fresh, _prio, _orth, _bid, _pid, _ch, job in pending:
            s = job["settings"]
            sig = (s["region"], s["universe"], s["delay"], s["simulationMode"])
            cc_map = _sig_core_counts.setdefault(sig, {})
            csig = core_signal_signature(job["expression"])
            if csig and cc_map.get(csig, 0) >= 2:
                continue
            if csig:
                cc_map[csig] = cc_map.get(csig, 0) + 1
            st_rec = _sig_stats.setdefault(
                sig,
                {"count": 0, "max_fresh": _fresh, "max_prio": _prio, "has_top_date": False},
            )
            st_rec["count"] += 1
            if _fresh[0] == _top_date:
                st_rec["has_top_date"] = True

        _min_full = eff_limit
        _last_reg = _LAST_DISPATCHED_REG_BY_DB.get(_db_cache_k, "")

        def _sig_rank(kv: tuple[tuple[str, str, int, str], dict[str, Any]]) -> tuple[Any, ...]:
            _p420_tag = "P420_EXPERT_GAP_D0_PRIORITY"
            _ = _p420_tag
            sig, info = kv
            reg = sig[0]
            dly = int(sig[2])
            sim_m = str(sig[3] or "FULL").strip().upper()
            reg_cap = eff_limit
            is_full = 1 if info["count"] >= min(reg_cap, _min_full) else 0
            is_eur_osmo_gap = 1 if (reg == "EUR" and dly == 1) else 0
            is_usa_d0_gap = 1 if (reg == "USA" and dly == 0) else 0
            rot_ok = 1 if (reg != _last_reg or len(_sig_stats) <= 1) else 0
            return (
                is_usa_d0_gap if is_full else 0,
                is_full,
                is_eur_osmo_gap if is_full else 0,
                1 if info["has_top_date"] else 0,
                rot_ok if is_full else 1,
                info["max_fresh"],
                info["max_prio"],
                info["count"],
            )

        anchor_sig = max(_sig_stats.items(), key=_sig_rank)[0] if _sig_stats else (
            pending[0][6]["settings"]["region"],
            pending[0][6]["settings"]["universe"],
            pending[0][6]["settings"]["delay"],
            pending[0][6]["settings"]["simulationMode"],
        )
        batch_cap = eff_limit

        selected: list[tuple[str, str, str, dict[str, Any]]] = []
        core_counts: dict[str, int] = {}
        for _fresh, _prio, _orth, batch_id, parent_id, chash, job in pending:
            s = job["settings"]
            sig = (s["region"], s["universe"], s["delay"], s["simulationMode"])
            if sig == anchor_sig:
                csig = core_signal_signature(job["expression"])
                if csig and core_counts.get(csig, 0) >= 2:
                    continue
                if _active_ast_pruner is not None:
                    _ast_ok, _ast_sim, _ast_ref = _active_ast_pruner.check(job["expression"])
                    if not _ast_ok:
                        _logger.debug("ASTFamilyPruner dropped ai_tuned candidate (sim=%.3f ref=%s)", _ast_sim, _ast_ref)
                        continue
                    _active_ast_pruner.add(job["expression"], item_id=chash[:12])
                if csig:
                    core_counts[csig] = core_counts.get(csig, 0) + 1
                selected.append((batch_id, parent_id, chash, job))
                if len(selected) >= batch_cap:
                    break

        now_iso = datetime.now(timezone.utc).isoformat()
        claimed_jobs: list[dict[str, Any]] = []
        _slow_lock_failed = False
        for _sl_try, _sl_wait in enumerate((0.15, 0.4, 0.8)):
            try:
                with conn:
                    conn.execute("BEGIN IMMEDIATE")
                    for batch_id, parent_id, chash, job in selected:
                        cur = conn.execute(
                            """
                            INSERT OR IGNORE INTO ai_tuned_ingest_history
                                (candidate_hash, parent_alpha_id, batch_id, expression, region, status, ingested_at)
                            VALUES (?, ?, ?, ?, ?, 'DISPATCHED', ?)
                            """,
                            (chash, parent_id, batch_id, job["expression"], job["settings"]["region"], now_iso),
                        )
                        if cur.rowcount == 1:
                            claimed_jobs.append(job)
                _slow_lock_failed = False
                break
            except sqlite3.OperationalError as _sl_exc:
                _logger.debug("slow pool BEGIN IMMEDIATE retry %d: %s", _sl_try + 1, _sl_exc)
                claimed_jobs.clear()
                _slow_lock_failed = True
                if _sl_try < 2:
                    time.sleep(_sl_wait)
        if _slow_lock_failed:
            return []
        if claimed_jobs:
            for _cj in claimed_jobs:
                _cjh = str(_cj.get("ai_tuned_hash") or "").strip()
                if _cjh:
                    seen_hashes.add(_cjh)
            _SEEN_HASHES_COUNT[_db_cache_k] = int((conn.execute("SELECT COUNT(*) FROM ai_tuned_ingest_history").fetchone() or [0])[0])
            _LAST_DISPATCHED_REG_BY_DB[_db_cache_k] = anchor_sig[0]
        return claimed_jobs


def get_ai_tuned_pool_stats(
    db_path: str | Path,
    *,
    pool_dir: str | Path | None = None,
) -> dict[str, int]:
    """Return counts of batch files, total valid candidates, already dispatched, and pending."""
    target_dir = Path(pool_dir) if pool_dir is not None else _DEFAULT_POOL_DIR
    batch_files = _iter_batch_files(target_dir)
    dispatched = 0
    seen_hashes: set[str] = set()
    db_p = Path(db_path)
    if db_p.exists():
        try:
            with closing(sqlite3.connect(str(db_p), timeout=3.0)) as conn:
                _ensure_history_table(conn)
                rows = conn.execute("SELECT candidate_hash FROM ai_tuned_ingest_history").fetchall()
                seen_hashes = {str(r[0]) for r in rows if r and r[0]}
                dispatched = len(seen_hashes)
        except Exception as _srm_exc:
            _logger.debug("Suppressed %s at ai_tuned_pool_loader.py:%d: %s", type(_srm_exc).__name__, 948, _srm_exc)
    total_valid = 0
    pending_count = 0
    local_seen: set[str] = set()
    for bf in batch_files:
        parsed_batch = _read_batch_json_safe(bf)
        if parsed_batch is None:
            continue
        _bid, items = parsed_batch
        for item in items:
            if not isinstance(item, Mapping):
                continue
            expr = str(item.get("expression") or "").strip()
            if not _is_gold_safe_expression(expr):
                continue
            sett = _sanitize_settings(item.get("settings") if isinstance(item.get("settings"), Mapping) else {})
            if _is_region_locked(sett["region"]):
                continue
            _toks_st = {t.lower() for t in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b(?!\s*\()", expr)}
            _apply_turnover_floor_if_raw_pv(expr, sett, _toks_st)
            chash = _candidate_hash(sett["region"], expr, sett["decay"], sett["neutralization"], sett["truncation"])
            if chash in local_seen:
                continue
            local_seen.add(chash)
            total_valid += 1
            if chash not in seen_hashes:
                pending_count += 1
    return {
        "batch_files": len(batch_files),
        "total_valid": total_valid,
        "dispatched": dispatched,
        "pending": pending_count,
    }


def prune_dispatched_ai_tuned_batches(
    db_path: str | Path,
    *,
    pool_dir: str | Path | None = None,
    max_age_days: int = 3,
    now_utc: datetime | None = None,
) -> list[str]:
    """Delete old `ai_tuned_batch_*.json` files older than `max_age_days` whose valid candidates are all DISPATCHED."""
    if os.getenv("BRAIN_ALLOW_AI_POOL_PRUNE", "0").strip().lower() not in ("1", "true", "yes"):
        return []
    target_dir = Path(pool_dir) if pool_dir is not None else _DEFAULT_POOL_DIR
    batch_files = _iter_batch_files(target_dir)
    if not batch_files:
        return []
    db_p = Path(db_path)
    if not db_p.exists():
        return []
    try:
        with closing(sqlite3.connect(str(db_p), timeout=3.0)) as conn:
            _ensure_history_table(conn)
            seen_hashes = {
                str(r[0])
                for r in conn.execute("SELECT candidate_hash FROM ai_tuned_ingest_history").fetchall()
                if r and r[0]
            }
    except Exception:
        return []

    ref_now = (now_utc or datetime.now(timezone.utc)).timestamp()
    cutoff_sec = max(1, int(max_age_days)) * 86400.0
    pruned: list[str] = []
    for bf in batch_files:
        if bf.name == _MASTER_BATCH_FILENAME:
            continue
        try:
            age_sec = ref_now - bf.stat().st_mtime
            if age_sec < cutoff_sec:
                continue
            parsed_batch = _read_batch_json_safe(bf)
        except Exception:
            continue
        items = parsed_batch[1] if parsed_batch is not None else []
        valid_hashes: list[str] = []
        for item in items:
            if not isinstance(item, Mapping):
                continue
            expr = str(item.get("expression") or "").strip()
            if not _is_gold_safe_expression(expr):
                continue
            sett = _sanitize_settings(item.get("settings") if isinstance(item.get("settings"), Mapping) else {})
            _toks_pr = {t.lower() for t in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b(?!\s*\()", expr)}
            _apply_turnover_floor_if_raw_pv(expr, sett, _toks_pr)
            valid_hashes.append(
                _candidate_hash(sett["region"], expr, sett["decay"], sett["neutralization"], sett["truncation"])
            )
        if valid_hashes and all(h in seen_hashes for h in valid_hashes):
            try:
                bf.unlink()
                pruned.append(bf.name)
            except OSError as _exc_l1215:
                _logger.debug("Suppressed %s at ai_tuned_pool_loader.py:1215: %s", type(_exc_l1215).__name__, _exc_l1215)
    return pruned


def release_unsimulated_ai_tuned(db_path: str | Path, hashes: list[str] | tuple[str, ...] | set[str]) -> int:
    """Release transient 429/AUTH_FAILED ai_tuned_ingest_history entries so unsimulated alphas retry later."""
    _EXHAUSTED_FILE_CACHE.clear()
    clean = [str(h or "").strip() for h in hashes if str(h or "").strip()]
    if not clean:
        return 0
    db_p = Path(db_path)
    if not db_p.exists():
        return 0
    try:
        with closing(sqlite3.connect(str(db_p), timeout=5.0)) as conn:
            conn.execute("PRAGMA busy_timeout=5000")
            _ensure_history_table(conn)
            with conn:
                cur = conn.executemany(
                    "DELETE FROM ai_tuned_ingest_history WHERE candidate_hash = ?",
                    [(h,) for h in clean],
                )
            _db_k_rel = str(db_p.resolve())
            if _db_k_rel in _SEEN_HASHES_CACHE:
                for h in clean:
                    _SEEN_HASHES_CACHE[_db_k_rel].discard(h)
                _SEEN_HASHES_COUNT[_db_k_rel] = len(_SEEN_HASHES_CACHE[_db_k_rel])
            return int(cur.rowcount or 0)
    except Exception as exc:
        _logger.debug("release_unsimulated_ai_tuned skipped: %s", exc)
        return 0

_P334_UNBLOCK_RESERVE_AND_AI_POOL_PRIORITY = True
