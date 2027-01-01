"""Core-signal skeleton normalization, cross-region field validation, and correlation immunity tracker."""
from __future__ import annotations

import logging
_logger = logging.getLogger(__name__)
import json
import os
import re
import sqlite3
import threading
import time
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import Any, Mapping, Sequence

from quant_core.db import managed_connection
from worldquant_brain.expr_kernel import (
    extract_data_fields as _ek_extract_data_fields,
    extract_local_vars as _ek_extract_local_vars,
    split_last_semicolon_stmt as _ek_split_last_semicolon_stmt,
    strip_outer_parens as _ek_strip_outer_parens,
    try_parse_ast as _ek_try_parse_ast,
)
from worldquant_brain.fastexpr_linter import _split_top_args

_CI_CACHE_LOCK = threading.Lock()
_FIELD_INDEX_MEM_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_TRACKER_SNAP_CACHE: dict[tuple[Any, ...], tuple[float, dict[str, Any]]] = {}
_P432_CORR_IMMUNE_WRAPPER_AND_REPEAT_NEUT_GUARD = True

COSMETIC_WRAPPER_OPS: frozenset[str] = frozenset({
    "rank",
    "winsorize",
    "quantile",
    "zscore",
    "scale",
    "signed_power",
    "ts_decay_linear",
    "ts_target_tvr_decay",
    "ts_target_tvr_hump",
    "hump",
    "ts_mean",
    "group_rank",
    "group_neutralize",
    "group_scale",
    "group_zscore",
    "group_backfill",
    "normalize",
    "truncate",
    "reverse",
    "ts_backfill",
    "ts_scale",
    "ts_quantile",
    "sigmoid",
    "tanh",
    "tail",
    "pasteurize",
})

ORTHOG_OPS: frozenset[str] = frozenset({
    "vector_neut",
    "ts_regression",
    "group_mean",
    "regression_neut",
})

UNIVERSAL_BASE_FIELDS: frozenset[str] = frozenset({
    "open",
    "high",
    "low",
    "close",
    "vwap",
    "volume",
    "adv20",
    "returns",
    "cap",
    "sharesout",
    "split",
    "dividend",
    "assets",
    "assets_curr",
    "debt",
    "debt_lt",
    "equity",
    "liabilities",
    "sales",
    "revenue",
    "operating_income",
    "ebitda",
    "cashflow_op",
    "capex",
    "eps",
    "sector",
    "industry",
    "subindustry",
    "market",
    "country",
    "exchange",
    "currency",
    "true",
    "false",
    "nan",
    "inf",
})

_NON_FIELD_PARAM_WORDS: frozenset[str] = frozenset({
    "std",
    "lag",
    "rettype",
    "hump",
    "lambda_min",
    "lambda_max",
    "target_tvr",
    "driver",
    "gaussian",
    "uniform",
    "cauchy",
    "filter",
    "scale",
    "longscale",
    "shortscale",
    "days",
    "range",
    "buckets",
    "skip",
    "constant",
    "pct",
    "threshold",
    "sigma",
    "mode",
})

_P612_CORR_IMMUNE_LOCAL_VAR_AND_MULTISTMT_AST = True
_OP_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_ASSIGN_LHS_RE = re.compile(r"(?:^|;)\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)")


def _last_top_level_stmt(expr: str) -> str:
    _, tail = _ek_split_last_semicolon_stmt(expr)
    return tail


def _strip_outer_parens(expr: str) -> str:
    return _ek_strip_outer_parens(expr)


def strip_cosmetic_wrappers(expr: str) -> str:
    """Recursively unwrap outer monotonic/cosmetic transforms to expose the underlying signal."""
    cur = _strip_outer_parens(expr)
    for _ in range(16):
        cur = _strip_outer_parens(cur)
        if not cur:
            break
        if cur.startswith("-"):
            nxt = _strip_outer_parens(cur[1:].strip())
            if nxt != cur:
                cur = nxt
                continue
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\(", cur)
        if not m or not cur.endswith(")"):
            break
        op_name = m.group(1).lower()
        open_idx = cur.find("(")
        depth = 0
        closes_at_end = False
        for i in range(open_idx, len(cur)):
            ch = cur[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    closes_at_end = (i == len(cur) - 1)
                    break
        if not closes_at_end or op_name not in COSMETIC_WRAPPER_OPS:
            break
        inner = cur[open_idx + 1 : -1].strip()
        args = _split_top_args(inner)
        if not args:
            break
        cur = args[0].strip()
    return cur


def core_signal_signature(expr: str) -> str:
    """Return a whitespace/number-normalized core signal signature invariant to cosmetic wrappers."""
    core = strip_cosmetic_wrappers(expr)
    compact = re.sub(r"\s+", "", core).lower()
    return _NUM_RE.sub("N", compact)


def extract_data_fields(expr: str) -> list[str]:
    """Return ordered unique non-operator identifiers used as data fields in expr."""
    s = str(expr or "")
    parsed, _ = _ek_try_parse_ast(s)
    if parsed is not None:
        return [
            f for f in _ek_extract_data_fields(s)
            if f not in _NON_FIELD_PARAM_WORDS and not f.isdigit()
        ]
    ops = {o.lower() for o in _OP_RE.findall(s)}
    local_vars = set(_ek_extract_local_vars(s)) | {v.lower() for v in _ASSIGN_LHS_RE.findall(s)}
    out: list[str] = []
    seen: set[str] = set()
    for tok in _IDENT_RE.findall(s):
        low = tok.lower()
        if low in ops or low in local_vars or low in _NON_FIELD_PARAM_WORDS or low.isdigit():
            continue
        if low not in seen:
            seen.add(low)
            out.append(low)
    return out


def has_orthogonalization_op(expr: str) -> bool:
    """True when expr introduces a structural orthogonalizer or combines >=2 non-universal fields."""
    s = str(expr or "")
    ops = {o.lower() for o in _OP_RE.findall(s)}
    if ops & ORTHOG_OPS:
        return True
    fields = [f for f in extract_data_fields(s) if f not in UNIVERSAL_BASE_FIELDS]
    if len(fields) >= 2:
        return True
    all_non_group = [f for f in extract_data_fields(s) if f not in {"sector", "industry", "subindustry", "market", "country", "exchange", "currency", "true", "false", "nan", "inf"}]
    return len(fields) >= 1 and len(all_non_group) >= 3


def resolve_state_dir() -> Path:
    env_dir = (os.getenv("QUANT_LOCAL_STATE_DIR") or "").strip()
    if env_dir:
        return Path(env_dir)
    default_win = Path(r"C:\quant_envs\state")
    if default_win.exists():
        return default_win
    return Path(__file__).resolve().parents[1] / "data_persistence"


def load_region_field_index(
    cache_path: str | Path | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load known fields per region and quarantined (region, field) pairs without network calls."""
    import gzip

    state_dir = resolve_state_dir()
    fp = Path(cache_path) if cache_path is not None else (state_dir / "region_fields_cache.json")
    live_cat = (state_dir / "brain_live_catalog_full.json.gz") if cache_path is None else None
    db_p = Path(db_path) if (db_path and str(db_path) != ":memory:") else None

    def _fsig(p: Path | None) -> tuple[int, int] | None:
        if p is None:
            return None
        try:
            st = p.stat()
            return (int(st.st_size), int(st.st_mtime_ns))
        except OSError:
            return None

    cache_key = (
        str(fp.resolve()),
        _fsig(fp),
        str(live_cat.resolve()) if live_cat is not None else "",
        _fsig(live_cat),
        str(db_p.resolve()) if db_p is not None else "",
        _fsig(db_p),
        _fsig(Path(f"{db_p}-wal")) if db_p is not None else None,
    )
    with _CI_CACHE_LOCK:
        hit = _FIELD_INDEX_MEM_CACHE.get(cache_key)
        if hit is not None:
            return hit

    fields_by_region: dict[str, set[str]] = {}
    dataset_count_by_region: dict[str, int] = {}
    global_field_regions: dict[str, set[str]] = {}
    if fp.exists():
        try:
            raw = json.loads(fp.read_text(encoding="utf-8-sig"))
            regs = raw.get("regions") if isinstance(raw, Mapping) else {}
            if isinstance(regs, Mapping):
                for reg, ds_map in regs.items():
                    if not isinstance(ds_map, Mapping):
                        continue
                    ru = str(reg).strip().upper()
                    rset = fields_by_region.setdefault(ru, set())
                    dataset_count_by_region[ru] = max(dataset_count_by_region.get(ru, 0), len(ds_map))
                    for flist in ds_map.values():
                        if not isinstance(flist, list):
                            continue
                        for f in flist:
                            fl = str(f or "").strip()
                            if fl.lower().startswith("vec:"):
                                fl = fl[4:].strip()
                            fl_low = fl.lower()
                            if fl_low:
                                rset.add(fl_low)
                                global_field_regions.setdefault(fl_low, set()).add(ru)
        except Exception as _silent_exc:
            _logger.debug("Suppressed %s at corr_immune.py:293: %s", type(_silent_exc).__name__, _silent_exc)

    if cache_path is None:
        live_cat = state_dir / "brain_live_catalog_full.json.gz"
        if live_cat.exists():
            try:
                with gzip.open(live_cat, "rt", encoding="utf-8-sig") as gz_f:
                    cat = json.load(gz_f)
                fb = cat.get("fields_by_dataset") if isinstance(cat, Mapping) else {}
                if isinstance(fb, Mapping):
                    for flist in fb.values():
                        if not isinstance(flist, list):
                            continue
                        for item in flist:
                            if not isinstance(item, Mapping):
                                continue
                            fid = str(item.get("id") or "").strip().lower()
                            freg = str(item.get("region") or "").strip().upper()
                            if fid and freg:
                                global_field_regions.setdefault(fid, set()).add(freg)
            except Exception as _silent_exc:
                _logger.debug("Suppressed %s at corr_immune.py:314: %s", type(_silent_exc).__name__, _silent_exc)

    quarantined: set[tuple[str, str]] = set()
    if db_path and str(db_path) != ":memory:" and Path(db_path).exists():
        try:
            with managed_connection(str(db_path), timeout=4.0, readonly=True) as conn:
                tbls = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "afv2_quarantine" in tbls:
                    for (qkey,) in conn.execute(
                        "SELECT field_name FROM afv2_quarantine WHERE field_name LIKE 'fld:%'"
                    ).fetchall():
                        parts = str(qkey or "").split(":", 2)
                        if len(parts) == 3:
                            quarantined.add((parts[1].strip().upper(), parts[2].strip().lower()))
        except Exception as _silent_exc:
            _logger.debug("Suppressed %s at corr_immune.py:329: %s", type(_silent_exc).__name__, _silent_exc)

    result = {
        "fields_by_region": fields_by_region,
        "dataset_count_by_region": dataset_count_by_region,
        "global_field_regions": global_field_regions,
        "quarantined": quarantined,
    }
    with _CI_CACHE_LOCK:
        if len(_FIELD_INDEX_MEM_CACHE) >= 32:
            _FIELD_INDEX_MEM_CACHE.clear()
        _FIELD_INDEX_MEM_CACHE[cache_key] = result
    return result


_DATASET_PREFIX_RE = re.compile(
    r"^(?:(?:fnd|anl|mdl|nws|scl|snt|pv\d+|other|oth|risk|rsk|mac|ins|opt|est|actual|credit)\d*_|(?:historical_volatility|parkinson_volatility|implied_volatility|call_breakeven|put_breakeven|option_breakeven|beginning_cash_balance|bonus_share_rate)(?:_|\b))"
)


def is_expression_region_compatible(
    region: str,
    expr: str,
    field_index: Mapping[str, Any] | None,
) -> tuple[bool, str]:
    """Reject expressions referencing quarantined fields or fields unavailable in the target region."""
    if not isinstance(field_index, Mapping) or not field_index:
        return True, "NO_INDEX"
    reg_u = str(region or "USA").strip().upper() or "USA"
    fields = extract_data_fields(expr)
    if not fields:
        return True, "OK"
    quarantined = field_index.get("quarantined") or set()
    for f in fields:
        if (reg_u, f) in quarantined or ("ALL", f) in quarantined:
            return False, f"QUARANTINED_FIELD:{reg_u}:{f}"

    fields_by_reg = field_index.get("fields_by_region") or {}
    ds_counts = field_index.get("dataset_count_by_region") or {}
    global_regs = field_index.get("global_field_regions") or {}
    reg_fields = fields_by_reg.get(reg_u) or set()
    if not reg_fields:
        return True, "REGION_NOT_CACHED"

    raw_ds_cnt = ds_counts.get(reg_u, 0)
    try:
        reg_ds_cnt = 0 if isinstance(raw_ds_cnt, bool) or raw_ds_cnt is None else int(float(raw_ds_cnt))
    except (TypeError, ValueError, OverflowError):
        reg_ds_cnt = 0
    for f in fields:
        if f in UNIVERSAL_BASE_FIELDS or f in reg_fields:
            continue
        known_elsewhere = global_regs.get(f) or set()
        if known_elsewhere and reg_u not in known_elsewhere and reg_ds_cnt >= 4:
            return False, f"CROSS_REGION_FIELD_MISMATCH:{f}->{sorted(known_elsewhere)[:3]}"
        if reg_u in {"IND", "DEU", "EUR", "ASI", "GLB", "GBR", "JPN", "CHN"} and reg_ds_cnt >= 4 and _DATASET_PREFIX_RE.match(f):
            return False, f"SPARSE_REGION_FIELD_MISSING:{reg_u}:{f}"
    return True, "OK"


_OUTER_ORTHO_WRAPPERS: frozenset[str] = frozenset({
    "rank",
    "zscore",
    "winsorize",
    "quantile",
    "group_neutralize",
    "group_rank",
    "group_zscore",
    "group_scale",
    "scale",
    "normalize",
    "hump",
    "ts_decay_linear",
    "ts_target_tvr_decay",
    "trade_when",
    "signed_power",
    "tail",
    "sigmoid",
    "tanh",
})
_STRUCT_ORTHO_OPS: frozenset[str] = frozenset({
    "vector_neut",
    "regression_neut",
    "ts_regression",
})


def _split_top_level_args(arg_str: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    buf: list[str] = []
    for ch in arg_str:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
            continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _strip_top_level_numeric_scaling(s: str) -> str:
    cur = _strip_outer_parens(s)
    if cur.startswith("-") or cur.startswith("+"):
        return cur[1:].strip()
    depth = 0
    for i, ch in enumerate(cur):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif depth == 0 and ch in ("*", "/"):
            left = cur[:i].strip()
            right = cur[i + 1 :].strip()
            if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", left):
                return right
            if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", right):
                return left
            return cur
        elif depth == 0 and ch in ("+", "-") and i > 0:
            return cur
    return cur


def has_outer_orthogonalization_ast(expr: str, *, ops: frozenset[str] = _STRUCT_ORTHO_OPS) -> bool:
    cur = _strip_top_level_numeric_scaling(_last_top_level_stmt(str(expr or "")))
    if not cur:
        return False
    m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\(", cur)
    if not m or not cur.endswith(")"):
        return False
    open_idx = cur.find("(")
    depth = 0
    closes_at_end = False
    for idx in range(open_idx, len(cur)):
        ch = cur[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                closes_at_end = (idx == len(cur) - 1)
                break
    if not closes_at_end:
        return False
    fn = m.group(1).lower()
    args_raw = cur[open_idx + 1 : -1]
    if fn in ops:
        return True
    if fn not in _OUTER_ORTHO_WRAPPERS:
        return False
    args = _split_top_level_args(args_raw)
    if not args:
        return False
    if fn == "trade_when" and len(args) >= 2:
        return has_outer_orthogonalization_ast(args[1], ops=ops)
    return has_outer_orthogonalization_ast(args[0], ops=ops)


class CorrImmuneTracker:
    """Track historical PROD/SELF correlation failures by (region, core_signal) and primary field."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = str(db_path) if db_path else ""
        self.corr_fail_counts: Counter[tuple[str, str]] = Counter()
        self.submitted_counts: Counter[tuple[str, str]] = Counter()
        self.pending_elite_counts: Counter[tuple[str, str]] = Counter()
        self.tried_corr_neuts: dict[tuple[str, str], set[str]] = {}
        self.field_corr_fails: Counter[tuple[str, str]] = Counter()
        self.field_submitted: Counter[tuple[str, str]] = Counter()
        self.field_pending_elites: Counter[tuple[str, str]] = Counter()
        if self.db_path and self.db_path != ":memory:" and Path(self.db_path).exists():
            self.reload(use_cache=True)

    @staticmethod
    def _parse_region(raw_reg: Any, settings_json: Any, fallback: str = "") -> str:
        r = str(raw_reg or "").strip().upper()
        if r and r not in ("UNK", "UNKNOWN", "NONE"):
            return r
        if settings_json:
            try:
                parsed = json.loads(str(settings_json))
                if isinstance(parsed, dict):
                    sr = str(parsed.get("region") or "").strip().upper()
                    if sr and sr not in ("UNK", "UNKNOWN", "NONE"):
                        return sr
            except Exception as _silent_exc:
                _logger.debug("Suppressed %s at corr_immune.py:413: %s", type(_silent_exc).__name__, _silent_exc)
        fb = str(fallback or "").strip().upper()
        return fb if fb else "ANY"

    def reload(self, *, use_cache: bool = False) -> None:
        self.corr_fail_counts.clear()
        self.submitted_counts.clear()
        self.pending_elite_counts.clear()
        self.tried_corr_neuts.clear()
        self.field_corr_fails.clear()
        self.field_submitted.clear()
        self.field_pending_elites.clear()
        if not self.db_path or self.db_path == ":memory:" or not Path(self.db_path).exists():
            return
        db_p = Path(self.db_path)
        def _dbsig(p: Path) -> tuple[int, int] | None:
            try:
                st = p.stat()
                return (int(st.st_size), int(st.st_mtime_ns))
            except OSError:
                return None
        ckey = (str(db_p.resolve()), _dbsig(db_p), _dbsig(Path(f"{db_p}-wal")))
        now_m = time.monotonic()
        if use_cache:
            with _CI_CACHE_LOCK:
                cached = _TRACKER_SNAP_CACHE.get(ckey)
                if cached is not None and (now_m - cached[0]) < 45.0:
                    snap = cached[1]
                    self.corr_fail_counts.update(snap["corr_fail_counts"])
                    self.submitted_counts.update(snap["submitted_counts"])
                    self.pending_elite_counts.update(snap["pending_elite_counts"])
                    self.tried_corr_neuts.update({k: set(v) for k, v in snap["tried_corr_neuts"].items()})
                    self.field_corr_fails.update(snap["field_corr_fails"])
                    self.field_submitted.update(snap["field_submitted"])
                    self.field_pending_elites.update(snap["field_pending_elites"])
                    return
        try:
            with managed_connection(self.db_path, timeout=5.0, readonly=True) as conn:
                self._load_from_conn(conn)
            snap = {
                "corr_fail_counts": Counter(self.corr_fail_counts),
                "submitted_counts": Counter(self.submitted_counts),
                "pending_elite_counts": Counter(self.pending_elite_counts),
                "tried_corr_neuts": {k: set(v) for k, v in self.tried_corr_neuts.items()},
                "field_corr_fails": Counter(self.field_corr_fails),
                "field_submitted": Counter(self.field_submitted),
                "field_pending_elites": Counter(self.field_pending_elites),
            }
            with _CI_CACHE_LOCK:
                if len(_TRACKER_SNAP_CACHE) >= 16:
                    _TRACKER_SNAP_CACHE.clear()
                _TRACKER_SNAP_CACHE[ckey] = (time.monotonic(), snap)
        except Exception as _silent_exc:
            _logger.debug("Suppressed %s at corr_immune.py:466: %s", type(_silent_exc).__name__, _silent_exc)

    def _load_from_conn(self, conn: sqlite3.Connection) -> None:
        tbls = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        seen_alpha_ids: set[str] = set()

        def _ingest(aid: str, expr: str, status_u: str, reg_u: str, neut_u: str) -> None:
            if aid and (aid, status_u) in seen_alpha_ids:
                return
            if aid:
                seen_alpha_ids.add((aid, status_u))
            csig = core_signal_signature(expr)
            if not csig:
                return
            regs = (reg_u,) if reg_u != "ANY" else ("ANY",)
            non_base_fields = [f for f in extract_data_fields(expr) if f not in UNIVERSAL_BASE_FIELDS]
            if status_u == "SUBMITTED":
                for rk in regs:
                    self.submitted_counts[(rk, csig)] += 1
                    for f in non_base_fields[:3]:
                        self.field_submitted[(rk, f)] += 1
            elif status_u in ("PENDING", "STALE_PENDING_REVIEW"):
                for rk in regs:
                    self.pending_elite_counts[(rk, csig)] += 1
                    for f in non_base_fields[:3]:
                        self.field_pending_elites[(rk, f)] += 1
            elif status_u == "FAILED_CORR":
                for rk in regs:
                    self.corr_fail_counts[(rk, csig)] += 1
                    if neut_u:
                        self.tried_corr_neuts.setdefault((rk, csig), set()).add(neut_u)
                    for f in non_base_fields[:3]:
                        self.field_corr_fails[(rk, f)] += 1

        if "brain_candidate_pool" in tbls:
            has_q = "qualified_alpha_archive" in tbls
            has_a = "alphas" in tbls
            has_f = "funnel_reference_db" in tbls
            joins: list[str] = []
            sels = ["p.alpha_id", "p.expression", "UPPER(COALESCE(p.status,''))"]
            reg_exprs: list[str] = []
            sett_exprs: list[str] = []
            if has_q:
                q_cols = {r[1] for r in conn.execute("PRAGMA table_info(qualified_alpha_archive)").fetchall()}
                if "alpha_id" in q_cols and "settings_json" in q_cols:
                    joins.append("LEFT JOIN qualified_alpha_archive q ON q.alpha_id = p.alpha_id")
                    sett_exprs.append("q.settings_json")
            f_has_reason = False
            if has_f:
                f_cols = {r[1] for r in conn.execute("PRAGMA table_info(funnel_reference_db)").fetchall()}
                if "alpha_id" in f_cols and "settings_json" in f_cols:
                    joins.append("LEFT JOIN funnel_reference_db f ON f.alpha_id = p.alpha_id")
                    sett_exprs.append("f.settings_json")
                    f_has_reason = "reason" in f_cols
            a_reason_exprs: list[str] = []
            if has_a:
                a_cols = {r[1] for r in conn.execute("PRAGMA table_info(alphas)").fetchall()}
                if ("brain_alpha_id" in a_cols or "alpha_id" in a_cols) and "region" in a_cols:
                    a_id_col = "COALESCE(a.brain_alpha_id, a.alpha_id)" if {"brain_alpha_id", "alpha_id"}.issubset(a_cols) else ("a.brain_alpha_id" if "brain_alpha_id" in a_cols else "a.alpha_id")
                    joins.append(f"LEFT JOIN alphas a ON {a_id_col} = p.alpha_id")
                    reg_exprs.append("a.region")
                    if "rejection_reason" in a_cols:
                        a_reason_exprs.append("COALESCE(a.rejection_reason, '')")
                    if "rejection_code" in a_cols:
                        a_reason_exprs.append("COALESCE(a.rejection_code, '')")
            if f_has_reason:
                a_reason_exprs.append("COALESCE(f.reason, '')")
            reason_sel = " || ';' || ".join(a_reason_exprs) if a_reason_exprs else "''"
            sels.append(f"COALESCE({', '.join(reg_exprs)}, '')" if reg_exprs else "''")
            sels.append(f"COALESCE({', '.join(sett_exprs)}, '')" if sett_exprs else "''")
            sels.append(reason_sel)
            sql = (
                f"SELECT {', '.join(sels)} FROM brain_candidate_pool p {' '.join(joins)} "
                "WHERE UPPER(COALESCE(p.status,'')) IN ('SUBMITTED', 'FAILED_CORR', 'FAILED_CHECKS') "
                "OR (UPPER(COALESCE(p.status,'')) IN ('PENDING', 'STALE_PENDING_REVIEW') AND COALESCE(p.sharpe, 0.0) >= 1.50 AND COALESCE(p.fitness, 0.0) >= 0.90)"
            )
            _corr_reason_tokens = ("PROD_CORR", "PRODUCTION_CORR", "SELF_CORR", "PP_CORR", "POWER_POOL_CORR", "CLUSTER_TEST")
            for aid, expr, st_u, raw_r, sjson, rsn_blob in conn.execute(sql).fetchall():
                eff_st = str(st_u or "")
                if eff_st == "FAILED_CHECKS":
                    rsn_u = str(rsn_blob or "").upper()
                    if any(tok in rsn_u for tok in _corr_reason_tokens):
                        eff_st = "FAILED_CORR"
                    else:
                        continue
                reg_u = self._parse_region(raw_r, sjson, "")
                neut_u = ""
                if sjson:
                    try:
                        neut_u = str((json.loads(sjson) or {}).get("neutralization") or "").strip().upper()
                    except Exception:
                        neut_u = ""
                _ingest(str(aid or ""), str(expr or ""), eff_st, reg_u, neut_u)

        if "funnel_reference_db" in tbls:
            f_tbl_cols = {r[1] for r in conn.execute("PRAGMA table_info(funnel_reference_db)").fetchall()}
            _corr_reason_tokens = ("PROD_CORR", "PRODUCTION_CORR", "SELF_CORR", "PP_CORR", "POWER_POOL_CORR", "CLUSTER_TEST")
            if "reason" in f_tbl_cols:
                f_rows = conn.execute(
                    "SELECT alpha_id, expression, UPPER(COALESCE(outcome,'')), settings_json, COALESCE(reason,'') "
                    "FROM funnel_reference_db WHERE UPPER(COALESCE(outcome,'')) IN ('SUBMITTED', 'FAILED_CORR', 'FAILED_CHECKS')"
                ).fetchall()
            else:
                f_rows = [
                    (r[0], r[1], r[2], r[3], "")
                    for r in conn.execute(
                        "SELECT alpha_id, expression, UPPER(COALESCE(outcome,'')), settings_json "
                        "FROM funnel_reference_db WHERE UPPER(COALESCE(outcome,'')) IN ('SUBMITTED', 'FAILED_CORR')"
                    ).fetchall()
                ]
            for aid, expr, outc, sjson, rsn_str in f_rows:
                eff_outc = str(outc or "")
                if eff_outc == "FAILED_CHECKS":
                    rsn_u = str(rsn_str or "").upper()
                    if any(tok in rsn_u for tok in _corr_reason_tokens):
                        eff_outc = "FAILED_CORR"
                    else:
                        continue
                reg_u = self._parse_region("", sjson, "")
                neut_u = ""
                if sjson:
                    try:
                        neut_u = str((json.loads(sjson) or {}).get("neutralization") or "").strip().upper()
                    except Exception:
                        neut_u = ""
                _ingest(str(aid or ""), str(expr or ""), eff_outc, reg_u, neut_u)

    def corr_counts_for(self, region: str, expr: str) -> tuple[int, int, set[str]]:
        reg_u = str(region or "USA").strip().upper() or "USA"
        csig = core_signal_signature(expr)
        if not csig:
            return 0, 0, set()
        fails = self.corr_fail_counts.get((reg_u, csig), 0) + self.corr_fail_counts.get(("ANY", csig), 0)
        subs = self.submitted_counts.get((reg_u, csig), 0) + self.submitted_counts.get(("ANY", csig), 0)
        neuts = set(self.tried_corr_neuts.get((reg_u, csig), ())) | set(self.tried_corr_neuts.get(("ANY", csig), ()))
        return fails, subs, neuts

    def should_block_candidate(
        self,
        region: str,
        expr: str,
        *,
        is_rescue: bool = False,
        neutralization: str = "",
    ) -> tuple[bool, str]:
        """Block cosmetic clones of SUBMITTED/FAILED_CORR signals while sparing genuinely new orthogonal rescue."""
        fails, subs, tried_neuts = self.corr_counts_for(region, expr)
        reg_u = str(region or "USA").strip().upper() or "USA"
        csig = core_signal_signature(expr)
        pend_elites = (self.pending_elite_counts.get((reg_u, csig), 0) + self.pending_elite_counts.get(("ANY", csig), 0)) if csig else 0
        neut_u = str(neutralization or "").strip().upper()
        novel_neut = bool(neut_u and neut_u not in tried_neuts and neut_u in {"CROWDING", "STATISTICAL", "FAST", "SLOW_AND_FAST", "REVERSION_AND_MOMENTUM"})
        has_struct_orth = has_outer_orthogonalization_ast(expr)
        has_vec_neut = has_outer_orthogonalization_ast(expr, ops=frozenset({"vector_neut"}))
        non_base_f = [f for f in extract_data_fields(expr) if f not in UNIVERSAL_BASE_FIELDS]
        for nf in non_base_f[:3]:
            nf_fc = self.field_corr_fails.get((reg_u, nf), 0) + self.field_corr_fails.get(("ANY", nf), 0)
            nf_sub = self.field_submitted.get((reg_u, nf), 0) + self.field_submitted.get(("ANY", nf), 0)
            nf_pend = self.field_pending_elites.get((reg_u, nf), 0) + self.field_pending_elites.get(("ANY", nf), 0)
            if (nf_fc >= 4 or nf_sub >= 2 or nf_pend >= 2) and not has_struct_orth:
                return True, f"OVER_CORRELATED_FIELD({nf}:fc={nf_fc},sub={nf_sub},pend={nf_pend})"
            if nf_fc >= 6 and not (novel_neut and has_vec_neut):
                return True, f"FIELD_CORR_EXHAUSTED({nf}:{nf_fc})"
        if subs >= 1:
            if not is_rescue or not has_vec_neut:
                return True, f"CORE_ALREADY_SUBMITTED({subs})"
        if pend_elites >= 1:
            if not has_outer_orthogonalization_ast(expr, ops=frozenset({"vector_neut", "ts_regression"})):
                return True, f"CORE_PENDING_ELITE_EXISTS({pend_elites})"
        if fails == 0:
            return False, "OK"
        if neut_u and neut_u in tried_neuts and (fails >= 2 or not has_struct_orth):
            return True, f"REPEAT_FAILED_CORR_NEUT({neut_u}:{fails})"
        has_orthog = has_orthogonalization_op(expr)
        if not is_rescue:
            if fails >= 1 and not has_vec_neut:
                return True, f"CORE_FAILED_CORR({fails})"
        elif fails >= 1 and not has_struct_orth and not novel_neut:
            return True, f"RESCUE_COSMETIC_CORR_CLONE({fails})"
        if fails >= 2:
            if not has_vec_neut and not novel_neut:
                return True, f"COSMETIC_CORR_CLONE({fails})"
        if fails >= 5:
            if fails >= 6 or not (novel_neut and has_vec_neut):
                return True, f"EXHAUSTED_CORR_CLUSTER({fails})"
        if fails >= 4 and not (has_vec_neut and has_orthog):
            return True, f"EXHAUSTED_CORR_CLUSTER({fails})"
        return False, "OK"

    def dataset_corr_penalty(self, region: str, fields: Sequence[str] | None) -> float:
        """Return a penalty score (>= 0) reflecting repeated FAILED_CORR hits on a dataset's fields."""
        if not fields:
            return 0.0
        field_iter: Sequence[str] = [fields] if isinstance(fields, str) else fields
        reg_u = str(region or "USA").strip().upper() or "USA"
        total_fails = 0
        total_subs = 0
        for f in field_iter:
            fl = str(f or "").strip()
            if fl.lower().startswith("vec:"):
                fl = fl[4:].strip()
            fl = fl.lower()
            if not fl or fl in UNIVERSAL_BASE_FIELDS:
                continue
            total_fails += self.field_corr_fails.get((reg_u, fl), 0) + self.field_corr_fails.get(("ANY", fl), 0)
            total_subs += self.field_submitted.get((reg_u, fl), 0) + self.field_submitted.get(("ANY", fl), 0)
        if total_fails <= total_subs * 2:
            return 0.0
        excess = total_fails - total_subs * 2
        return min(3.5, 0.25 * excess)


def purge_stale_corr_clones(db_path: str | Path) -> int:
    """Mark already-queued cosmetic FAILED_CORR clones in afv2_queue as SKIPPED_CORR_CLONE."""
    db_p = Path(db_path)
    if str(db_path) == ":memory:" or not db_p.exists():
        return 0
    tracker = CorrImmuneTracker(db_p)
    skipped_ids: list[int] = []
    try:
        with managed_connection(str(db_p), immediate_write=True) as conn:
            tbls = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "afv2_queue" not in tbls:
                return 0
            rows = conn.execute(
                "SELECT id, region, queue_type, archetype, expression, settings_json "
                "FROM afv2_queue WHERE status = 'PENDING'"
            ).fetchall()
            for row_id, reg, qtype, arch, expr, sjson in rows:
                neut = ""
                if sjson:
                    try:
                        neut = str((json.loads(str(sjson)) or {}).get("neutralization") or "").upper()
                    except Exception:
                        neut = ""
                arch_u = str(arch or "").upper()
                is_cosmetic_heal = arch_u in ("DB_CORR_GAUSS_HUMP", "HEAL_GAUSS_HUMP", "HEAL_TO_HUMP8", "HEAL_TO_TARGET", "S2_GAUSS_HUMP", "S2_WINSOR_SUB", "S2_FIT_CONC135")
                blocked, _ = tracker.should_block_candidate(
                    str(reg or "USA"),
                    str(expr or ""),
                    is_rescue=True,
                    neutralization=neut,
                )
                if blocked or (is_cosmetic_heal and "CORR" in arch_u):
                    skipped_ids.append(int(row_id))
            if skipped_ids:
                conn.execute(
                    f"UPDATE afv2_queue SET status = 'SKIPPED_CORR_CLONE' WHERE id IN ({','.join('?' for _ in skipped_ids)})",
                    skipped_ids,
                )
            conn.commit()
    except Exception:
        return 0
    return len(skipped_ids)
