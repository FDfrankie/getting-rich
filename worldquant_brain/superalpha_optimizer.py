from __future__ import annotations

import json
import logging
import math
import os
import re
import sqlite3
import time
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from quant_core.io_utils import atomic_write_json
from worldquant_brain.ai_tuned_triage_index import _parse_region_delay, default_vault_db_path
from worldquant_brain.consultant_rules import (
    CONSULTANT_REGION_PROFILES,
    LIVE_Q4_2026_PYRAMID_MULTIPLIERS,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_SIM_OUT = _REPO_ROOT / "data_persistence" / "superalpha_portfolio_sim_p587.json"
_DEFAULT_TELEMETRY = _REPO_ROOT / "data_persistence" / "brain_account_telemetry.json"
_DEFAULT_SURVEY_AUDIT = _REPO_ROOT / "data_persistence" / "survey_full_audit_p579.json"
_DEFAULT_KB_SUMMARY = _REPO_ROOT / "data_persistence" / "kb_catalog_summary.json"

_LOCKED_GOLD_REGIONS: frozenset[str] = frozenset({"KOR", "TWN", "HKG"})
_POISON_RE = re.compile(r"\bfnd110_[a-z0-9_]*\b|\bfundamental110\b|\bts_target_tvr_decay\b", re.IGNORECASE)
_TOKEN_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{2,})\b")
_STOP_WORDS: frozenset[str] = frozenset({
    "rank", "group_rank", "group_neutralize", "group_zscore", "ts_decay_linear",
    "ts_zscore", "ts_rank", "ts_delta", "ts_mean", "ts_std_dev", "ts_regression",
    "ts_backfill", "ts_delay", "vector_neut", "winsorize", "zscore", "scale",
    "quantile", "signed_power", "trade_when", "hump", "abs", "log", "sign",
    "max", "min", "add", "subtract", "multiply", "divide", "power", "vec_avg",
    "vec_sum", "subindustry", "industry", "sector", "market", "crowding",
    "fast", "reversion_and_momentum", "true", "false", "std", "driver", "gaussian",
})

_logger = logging.getLogger(__name__)
_P655_SUPERALPHA_OPTIMIZER_HARDENING = True
_SIM_CACHE: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}
_UNSET = object()


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _extract_feature_tokens(expr: str) -> frozenset[str]:
    return frozenset(
        tok.lower()
        for tok in _TOKEN_RE.findall(str(expr or ""))
        if tok.lower() not in _STOP_WORDS and not tok.isdigit()
    )


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return float(inter) / float(len(a | b))


def _infer_category(dataset_id: str, expr: str) -> str:
    ds_l = str(dataset_id or "").lower()
    if ds_l.startswith("pv") or "_pv" in ds_l:
        return "pv"
    if ds_l.startswith(("fnd", "fund")):
        return "fundamental"
    if ds_l.startswith(("anl", "analyst")):
        return "analyst"
    if ds_l.startswith(("mdl", "model")):
        return "model"
    if ds_l.startswith("opt"):
        return "option"
    if ds_l.startswith(("nws", "news", "snt")):
        return "news"
    if ds_l.startswith(("rsk", "risk")):
        return "risk"
    if ds_l.startswith(("mac", "macro")):
        return "macro"
    if ds_l.startswith(("ins", "insider")):
        return "insider"
    if ds_l.startswith(("inst", "institution")):
        return "institution"
    ex_l = str(expr or "").lower()
    if any(k in ex_l for k in ("implied_volatility", "pcr_", "option")):
        return "option"
    if any(k in ex_l for k in ("sales", "assets", "equity", "debt", "ebitda", "cashflow", "revenue", "operating_income", "fnd6_")):
        return "fundamental"
    if any(k in ex_l for k in ("close", "vwap", "volume", "returns", "adv20")):
        return "pv"
    return "other"


def _normalize_family_key(expr: str, dataset_id: str = "") -> str:
    s = re.sub(r"\s+", "", str(expr or "").lower())
    if not s:
        return f"ds:{str(dataset_id or '').strip().lower()}"
    s = re.sub(r"_(median|avg|mean|std|stddev|min|max)\b", "_AGG", s)
    s = re.sub(r"\b\d+(?:\.\d+)?\b", "N", s)
    return s


def _safe_json_loads(raw: Any, default: Any = None) -> Any:
    if isinstance(raw, (dict, list)):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return default
    try:
        return json.loads(raw)
    except Exception as _json_exc:
        _logger.debug("_safe_json_loads fallback: %s", _json_exc)
        return default


def load_superalpha_universe(
    vault_db_path: str | Path | None = None,
    *,
    min_candidate_sharpe: float = 1.50,
    min_candidate_fitness: float = 0.90,
    max_candidates: int = 300,
) -> dict[str, Any]:
    v_path = Path(vault_db_path) if vault_db_path else default_vault_db_path()
    if not v_path.is_file():
        return {
            "ok": False,
            "error": "vault_db_missing",
            "submitted": [],
            "candidates": [],
            "pnl_cache": {},
            "daily_submissions_count": 0,
        }

    submitted: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    pnl_cache: dict[str, np.ndarray] = {}
    daily_sub_count = 0
    seen_ids: set[str] = set()

    uri = f"file:{v_path.as_posix()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=5.0)) as conn:
        tables = {
            str(r[0])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }

        if "active_alpha_pnl_cache" in tables:
            for aid, pnl_raw in conn.execute("SELECT alpha_id, pnl_diffs_json FROM active_alpha_pnl_cache"):
                parsed = _safe_json_loads(pnl_raw, [])
                if isinstance(parsed, list) and len(parsed) >= 2:
                    arr = np.asarray([float(x) for x in parsed if x is not None], dtype=np.float64)
                    arr = arr[np.isfinite(arr)]
                    if len(arr) >= 2:
                        pnl_cache[str(aid)] = arr

        if "brain_daily_submissions" in tables:
            daily_sub_count = int(conn.execute("SELECT COUNT(*) FROM brain_daily_submissions").fetchone()[0] or 0)

        arch_cols: set[str] = set()
        if "qualified_alpha_archive" in tables:
            arch_cols = {
                str(r[1]).lower()
                for r in conn.execute("PRAGMA table_info(qualified_alpha_archive)").fetchall()
            }

        if "brain_candidate_pool" in tables:
            has_archive = "qualified_alpha_archive" in tables
            if has_archive:
                q_sett = "COALESCE(q.settings_json, '')" if "settings_json" in arch_cols else "''"
                q_src = "COALESCE(q.source, '')" if "source" in arch_cols else "''"
                q_sub = f"""
                    SELECT p.alpha_id, p.expression, p.sharpe, p.fitness, p.turnover,
                           {q_sett}, {q_src}, COALESCE(p.status, '')
                    FROM brain_candidate_pool p
                    LEFT JOIN qualified_alpha_archive q ON p.alpha_id = q.alpha_id
                    WHERE UPPER(COALESCE(p.status, '')) = 'SUBMITTED'
                """
            else:
                q_sub = """
                    SELECT alpha_id, expression, sharpe, fitness, turnover, '', '', COALESCE(status, '')
                    FROM brain_candidate_pool
                    WHERE UPPER(COALESCE(status, '')) = 'SUBMITTED'
                """
            for aid, expr, sh, fit, to_v, sett_raw, src, st in conn.execute(q_sub):
                aid_s = str(aid or "").strip()
                expr_s = str(expr or "").strip()
                if not aid_s or aid_s in seen_ids:
                    continue
                seen_ids.add(aid_s)
                reg, dly = _parse_region_delay(str(sett_raw or ""), "USA", 1)
                cat = _infer_category(str(src or ""), expr_s)
                rec = {
                    "alpha_id": aid_s,
                    "expression": expr_s,
                    "region": reg,
                    "delay": dly,
                    "category": cat,
                    "dataset_id": str(src or cat),
                    "sharpe": float(sh or 0.0),
                    "fitness": float(fit or 0.0),
                    "turnover": float(to_v or 0.0),
                    "status": str(st or "SUBMITTED"),
                    "is_submitted": True,
                    "tokens": _extract_feature_tokens(expr_s),
                    "family_key": _normalize_family_key(expr_s, str(src or cat)),
                }
                submitted.append(rec)

        if "qualified_alpha_archive" in tables:
            sub_st_col = "COALESCE(submit_status, '')" if "submit_status" in arch_cols else "''"
            src_col = "COALESCE(source, '')" if "source" in arch_cols else "''"
            sett_col = "COALESCE(settings_json, '')" if "settings_json" in arch_cols else "''"
            q_arch = f"""
                SELECT alpha_id, expression, sharpe, fitness, turnover,
                       {sett_col}, {src_col}, {sub_st_col}
                FROM qualified_alpha_archive
                WHERE COALESCE(sharpe, 0.0) >= ?
                  AND COALESCE(fitness, 0.0) >= ?
                  AND COALESCE(turnover, 1.0) >= 0.01
                  AND COALESCE(turnover, 1.0) <= 0.70
                ORDER BY COALESCE(fitness, 0.0) DESC, COALESCE(sharpe, 0.0) DESC
                LIMIT ?
            """
            for aid, expr, sh, fit, to_v, sett_raw, src, sub_st in conn.execute(
                q_arch, (float(min_candidate_sharpe), float(min_candidate_fitness), int(max_candidates) * 2)
            ):
                aid_s = str(aid or "").strip()
                expr_s = str(expr or "").strip()
                if not aid_s or aid_s in seen_ids or not expr_s or _POISON_RE.search(expr_s):
                    continue
                sub_st_u = str(sub_st or "").upper()
                if sub_st_u in ("FAILED_CHECKS", "EXPIRED_LEGACY", "REJECTED"):
                    continue
                reg, dly = _parse_region_delay(str(sett_raw or ""), "USA", 1)
                if reg in _LOCKED_GOLD_REGIONS:
                    continue
                seen_ids.add(aid_s)
                cat = _infer_category(str(src or ""), expr_s)
                candidates.append({
                    "alpha_id": aid_s,
                    "expression": expr_s,
                    "region": reg,
                    "delay": dly,
                    "category": cat,
                    "dataset_id": str(src or cat),
                    "sharpe": float(sh or 0.0),
                    "fitness": float(fit or 0.0),
                    "turnover": float(to_v or 0.0),
                    "status": sub_st_u or "ARCHIVED",
                    "is_submitted": sub_st_u == "SUBMITTED",
                    "tokens": _extract_feature_tokens(expr_s),
                    "family_key": _normalize_family_key(expr_s, str(src or cat)),
                })
                if len(candidates) >= int(max_candidates):
                    break

        if "brain_candidate_pool" in tables and len(candidates) < int(max_candidates):
            has_archive = "qualified_alpha_archive" in tables
            if has_archive:
                q_sett = "COALESCE(q.settings_json, '')" if "settings_json" in arch_cols else "''"
                q_src = "COALESCE(q.source, '')" if "source" in arch_cols else "''"
                q_pool = f"""
                    SELECT p.alpha_id, p.expression, p.sharpe, p.fitness, p.turnover,
                           {q_sett}, {q_src}, COALESCE(p.status, '')
                    FROM brain_candidate_pool p
                    LEFT JOIN qualified_alpha_archive q ON p.alpha_id = q.alpha_id
                    WHERE COALESCE(p.sharpe, 0.0) >= ?
                      AND COALESCE(p.fitness, 0.0) >= ?
                      AND COALESCE(p.turnover, 1.0) >= 0.01
                      AND COALESCE(p.turnover, 1.0) <= 0.70
                      AND UPPER(COALESCE(p.status, '')) NOT IN ('FAILED_CORR', 'FAILED_CHECKS', 'EXPIRED_LEGACY', 'REJECTED')
                    ORDER BY COALESCE(p.fitness, 0.0) DESC, COALESCE(p.sharpe, 0.0) DESC
                    LIMIT ?
                """
            else:
                q_pool = """
                    SELECT alpha_id, expression, sharpe, fitness, turnover, '', '', COALESCE(status, '')
                    FROM brain_candidate_pool
                    WHERE COALESCE(sharpe, 0.0) >= ?
                      AND COALESCE(fitness, 0.0) >= ?
                      AND COALESCE(turnover, 1.0) >= 0.01
                      AND COALESCE(turnover, 1.0) <= 0.70
                      AND UPPER(COALESCE(status, '')) NOT IN ('FAILED_CORR', 'FAILED_CHECKS', 'EXPIRED_LEGACY', 'REJECTED')
                    ORDER BY COALESCE(fitness, 0.0) DESC, COALESCE(sharpe, 0.0) DESC
                    LIMIT ?
                """
            for aid, expr, sh, fit, to_v, sett_raw, src, st in conn.execute(
                q_pool, (float(min_candidate_sharpe), float(min_candidate_fitness), int(max_candidates))
            ):
                aid_s = str(aid or "").strip()
                expr_s = str(expr or "").strip()
                if not aid_s or aid_s in seen_ids or not expr_s or _POISON_RE.search(expr_s):
                    continue
                reg, dly = _parse_region_delay(str(sett_raw or ""), "USA", 1)
                if reg in _LOCKED_GOLD_REGIONS:
                    continue
                seen_ids.add(aid_s)
                cat = _infer_category(str(src or ""), expr_s)
                candidates.append({
                    "alpha_id": aid_s,
                    "expression": expr_s,
                    "region": reg,
                    "delay": dly,
                    "category": cat,
                    "dataset_id": str(src or cat),
                    "sharpe": float(sh or 0.0),
                    "fitness": float(fit or 0.0),
                    "turnover": float(to_v or 0.0),
                    "status": str(st or "PENDING"),
                    "is_submitted": False,
                    "tokens": _extract_feature_tokens(expr_s),
                    "family_key": _normalize_family_key(expr_s, str(src or cat)),
                })
                if len(candidates) >= int(max_candidates):
                    break

    return {
        "ok": True,
        "submitted": submitted,
        "candidates": candidates,
        "pnl_cache": pnl_cache,
        "daily_submissions_count": daily_sub_count,
    }


def compute_pair_correlation(
    alpha_a: Mapping[str, Any],
    alpha_b: Mapping[str, Any],
    pnl_cache: Mapping[str, np.ndarray] | None = None,
    *,
    min_overlap_days: int = 30,
) -> tuple[float, str]:
    aid_a = str(alpha_a.get("alpha_id") or "")
    aid_b = str(alpha_b.get("alpha_id") or "")
    if aid_a and aid_a == aid_b:
        return 1.0, "identity"

    cache = pnl_cache or {}
    pa = cache.get(aid_a)
    pb = cache.get(aid_b)
    if pa is not None and pb is not None:
        overlap = min(len(pa), len(pb))
        if overlap >= int(min_overlap_days):
            xa = np.asarray(pa[-overlap:], dtype=np.float64)
            xb = np.asarray(pb[-overlap:], dtype=np.float64)
            mask = np.isfinite(xa) & np.isfinite(xb)
            if int(np.sum(mask)) >= int(min_overlap_days):
                xa_m = xa[mask]
                xb_m = xb[mask]
                if float(np.std(xa_m)) > 1e-12 and float(np.std(xb_m)) > 1e-12:
                    rho = float(np.corrcoef(xa_m, xb_m)[0, 1])
                    if math.isfinite(rho):
                        return max(-1.0, min(1.0, rho)), "pnl_pearson"

    tok_a = alpha_a.get("tokens")
    if not isinstance(tok_a, (set, frozenset)):
        tok_a = _extract_feature_tokens(str(alpha_a.get("expression") or ""))
    tok_b = alpha_b.get("tokens")
    if not isinstance(tok_b, (set, frozenset)):
        tok_b = _extract_feature_tokens(str(alpha_b.get("expression") or ""))
    jacc = _jaccard(frozenset(tok_a), frozenset(tok_b))
    proxy = min(0.95, max(0.0, 0.10 + 0.70 * jacc))
    return round(proxy, 6), "ast_proxy"


def build_account_correlation_matrix(
    alphas: Sequence[Mapping[str, Any]],
    pnl_cache: Mapping[str, np.ndarray] | None = None,
    *,
    min_overlap_days: int = 30,
    include_matrix: bool = True,
) -> dict[str, Any]:
    items = list(alphas)
    n = len(items)
    if n == 0:
        return {
            "alpha_count": 0,
            "pnl_backed_count": 0,
            "pnl_pair_count": 0,
            "ast_proxy_pair_count": 0,
            "mean_offdiag_corr": 0.0,
            "mean_abs_offdiag_corr": 0.0,
            "max_offdiag_corr": 0.0,
            "effective_independent_alphas": 0.0,
            "effective_n_mean_corr": 0.0,
            "top_correlated_pairs": [],
            "alpha_ids": [],
            "matrix": [],
        }

    cache = pnl_cache or {}
    mat = np.eye(n, dtype=np.float64)
    offdiag: list[float] = []
    pair_records: list[dict[str, Any]] = []
    pnl_pairs = 0
    ast_pairs = 0

    for i in range(n):
        for j in range(i + 1, n):
            rho, method = compute_pair_correlation(
                items[i],
                items[j],
                cache,
                min_overlap_days=min_overlap_days,
            )
            mat[i, j] = rho
            mat[j, i] = rho
            offdiag.append(rho)
            if method == "pnl_pearson":
                pnl_pairs += 1
            else:
                ast_pairs += 1
            pair_records.append({
                "alpha_id_a": str(items[i].get("alpha_id") or ""),
                "alpha_id_b": str(items[j].get("alpha_id") or ""),
                "region_a": str(items[i].get("region") or ""),
                "region_b": str(items[j].get("region") or ""),
                "corr": round(float(rho), 4),
                "method": method,
            })

    mean_off = float(np.mean(offdiag)) if offdiag else 0.0
    mean_abs_off = float(np.mean(np.abs(offdiag))) if offdiag else 0.0
    max_off = float(np.max(offdiag)) if offdiag else 0.0

    eigs = np.linalg.eigvalsh(0.5 * (mat + mat.T))
    pos_eigs = np.maximum(eigs, 0.0)
    s1 = float(np.sum(pos_eigs))
    s2 = float(np.sum(pos_eigs * pos_eigs))
    eff_eigen = (s1 * s1 / s2) if s2 > 1e-12 else float(n)
    eff_mean = float(n) / (1.0 + max(0, n - 1) * max(0.0, mean_off))

    pair_records.sort(key=lambda r: abs(float(r["corr"])), reverse=True)
    pnl_backed_count = sum(
        1 for item in items if str(item.get("alpha_id") or "") in cache and len(cache[str(item.get("alpha_id") or "")]) >= int(min_overlap_days)
    )

    out: dict[str, Any] = {
        "alpha_count": n,
        "pnl_backed_count": int(pnl_backed_count),
        "pnl_pair_count": int(pnl_pairs),
        "ast_proxy_pair_count": int(ast_pairs),
        "mean_offdiag_corr": round(mean_off, 4),
        "mean_abs_offdiag_corr": round(mean_abs_off, 4),
        "max_offdiag_corr": round(max_off, 4),
        "effective_independent_alphas": round(eff_eigen, 2),
        "effective_n_mean_corr": round(eff_mean, 2),
        "top_correlated_pairs": pair_records[:12],
        "alpha_ids": [str(x.get("alpha_id") or "") for x in items],
    }
    if include_matrix:
        out["matrix"] = [[round(float(mat[r, c]), 4) for c in range(n)] for r in range(n)]
    return out


def _load_kb_survey_densities(
    survey_audit_path: str | Path | None = None,
    kb_summary_path: str | Path | None = None,
) -> dict[str, Any]:
    s_path = Path(survey_audit_path) if survey_audit_path else _DEFAULT_SURVEY_AUDIT
    k_path = Path(kb_summary_path) if kb_summary_path else _DEFAULT_KB_SUMMARY

    sub_counts: dict[str, int] = {}
    total_survey = 0
    if s_path.is_file():
        s_raw = _safe_json_loads(s_path.read_text(encoding="utf-8-sig"), {})
        sc = s_raw.get("survey_consolidated") if isinstance(s_raw, Mapping) else {}
        if isinstance(sc, Mapping):
            total_survey = int(sc.get("total_entries") or 0)
            raw_sub = sc.get("subcategory_counts")
            if isinstance(raw_sub, Mapping):
                sub_counts = {str(k): int(v or 0) for k, v in raw_sub.items()}

    total_kb_docs = 0
    if k_path.is_file():
        k_raw = _safe_json_loads(k_path.read_text(encoding="utf-8-sig"), {})
        if isinstance(k_raw, Mapping):
            total_kb_docs = int(k_raw.get("total_searchable_docs") or 0)

    opt_d0_cnt = int(sub_counts.get("IMPLEMENTED_VERIFIED:BRAIN_OPTIONS_ALT_D0", 0))
    ortho_cnt = int(sub_counts.get("IMPLEMENTED_VERIFIED:BRAIN_ORTHO_CORR", 0))
    tvr_cnt = int(sub_counts.get("IMPLEMENTED_VERIFIED:BRAIN_TURNOVER_WEIGHT", 0))
    usa_d0_cnt = int(sub_counts.get("HIGH_VALUE_ACTIONABLE:USA_D0_PV_FUND_ORTHO", 0))
    denom = float(max(1, total_survey))

    cat_density = {
        "option": round(1.0 + min(0.35, 2.0 * opt_d0_cnt / denom), 4),
        "fundamental": round(1.0 + min(0.35, 0.15 + 3.0 * (ortho_cnt + usa_d0_cnt * 100) / denom), 4),
        "pv": round(1.0 + min(0.35, 0.14 + 3.0 * (tvr_cnt + usa_d0_cnt * 100) / denom), 4),
        "model": round(1.0 + min(0.25, 0.10 + 2.0 * ortho_cnt / denom), 4),
        "analyst": round(1.0 + min(0.25, 0.08 + 1.5 * ortho_cnt / denom), 4),
        "other": round(1.0 + min(0.20, 0.06 + ortho_cnt / denom), 4),
    }
    return {
        "survey_entries": total_survey,
        "total_searchable_docs": total_kb_docs,
        "category_density_bonus": cat_density,
    }


def build_pyramid_osmosis_gap_map(
    submitted: Sequence[Mapping[str, Any]],
    *,
    telemetry_path: str | Path | None = None,
    survey_audit_path: str | Path | None = None,
    kb_summary_path: str | Path | None = None,
) -> dict[str, Any]:
    tel_p = Path(telemetry_path) if telemetry_path else _DEFAULT_TELEMETRY
    telemetry = _safe_json_loads(tel_p.read_text(encoding="utf-8-sig"), {}) if tel_p.is_file() else {}
    kb_info = _load_kb_survey_densities(survey_audit_path=survey_audit_path, kb_summary_path=kb_summary_path)
    cat_densities: dict[str, float] = dict(kb_info.get("category_density_bonus") or {})

    reg_counts: Counter[str] = Counter()
    rdc_counts: Counter[tuple[str, int, str]] = Counter()
    for row in submitted:
        reg = str(row.get("region") or "USA").upper()
        dly = int(row.get("delay") if row.get("delay") is not None else 1)
        cat = str(row.get("category") or "other").lower()
        reg_counts[reg] += 1
        rdc_counts[(reg, dly, cat)] += 1

    skip_amr = os.getenv("BRAIN_SKIP_AMR_400", "1").strip().lower() not in ("0", "false", "no", "off")
    expert_gaps = {("USA", 0, "pv"), ("USA", 0, "fundamental")}
    candidate_cells: set[tuple[str, int, str]] = set(LIVE_Q4_2026_PYRAMID_MULTIPLIERS.keys()) | expert_gaps | {("USA", 0, "option")}
    for reg_k in CONSULTANT_REGION_PROFILES:
        if reg_k in _LOCKED_GOLD_REGIONS:
            continue
        if skip_amr and reg_k == "AMR":
            continue
        for cat_k in ("fundamental", "analyst", "model", "pv", "option", "other"):
            candidate_cells.add((reg_k, 1, cat_k))

    cells: list[dict[str, Any]] = []
    for reg, dly, cat in sorted(candidate_cells):
        if reg in _LOCKED_GOLD_REGIONS or reg not in CONSULTANT_REGION_PROFILES:
            continue
        if skip_amr and reg == "AMR":
            continue
        fill = int(rdc_counts.get((reg, dly, cat), 0))
        deficit = max(0, 3 - fill)
        reg_fill = int(reg_counts.get(reg, 0))
        pyr_mult = float(LIVE_Q4_2026_PYRAMID_MULTIPLIERS.get((reg, dly, cat), 1.0))
        if (reg, dly, cat) in expert_gaps:
            e2m_priority = 2.6
        elif reg == "USA" and dly == 0:
            e2m_priority = 2.0
        elif dly == 1 and reg in ("GLB", "ASI", "JPN", "EUR", "CHN", "DEU"):
            e2m_priority = 1.25
        else:
            e2m_priority = 1.0
        osmosis_bonus = 1.40 if reg_fill == 0 else (1.25 if reg_fill == 1 else (1.10 if reg_fill <= 5 else 1.0))
        crowd_mult = 1.0 if (reg == "USA" and dly == 0) else max(0.42, 1.0 - 0.035 * float(reg_fill))
        kb_dens = float(cat_densities.get(cat, cat_densities.get("other", 1.05)))
        empty_boost = 1.35 if fill == 0 else 1.0
        gap_score = round(
            pyr_mult
            * (1.0 + 0.35 * float(deficit))
            * empty_boost
            * e2m_priority
            * osmosis_bonus
            * kb_dens
            * crowd_mult,
            4,
        )
        cells.append({
            "cell_key": f"{reg}|D{dly}|{cat}",
            "region": reg,
            "delay": dly,
            "category": cat,
            "pyramid_multiplier": pyr_mult,
            "submitted_fill": fill,
            "deficit_to_3": deficit,
            "region_submitted_total": reg_fill,
            "usa_d0_e2m_priority": e2m_priority,
            "osmosis_diversity_bonus": osmosis_bonus,
            "kb_survey_density": kb_dens,
            "gap_value_score": gap_score,
        })

    cells.sort(key=lambda c: c["gap_value_score"], reverse=True)
    scores = [c["gap_value_score"] for c in cells]
    med_score = sorted(scores)[len(scores) // 2] if scores else 1.0
    denom = max(1e-6, float(med_score))

    family_weights: dict[str, float] = {}
    for c in cells:
        ratio = float(c["gap_value_score"]) / denom
        w = 0.85 + 0.45 * min(1.30, max(0.0, ratio - 0.40))
        if c["region"] == "USA" and int(c["delay"]) == 0 and c["category"] in ("pv", "fundamental"):
            w = max(1.22, w)
        elif c["region"] == "USA" and int(c["delay"]) == 0 and c["category"] == "option":
            w = max(1.16, w)
        w = round(max(0.80, min(1.35, w)), 4)
        c["marginal_family_weight"] = w
        family_weights[c["cell_key"]] = w

    return {
        "pyramid_filled": int(telemetry.get("pyramid_filled") or 0),
        "pyramid_total": int(telemetry.get("pyramid_total") or 211),
        "submitted_total": len(submitted),
        "submitted_by_region": dict(reg_counts.most_common()),
        "kb_survey_context": kb_info,
        "total_unlocked_cells": len(cells),
        "top_gap_cells": cells[:25],
        "all_cells": cells,
        "family_weights": dict(sorted(family_weights.items())),
    }


def _project_capped_simplex(raw_w: np.ndarray, cap: float) -> np.ndarray:
    arr = np.asarray(raw_w, dtype=np.float64)
    n = len(arr)
    if n <= 0:
        return arr
    safe_cap = min(1.0, max(0.0, _safe_float(cap, 1.0)))
    eff_cap = max(safe_cap, 1.0 / float(n) + 1e-9)
    w = np.where(np.isfinite(arr), np.maximum(arr, 0.0), 0.0)
    s = float(np.sum(w))
    if (not math.isfinite(s)) or s <= 1e-12:
        w = np.full(n, 1.0 / float(n), dtype=np.float64)
    else:
        w = w / s
    for _ in range(20):
        over = w > eff_cap
        if not np.any(over):
            break
        excess = float(np.sum(w[over] - eff_cap))
        w[over] = eff_cap
        under = w < (eff_cap - 1e-12)
        if not np.any(under) or excess <= 1e-15:
            break
        u_sum = float(np.sum(w[under]))
        if u_sum <= 1e-15:
            cnt = int(np.sum(under))
            w[under] += excess / float(cnt)
        else:
            w[under] += excess * (w[under] / u_sum)
    tot = float(np.sum(w))
    if math.isfinite(tot) and tot > 1e-12:
        w = w / tot
    else:
        w = np.full(n, 1.0 / float(n), dtype=np.float64)
    return np.clip(w, 0.0, eff_cap)


def simulate_superalpha_portfolios(
    alphas: Sequence[Mapping[str, Any]],
    gap_map: Mapping[str, Any],
    pnl_cache: Mapping[str, np.ndarray] | None = None,
    *,
    basket_sizes: Sequence[int] = (3, 5, 8, 10),
    max_weight: float = 0.25,
    max_pairwise_corr: float = 0.45,
    max_turnover: float = 0.40,
    min_overlap_days: int = 30,
) -> dict[str, Any]:
    cache = pnl_cache or {}
    cell_lookup: dict[str, Mapping[str, Any]] = {
        str(c["cell_key"]): c for c in (gap_map.get("all_cells") or [])
    }
    fam_weights: dict[str, float] = dict(gap_map.get("family_weights") or {})

    eligible: list[dict[str, Any]] = []
    for a in alphas:
        sh = float(a.get("sharpe") or 0.0)
        fit = float(a.get("fitness") or 0.0)
        to_v = float(a.get("turnover") or 0.0)
        is_sub = bool(a.get("is_submitted"))
        min_sh_a = 1.20 if is_sub else 1.50
        min_fit_a = 0.60 if is_sub else 0.90
        max_to_a = 0.70 if is_sub else float(max_turnover)
        if sh < min_sh_a or fit < min_fit_a:
            continue
        if to_v <= 0.005 or to_v > max_to_a:
            continue
        expr = str(a.get("expression") or "")
        if _POISON_RE.search(expr):
            continue
        reg = str(a.get("region") or "USA").upper()
        if reg in _LOCKED_GOLD_REGIONS:
            continue
        dly = int(a.get("delay") if a.get("delay") is not None else 1)
        cat = str(a.get("category") or "other").lower()
        ckey = f"{reg}|D{dly}|{cat}"
        cell = cell_lookup.get(ckey) or {}
        gap_sc = float(cell.get("gap_value_score") or 1.0)
        f_w = float(fam_weights.get(ckey, 1.0))
        rec = dict(a)
        rec["cell_key"] = ckey
        rec["gap_value_score"] = gap_sc
        rec["cell_weight_prior"] = f_w
        rec["pyramid_multiplier"] = float(cell.get("pyramid_multiplier") or 1.0)
        rec["osmosis_diversity_bonus"] = float(cell.get("osmosis_diversity_bonus") or 1.0)
        rec["usa_d0_e2m_priority"] = float(cell.get("usa_d0_e2m_priority") or 1.0)
        eligible.append(rec)

    eligible.sort(
        key=lambda r: (float(r["sharpe"]) * math.sqrt(max(0.1, float(r["fitness"]))) * float(r["cell_weight_prior"])),
        reverse=True,
    )

    pair_cache: dict[tuple[str, str], tuple[float, str]] = {}

    def _get_corr(x: Mapping[str, Any], y: Mapping[str, Any]) -> tuple[float, str]:
        ax = str(x.get("alpha_id") or "")
        ay = str(y.get("alpha_id") or "")
        pk = (ax, ay) if ax <= ay else (ay, ax)
        hit = pair_cache.get(pk)
        if hit is not None:
            return hit
        res = compute_pair_correlation(x, y, cache, min_overlap_days=min_overlap_days)
        pair_cache[pk] = res
        return res

    baskets: list[dict[str, Any]] = []
    family_contrib: Counter[str] = Counter()

    for bsize in basket_sizes:
        k_target = max(1, int(bsize))
        selected: list[dict[str, Any]] = []
        seen_fams: set[str] = set()
        seen_regs: set[str] = set()
        seen_cells: set[str] = set()

        while len(selected) < k_target:
            best_idx = -1
            best_util = -1e18
            for idx, cand in enumerate(eligible):
                if any(s["alpha_id"] == cand["alpha_id"] for s in selected):
                    continue
                fk = str(cand.get("family_key") or "")
                if fk and fk in seen_fams:
                    continue
                max_c = 0.0
                corr_ok = True
                for s in selected:
                    rho, _ = _get_corr(cand, s)
                    if abs(rho) > float(max_pairwise_corr):
                        corr_ok = False
                        break
                    if abs(rho) > max_c:
                        max_c = abs(rho)
                if not corr_ok:
                    continue
                reg = str(cand["region"])
                if reg == "IND" and k_target >= 4 and sum(1 for s in selected if str(s["region"]) == "IND") >= 2:
                    continue
                ckey = str(cand["cell_key"])
                div_mult = 1.0 + (0.18 if reg not in seen_regs else 0.0) + (0.14 if ckey not in seen_cells else 0.0)
                ortho_mult = max(0.25, 1.0 - max_c)
                base_mult = float(cand["pyramid_multiplier"]) * float(cand["osmosis_diversity_bonus"]) * (0.65 + 0.35 * float(cand["usa_d0_e2m_priority"]))
                util = (
                    float(cand["sharpe"])
                    * math.sqrt(max(0.1, float(cand["fitness"])))
                    * float(cand["cell_weight_prior"])
                    * base_mult
                    * div_mult
                    * ortho_mult
                )
                if util > best_util:
                    best_util = util
                    best_idx = idx
            if best_idx < 0:
                break
            chosen = eligible[best_idx]
            selected.append(chosen)
            if chosen.get("family_key"):
                seen_fams.add(str(chosen["family_key"]))
            seen_regs.add(str(chosen["region"]))
            seen_cells.add(str(chosen["cell_key"]))

        m = len(selected)
        if m == 0:
            continue

        corr_m = np.eye(m, dtype=np.float64)
        off_corrs: list[float] = []
        for i in range(m):
            for j in range(i + 1, m):
                rho, _ = _get_corr(selected[i], selected[j])
                corr_m[i, j] = rho
                corr_m[j, i] = rho
                off_corrs.append(rho)

        vols = np.zeros(m, dtype=np.float64)
        for i, s_item in enumerate(selected):
            aid_s = str(s_item["alpha_id"])
            p_arr = cache.get(aid_s)
            if p_arr is not None and len(p_arr) >= int(min_overlap_days):
                mean_abs = float(np.mean(np.abs(p_arr)))
                sd_v = float(np.std(p_arr))
                vols[i] = max(0.35, min(2.5, sd_v / max(1e-6, mean_abs)))
            else:
                vols[i] = 1.0 / max(0.55, min(2.2, math.sqrt(float(s_item["fitness"]))))
        med_vol = float(np.median(vols)) if m > 0 else 1.0
        vols = vols / max(1e-6, med_vol)

        reg_corr = 0.90 * corr_m + 0.10 * np.eye(m, dtype=np.float64)
        cov = np.outer(vols, vols) * reg_corr
        sharpes = np.asarray([float(x["sharpe"]) for x in selected], dtype=np.float64)
        fitnesses = np.asarray([float(x["fitness"]) for x in selected], dtype=np.float64)
        turnovers = np.asarray([float(x["turnover"]) for x in selected], dtype=np.float64)

        inv_vol_w = 1.0 / np.maximum(vols, 0.20)
        inv_vol_w = inv_vol_w / float(np.sum(inv_vol_w))
        mu_vec = sharpes * vols
        try:
            mv_raw = np.linalg.solve(cov + 0.15 * np.eye(m, dtype=np.float64), mu_vec)
            mv_raw = np.maximum(mv_raw, 0.0)
            mv_w = (mv_raw / float(np.sum(mv_raw))) if float(np.sum(mv_raw)) > 1e-12 else inv_vol_w
        except np.linalg.LinAlgError:
            mv_w = inv_vol_w

        blend_w = 0.50 * inv_vol_w + 0.50 * mv_w
        cap_feasible = (float(m) * float(max_weight)) >= 1.0 - 1e-9
        eff_cap = float(max_weight) if cap_feasible else round(1.0 / float(m) + 0.04, 4)
        weights = _project_capped_simplex(blend_w, eff_cap)

        port_var = max(1e-12, float(weights @ cov @ weights))
        port_std = math.sqrt(port_var)
        port_sharpe = float((weights @ (sharpes * vols)) / port_std)
        port_turnover = float(weights @ turnovers)
        mean_sh = float(np.mean(sharpes))
        best_single_sh = float(np.max(sharpes))
        sharpe_lift_vs_best = port_sharpe - best_single_sh
        sharpe_lift_vs_mean = port_sharpe - mean_sh

        avg_pw_corr = float(np.mean(off_corrs)) if off_corrs else 0.0
        max_pw_corr = float(np.max(np.abs(off_corrs))) if off_corrs else 0.0
        distinct_regs = len({str(x["region"]) for x in selected})
        distinct_cats = len({str(x["category"]) for x in selected})

        weighted_pyr = float(sum(float(weights[i]) * float(selected[i]["pyramid_multiplier"]) for i in range(m)))
        weighted_osm = float(sum(float(weights[i]) * float(selected[i]["osmosis_diversity_bonus"]) for i in range(m)))
        weighted_e2m = float(sum(float(weights[i]) * float(selected[i]["usa_d0_e2m_priority"]) for i in range(m)))
        div_bonus = 1.0 + 0.05 * float(max(0, distinct_regs - 1)) + 0.04 * float(max(0, distinct_cats - 1))
        corr_discount = max(0.30, 1.0 - max(0.0, avg_pw_corr))
        payout_mult_lift = round(weighted_pyr * weighted_osm * (0.65 + 0.35 * weighted_e2m) * div_bonus * corr_discount, 4)

        for i, item in enumerate(selected):
            family_contrib[str(item["cell_key"])] += float(weights[i]) * max(1.0, port_sharpe)

        members = [
            {
                "alpha_id": str(selected[i]["alpha_id"]),
                "region": str(selected[i]["region"]),
                "delay": int(selected[i]["delay"]),
                "category": str(selected[i]["category"]),
                "cell_key": str(selected[i]["cell_key"]),
                "weight": round(float(weights[i]), 4),
                "sharpe": round(float(selected[i]["sharpe"]), 3),
                "fitness": round(float(selected[i]["fitness"]), 3),
                "turnover": round(float(selected[i]["turnover"]), 4),
                "is_submitted": bool(selected[i].get("is_submitted")),
            }
            for i in range(m)
        ]

        baskets.append({
            "target_basket_size": k_target,
            "actual_basket_size": m,
            "max_weight_cap_target": float(max_weight),
            "max_weight_feasible": bool(cap_feasible),
            "effective_max_weight": round(float(np.max(weights)), 4),
            "max_pairwise_corr_cap": float(max_pairwise_corr),
            "max_pairwise_corr": round(max_pw_corr, 4),
            "avg_pairwise_corr": round(avg_pw_corr, 4),
            "max_turnover_cap": float(max_turnover),
            "portfolio_turnover": round(port_turnover, 4),
            "mean_constituent_sharpe": round(mean_sh, 3),
            "best_constituent_sharpe": round(best_single_sh, 3),
            "simulated_portfolio_sharpe": round(port_sharpe, 3),
            "marginal_sharpe_lift_vs_best": round(sharpe_lift_vs_best, 3),
            "marginal_sharpe_lift_vs_mean": round(sharpe_lift_vs_mean, 3),
            "distinct_regions": distinct_regs,
            "distinct_categories": distinct_cats,
            "consultant_payout_multiplier_lift": payout_mult_lift,
            "members": members,
        })

    low_corr_families: list[dict[str, Any]] = []
    for cell in (gap_map.get("all_cells") or []):
        ckey = str(cell["cell_key"])
        sim_w = float(family_contrib.get(ckey, 0.0))
        combined_rank = round(float(cell["gap_value_score"]) * (1.0 + 0.15 * sim_w), 4)
        low_corr_families.append({
            "cell_key": ckey,
            "region": cell["region"],
            "delay": cell["delay"],
            "category": cell["category"],
            "submitted_fill": cell["submitted_fill"],
            "deficit_to_3": cell["deficit_to_3"],
            "pyramid_multiplier": cell["pyramid_multiplier"],
            "usa_d0_e2m_priority": cell["usa_d0_e2m_priority"],
            "osmosis_diversity_bonus": cell["osmosis_diversity_bonus"],
            "gap_value_score": cell["gap_value_score"],
            "superalpha_sim_contribution": round(sim_w, 4),
            "marginal_family_weight": cell["marginal_family_weight"],
            "combined_priority_score": combined_rank,
        })
    low_corr_families.sort(key=lambda r: r["combined_priority_score"], reverse=True)

    return {
        "eligible_pool_size": len(eligible),
        "baskets": baskets,
        "recommended_low_corr_families": low_corr_families[:18],
        "recommended_genetic_targets": [
            [f["region"], int(f["delay"])]
            for f in _dedup_region_delay(low_corr_families, limit=6)
        ],
    }


def _dedup_region_delay(rows: Sequence[Mapping[str, Any]], *, limit: int = 6) -> list[Mapping[str, Any]]:
    seen: set[tuple[str, int]] = set()
    out: list[Mapping[str, Any]] = []
    for r in rows:
        tk = (str(r["region"]).upper(), int(r["delay"]))
        if tk not in seen:
            seen.add(tk)
            out.append(r)
        if len(out) >= limit:
            break
    return out


def run_superalpha_optimization(
    *,
    vault_db_path: str | Path | None = None,
    telemetry_path: str | Path | None = None,
    survey_audit_path: str | Path | None = None,
    kb_summary_path: str | Path | None = None,
    output_path: Any = _UNSET,
    basket_sizes: Sequence[int] = (3, 5, 8, 10),
    max_weight: float = 0.25,
    max_pairwise_corr: float = 0.45,
    max_turnover: float = 0.40,
) -> dict[str, Any]:
    t0 = time.monotonic()
    v_path = Path(vault_db_path) if vault_db_path else default_vault_db_path()
    if output_path is _UNSET:
        out_p: Path | None = _DEFAULT_SIM_OUT
    elif output_path is None:
        out_p = None
    else:
        out_p = Path(output_path)

    uni = load_superalpha_universe(v_path)
    if not uni.get("ok"):
        return uni

    submitted = uni["submitted"]
    candidates = uni["candidates"]
    pnl_cache = uni["pnl_cache"]

    submitted_corr = build_account_correlation_matrix(submitted, pnl_cache, include_matrix=True)
    combined_pool = submitted + candidates
    pool_corr = build_account_correlation_matrix(combined_pool[:120], pnl_cache, include_matrix=False)
    gap_map = build_pyramid_osmosis_gap_map(
        submitted,
        telemetry_path=telemetry_path,
        survey_audit_path=survey_audit_path,
        kb_summary_path=kb_summary_path,
    )
    sim = simulate_superalpha_portfolios(
        combined_pool,
        gap_map,
        pnl_cache,
        basket_sizes=basket_sizes,
        max_weight=max_weight,
        max_pairwise_corr=max_pairwise_corr,
        max_turnover=max_turnover,
    )

    report = {
        "ok": True,
        "schema_version": "superalpha_sim_p587_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "vault_db_path": str(v_path),
        "universe_counts": {
            "submitted_count": len(submitted),
            "candidate_pool_count": len(candidates),
            "pnl_cache_count": len(pnl_cache),
            "daily_submissions_count": int(uni.get("daily_submissions_count") or 0),
        },
        "account_correlation_matrix": submitted_corr,
        "combined_pool_correlation_summary": {
            k: v for k, v in pool_corr.items() if k != "alpha_ids"
        },
        "pyramid_osmosis_gap_map": {
            k: v for k, v in gap_map.items() if k != "all_cells"
        },
        "superalpha_simulation": sim,
        "family_weights": dict(gap_map.get("family_weights") or {}),
        "recommended_genetic_targets": sim.get("recommended_genetic_targets") or [],
        "elapsed_seconds": round(time.monotonic() - t0, 3),
    }

    if out_p is not None:
        atomic_write_json(out_p, report, indent=2, ensure_ascii=False, allow_nan=False)
    return report


def load_cached_superalpha_sim(
    root: str | Path | None = None,
    *,
    sim_path: str | Path | None = None,
    max_age_hours: float = 168.0,
) -> dict[str, Any]:
    if sim_path is not None:
        fp = Path(sim_path)
    else:
        base = Path(root) if root else _REPO_ROOT
        fp = base / "data_persistence" / "superalpha_portfolio_sim_p587.json"
    if not fp.is_file():
        return {}
    safe_max_age = max(0.0, _safe_float(max_age_hours, 168.0))
    try:
        st = fp.stat()
        mt = float(st.st_mtime)
        mt_key = (st.st_mtime_ns, st.st_size)
        if safe_max_age > 0.0:
            age_h = (time.time() - mt) / 3600.0
            if age_h > safe_max_age:
                return {}
        key = str(fp.resolve())
        hit = _SIM_CACHE.get(key)
        if hit is not None and hit[0] == mt_key:
            return dict(hit[1])
        raw = json.loads(fp.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, Mapping) or not raw.get("ok"):
            return {}
        gen_iso = str(raw.get("generated_at_utc") or "")
        if gen_iso and safe_max_age > 0.0:
            try:
                gdt = datetime.fromisoformat(gen_iso.replace("Z", "+00:00"))
                if gdt.tzinfo is None:
                    gdt = gdt.replace(tzinfo=timezone.utc)
                if (datetime.now(timezone.utc) - gdt).total_seconds() / 3600.0 > safe_max_age:
                    return {}
            except ValueError as _gdt_exc:
                _logger.debug("superalpha sim timestamp parse skipped: %s", _gdt_exc)
        parsed = dict(raw)
        _SIM_CACHE[key] = (mt_key, parsed)
        return dict(parsed)
    except Exception as _sim_exc:
        _logger.debug("load_cached_superalpha_sim skipped for %s: %s", fp, _sim_exc)
        return {}


def get_superalpha_family_weights(
    root: str | Path | None = None,
    *,
    sim_path: str | Path | None = None,
    max_age_hours: float = 168.0,
) -> dict[str, float]:
    cached = load_cached_superalpha_sim(root=root, sim_path=sim_path, max_age_hours=max_age_hours)
    fw = cached.get("family_weights")
    if not isinstance(fw, Mapping):
        return {}
    out: dict[str, float] = {}
    for k, v in fw.items():
        fv = _safe_float(v, float("nan"))
        if not math.isfinite(fv):
            continue
        parts = str(k).split("|")
        if len(parts) == 3:
            norm_k = f"{parts[0].strip().upper()}|{parts[1].strip().upper()}|{parts[2].strip().lower()}"
        else:
            norm_k = str(k).strip()
        out[norm_k] = fv
    return out


def _compute_weighting_comparison(
    members: Sequence[Mapping[str, Any]],
    *,
    pnl_cache: Mapping[str, np.ndarray],
    max_weight: float,
    min_overlap_days: int = 30,
) -> dict[str, Any]:
    m = len(members)
    if m == 0:
        return {}
    corr_m = np.eye(m, dtype=np.float64)
    for i in range(m):
        for j in range(i + 1, m):
            rho, _ = compute_pair_correlation(members[i], members[j], pnl_cache, min_overlap_days=min_overlap_days)
            corr_m[i, j] = rho
            corr_m[j, i] = rho
    sharpes = np.asarray([float(x.get("sharpe") or 0.0) for x in members], dtype=np.float64)
    fitnesses = np.asarray([float(x.get("fitness") or 0.0) for x in members], dtype=np.float64)
    turnovers = np.asarray([max(0.01, float(x.get("turnover") or 0.10)) for x in members], dtype=np.float64)
    vols = np.asarray([1.0 / max(0.55, min(2.2, math.sqrt(max(0.1, float(x.get("fitness") or 1.0))))) for x in members], dtype=np.float64)
    vols = vols / max(1e-6, float(np.median(vols)))
    cov = np.outer(vols, vols) * (0.90 * corr_m + 0.10 * np.eye(m, dtype=np.float64))

    def _eval_weights(raw_w: np.ndarray) -> dict[str, Any]:
        eff_cap = max(float(max_weight), (1.0 / float(m)) + 0.001)
        w = _project_capped_simplex(raw_w, eff_cap)
        p_std = math.sqrt(max(1e-12, float(w @ cov @ w)))
        p_sh = float((w @ (sharpes * vols)) / p_std)
        p_to = float(w @ turnovers)
        p_fit = float(w @ fitnesses) * (p_sh / max(0.1, float(w @ sharpes)))
        return {
            "weights": [round(float(x), 4) for x in w],
            "sim_sharpe": round(p_sh, 4),
            "sim_fitness": round(p_fit, 4),
            "portfolio_turnover": round(p_to, 4),
            "max_weight": round(float(np.max(w)), 4),
        }

    eq_w = np.ones(m, dtype=np.float64) / float(m)
    inv_to_raw = 1.0 / turnovers
    inv_to_w = inv_to_raw / max(1e-12, float(np.sum(inv_to_raw)))
    inv_vol_raw = 1.0 / np.maximum(vols, 0.20)
    inv_vol_w = inv_vol_raw / max(1e-12, float(np.sum(inv_vol_raw)))
    mult_priors = np.asarray([
        max(0.5, float(x.get("pyramid_multiplier") or 1.0) * float(x.get("osmosis_diversity_bonus") or 1.0) * (0.65 + 0.35 * float(x.get("usa_d0_e2m_priority") or 1.0)))
        for x in members
    ], dtype=np.float64)
    mult_rp_raw = inv_vol_w * mult_priors
    mult_rp_w = mult_rp_raw / max(1e-12, float(np.sum(mult_rp_raw)))
    low_to_rp_raw = 0.50 * inv_to_w + 0.50 * inv_vol_w
    low_to_rp_w = low_to_rp_raw / max(1e-12, float(np.sum(low_to_rp_raw)))

    def _eval_with_mult(raw_w: np.ndarray) -> dict[str, Any]:
        ev = _eval_weights(raw_w)
        w_arr = np.asarray(ev["weights"], dtype=np.float64)
        ev["mult_lift"] = round(float(w_arr @ mult_priors), 4)
        return ev

    pair_map: dict[str, float] = {}
    for i in range(m):
        ai = str(members[i].get("alpha_id") or f"m{i}")
        for j in range(i + 1, m):
            aj = str(members[j].get("alpha_id") or f"m{j}")
            pair_map[f"{ai}|{aj}"] = round(float(corr_m[i, j]), 4)
    return {
        "equal_weight": _eval_with_mult(eq_w),
        "inverse_turnover": _eval_with_mult(inv_to_w),
        "risk_parity": _eval_with_mult(inv_vol_w),
        "mult_tilted_rp": _eval_with_mult(mult_rp_w),
        "low_to_rp_blend": _eval_with_mult(low_to_rp_w),
        "pairwise_corr_matrix": pair_map,
    }


def _build_superalpha_combo_expression(
    member_ids: Sequence[str],
    weights: Sequence[float],
    weighting_name: str,
) -> str:
    if not member_ids:
        return ""
    if weighting_name in ("inverse_turnover", "low_to_rp_blend"):
        return "scale(combo_a(alpha, nlength=255, mode='algo1') / (turnover + 0.05))"
    if weighting_name in ("risk_parity", "mult_tilted_rp"):
        return "scale(combo_a(alpha, nlength=255, mode='algo2'))"
    terms = [f"{float(w):.4f} * {aid}" for aid, w in zip(member_ids, weights)]
    return " + ".join(terms)


def assemble_and_precheck_superalpha_candidates(
    *,
    vault_db_path: str | Path | None = None,
    sim_report: Mapping[str, Any] | None = None,
    output_path: str | Path | None = None,
    hard_corr_veto: float = 0.70,
    target_corr_cap: float = 0.45,
    max_single_weight: float = 0.25,
    max_turnover: float = 0.40,
    excluded_pairs_min_corr: float = 0.70,
) -> dict[str, Any]:
    v_path = Path(vault_db_path) if vault_db_path else default_vault_db_path()
    report = dict(sim_report) if isinstance(sim_report, Mapping) else run_superalpha_optimization(
        vault_db_path=v_path,
        output_path=None,
    )
    if not report.get("ok"):
        return {"ok": False, "error": report.get("error") or "superalpha_sim_failed"}

    uni = load_superalpha_universe(v_path)
    submitted_list = list(uni.get("submitted") or [])
    submitted_ids = {str(r.get("alpha_id") or "").strip() for r in submitted_list if str(r.get("alpha_id") or "").strip()}
    pnl_cache = uni.get("pnl_cache") or {}
    all_by_id: dict[str, dict[str, Any]] = {}
    for rec in submitted_list + list(uni.get("candidates") or []):
        aid = str(rec.get("alpha_id") or "").strip()
        if aid:
            all_by_id[aid] = rec

    corr_mat = report.get("account_correlation_matrix") or {}
    vetoed_pairs: list[dict[str, Any]] = []
    for pair in (corr_mat.get("top_correlated_pairs") or []):
        rho = abs(float(pair.get("corr") or 0.0))
        if rho >= float(excluded_pairs_min_corr):
            vetoed_pairs.append({
                "alpha_id_a": str(pair.get("alpha_id_a") or ""),
                "alpha_id_b": str(pair.get("alpha_id_b") or ""),
                "corr": round(float(pair.get("corr") or 0.0), 4),
                "method": str(pair.get("method") or ""),
                "reason": "HARD_CORR_VETO_GE_0.70",
            })

    vetoed_edge_set = {
        tuple(sorted((p["alpha_id_a"], p["alpha_id_b"])))
        for p in vetoed_pairs
        if p["alpha_id_a"] and p["alpha_id_b"]
    }

    def _evaluate_baskets(raw_baskets: Sequence[Mapping[str, Any]], *, require_all_submitted: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        accepted: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        for b in raw_baskets:
            members_raw = list(b.get("members") or [])
            m_ids = [str(x.get("alpha_id") or "") for x in members_raw if str(x.get("alpha_id") or "")]
            if not m_ids:
                continue
            unsubmitted_reqs = [
                {
                    "alpha_id": str(x.get("alpha_id") or ""),
                    "region": str(x.get("region") or ""),
                    "delay": int(x.get("delay") if x.get("delay") is not None else 1),
                    "sharpe": float(x.get("sharpe") or 0.0),
                    "fitness": float(x.get("fitness") or 0.0),
                }
                for x in members_raw
                if str(x.get("alpha_id") or "") not in submitted_ids
            ]
            violated_pairs: list[dict[str, Any]] = []
            max_seen_corr = 0.0
            for i in range(len(m_ids)):
                for j in range(i + 1, len(m_ids)):
                    ek = tuple(sorted((m_ids[i], m_ids[j])))
                    if ek in vetoed_edge_set:
                        violated_pairs.append({"pair": list(ek), "reason": "ACCOUNT_TOP_VETOED_PAIR"})
                    ra = all_by_id.get(m_ids[i])
                    rb = all_by_id.get(m_ids[j])
                    if ra is not None and rb is not None:
                        rho, meth = compute_pair_correlation(ra, rb, pnl_cache)
                        if abs(rho) > max_seen_corr:
                            max_seen_corr = abs(rho)
                        if abs(rho) >= float(hard_corr_veto):
                            violated_pairs.append({"pair": list(ek), "corr": round(rho, 4), "method": meth, "reason": "HARD_CORR_VETO"})

            eff_max_w = float(b.get("effective_max_weight") or max((float(x.get("weight") or 0.0) for x in members_raw), default=0.0))
            port_to = float(b.get("portfolio_turnover") or 0.0)
            bsize = int(b.get("actual_basket_size") or len(m_ids))
            cap_relaxed_small = bsize < 4
            issues: list[str] = []
            if require_all_submitted and unsubmitted_reqs:
                issues.append(f"CONTAINS_UNSUBMITTED:{len(unsubmitted_reqs)}")
            if violated_pairs:
                issues.append("PAIRWISE_CORR_GE_0.70")
            if max_seen_corr > float(target_corr_cap):
                issues.append(f"PAIRWISE_CORR_ABOVE_TARGET:{max_seen_corr:.4f}")
            if (not cap_relaxed_small) and eff_max_w > float(max_single_weight) + 1e-4:
                issues.append(f"MAX_WEIGHT_EXCEEDED:{eff_max_w:.4f}")
            if port_to > float(max_turnover) + 1e-4:
                issues.append(f"TURNOVER_EXCEEDED:{port_to:.4f}")

            rich_members = [all_by_id.get(mid, x) for mid, x in zip(m_ids, members_raw)]
            w_cmp = _compute_weighting_comparison(
                rich_members,
                pnl_cache=pnl_cache,
                max_weight=float(max_single_weight),
            )
            pair_corr_mat = w_cmp.pop("pairwise_corr_matrix", {})
            _w_modes = ("mult_tilted_rp", "low_to_rp_blend", "inverse_turnover", "risk_parity", "equal_weight")
            _feasible_w = [
                k for k in _w_modes
                if float((w_cmp.get(k) or {}).get("portfolio_turnover", 1.0)) <= float(max_turnover) + 1e-4
                and (cap_relaxed_small or float((w_cmp.get(k) or {}).get("max_weight", 1.0)) <= float(max_single_weight) + 1e-4)
            ] or list(_w_modes)
            rec_w = max(
                _feasible_w,
                key=lambda k: float((w_cmp.get(k) or {}).get("sim_sharpe", 0.0)) * float((w_cmp.get(k) or {}).get("mult_lift", 1.0)),
            )
            rec_weights = (w_cmp.get(rec_w) or {}).get("weights") or [1.0 / len(m_ids)] * len(m_ids)
            entry: dict[str, Any] = {
                "track": "LIVE_SUBMITTED" if (require_all_submitted or not unsubmitted_reqs) else "SHADOW_POTENTIAL",
                "target_basket_size": int(b.get("target_basket_size") or bsize),
                "actual_basket_size": bsize,
                "member_ids": m_ids,
                "distinct_regions": int(b.get("distinct_regions") or 0),
                "distinct_categories": int(b.get("distinct_categories") or 0),
                "max_pairwise_corr": round(max_seen_corr, 4),
                "avg_pairwise_corr": round(float(b.get("avg_pairwise_corr") or 0.0), 4),
                "pairwise_corr_matrix": pair_corr_mat,
                "portfolio_turnover": round(port_to, 4),
                "effective_max_weight": round(eff_max_w, 4),
                "simulated_portfolio_sharpe": float(b.get("simulated_portfolio_sharpe") or 0.0),
                "consultant_payout_multiplier_lift": float(b.get("consultant_payout_multiplier_lift") or 1.0),
                "weighting_comparison": w_cmp,
                "recommended_weighting": rec_w,
                "combo_expression": _build_superalpha_combo_expression(m_ids, rec_weights, rec_w),
                "unlock_requires_regular_alphas": unsubmitted_reqs,
                "precheck_passed": len(issues) == 0 and not cap_relaxed_small,
                "issues": issues,
                "violated_pairs": violated_pairs,
                "members": members_raw,
            }
            if entry["precheck_passed"]:
                accepted.append(entry)
            else:
                rejected.append(entry)
        return accepted, rejected

    gap_map = build_pyramid_osmosis_gap_map(submitted_list) if submitted_list else {}
    live_sim = simulate_superalpha_portfolios(
        submitted_list,
        gap_map,
        pnl_cache,
        basket_sizes=(4, 6, 8, 10),
        max_weight=float(max_single_weight),
        max_pairwise_corr=float(target_corr_cap),
        max_turnover=float(max_turnover),
    ) if len(submitted_list) >= 4 else {"baskets": []}
    live_ready, live_rejected = _evaluate_baskets(live_sim.get("baskets") or [], require_all_submitted=True)
    if not live_ready and len(submitted_list) >= 4:
        live_sim_relaxed = simulate_superalpha_portfolios(
            submitted_list,
            gap_map,
            pnl_cache,
            basket_sizes=(4, 6, 8, 10),
            max_weight=0.35,
            max_pairwise_corr=float(target_corr_cap),
            max_turnover=float(max_turnover),
        )
        live_ready, live_rejected = _evaluate_baskets(live_sim_relaxed.get("baskets") or [], require_all_submitted=True)
        for lr in live_ready:
            lr["weight_cap_relaxed_to"] = 0.35

    shadow_ready, shadow_rejected = _evaluate_baskets(
        (report.get("superalpha_simulation") or {}).get("baskets") or [],
        require_all_submitted=False,
    )
    primary_ready = live_ready if live_ready else shadow_ready
    primary_rejected = live_rejected + shadow_rejected

    out_payload = {
        "ok": True,
        "schema_version": "superalpha_ready_baskets_p591_v2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "vault_db_path": str(v_path),
        "precheck_gates": {
            "hard_corr_veto": float(hard_corr_veto),
            "target_corr_cap": float(target_corr_cap),
            "max_single_weight": float(max_single_weight),
            "max_turnover": float(max_turnover),
            "superalpha_daily_quota": 1,
        },
        "vetoed_high_corr_pairs": vetoed_pairs,
        "live_submitted_baskets_count": len(live_ready),
        "live_submitted_baskets": live_ready,
        "best_live_submitted_basket": max(live_ready, key=lambda x: x["consultant_payout_multiplier_lift"]) if live_ready else None,
        "shadow_potential_baskets_count": len(shadow_ready),
        "shadow_potential_baskets": shadow_ready,
        "ready_baskets_count": len(primary_ready),
        "ready_baskets": primary_ready,
        "rejected_baskets_count": len(primary_rejected),
        "rejected_baskets": primary_rejected,
        "best_ready_basket": primary_ready[-1] if primary_ready else None,
    }
    target_p = Path(output_path) if output_path is not None else (_REPO_ROOT / "data_persistence" / "superalpha_ready_baskets.json")
    atomic_write_json(target_p, out_payload, indent=2, ensure_ascii=False)
    return out_payload
