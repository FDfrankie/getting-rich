from __future__ import annotations

import argparse
import json
import logging
import math
import os
import pickle
import re
import sqlite3
import threading
import time
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from worldquant_brain.ai_tuned_pool_loader import (
    _OP_CALL_RE,
    _UNCOVERED_PYRAMID_REGIONS,
    _USA_ONLY_UNIVERSE_FLAGS,
    _candidate_hash,
    _extract_batch_date,
    _is_gold_safe_expression,
    _is_region_locked,
    _iter_batch_files,
    _read_batch_json_safe,
    _safe_int,
    _sanitize_settings,
    compute_eiv_priority_score,
    compute_freshness_decay,
)
from worldquant_brain.d0_and_ast_engine import validate_usa_d0_expression
from worldquant_brain.fastexpr_linter import has_nested_turnover_wrapper, lint_fastexpr
from worldquant_brain.local_alpha_prescreener import (
    _SURROGATE_RAW_PV,
    _SURROGATE_STOP_TOKS,
    _SURROGATE_TOKEN_RE,
    _atomic_replace_with_retry,
    _predict_corr_estimator_proba,
    _read_bytes_with_retry,
    _surrogate_core_signature,
    _surrogate_non_pv_tokens,
    _surrogate_prefix,
    apply_causal_prior_shift,
    extract_alpha_surrogate_features,
    resolve_effective_corr_threshold,
)
from worldquant_brain.shared_constants import NON_FIELD_TOKENS

_logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_POOL_DIR = _REPO_ROOT / "ai_tuned_alphas"
_DEFAULT_REPORT_PATH = _REPO_ROOT / "data_persistence" / "ai_tuned_triage_report.json"
_DEFAULT_FEEDBACK_PATH = _REPO_ROOT / "data_persistence" / "failed_checks_feedback.json"

_POISON_FND110_RE = re.compile(r"\bfnd110_[a-z0-9_]*\b|\bfundamental110\b", re.IGNORECASE)
_LONG_TS_WINDOW_RE = re.compile(r"\bts_[a-z0-9_]+\([^;]+,\s*(?:[6-9]\d\d|\d{4,})\s*(?:,|\))", re.IGNORECASE)
_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b(?!\s*\()")
_WS_RE = re.compile(r"\s+")

_USA_D0_DEAD_DATASETS: frozenset[str] = frozenset({
    "ai_news_scores",
    "social_sent_score",
    "acquisition_model",
    "other545",
    "model68",
    "forward_beta_risk",
    "event_sentiment_signals",
    "model267",
    "news_sentiment_nlp",
    "news_sentiment_transfer",
})
_WINNING_NEUTS: frozenset[str] = frozenset({"CROWDING", "FAST", "REVERSION_AND_MOMENTUM"})
_WINNING_OPS: frozenset[str] = frozenset({"winsorize", "zscore", "vector_neut", "ts_decay_linear", "hump"})
_DEFICIT_REGIONS: frozenset[str] = frozenset({"CHN", "DEU", "GLB", "ASI", "JPN", "EUR", "GBR"})
_POSTING_CAP = 80

_LOOKUP_CACHE_LOCK = threading.Lock()
_LOOKUP_CACHE: dict[str, tuple[tuple[int, int], dict[str, tuple[str, float, float]]]] = {}


def default_triage_index_path() -> Path:
    state_dir = Path(os.getenv("QUANT_LOCAL_STATE_DIR") or r"C:\quant_envs\state")
    return state_dir / "ai_tuned_triage_index.sqlite"


def default_vault_db_path() -> Path:
    state_dir = Path(os.getenv("QUANT_LOCAL_STATE_DIR") or r"C:\quant_envs\state")
    return state_dir / "alpha_vault.db"


def default_surrogate_model_dir() -> Path:
    state_dir = Path(os.getenv("QUANT_LOCAL_STATE_DIR") or r"C:\quant_envs\state")
    return state_dir / "models"


def _canon_norm(expr: str) -> str:
    return _WS_RE.sub("", str(expr or "").strip().lower())


def _extract_ast_tokens(expr: str) -> tuple[frozenset[str], frozenset[str], tuple[str, ...]]:
    ops_raw = [m.lower() for m in _OP_CALL_RE.findall(expr)]
    op_set = frozenset(ops_raw)
    all_ids = {m.lower() for m in _IDENT_RE.findall(expr)}
    fields = frozenset(t for t in all_ids if t not in NON_FIELD_TOKENS and t not in op_set and len(t) >= 2)
    return op_set, fields, tuple(sorted(ops_raw))


def _jaccard_sets(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return float(inter) / float(len(a) + len(b) - inter)


class _RegionDelayInvertedIndex:
    def __init__(self, *, posting_cap: int = _POSTING_CAP) -> None:
        self.posting_cap = max(8, int(posting_cap))
        self.exact_norms: dict[tuple[str, int], set[str]] = {}
        self.exact_skeletons: dict[tuple[str, int], set[tuple[tuple[str, ...], frozenset[str]]]] = {}
        self.field_postings: dict[tuple[str, int], dict[str, list[frozenset[str]]]] = {}
        self.combined_postings: dict[tuple[str, int], dict[str, list[frozenset[str]]]] = {}

    def add(
        self,
        region: str,
        delay: int,
        expr: str,
        *,
        include_ast_clone: bool = True,
        include_field_overlap: bool = False,
    ) -> None:
        rk = (str(region or "USA").strip().upper() or "USA", int(delay))
        norm = _canon_norm(expr)
        if not norm:
            return
        op_set, field_set, sorted_ops = _extract_ast_tokens(expr)
        if include_ast_clone:
            self.exact_norms.setdefault(rk, set()).add(norm)
            if field_set:
                self.exact_skeletons.setdefault(rk, set()).add((sorted_ops, field_set))
                combined = op_set | field_set
                cp = self.combined_postings.setdefault(rk, {})
                for fld in field_set:
                    lst = cp.get(fld)
                    if lst is None:
                        cp[fld] = [combined]
                    elif len(lst) < self.posting_cap:
                        lst.append(combined)
        if include_field_overlap and field_set:
            fp = self.field_postings.setdefault(rk, {})
            for fld in field_set:
                lst = fp.get(fld)
                if lst is None:
                    fp[fld] = [field_set]
                elif len(lst) < self.posting_cap:
                    lst.append(field_set)

    def max_ast_similarity(
        self,
        region: str,
        delay: int,
        canon_norm: str,
        op_set: frozenset[str],
        field_set: frozenset[str],
        sorted_ops: tuple[str, ...],
    ) -> float:
        rk = (region, delay)
        en = self.exact_norms.get(rk)
        if en and canon_norm in en:
            return 1.0
        es = self.exact_skeletons.get(rk)
        if es and field_set and (sorted_ops, field_set) in es:
            return 1.0
        cp = self.combined_postings.get(rk)
        if not cp or not field_set:
            return 0.0
        combined = op_set | field_set
        rarest = sorted(
            (f for f in field_set if f in cp),
            key=lambda f: len(cp[f]),
        )[:2]
        best = 0.0
        for fld in rarest:
            for ref in cp[fld]:
                sim = _jaccard_sets(combined, ref)
                if sim > best:
                    best = sim
                    if best > 0.85:
                        return best
        return best

    def max_field_jaccard(self, region: str, delay: int, field_set: frozenset[str]) -> float:
        fp = self.field_postings.get((region, delay))
        if not fp or not field_set:
            return 0.0
        rarest = sorted(
            (f for f in field_set if f in fp),
            key=lambda f: len(fp[f]),
        )[:2]
        best = 0.0
        for fld in rarest:
            for ref in fp[fld]:
                sim = _jaccard_sets(field_set, ref)
                if sim > best:
                    best = sim
                    if best >= 0.99:
                        return best
        return best


def _parse_region_delay(settings_raw: Any, fallback_region: str = "USA", fallback_delay: int = 1) -> tuple[str, int]:
    if isinstance(settings_raw, Mapping):
        cfg = settings_raw
    elif isinstance(settings_raw, str) and settings_raw.strip():
        try:
            loaded = json.loads(settings_raw)
            cfg = loaded if isinstance(loaded, Mapping) else {}
        except (TypeError, ValueError):
            cfg = {}
    else:
        cfg = {}
    reg = str(cfg.get("region") or fallback_region or "USA").strip().upper() or "USA"
    raw_dly = cfg.get("delay")
    try:
        dly = int(raw_dly) if raw_dly is not None else int(fallback_delay)
    except (TypeError, ValueError):
        dly = int(fallback_delay)
    return reg, dly


def _load_vault_and_failed_corr_indices(
    vault_db_path: Path | None,
    feedback_path: Path | None,
) -> tuple[_RegionDelayInvertedIndex, _RegionDelayInvertedIndex, dict[str, int]]:
    vault_idx = _RegionDelayInvertedIndex(posting_cap=_POSTING_CAP)
    failed_idx = _RegionDelayInvertedIndex(posting_cap=_POSTING_CAP)
    stats = {"vault_rows": 0, "failed_corr_rows": 0, "feedback_rows": 0}
    if vault_db_path is not None and vault_db_path.is_file():
        try:
            uri = f"file:{vault_db_path.as_posix()}?mode=ro"
            with closing(sqlite3.connect(uri, uri=True, timeout=5.0)) as conn:
                tbls = {
                    str(r[0])
                    for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                    if r and r[0]
                }
                if "funnel_reference_db" in tbls:
                    cur = conn.execute(
                        "SELECT expression, settings_json, outcome, reason, updated_at FROM funnel_reference_db"
                    )
                    for expr, s_json, outcome, reason, _upd in cur:
                        if not expr:
                            continue
                        reg, dly = _parse_region_delay(s_json)
                        expr_s = str(expr)
                        vault_idx.add(reg, dly, expr_s, include_ast_clone=True, include_field_overlap=False)
                        stats["vault_rows"] += 1
                        out_u = str(outcome or "").upper()
                        rsn_u = str(reason or "").upper()
                        if (
                            "CORR" in out_u
                            or "PROD_CORRELATION" in rsn_u
                            or "SELF_CORRELATION" in rsn_u
                            or "CLUSTER_TEST" in rsn_u
                        ):
                            failed_idx.add(reg, dly, expr_s, include_ast_clone=False, include_field_overlap=True)
                            stats["failed_corr_rows"] += 1
                if "alphas" in tbls:
                    cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(alphas)").fetchall() if len(r) > 1}
                    if "expression" in cols:
                        sel_reg = "region" if "region" in cols else "'USA'"
                        sel_set = "settings_json" if "settings_json" in cols else "NULL"
                        for expr, reg_v, s_json in conn.execute(
                            f"SELECT expression, {sel_reg}, {sel_set} FROM alphas"
                        ):
                            if not expr:
                                continue
                            reg, dly = _parse_region_delay(s_json, fallback_region=str(reg_v or "USA"))
                            vault_idx.add(reg, dly, str(expr), include_ast_clone=True, include_field_overlap=False)
                            stats["vault_rows"] += 1
        except Exception as exc:
            _logger.warning("Vault preload warning during triage indexing: %s", exc)
    if feedback_path is not None and feedback_path.is_file():
        try:
            fb_raw = json.loads(feedback_path.read_text(encoding="utf-8-sig"))
            for row in (fb_raw.get("recent_failures") or []):
                if not isinstance(row, Mapping):
                    continue
                expr = str(row.get("expression") or "").strip()
                if not expr:
                    continue
                checks_txt = " ".join(str(row.get(k) or "") for k in ("status", "reason", "raw_reason", "failure_code", "check", "failed_checks", "failed_codes")).upper()
                if not any(k in checks_txt for k in ("CORR", "CLUSTER")):
                    continue
                reg, dly = _parse_region_delay(row.get("settings"), fallback_region=str(row.get("region") or "USA"), fallback_delay=int(row.get("delay") if row.get("delay") is not None else 1))
                failed_idx.add(reg, dly, expr, include_ast_clone=False, include_field_overlap=True)
                stats["feedback_rows"] += 1
        except Exception as exc:
            _logger.warning("Feedback preload warning during triage indexing: %s", exc)
    return vault_idx, failed_idx, stats


def _load_surrogate_artifact(model_dir: Path | None) -> tuple[dict[str, Any] | None, float | None]:
    if model_dir is None:
        return None, None
    mp = model_dir / "brain_surrogate_prescreener.pkl"
    if not mp.is_file():
        return None, None
    try:
        art = pickle.loads(_read_bytes_with_retry(mp))
        if not isinstance(art, dict):
            return None, None
        raw_thr = art.get("recommended_corr_threshold")
        rec_thr: float | None = None
        if raw_thr is not None and not isinstance(raw_thr, bool):
            rf = float(raw_thr)
            if math.isfinite(rf):
                rec_thr = rf
        return art, rec_thr
    except Exception as exc:
        _logger.warning("Surrogate model load skipped during triage indexing: %s", exc)
        return None, None


def _apply_corr_calibrator_vec(probs: np.ndarray, cal_obj: Any) -> np.ndarray:
    if not isinstance(cal_obj, dict) or probs.size == 0:
        return probs
    kind = str(cal_obj.get("kind") or "")
    out = probs.astype(np.float64, copy=True)
    ep = np.clip(out, 1e-6, 1.0 - 1e-6)
    if kind == "temperature":
        temp = max(0.25, float(cal_obj.get("temperature") or 1.0))
        lv = np.log(ep / (1.0 - ep))
        return 1.0 / (1.0 + np.exp(-lv / temp))
    if kind == "beta":
        ba = max(0.05, float(cal_obj.get("a", 1.0)))
        bb = max(0.05, float(cal_obj.get("b", 1.0)))
        bc = float(cal_obj.get("c", 0.0))
        zv = np.clip(ba * np.log(ep) - bb * np.log(1.0 - ep) + bc, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-zv))
    if kind == "isotonic_beta" and cal_obj.get("iso_model") is not None:
        p_iso = np.asarray(cal_obj["iso_model"].predict(ep), dtype=np.float64)
        ba = max(0.05, float(cal_obj.get("a", 1.0)))
        bb = max(0.05, float(cal_obj.get("b", 1.0)))
        bc = float(cal_obj.get("c", 0.0))
        zv = np.clip(ba * np.log(ep) - bb * np.log(1.0 - ep) + bc, -30.0, 30.0)
        p_b = 1.0 / (1.0 + np.exp(-zv))
        return 0.80 * p_iso + 0.20 * p_b
    if kind == "isotonic" and cal_obj.get("model") is not None:
        return np.asarray(cal_obj["model"].predict(out), dtype=np.float64)
    if kind == "platt" and cal_obj.get("model") is not None:
        lv = np.log(ep / (1.0 - ep)).reshape(-1, 1)
        return np.asarray(cal_obj["model"].predict_proba(lv)[:, 1], dtype=np.float64)
    return out


def _score_batch_with_surrogate(
    candidates: list[dict[str, Any]],
    art: dict[str, Any] | None,
    *,
    base_max_corr_risk: float = 0.88,
    chunk_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    n = len(candidates)
    if n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), []
    if art is None or (art.get("pass_model") is None and art.get("corr_model") is None):
        return np.full(n, 0.5, dtype=np.float64), np.zeros(n, dtype=np.float64), [float(base_max_corr_risk)] * n

    cols = art["feature_columns"]
    pass_cols = art.get("pass_feature_columns") or cols
    corr_cols = art.get("corr_feature_columns") or cols
    prs = art.get("pass_rate_stats") if isinstance(art.get("pass_rate_stats"), dict) else None
    crs = art.get("corr_rate_stats") if isinstance(art.get("corr_rate_stats"), dict) else None
    need_pass_tr = bool(prs is not None and "tok_max_rate_tr" in pass_cols)
    need_corr_tr = bool(crs is not None and "reg_ds_corr_rate_tr" in corr_cols)
    need_t7 = bool(need_corr_tr and ("tok_7d_corr_mean" in corr_cols or "tok_7d_corr_max" in corr_cols))
    need_ta = bool(need_corr_tr and ("tok_all_corr_mean" in corr_cols or "tok_all_corr_max" in corr_cols or "tok_max_cnt_log1p" in corr_cols))
    need_rdd = bool(need_corr_tr and ("rdd_corr_rate_tr" in corr_cols or "skel_corr_rate_tr" in corr_cols or "non_pv_density" in corr_cols))
    need_cs = bool(need_corr_tr and ("core_sig_corr_rate_tr" in corr_cols or "core_sig_cnt_log1p" in corr_cols))
    need_rd7 = bool(need_corr_tr and ("rd_7d_corr_rate_tr" in corr_cols))
    need_ho = bool(need_corr_tr and ("has_outer_ortho_ast" in corr_cols))

    if need_rdd:
        from worldquant_brain.d0_and_ast_engine import skeleton_hash as _sk_fn
    else:
        _sk_fn = None
    if need_ho:
        from worldquant_brain.corr_immune import has_outer_orthogonalization_ast as _ho_fn
    else:
        _ho_fn = None

    glob_ece = art.get("corr_ece")
    glob_ece_ok = True
    if glob_ece is not None and not isinstance(glob_ece, bool):
        try:
            if float(glob_ece) > 0.15:
                glob_ece_ok = False
        except (TypeError, ValueError):
            glob_ece_ok = True
    reg_metrics = art.get("corr_regional_metrics") or {}
    rd_metrics = art.get("corr_region_delay_metrics") or {}
    raw_rec_thr = art.get("recommended_corr_threshold")
    rec_thr_val: float | None = None
    if raw_rec_thr is not None and not isinstance(raw_rec_thr, bool):
        try:
            rf = float(raw_rec_thr)
            if math.isfinite(rf):
                rec_thr_val = round(rf, 4)
        except (TypeError, ValueError):
            rec_thr_val = None

    pass_out = np.full(n, 0.5, dtype=np.float64)
    corr_out = np.zeros(n, dtype=np.float64)
    thr_out = [float(base_max_corr_risk)] * n

    pass_model = art.get("pass_model")
    corr_model = art.get("corr_model")
    cal_obj = art.get("corr_calibrator")
    cps_obj = art.get("corr_prior_shift") if isinstance(art.get("corr_prior_shift"), dict) else None
    use_prior_shift = bool(cps_obj is not None and cps_obj.get("enabled"))

    for start in range(0, n, max(256, int(chunk_size))):
        end = min(n, start + max(256, int(chunk_size)))
        m = end - start
        mat_p = np.zeros((m, len(pass_cols)), dtype=np.float64)
        mat_c = np.zeros((m, len(corr_cols)), dtype=np.float64)
        for row_i in range(m):
            cand = candidates[start + row_i]
            expr = cand["expression"]
            reg_u = cand["region"]
            ds_l = cand["dataset_id"]
            dly = cand["delay"]
            f_map = extract_alpha_surrogate_features(expr, reg_u, ds_l, dly)
            t_list: list[str] | None = None
            if need_pass_tr and prs is not None:
                pw = float(prs.get("prior_w", 10.0))
                rpw = float(prs.get("reg_prior_w", 20.0))
                g_prior = (float(prs.get("g_f", 0.0)) + 2.0) / (float(prs.get("g_a", 0.0)) + 10.0)
                r_prior = (float((prs.get("reg_f") or {}).get(reg_u, 0.0)) + rpw * g_prior) / (float((prs.get("reg_a") or {}).get(reg_u, 0.0)) + rpw)
                t_list = _surrogate_non_pv_tokens(expr)
                tok_set = set(t_list)
                tok_f = prs.get("tok_f") or {}
                tok_a = prs.get("tok_a") or {}
                if tok_set:
                    rates = [(float(tok_f.get(f"{reg_u}|{t}", 0.0)) + pw * r_prior) / (float(tok_a.get(f"{reg_u}|{t}", 0.0)) + pw) for t in tok_set]
                    f_map["tok_max_rate_tr"] = max(rates)
                    f_map["tok_mean_rate_tr"] = float(np.mean(rates))
                else:
                    f_map["tok_max_rate_tr"] = r_prior
                    f_map["tok_mean_rate_tr"] = r_prior
                f_map["reg_rate_tr"] = r_prior
            if need_corr_tr and crs is not None:
                if t_list is None:
                    t_list = _surrogate_non_pv_tokens(expr)
                pfx = _surrogate_prefix(expr)
                pw_c = float(crs.get("prior_w", 15.0))
                rpw_c = float(crs.get("reg_prior_w", 10.0))
                gp_c = (float(crs.get("g_f", 0.0)) + 2.0) / (float(crs.get("g_a", 0.0)) + 10.0)
                rr_c = (float((crs.get("reg_f") or {}).get(reg_u, 0.0)) + rpw_c * gp_c) / (float((crs.get("reg_a") or {}).get(reg_u, 0.0)) + rpw_c)
                ds_k = f"{reg_u}|{ds_l}"
                pf_k = f"{reg_u}|{pfx}"
                f_map["reg_corr_rate_tr"] = rr_c
                f_map["reg_ds_corr_rate_tr"] = (float((crs.get("rds_f") or {}).get(ds_k, 0.0)) + pw_c * rr_c) / (float((crs.get("rds_a") or {}).get(ds_k, 0.0)) + pw_c)
                f_map["reg_pfx_corr_rate_tr"] = (float((crs.get("rpf_f") or {}).get(pf_k, 0.0)) + pw_c * rr_c) / (float((crs.get("rpf_a") or {}).get(pf_k, 0.0)) + pw_c)
                f_map["window_max_norm"] = float(f_map.get("window_max", 0.0)) / 100.0
                if need_t7:
                    t7_pw = float(crs.get("tok7_prior_w", 3.0))
                    t7_fm = crs.get("tok7_f") or {}
                    t7_am = crs.get("tok7_a") or {}
                    if t_list:
                        t7_r = [(float(t7_fm.get(f"{reg_u}|{tk}", 0.0)) + t7_pw * rr_c) / (float(t7_am.get(f"{reg_u}|{tk}", 0.0)) + t7_pw) for tk in set(t_list)]
                        f_map["tok_7d_corr_mean"] = float(np.mean(t7_r))
                        f_map["tok_7d_corr_max"] = float(max(t7_r))
                    else:
                        f_map["tok_7d_corr_mean"] = rr_c
                        f_map["tok_7d_corr_max"] = rr_c
                if need_ta:
                    t7_pw = float(crs.get("tok7_prior_w", 3.0))
                    ta_fm = crs.get("tok_all_f") or {}
                    ta_am = crs.get("tok_all_a") or {}
                    if t_list:
                        tk_u = set(t_list)
                        ta_r = [(float(ta_fm.get(f"{reg_u}|{tk}", 0.0)) + t7_pw * rr_c) / (float(ta_am.get(f"{reg_u}|{tk}", 0.0)) + t7_pw) for tk in tk_u]
                        ta_mc = float(max(float(ta_am.get(f"{reg_u}|{tk}", 0.0)) for tk in tk_u))
                        f_map["tok_all_corr_mean"] = float(np.mean(ta_r))
                        f_map["tok_all_corr_max"] = float(max(ta_r))
                        f_map["tok_max_cnt_log1p"] = float(math.log1p(ta_mc))
                    else:
                        f_map["tok_all_corr_mean"] = rr_c
                        f_map["tok_all_corr_max"] = rr_c
                        f_map["tok_max_cnt_log1p"] = 0.0
                f_map["is_d0"] = 1.0 if dly == 0 else 0.0
                f_map["reg_USA_d0"] = 1.0 if (reg_u == "USA" and dly == 0) else 0.0
                f_map["ast_depth_x_neut"] = float(f_map.get("ast_depth", 0.0)) * float(f_map.get("has_neut", 0.0))
                if need_rdd:
                    rdd_k = f"{reg_u}|{dly}|{ds_l}"
                    rdd_r = (float((crs.get("rdd_f") or {}).get(rdd_k, 0.0)) + 12.0 * rr_c) / (float((crs.get("rdd_a") or {}).get(rdd_k, 0.0)) + 12.0)
                    f_map["rdd_corr_rate_tr"] = rdd_r
                    r7_fm = crs.get("rdd7_f")
                    r7_am = crs.get("rdd7_a")
                    r30_fm = crs.get("rdd30_f")
                    r30_am = crs.get("rdd30_a")
                    f_map["rdd_7d_corr_rate_tr"] = (float(r7_fm.get(rdd_k, 0.0)) + 10.0 * rdd_r) / (float(r7_am.get(rdd_k, 0.0)) + 10.0) if (isinstance(r7_fm, dict) and isinstance(r7_am, dict)) else rdd_r
                    f_map["rdd_30d_corr_rate_tr"] = (float(r30_fm.get(rdd_k, 0.0)) + 10.0 * rdd_r) / (float(r30_am.get(rdd_k, 0.0)) + 10.0) if (isinstance(r30_fm, dict) and isinstance(r30_am, dict)) else rdd_r
                    sk_s = _sk_fn(expr) if _sk_fn is not None else ""
                    sk_k = f"{reg_u}|{sk_s}"
                    sk_cnt_v = float((crs.get("sk_a") or {}).get(sk_k, 0.0))
                    f_map["skel_corr_rate_tr"] = (float((crs.get("sk_f") or {}).get(sk_k, 0.0)) + 8.0 * rr_c) / (sk_cnt_v + 8.0)
                    f_map["skel_cnt_log1p"] = float(math.log1p(sk_cnt_v))
                    all_t_s = {t for t in _SURROGATE_TOKEN_RE.findall(expr.lower()) if t not in _SURROGATE_STOP_TOKS and len(t) >= 3}
                    f_map["non_pv_density"] = float(len(all_t_s - _SURROGATE_RAW_PV)) / max(1.0, float(len(all_t_s)))
                if need_cs:
                    cs_k = f"{reg_u}|{_surrogate_core_signature(expr)}"
                    cs_cnt_v = float((crs.get("cs_a") or {}).get(cs_k, 0.0))
                    f_map["core_sig_corr_rate_tr"] = (float((crs.get("cs_f") or {}).get(cs_k, 0.0)) + 5.0 * rr_c) / (cs_cnt_v + 5.0)
                    f_map["core_sig_cnt_log1p"] = float(math.log1p(cs_cnt_v))
                if need_rd7:
                    rd_k = f"{reg_u}|{dly}"
                    rd_base = (float((crs.get("rd_f") or {}).get(rd_k, 0.0)) + 10.0 * rr_c) / (float((crs.get("rd_a") or {}).get(rd_k, 0.0)) + 10.0)
                    rd7_fm = crs.get("rd7_f")
                    rd7_am = crs.get("rd7_a")
                    f_map["rd_7d_corr_rate_tr"] = (float(rd7_fm.get(rd_k, 0.0)) + 8.0 * rd_base) / (float(rd7_am.get(rd_k, 0.0)) + 8.0) if (isinstance(rd7_fm, dict) and isinstance(rd7_am, dict)) else rd_base
                if need_ho:
                    f_map["has_outer_ortho_ast"] = 1.0 if (_ho_fn is not None and _ho_fn(expr)) else 0.0
            for ci, cname in enumerate(pass_cols):
                mat_p[row_i, ci] = float(f_map.get(cname, 0.0))
            for ci, cname in enumerate(corr_cols):
                mat_c[row_i, ci] = float(f_map.get(cname, 0.0))
            trusted = glob_ece_ok
            reg_m = reg_metrics.get(reg_u)
            if isinstance(reg_m, dict) and int(reg_m.get("n") or 0) >= 25:
                rauc = reg_m.get("auc")
                if rauc is None or float(rauc) < 0.55:
                    trusted = False
            rd_m = rd_metrics.get(f"{reg_u}|D{dly}")
            if isinstance(rd_m, dict) and int(rd_m.get("n") or 0) >= 25:
                rd_auc = rd_m.get("auc")
                rd_ece = rd_m.get("ece")
                if (rd_auc is None or float(rd_auc) < 0.55) or (rd_ece is not None and float(rd_ece) > 0.15):
                    trusted = False
            thr_out[start + row_i] = float(
                resolve_effective_corr_threshold(
                    float(base_max_corr_risk),
                    {"recommended_corr_threshold": rec_thr_val, "corr_gate_trusted": trusted},
                )
            )
        if pass_model is not None:
            pass_out[start:end] = np.clip(np.asarray(_predict_corr_estimator_proba(pass_model, mat_p), dtype=np.float64), 0.0, 1.0)
        if corr_model is not None:
            raw_c = np.asarray(_predict_corr_estimator_proba(corr_model, mat_c), dtype=np.float64)
            if use_prior_shift and cps_obj is not None:
                _tr_p = float(cps_obj.get("train_prior") or 0.25)
                _damp = float(cps_obj.get("damp") or 0.75)
                _min_obs = max(1, int(cps_obj.get("min_obs") or 12))
                _win = int(cps_obj.get("window") or 30)
                _pcnt = float(cps_obj.get("pseudo_count") or 4.0)
                _by_reg = cps_obj.get("recent_labels_by_region") or {}
                _glob_h = list(cps_obj.get("recent_labels_global") or [])
                for row_i in range(m):
                    _ru = candidates[start + row_i]["region"]
                    _rh = _by_reg.get(_ru) if isinstance(_by_reg, dict) else None
                    _uh = _rh if (isinstance(_rh, list) and len(_rh) >= _min_obs) else _glob_h
                    corr_out[start + row_i] = min(
                        1.0,
                        max(
                            0.0,
                            apply_causal_prior_shift(
                                float(raw_c[row_i]),
                                _tr_p,
                                _uh,
                                damp=_damp,
                                min_obs=_min_obs,
                                window=_win,
                                pseudo_count=_pcnt,
                            ),
                        ),
                    )
            else:
                corr_out[start:end] = np.clip(_apply_corr_calibrator_vec(raw_c, cal_obj), 0.0, 1.0)

    return pass_out, corr_out, thr_out


def _is_usa_d0_expert_gap_item(dataset_id: str, expr: str) -> bool:
    ds_l = dataset_id.lower()
    ex_l = expr.lower()
    if any(k in ds_l for k in ("pv", "fnd", "fund")):
        return True
    return any(k in ex_l for k in ("close", "vwap", "returns", "cashflow", "assets", "ebitda", "operating_income", "sales", "equity", "debt"))


def build_ai_tuned_triage_index(
    *,
    pool_dir: str | Path | None = None,
    vault_db_path: str | Path | None = None,
    index_path: str | Path | None = None,
    report_path: str | Path | None = None,
    feedback_path: str | Path | None = None,
    surrogate_model_dir: str | Path | None = None,
    base_max_corr_risk: float = 0.88,
) -> dict[str, Any]:
    t0 = time.monotonic()
    target_pool = Path(pool_dir) if pool_dir is not None else _DEFAULT_POOL_DIR
    target_vault = Path(vault_db_path) if vault_db_path is not None else default_vault_db_path()
    target_index = Path(index_path) if index_path is not None else default_triage_index_path()
    target_report = Path(report_path) if report_path is not None else _DEFAULT_REPORT_PATH
    target_fb = Path(feedback_path) if feedback_path is not None else _DEFAULT_FEEDBACK_PATH
    target_model_dir = Path(surrogate_model_dir) if surrogate_model_dir is not None else default_surrogate_model_dir()

    batch_files = _iter_batch_files(target_pool)
    vault_idx, failed_idx, preload_stats = _load_vault_and_failed_corr_indices(target_vault, target_fb)
    surrogate_art, _ = _load_surrogate_artifact(target_model_dir)

    seen_hashes: set[str] = set()
    pool_seen_norms: set[tuple[str, int, str]] = set()
    pool_seen_skels: set[tuple[str, int, tuple[str, ...], frozenset[str]]] = set()
    lint_cache: dict[tuple[str, int, str, int, str, float], dict[str, Any]] = {}

    rows_x: list[tuple[str, str, str, str, int, str, float, float, float, str, str, str, str]] = []
    survivors: list[dict[str, Any]] = []
    total_raw_items = 0
    now_iso = datetime.now(timezone.utc).isoformat()

    for bf in batch_files:
        parsed = _read_batch_json_safe(bf)
        if parsed is None:
            continue
        batch_id, raw_items = parsed
        batch_date = _extract_batch_date(bf.name)
        fresh_decay = compute_freshness_decay(batch_date)
        batch_n = len(raw_items)
        for item in raw_items:
            if not isinstance(item, Mapping):
                continue
            total_raw_items += 1
            expr = str(item.get("expression") or "").strip()
            sett = _sanitize_settings(
                item.get("settings") if isinstance(item.get("settings"), Mapping) else {},
                item=item,
                batch_size=batch_n,
            )
            _apply_triage_turnover_floor(expr, sett)
            reg_u = str(sett.get("region") or "USA").strip().upper() or "USA"
            dly = int(sett.get("delay") if sett.get("delay") is not None else 1)
            ds_id = str(item.get("dataset_id") or "ai_tuned_pool").strip().lower() or "ai_tuned_pool"
            chash = _candidate_hash(
                reg_u,
                expr,
                int(sett.get("decay") or 0),
                str(sett.get("neutralization") or ""),
                float(sett.get("truncation") or 0.0),
            )
            if chash in seen_hashes:
                continue
            seen_hashes.add(chash)

            x_reason = ""
            if (not expr) or (not _is_gold_safe_expression(expr)) or has_nested_turnover_wrapper(expr):
                x_reason = "X:GOLD_UNSAFE"
            elif _is_region_locked(reg_u):
                x_reason = "X:LOCKED_REGION"
            elif _POISON_FND110_RE.search(expr) or _POISON_FND110_RE.search(ds_id):
                x_reason = "X:POISON_FND110"
            elif _LONG_TS_WINDOW_RE.search(expr):
                x_reason = "X:LONG_TS_WINDOW_600"
            else:
                op_cnt = len(_OP_CALL_RE.findall(expr))
                if op_cnt > 28 or expr.lower().count("ts_regression(") > 1:
                    x_reason = "X:GOLD_UNSAFE"
                elif reg_u != "USA" and (
                    {t.lower() for t in _IDENT_RE.findall(expr)} & _USA_ONLY_UNIVERSE_FLAGS
                ):
                    x_reason = "X:USA_ONLY_UNIVERSE_FLAG"
            norm = _canon_norm(expr)
            if not x_reason:
                lint_k = (
                    reg_u,
                    dly,
                    norm,
                    int(sett.get("decay") or 0),
                    str(sett.get("neutralization") or ""),
                    round(float(sett.get("truncation") or 0.0), 4),
                )
                lint_res = lint_cache.get(lint_k)
                if lint_res is None:
                    lint_res = lint_fastexpr(expr, sett, consultant_mode=True)
                    lint_cache[lint_k] = lint_res
                if not lint_res.get("ok", False):
                    err_list = lint_res.get("errors") or lint_res.get("violations") or []
                    code_txt = ""
                    if err_list:
                        first_e = err_list[0]
                        if isinstance(first_e, Mapping):
                            code_txt = str(first_e.get("code") or first_e.get("rule") or "FAIL")
                        else:
                            code_txt = str(first_e).split(":", 1)[0].strip()
                    code_clean = re.sub(r"[^A-Za-z0-9_]+", "_", code_txt)[:24] or "FAIL"
                    x_reason = f"X:LINT_{code_clean.upper()}"
            _apply_triage_turnover_floor(expr, sett)
            chash = _candidate_hash(reg_u, expr, int(sett["decay"]), str(sett["neutralization"]), float(sett["truncation"]))
            if not x_reason and reg_u == "USA" and dly == 0:
                d0_chk = validate_usa_d0_expression(expr, sett)
                if not d0_chk.get("ok", False):
                    x_reason = "X:USA_D0_INVALID"

            if x_reason:
                rows_x.append((chash, "X", x_reason, reg_u, dly, ds_id, 0.0, 0.0, 0.0, bf.name, now_iso, norm, expr))
                continue

            op_set, field_set, sorted_ops = _extract_ast_tokens(expr)
            norm_k = (reg_u, dly, norm)
            skel_k = (reg_u, dly, sorted_ops, field_set)
            if norm_k in pool_seen_norms or (field_set and skel_k in pool_seen_skels):
                rows_x.append((chash, "X", "X:CANONICAL_AST_DUP", reg_u, dly, ds_id, 0.0, 0.0, 0.0, bf.name, now_iso, norm, expr))
                continue
            pool_seen_norms.add(norm_k)
            if field_set:
                pool_seen_skels.add(skel_k)

            vault_sim = vault_idx.max_ast_similarity(reg_u, dly, norm, op_set, field_set, sorted_ops)
            if vault_sim > 0.85:
                rows_x.append((chash, "X", "X:VAULT_AST_CLONE", reg_u, dly, ds_id, 0.0, 0.0, 0.0, bf.name, now_iso, norm, expr))
                continue

            fc_jacc = failed_idx.max_field_jaccard(reg_u, dly, field_set)
            neut_u = str(sett.get("neutralization") or "").strip().upper()
            win_score = (2 if neut_u in _WINNING_NEUTS else 0) + min(3, len(op_set & _WINNING_OPS))
            if reg_u == "USA" and dly == 0 and ds_id not in _USA_D0_DEAD_DATASETS and _is_usa_d0_expert_gap_item(ds_id, expr):
                win_score += 1
            survivors.append({
                "chash": chash,
                "expression": expr,
                "canon_norm": norm,
                "region": reg_u,
                "delay": dly,
                "dataset_id": ds_id,
                "neut": neut_u,
                "decay": int(sett.get("decay") or 0),
                "truncation": float(sett.get("truncation") or 0.0),
                "fresh_decay": fresh_decay,
                "win_score": win_score,
                "fc_jacc": fc_jacc,
                "prio": _safe_int(item.get("priority"), 90, lo=0, hi=1000),
                "batch_file": bf.name,
                "batch_id": batch_id,
            })

    pass_probs, corr_risks, eff_thrs = _score_batch_with_surrogate(
        survivors,
        surrogate_art,
        base_max_corr_risk=base_max_corr_risk,
    )

    all_rows: list[tuple[str, str, str, str, int, str, float, float, float, str, str, str, str]] = list(rows_x)
    for i, cand in enumerate(survivors):
        reg_u = cand["region"]
        dly = cand["delay"]
        ds_id = cand["dataset_id"]
        fc_jacc = cand["fc_jacc"]
        win_score = cand["win_score"]
        p_pass = float(pass_probs[i])
        p_corr = float(corr_risks[i])
        eff_thr = float(eff_thrs[i])

        gap_w = 3.0 if (reg_u == "USA" and dly == 0) else (1.8 if reg_u in _UNCOVERED_PYRAMID_REGIONS else 1.0)
        if reg_u == "USA" and dly == 0:
            if cand["neut"] in _WINNING_NEUTS:
                gap_w *= 1.15
            if ds_id in _USA_D0_DEAD_DATASETS:
                gap_w *= 0.55
        _ds_vs_meta = None
        try:
            from worldquant_brain.catalog_value_prior import (
                compute_catalog_value_multiplier as _cvm_tr,
                get_dataset_value_meta as _gvm_tr,
            )
            gap_w *= _cvm_tr(reg_u, dly, ds_id, cand["expression"], min_mult=0.80, max_mult=1.30, exempt_usa_d0_penalty=True)
            _ds_vs_meta = _gvm_tr(reg_u, dly, ds_id)
        except Exception as _cvm_exc:
            import logging as _lg_cvm
            _lg_cvm.getLogger(__name__).debug("catalog_value_prior triage skipped: %s", _cvm_exc)
            _ds_vs_meta = None
        ev_score = float(compute_eiv_priority_score(p_pass, p_corr, cand["fresh_decay"], gap_w))

        tier, reason = _classify_triage_tier(
            reg_u=reg_u,
            dly=dly,
            ds_id=ds_id,
            expr=cand["expression"],
            p_corr=p_corr,
            p_pass=p_pass,
            ev_score=ev_score,
            thr=eff_thr,
            fc_jacc=fc_jacc,
            win_score=win_score,
            has_surrogate=(surrogate_art is not None),
            ds_vs_meta=_ds_vs_meta if isinstance(_ds_vs_meta, Mapping) else None,
        )

        all_rows.append((
            cand["chash"],
            tier,
            reason,
            reg_u,
            dly,
            ds_id,
            round(ev_score, 5),
            round(p_corr, 5),
            round(p_pass, 5),
            cand["batch_file"],
            now_iso,
            cand["canon_norm"],
            cand["expression"],
            int(cand.get("decay") or 0),
            str(cand.get("neut") or ""),
            float(cand.get("truncation") or 0.0),
        ))

    target_index.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = target_index.with_name(f"{target_index.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    if tmp_db.exists():
        try:
            tmp_db.unlink()
        except OSError as rm_exc:
            _logger.debug("old triage tmp unlink skipped: %s", rm_exc)
    model_pkl_path = target_model_dir / "brain_surrogate_prescreener.pkl"
    model_mtime_val = float(model_pkl_path.stat().st_mtime) if model_pkl_path.is_file() else 0.0
    try:
        with closing(sqlite3.connect(str(tmp_db), timeout=10.0)) as conn:
            conn.execute("PRAGMA journal_mode=DELETE")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute(
                """
                CREATE TABLE ai_tuned_triage (
                    candidate_hash TEXT PRIMARY KEY,
                    tier TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    region TEXT NOT NULL,
                    delay INTEGER NOT NULL,
                    dataset_id TEXT NOT NULL,
                    ev_score REAL NOT NULL,
                    corr_risk REAL NOT NULL,
                    pass_prob REAL NOT NULL,
                    batch_file TEXT NOT NULL,
                    indexed_at_utc TEXT NOT NULL,
                    canon_norm TEXT,
                    expression TEXT,
                    decay INTEGER,
                    neutralization TEXT,
                    truncation REAL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE triage_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            conn.executemany(
                """
                INSERT OR REPLACE INTO ai_tuned_triage
                    (candidate_hash, tier, reason, region, delay, dataset_id, ev_score, corr_risk, pass_prob, batch_file, indexed_at_utc, canon_norm, expression, decay, neutralization, truncation)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [r + (None, None, None) if len(r) == 13 else r for r in all_rows],
            )
            conn.executemany(
                "INSERT OR REPLACE INTO triage_meta (key, value) VALUES (?, ?)",
                [
                    ("last_model_mtime", str(model_mtime_val)),
                    ("indexed_at_utc", now_iso),
                ],
            )
            conn.execute("CREATE INDEX idx_triage_tier_reg ON ai_tuned_triage (tier, region, delay)")
            conn.execute("CREATE INDEX idx_triage_ev ON ai_tuned_triage (tier, ev_score DESC)")
            conn.execute("CREATE INDEX idx_triage_reg_dly_norm ON ai_tuned_triage (region, delay, canon_norm)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_triage_tier_reg_dly_ev ON ai_tuned_triage (tier, region, delay, ev_score DESC)")
            conn.commit()
        _atomic_replace_with_retry(tmp_db, target_index)
    except Exception:
        try:
            if tmp_db.exists():
                tmp_db.unlink()
        except OSError as rm_exc:
            _logger.debug("triage tmp cleanup skipped: %s", rm_exc)
        raise

    with _LOOKUP_CACHE_LOCK:
        _LOOKUP_CACHE.pop(str(target_index.resolve()), None)

    tier_counts: Counter[str] = Counter()
    tier_by_region: dict[str, dict[str, int]] = {}
    tier_by_rd: dict[str, dict[str, int]] = {}
    x_reasons: Counter[str] = Counter()
    c_reasons: Counter[str] = Counter()
    a_reasons: Counter[str] = Counter()

    for _row_s in all_rows:
        _ch, tier, reason, reg_u, dly = _row_s[:5]
        tier_counts[tier] += 1
        r_d = tier_by_region.setdefault(reg_u, {"A": 0, "B": 0, "C": 0, "X": 0})
        r_d[tier] = r_d.get(tier, 0) + 1
        rd_k = f"{reg_u}|D{dly}"
        rd_d = tier_by_rd.setdefault(rd_k, {"A": 0, "B": 0, "C": 0, "X": 0})
        rd_d[tier] = rd_d.get(tier, 0) + 1
        if tier == "X":
            x_reasons[reason] += 1
        elif tier == "C":
            c_reasons[reason] += 1
        elif tier == "A":
            a_reasons[reason] += 1

    elapsed = round(time.monotonic() - t0, 2)
    report: dict[str, Any] = {
        "indexed_at_utc": now_iso,
        "pool_dir": str(target_pool),
        "index_path": str(target_index),
        "vault_db_path": str(target_vault),
        "surrogate_model_loaded": surrogate_art is not None,
        "preload_stats": preload_stats,
        "files_scanned": len(batch_files),
        "total_raw_items": total_raw_items,
        "unique_candidates": len(all_rows),
        "tier_counts": {k: int(tier_counts.get(k, 0)) for k in ("A", "B", "C", "X")},
        "tier_by_region": {k: v for k, v in sorted(tier_by_region.items())},
        "tier_by_region_delay": {k: v for k, v in sorted(tier_by_rd.items())},
        "top_tier_a_reasons": dict(a_reasons.most_common(10)),
        "top_tier_c_reasons": dict(c_reasons.most_common(10)),
        "top_tier_x_reasons": dict(x_reasons.most_common(15)),
        "elapsed_seconds": elapsed,
    }
    target_report.parent.mkdir(parents=True, exist_ok=True)
    _tmp_rep = target_report.with_suffix(target_report.suffix + f".{os.getpid()}.tmp")
    _tmp_rep.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    os.replace(_tmp_rep, target_report)
    return report


def _resolve_batch_file_path(pool_dir: Path, bf_name: str) -> Path | None:
    if not bf_name:
        return None
    direct = pool_dir / bf_name
    if direct.is_file():
        return direct
    arch = pool_dir / "_archive" / bf_name
    if arch.is_file():
        return arch
    return None


_P656_TRIAGE_INDEX_HARDENING = True


def _triage_safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _classify_triage_tier(
    *,
    reg_u: str,
    dly: int,
    ds_id: str,
    expr: str,
    p_corr: float,
    p_pass: float,
    ev_score: float,
    thr: float,
    fc_jacc: float,
    win_score: int = 0,
    has_surrogate: bool = False,
    ds_vs_meta: Mapping[str, Any] | None = None,
    quarantined_datasets: set[tuple[str, str]] | None = None,
) -> tuple[str, str]:
    ds_l = str(ds_id or "").strip().lower()
    safe_p_corr = _triage_safe_float(p_corr, 1.0)
    safe_p_pass = _triage_safe_float(p_pass, 0.0)
    safe_ev = _triage_safe_float(ev_score, 0.0)
    safe_thr = _triage_safe_float(thr, 0.70)
    safe_fc_jacc = _triage_safe_float(fc_jacc, 0.0)
    safe_win = _safe_int(win_score, 0)
    if quarantined_datasets and ((reg_u, ds_l) in quarantined_datasets or ("ALL", ds_l) in quarantined_datasets):
        return "C", "C:QUARANTINED_DATASET"
    if reg_u == "USA" and dly == 0 and ds_l in _USA_D0_DEAD_DATASETS:
        return "C", "C:USA_D0_DEAD_DATASET"
    if has_surrogate and safe_p_corr >= safe_thr:
        return "C", "C:CORR_MODEL_HIGH"
    if has_surrogate and safe_p_corr >= 0.70 and safe_fc_jacc >= 0.50:
        return "C", "C:CORR_AND_FAILED_OVERLAP"
    if safe_fc_jacc >= 0.75:
        return "C", "C:FAILED_CORR_FIELD_OVERLAP"
    if (
        isinstance(ds_vs_meta, Mapping)
        and _triage_safe_float(ds_vs_meta.get("value_score"), 0.0) >= 4.0
        and _triage_safe_float(ds_vs_meta.get("alphas_per_field"), 999.0) < 10.0
        and safe_p_corr < 0.55
        and (safe_p_pass >= 0.08 or safe_ev >= 0.12)
        and (reg_u not in ("JPN", "GLB") or expr.count("(") <= 8)
    ):
        return "A", "A:HIGH_VALUE_BLUE_OCEAN"
    if reg_u == "USA" and dly == 0 and ds_l not in _USA_D0_DEAD_DATASETS and safe_p_corr < 0.65:
        return "A", "A:EXPERT_USA_D0_GAP"
    if reg_u in _DEFICIT_REGIONS and safe_p_corr < 0.55 and (safe_p_pass >= 0.08 or safe_ev >= 0.12) and (reg_u not in ("JPN", "GLB") or expr.count("(") <= 8):
        return "A", "A:BLUE_OCEAN_GOLD"
    if safe_p_corr < 0.45 and safe_win >= 3 and safe_p_pass >= 0.22:
        return "A", "A:WINNING_STRUCTURE_GOLD"
    return "B", "B:STANDARD_RESERVE"


def _apply_triage_turnover_floor(expr: str, sett: dict[str, Any]) -> None:
    try:
        from worldquant_brain.ai_tuned_pool_loader import _apply_turnover_floor_if_raw_pv as _tf_floor_fn
    except Exception:
        _tf_floor_fn = None
    if _tf_floor_fn is not None:
        _toks_tf = {t.lower() for t in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b(?!\s*\()", expr)}
        _tf_floor_fn(expr, sett, _toks_tf)


def _load_triage_quarantined_datasets(vault_db_path: Path | None) -> set[tuple[str, str]]:
    out: set[tuple[str, str]] = set()
    if vault_db_path is None or not Path(vault_db_path).is_file():
        return out
    try:
        with closing(sqlite3.connect(f"file:{Path(vault_db_path).as_posix()}?mode=ro", uri=True, timeout=5.0)) as conn:
            tbls = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall() if r and r[0]}
            if "afv2_quarantine" in tbls:
                qcols = [str(r[1]) for r in conn.execute("PRAGMA table_info(afv2_quarantine)").fetchall() if len(r) > 1]
                qcol = next((c for c in ("field_name", "key", "quarantine_key") if c in qcols), None)
                if qcol:
                    for (qk,) in conn.execute(f"SELECT {qcol} FROM afv2_quarantine WHERE {qcol} LIKE 'ds:%'").fetchall():
                        parts = str(qk or "").split(":", 2)
                        if len(parts) == 3 and parts[1] and parts[2]:
                            out.add((parts[1].strip().upper(), parts[2].strip().lower()))
                        elif len(parts) == 2 and parts[1]:
                            out.add(("ALL", parts[1].strip().lower()))
    except Exception as exc:
        _logger.debug("triage quarantined datasets load skipped: %s", exc)
    return out


def _load_batch_hash_map(pool_dir: Path, bf_names: set[str]) -> dict[str, tuple[str, str, str]]:
    out: dict[str, tuple[str, str, str]] = {}
    for bf_name in sorted(bf_names):
        bf_path = _resolve_batch_file_path(pool_dir, bf_name)
        if bf_path is None:
            continue
        parsed = _read_batch_json_safe(bf_path)
        if parsed is None:
            continue
        _bid, raw_items = parsed
        batch_n = len(raw_items)
        for item in raw_items:
            if not isinstance(item, Mapping):
                continue
            expr = str(item.get("expression") or "").strip()
            if not expr:
                continue
            sett = _sanitize_settings(
                item.get("settings") if isinstance(item.get("settings"), Mapping) else {},
                item=item,
                batch_size=batch_n,
            )
            _apply_triage_turnover_floor(expr, sett)
            reg_u = str(sett.get("region") or "USA").strip().upper() or "USA"
            chash = _candidate_hash(
                reg_u,
                expr,
                int(sett.get("decay") or 0),
                str(sett.get("neutralization") or ""),
                float(sett.get("truncation") or 0.0),
            )
            out[chash] = (_canon_norm(expr), expr, bf_name)
    return out


def update_ai_tuned_triage_incremental(
    *,
    pool_dir: str | Path | None = None,
    vault_db_path: str | Path | None = None,
    index_path: str | Path | None = None,
    report_path: str | Path | None = None,
    feedback_path: str | Path | None = None,
    surrogate_model_dir: str | Path | None = None,
    base_max_corr_risk: float = 0.88,
    tier_c_cooldown_days: float | None = None,
    tier_c_cooldown_hours: float | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    target_index = Path(index_path) if index_path is not None else default_triage_index_path()
    if not target_index.is_file():
        return build_ai_tuned_triage_index(
            pool_dir=pool_dir,
            vault_db_path=vault_db_path,
            index_path=target_index,
            report_path=report_path,
            feedback_path=feedback_path,
            surrogate_model_dir=surrogate_model_dir,
            base_max_corr_risk=base_max_corr_risk,
        )
    target_pool = Path(pool_dir) if pool_dir is not None else _DEFAULT_POOL_DIR
    target_vault = Path(vault_db_path) if vault_db_path is not None else default_vault_db_path()
    target_fb = Path(feedback_path) if feedback_path is not None else _DEFAULT_FEEDBACK_PATH
    target_model_dir = Path(surrogate_model_dir) if surrogate_model_dir is not None else default_surrogate_model_dir()
    now_dt = datetime.now(timezone.utc)
    now_ep = now_dt.timestamp()
    now_iso = now_dt.isoformat()

    model_pkl_path = target_model_dir / "brain_surrogate_prescreener.pkl"
    cur_model_mtime = float(model_pkl_path.stat().st_mtime) if model_pkl_path.is_file() else 0.0

    with closing(sqlite3.connect(str(target_index), timeout=10.0)) as conn:
        tcols = {str(r[1]).lower() for r in conn.execute("PRAGMA table_info(ai_tuned_triage)").fetchall() if len(r) > 1}
        if "canon_norm" not in tcols:
            conn.execute("ALTER TABLE ai_tuned_triage ADD COLUMN canon_norm TEXT")
        if "expression" not in tcols:
            conn.execute("ALTER TABLE ai_tuned_triage ADD COLUMN expression TEXT")
        if "last_eval_at_utc" not in tcols:
            conn.execute("ALTER TABLE ai_tuned_triage ADD COLUMN last_eval_at_utc TEXT")
        if "decay" not in tcols:
            conn.execute("ALTER TABLE ai_tuned_triage ADD COLUMN decay INTEGER")
        if "neutralization" not in tcols:
            conn.execute("ALTER TABLE ai_tuned_triage ADD COLUMN neutralization TEXT")
        if "truncation" not in tcols:
            conn.execute("ALTER TABLE ai_tuned_triage ADD COLUMN truncation REAL")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_triage_reg_dly_norm ON ai_tuned_triage (region, delay, canon_norm)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_triage_tier_reg_dly_ev ON ai_tuned_triage (tier, region, delay, ev_score DESC)")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS triage_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        meta_row = conn.execute("SELECT value FROM triage_meta WHERE key = 'last_model_mtime'").fetchone()
        last_model_mtime = float(meta_row[0]) if (meta_row and meta_row[0]) else 0.0
        model_advanced = bool(cur_model_mtime > 0.0 and cur_model_mtime > (last_model_mtime + 1e-6))

        missing_rows = conn.execute(
            "SELECT candidate_hash, batch_file FROM ai_tuned_triage WHERE canon_norm IS NULL"
        ).fetchall()
        if missing_rows:
            missing_bfs = {str(bf or "") for _ch, bf in missing_rows if bf}
            hash_map = _load_batch_hash_map(target_pool, missing_bfs)
            backfill_updates: list[tuple[str, str, str]] = []
            for ch, _bf in missing_rows:
                ch_s = str(ch)
                hit = hash_map.get(ch_s)
                if hit is not None:
                    backfill_updates.append((hit[0], hit[1], ch_s))
                else:
                    backfill_updates.append(("", "", ch_s))
            if backfill_updates:
                conn.executemany(
                    "UPDATE ai_tuned_triage SET canon_norm = ?, expression = COALESCE(NULLIF(expression, ''), ?) WHERE candidate_hash = ?",
                    backfill_updates,
                )
        conn.commit()

        existing_hashes: set[str] = set()
        non_x_rows: list[tuple[str, str, str, str, int, str, float, float, float, str, str, str, str]] = []
        last_ts_epoch = 0.0
        for ch, tier, rsn, reg_u, dly, ds_id, ev_s, corr_r, pass_p, bf_name, idx_ts, c_norm, expr_s in conn.execute(
            "SELECT candidate_hash, tier, reason, region, delay, dataset_id, ev_score, corr_risk, pass_prob, batch_file, indexed_at_utc, COALESCE(canon_norm, ''), COALESCE(expression, '') FROM ai_tuned_triage"
        ):
            ch_s = str(ch)
            existing_hashes.add(ch_s)
            if idx_ts:
                try:
                    dt_v = datetime.fromisoformat(str(idx_ts).replace("Z", "+00:00"))
                    if dt_v.tzinfo is None:
                        dt_v = dt_v.replace(tzinfo=timezone.utc)
                    ep = dt_v.timestamp()
                    if ep > last_ts_epoch:
                        last_ts_epoch = ep
                except ValueError as _ts_exc:
                    _logger.debug("triage timestamp parse skipped: %s", _ts_exc)
            if str(tier) != "X":
                non_x_rows.append((
                    ch_s,
                    str(tier),
                    str(rsn or ""),
                    str(reg_u),
                    int(dly),
                    str(ds_id),
                    float(ev_s),
                    float(corr_r),
                    float(pass_p),
                    str(bf_name),
                    str(idx_ts or ""),
                    str(c_norm or ""),
                    str(expr_s or ""),
                ))

    simulated_hashes: set[str] = set()
    simulated_reg_dly_norms: set[tuple[str, int, str]] = set()
    if target_vault.is_file():
        try:
            uri = f"file:{target_vault.as_posix()}?mode=ro"
            with closing(sqlite3.connect(uri, uri=True, timeout=5.0)) as vconn:
                if vconn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='ai_tuned_ingest_history'").fetchone():
                    for (ch_s,) in vconn.execute("SELECT candidate_hash FROM ai_tuned_ingest_history"):
                        if ch_s:
                            simulated_hashes.add(str(ch_s))
                if vconn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='funnel_reference_db'").fetchone():
                    for expr_f, s_json_f in vconn.execute(
                        "SELECT expression, settings_json FROM funnel_reference_db WHERE expression IS NOT NULL AND expression != ''"
                    ):
                        reg_f, dly_f = _parse_region_delay(s_json_f)
                        cn_f = _canon_norm(str(expr_f))
                        if cn_f:
                            simulated_reg_dly_norms.add((reg_f, dly_f, cn_f))
        except Exception as exc:
            _logger.debug("incremental triage simulated scan warning: %s", exc)

    sim_x_targets: list[tuple[str, str]] = []
    sim_x_set: set[str] = set()
    c_eval_rows: list[tuple[str, str, str, str, int, str, float, float, float, str, str, str, str, bool]] = []
    for row in non_x_rows:
        ch_s, tier, rsn, reg_u, dly, ds_id, ev_s, corr_r, pass_p, bf_name, idx_ts, c_norm, expr_s = row
        if ch_s in simulated_hashes or (c_norm and (reg_u, dly, c_norm) in simulated_reg_dly_norms):
            sim_x_targets.append((now_iso, ch_s))
            sim_x_set.add(ch_s)
            continue
        if tier == "C":
            age_sec = 0.0
            if idx_ts:
                try:
                    dt_v = datetime.fromisoformat(idx_ts.replace("Z", "+00:00"))
                    if dt_v.tzinfo is None:
                        dt_v = dt_v.replace(tzinfo=timezone.utc)
                    age_sec = max(0.0, now_ep - dt_v.timestamp())
                except ValueError:
                    age_sec = 0.0
            if tier_c_cooldown_days is not None:
                req_sec = float(tier_c_cooldown_days) * 86400.0
            elif tier_c_cooldown_hours is not None:
                req_sec = float(tier_c_cooldown_hours) * 3600.0
            elif rsn == "C:FAILED_CORR_FIELD_OVERLAP":
                req_sec = 72.0 * 3600.0
            else:
                req_sec = 24.0 * 3600.0
            aged = bool(age_sec >= req_sec)
            if aged or model_advanced:
                c_eval_rows.append((ch_s, tier, rsn, reg_u, dly, ds_id, ev_s, corr_r, pass_p, bf_name, idx_ts, c_norm, expr_s, aged))

    marked_simulated = 0
    promoted_from_c = 0
    new_rows_added: list[tuple[str, str, str, str, int, str, float, float, float, str, str, str, str]] = []
    batch_files = _iter_batch_files(target_pool)
    modified_files = [
        bf for bf in batch_files
        if bf.exists() and (last_ts_epoch <= 0.0 or bf.stat().st_mtime > (last_ts_epoch - 5.0))
    ]
    need_scoring_ctx = bool(modified_files or c_eval_rows)
    vault_idx = None
    failed_idx = None
    surrogate_art = None
    if need_scoring_ctx:
        vault_idx, failed_idx, _ = _load_vault_and_failed_corr_indices(target_vault, target_fb)
        surrogate_art, _ = _load_surrogate_artifact(target_model_dir)

    if modified_files:
        survivors: list[dict[str, Any]] = []
        for bf in modified_files:
            parsed = _read_batch_json_safe(bf)
            if parsed is None:
                continue
            _bid, raw_items = parsed
            fresh_decay = compute_freshness_decay(_extract_batch_date(bf.name))
            batch_n = len(raw_items)
            for item in raw_items:
                if not isinstance(item, Mapping):
                    continue
                expr = str(item.get("expression") or "").strip()
                sett = _sanitize_settings(
                    item.get("settings") if isinstance(item.get("settings"), Mapping) else {},
                    item=item,
                    batch_size=batch_n,
                )
                _apply_triage_turnover_floor(expr, sett)
                reg_u = str(sett.get("region") or "USA").strip().upper() or "USA"
                dly = int(sett.get("delay") if sett.get("delay") is not None else 1)
                ds_id = str(item.get("dataset_id") or "ai_tuned_pool").strip().lower() or "ai_tuned_pool"
                chash = _candidate_hash(
                    reg_u, expr, int(sett.get("decay") or 0), str(sett.get("neutralization") or ""), float(sett.get("truncation") or 0.0)
                )
                if chash in existing_hashes:
                    continue
                existing_hashes.add(chash)
                norm = _canon_norm(expr)
                if chash in simulated_hashes or (norm and (reg_u, dly, norm) in simulated_reg_dly_norms):
                    new_rows_added.append((chash, "X", "X:ALREADY_SIMULATED", reg_u, dly, ds_id, 0.0, 0.0, 0.0, bf.name, now_iso, norm, expr))
                    continue
                if (not expr) or (not _is_gold_safe_expression(expr)) or has_nested_turnover_wrapper(expr):
                    new_rows_added.append((chash, "X", "X:GOLD_UNSAFE", reg_u, dly, ds_id, 0.0, 0.0, 0.0, bf.name, now_iso, norm, expr))
                    continue
                if _is_region_locked(reg_u):
                    new_rows_added.append((chash, "X", "X:LOCKED_REGION", reg_u, dly, ds_id, 0.0, 0.0, 0.0, bf.name, now_iso, norm, expr))
                    continue
                if _POISON_FND110_RE.search(expr) or _POISON_FND110_RE.search(ds_id):
                    new_rows_added.append((chash, "X", "X:POISON_FND110", reg_u, dly, ds_id, 0.0, 0.0, 0.0, bf.name, now_iso, norm, expr))
                    continue
                if _LONG_TS_WINDOW_RE.search(expr):
                    new_rows_added.append((chash, "X", "X:LONG_TS_WINDOW_600", reg_u, dly, ds_id, 0.0, 0.0, 0.0, bf.name, now_iso, norm, expr))
                    continue
                if not lint_fastexpr(expr, sett, consultant_mode=True).get("ok", False):
                    new_rows_added.append((chash, "X", "X:LINT_FAIL", reg_u, dly, ds_id, 0.0, 0.0, 0.0, bf.name, now_iso, norm, expr))
                    continue
                if reg_u == "USA" and dly == 0 and not validate_usa_d0_expression(expr, sett).get("ok", False):
                    new_rows_added.append((chash, "X", "X:USA_D0_INVALID", reg_u, dly, ds_id, 0.0, 0.0, 0.0, bf.name, now_iso, norm, expr))
                    continue
                op_set, field_set, sorted_ops = _extract_ast_tokens(expr)
                if vault_idx is not None and vault_idx.max_ast_similarity(reg_u, dly, norm, op_set, field_set, sorted_ops) > 0.85:
                    new_rows_added.append((chash, "X", "X:VAULT_AST_CLONE", reg_u, dly, ds_id, 0.0, 0.0, 0.0, bf.name, now_iso, norm, expr))
                    continue
                neut_u = str(sett.get("neutralization") or "").strip().upper()
                win_score = (2 if neut_u in _WINNING_NEUTS else 0) + min(3, len(op_set & _WINNING_OPS))
                if reg_u == "USA" and dly == 0 and ds_id not in _USA_D0_DEAD_DATASETS and _is_usa_d0_expert_gap_item(ds_id, expr):
                    win_score += 1
                survivors.append({
                    "chash": chash,
                    "expression": expr,
                    "canon_norm": norm,
                    "region": reg_u,
                    "delay": dly,
                    "dataset_id": ds_id,
                    "neut": neut_u,
                    "decay": int(sett.get("decay") or 0),
                    "truncation": float(sett.get("truncation") or 0.0),
                    "fresh_decay": fresh_decay,
                    "win_score": win_score,
                    "fc_jacc": failed_idx.max_field_jaccard(reg_u, dly, field_set) if failed_idx is not None else 0.0,
                    "batch_file": bf.name,
                })
        pass_p, corr_r, eff_t = _score_batch_with_surrogate(survivors, surrogate_art, base_max_corr_risk=base_max_corr_risk)
        for i, cand in enumerate(survivors):
            reg_u, dly, ds_id = cand["region"], cand["delay"], cand["dataset_id"]
            p_pass, p_corr, thr = float(pass_p[i]), float(corr_r[i]), float(eff_t[i])
            gap_w = 3.0 if (reg_u == "USA" and dly == 0) else (1.8 if reg_u in _UNCOVERED_PYRAMID_REGIONS else 1.0)
            ev_s = float(compute_eiv_priority_score(p_pass, p_corr, cand["fresh_decay"], gap_w))
            tier, reason = _classify_triage_tier(
                reg_u=reg_u,
                dly=dly,
                ds_id=ds_id,
                expr=cand["expression"],
                p_corr=p_corr,
                p_pass=p_pass,
                ev_score=ev_s,
                thr=thr,
                fc_jacc=cand["fc_jacc"],
                win_score=cand["win_score"],
                has_surrogate=(surrogate_art is not None),
            )
            new_rows_added.append((
                cand["chash"], tier, reason, reg_u, dly, ds_id,
                round(ev_s, 5), round(p_corr, 5), round(p_pass, 5),
                cand["batch_file"], now_iso, cand["canon_norm"], cand["expression"],
                int(cand.get("decay") or 0), str(cand.get("neut") or ""), float(cand.get("truncation") or 0.0),
            ))

    c_promo_updates: list[tuple[str, str, float, float, float, str, str, str, str]] = []
    c_score_updates: list[tuple[float, float, float, str, str]] = []
    if c_eval_rows:
        need_bf_lookup = {bf for *_r, bf, _ts, _cn, ex_s, _aged in c_eval_rows if not ex_s and bf}
        c_hash_map = _load_batch_hash_map(target_pool, need_bf_lookup) if need_bf_lookup else {}
        c_with_expr: list[dict[str, Any]] = []
        c_no_expr: list[tuple[str, str, str, str, int, str, float, float, float, str, str, bool]] = []
        for ch_s, _t, rsn, reg_u, dly, ds_id, ev_s, corr_r, pass_p, bf_name, idx_ts, c_norm, expr_s, aged in c_eval_rows:
            resolved_expr = expr_s
            resolved_norm = c_norm
            if not resolved_expr and ch_s in c_hash_map:
                resolved_norm, resolved_expr, _ = c_hash_map[ch_s]
            if resolved_expr:
                _op_s, fld_s, _ = _extract_ast_tokens(resolved_expr)
                fc_j = failed_idx.max_field_jaccard(reg_u, dly, fld_s) if failed_idx is not None else 0.0
                c_with_expr.append({
                    "chash": ch_s,
                    "expression": resolved_expr,
                    "canon_norm": resolved_norm or _canon_norm(resolved_expr),
                    "region": reg_u,
                    "delay": dly,
                    "dataset_id": ds_id,
                    "old_rsn": rsn,
                    "old_idx_ts": idx_ts,
                    "fc_jacc": fc_j,
                    "aged": aged,
                    "batch_file": bf_name,
                })
            elif aged:
                c_no_expr.append((ch_s, rsn, reg_u, dly, ds_id, ev_s, corr_r, pass_p, bf_name, idx_ts, aged))
        if c_with_expr:
            c_pp, c_cr, c_thr = _score_batch_with_surrogate(c_with_expr, surrogate_art, base_max_corr_risk=base_max_corr_risk)
            for idx_w, cw in enumerate(c_with_expr):
                reg_u, dly, ds_id = cw["region"], cw["delay"], cw["dataset_id"]
                p_pass, p_corr, thr = float(c_pp[idx_w]), float(c_cr[idx_w]), float(c_thr[idx_w])
                gap_w = 3.0 if (reg_u == "USA" and dly == 0) else (1.8 if reg_u in _UNCOVERED_PYRAMID_REGIONS else 1.0)
                ev_s = float(compute_eiv_priority_score(p_pass, p_corr, compute_freshness_decay(_extract_batch_date(cw["batch_file"])), gap_w))
                usa_d0_dead = bool(reg_u == "USA" and dly == 0 and ds_id in _USA_D0_DEAD_DATASETS)
                if (surrogate_art is None or p_corr < thr) and cw["fc_jacc"] < 0.75 and not (usa_d0_dead and p_corr >= 0.45):
                    if (reg_u == "USA" and dly == 0 and not usa_d0_dead and p_corr < 0.65) or (reg_u in _DEFICIT_REGIONS and p_corr < 0.55 and (p_pass >= 0.25 or ev_s >= 0.18)):
                        new_tier = "A"
                    else:
                        new_tier = "B"
                    rsn_tag = "COOLED_RETRY" if cw["aged"] else "MODEL_REFRESH"
                    new_rsn = f"{new_tier}:{rsn_tag}"
                    c_promo_updates.append((new_tier, new_rsn, round(ev_s, 5), round(p_corr, 5), round(p_pass, 5), now_iso, cw["canon_norm"], cw["expression"], cw["chash"]))
                else:
                    upd_ts = now_iso if cw["aged"] else cw["old_idx_ts"]
                    c_score_updates.append((round(ev_s, 5), round(p_corr, 5), round(p_pass, 5), upd_ts, cw["chash"]))
        if c_no_expr:
            fallback_thr = 0.65
            if surrogate_art is not None:
                fallback_thr = float(
                    resolve_effective_corr_threshold(
                        float(base_max_corr_risk),
                        {"recommended_corr_threshold": surrogate_art.get("recommended_corr_threshold"), "corr_gate_trusted": True},
                    )
                )
            for ch_s, _rsn, reg_u, dly, ds_id, ev_s, corr_r, pass_p, _bf, _its, _aged in c_no_expr:
                if surrogate_art is None and str(_rsn or "").upper() == "C:CORR_MODEL_HIGH":
                    continue
                if reg_u == "USA" and dly == 0 and ds_id in _USA_D0_DEAD_DATASETS:
                    continue
                if corr_r < fallback_thr:
                    new_tier = "A" if (reg_u == "USA" and dly == 0) else "B"
                    new_rsn = f"{new_tier}:COOLED_RETRY"
                    c_promo_updates.append((new_tier, new_rsn, round(ev_s, 5), round(corr_r, 5), round(pass_p, 5), now_iso, "", "", ch_s))

    with closing(sqlite3.connect(str(target_index), timeout=10.0)) as conn:
        if sim_x_targets:
            cur = conn.executemany(
                "UPDATE ai_tuned_triage SET tier = 'X', reason = 'X:ALREADY_SIMULATED', last_eval_at_utc = ? WHERE candidate_hash = ? AND tier != 'X'",
                sim_x_targets,
            )
            marked_simulated = int(cur.rowcount or 0)
        if c_promo_updates:
            cur_c = conn.executemany(
                """
                UPDATE ai_tuned_triage
                SET tier = ?, reason = ?, ev_score = ?, corr_risk = ?, pass_prob = ?, last_eval_at_utc = ?,
                    canon_norm = COALESCE(NULLIF(?, ''), canon_norm),
                    expression = COALESCE(NULLIF(?, ''), expression)
                WHERE candidate_hash = ?
                """,
                c_promo_updates,
            )
            promoted_from_c = int(cur_c.rowcount or 0)
        if c_score_updates:
            conn.executemany(
                "UPDATE ai_tuned_triage SET ev_score = ?, corr_risk = ?, pass_prob = ?, last_eval_at_utc = ? WHERE candidate_hash = ?",
                c_score_updates,
            )
        if new_rows_added:
            conn.executemany(
                """
                INSERT OR IGNORE INTO ai_tuned_triage
                    (candidate_hash, tier, reason, region, delay, dataset_id, ev_score, corr_risk, pass_prob, batch_file, indexed_at_utc, canon_norm, expression, decay, neutralization, truncation)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [r + (None, None, None) if len(r) == 13 else r for r in new_rows_added],
            )
        if cur_model_mtime > 0.0:
            conn.execute(
                "INSERT OR REPLACE INTO triage_meta (key, value) VALUES ('last_model_mtime', ?)",
                (str(cur_model_mtime),),
            )
        conn.execute(
            "INSERT OR REPLACE INTO triage_meta (key, value) VALUES ('indexed_at_utc', ?)",
            (now_iso,),
        )
        conn.commit()
        tier_counts = {str(t): int(n) for t, n in conn.execute("SELECT tier, COUNT(*) FROM ai_tuned_triage GROUP BY tier").fetchall()}

    with _LOOKUP_CACHE_LOCK:
        _LOOKUP_CACHE.pop(str(target_index.resolve()), None)

    return {
        "ok": True,
        "mode": "INCREMENTAL",
        "modified_files_scanned": len(modified_files),
        "new_rows_added": len(new_rows_added),
        "marked_simulated_x": marked_simulated,
        "tier_c_cooled_repromoted": promoted_from_c,
        "tier_c_evaluated": len(c_eval_rows),
        "model_advanced": model_advanced,
        "tier_counts": {k: int(tier_counts.get(k, 0)) for k in ("A", "B", "C", "X")},
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }


def load_triage_index_lookup(
    index_path: str | Path | None = None,
) -> dict[str, tuple[str, float, float]]:
    if str(os.getenv("BRAIN_AI_TRIAGE_ENABLED", "1") or "1").strip().lower() in ("0", "false", "no", "off"):
        return {}
    if index_path is None and os.getenv("PYTEST_CURRENT_TEST") and str(os.getenv("BRAIN_AI_TRIAGE_ENABLED", "") or "").strip() != "1":
        return {}
    target = Path(index_path) if index_path is not None else default_triage_index_path()
    if not target.is_file():
        return {}
    try:
        st = target.stat()
        sig = (int(st.st_size), int(st.st_mtime_ns))
        key = str(target.resolve())
    except OSError:
        return {}
    with _LOOKUP_CACHE_LOCK:
        hit = _LOOKUP_CACHE.get(key)
        if hit is not None and hit[0] == sig:
            return hit[1]
    lookup: dict[str, tuple[str, float, float]] = {}
    try:
        uri = f"file:{target.as_posix()}?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=3.0)) as conn:
            conn.execute("PRAGMA busy_timeout=3000")
            for chash, tier, ev_s, corr_r in conn.execute(
                "SELECT candidate_hash, tier, ev_score, corr_risk FROM ai_tuned_triage"
            ):
                if chash and tier:
                    lookup[str(chash)] = (
                        str(tier),
                        _triage_safe_float(ev_s, 0.0),
                        _triage_safe_float(corr_r, 0.0),
                    )
    except Exception as exc:
        _logger.debug("load_triage_index_lookup skipped: %s", exc)
        return {}
    with _LOOKUP_CACHE_LOCK:
        if len(_LOOKUP_CACHE) > 4:
            _LOOKUP_CACHE.clear()
        _LOOKUP_CACHE[key] = (sig, lookup)
    return lookup


_TURBO_UNIVERSE_MAP: dict[str, str] = {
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
}
_TURBO_MAX_TRADE_ON: frozenset[str] = frozenset({"ASI", "CHN", "JPN", "HKG", "KOR", "TWN"})
_TURBO_REGION_ROTATION: tuple[tuple[str, int], ...] = (
    ("EUR", 1),
    ("USA", 1),
    ("EUR", 1),
    ("CHN", 1),
    ("USA", 1),
    ("EUR", 1),
    ("IND", 1),
    ("USA", 1),
    ("ASI", 1),
    ("DEU", 1),
    ("GLB", 1),
    ("JPN", 1),
)
_TURBO_RR_STATE: dict[str, int] = {"idx": 0}
_GENERIC_DATASET_IDS: frozenset[str] = frozenset({
    "",
    "ai_tuned_pool",
    "ai_tuned",
    "unknown",
    "mixed",
    "pool",
    "general",
    "none",
})
_PV1_CORE_FIELDS: frozenset[str] = frozenset({
    "close",
    "open",
    "high",
    "low",
    "volume",
    "vwap",
    "returns",
    "adv20",
    "cap",
    "sharesout",
    "split",
    "dividend",
})
_CLUSTER_IGNORE_TOKS: frozenset[str] = frozenset({
    "subindustry",
    "industry",
    "sector",
    "market",
    "country",
    "exchange",
    "currency",
    "true",
    "false",
    "nan",
    "inf",
    "none",
    "std",
    "driver",
    "gaussian",
    "uniform",
    "cauchy",
    "hump",
    "scale",
    "filter",
    "ignore",
    "range",
    "buckets",
    "pct",
    "rate",
    "target",
    "sigma",
    "clip",
    "mode",
    "dense",
})
_DS_PREFIX_RE = re.compile(r"\b([a-z]{2,8}\d{1,4})_[a-z0-9_]+\b")
_IDENT_NON_CALL_RE = re.compile(r"\b([a-z][a-z0-9_]{1,})\b(?!\s*\()")
_GLB_OOM_VECTOR_PATTERNS: tuple[str, ...] = (
    "relation_strength_",
    "entity_connection_type_",
)


def _infer_expr_dataset_cluster(expr: str, dataset_id: str) -> str:
    ds_raw = str(dataset_id or "").strip().lower()
    if ds_raw not in _GENERIC_DATASET_IDS:
        return ds_raw
    expr_l = str(expr or "").lower()
    cleaned = re.sub(r'"[^"]*"|\'[^\']*\'', " ", expr_l)
    kw_names = {m.group(1) for m in re.finditer(r"\b([a-z_][a-z0-9_]*)\s*=(?!=)", cleaned)}
    pref = _DS_PREFIX_RE.search(cleaned)
    if pref:
        return pref.group(1)
    stem_counts: Counter[str] = Counter()
    pv1_hits = 0
    for m in _IDENT_NON_CALL_RE.finditer(cleaned):
        tok = m.group(1)
        if tok in kw_names or tok in _CLUSTER_IGNORE_TOKS:
            continue
        if tok in _PV1_CORE_FIELDS:
            pv1_hits += 1
            continue
        parts = tok.split("_")
        stem = "_".join(parts[:2]) if len(parts) >= 2 and len(parts[0]) <= 4 else parts[0]
        stem_counts[stem] += 1
    if stem_counts:
        return stem_counts.most_common(1)[0][0]
    if pv1_hits > 0:
        return "pv1_core"
    return "ai_tuned_pool"


def get_triage_indexed_at_epoch(index_path: str | Path | None = None) -> float:
    target = Path(index_path) if index_path is not None else default_triage_index_path()
    if not target.is_file():
        return 0.0
    try:
        uri = f"file:{target.as_posix()}?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=2.0)) as conn:
            conn.execute("PRAGMA busy_timeout=2000")
            row = conn.execute("SELECT value FROM triage_meta WHERE key = 'indexed_at_utc'").fetchone()
            if not row or not row[0]:
                return 0.0
            dt = datetime.fromisoformat(str(row[0]).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
    except Exception as _ep_exc:
        _logger.debug("get_triage_indexed_at_epoch skipped for %s: %s", target, _ep_exc)
        return 0.0


def pop_triage_turbo_candidates(
    index_path: str | Path | None,
    seen_hashes: set[str],
    *,
    limit: int = 10,
    exclude_regions: Sequence[str] | set[str] = (),
    exclude_region_delays: Sequence[Any] = (),
    exclude_canon_norms: set[str] | None = None,
    field_index: Mapping[str, Any] | None = None,
    quarantined_fields: set[tuple[str, str]] | None = None,
    quarantined_datasets: set[tuple[str, str]] | None = None,
    last_region: str = "",
    prefer_quick_only: bool = False,
    force_quick_d1: bool = True,
) -> list[dict[str, Any]]:
    target = Path(index_path) if index_path is not None else default_triage_index_path()
    if not target.is_file():
        return []
    eff_limit = max(1, min(10, int(limit or 10)))
    excl_regs = {str(r or "").strip().upper() for r in (exclude_regions or ()) if str(r or "").strip()}
    excl_rd: set[tuple[str, int]] = set()
    for item in (exclude_region_delays or ()):
        if isinstance(item, (tuple, list)) and len(item) == 2:
            try:
                excl_rd.add((str(item[0]).strip().upper(), int(item[1])))
            except (TypeError, ValueError):
                continue
        else:
            s = str(item or "").strip().upper()
            if "|D" in s:
                rp, dp = s.split("|D", 1)
                if rp and dp.isdigit():
                    excl_rd.add((rp.strip(), int(dp)))
    n_rot = len(_TURBO_REGION_ROTATION)
    start_i = _TURBO_RR_STATE["idx"] % n_rot
    _TURBO_RR_STATE["idx"] = (start_i + 1) % n_rot
    base_order: list[tuple[str, int]] = []
    if (not prefer_quick_only) and (start_i % 4 == 0) and "USA" not in excl_regs and ("USA", 0) not in excl_rd:
        base_order.append(("USA", 0))
    rot_targets = [
        _TURBO_REGION_ROTATION[(start_i + k) % n_rot]
        for k in range(n_rot)
        if _TURBO_REGION_ROTATION[(start_i + k) % n_rot][0] not in excl_regs
        and _TURBO_REGION_ROTATION[(start_i + k) % n_rot] not in excl_rd
    ]
    if last_region:
        lr = str(last_region).strip().upper()
        rot_targets.sort(key=lambda t: 1 if t[0] == lr else 0)
    candidate_order = base_order + rot_targets
    if not candidate_order:
        return []
    try:
        uri = f"file:{target.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=3.0)
    except Exception as exc:
        _logger.debug("pop_triage_turbo_candidates open failed: %s", exc)
        return []
    with closing(conn):
        _t_cols_ro = {str(r[1]).lower() for r in conn.execute("PRAGMA table_info(ai_tuned_triage)").fetchall() if len(r) > 1}
        _sel_dec = "decay" if "decay" in _t_cols_ro else "NULL"
        _sel_neut = "neutralization" if "neutralization" in _t_cols_ro else "NULL"
        _sel_trunc = "truncation" if "truncation" in _t_cols_ro else "NULL"
        for reg, dly in candidate_order:
            if _is_region_locked(reg):
                continue
            univ = _TURBO_UNIVERSE_MAP.get(reg, "TOP3000")
            neut = "COUNTRY" if reg == "GLB" else "SUBINDUSTRY"
            decay = 2 if dly == 0 else 4
            trunc = 0.03 if dly == 0 else 0.05
            max_trade = "ON" if reg in _TURBO_MAX_TRADE_ON else "OFF"
            reg_limit = min(eff_limit, 5) if reg in ("ASI", "JPN", "GLB") else eff_limit
            if prefer_quick_only or (force_quick_d1 and not (reg == "USA" and dly == 0)):
                sim_mode = "QUICK"
                test_period = "P2Y0M"
            else:
                sim_mode = "FULL"
                test_period = "P0Y0M"
            _cur_t = conn.execute(
                f"SELECT candidate_hash, tier, dataset_id, ev_score, corr_risk, pass_prob, batch_file, expression, {_sel_dec}, {_sel_neut}, {_sel_trunc} "
                "FROM ai_tuned_triage "
                "WHERE tier IN ('A', 'B') AND region = ? AND delay = ? "
                "  AND expression IS NOT NULL AND trim(expression) != '' "
                "ORDER BY CASE WHEN tier = 'A' THEN 0 ELSE 1 END, "
                "ROUND(ev_score, 2) DESC, corr_risk ASC, "
                "CASE WHEN LENGTH(expression) <= 160 THEN 0 WHEN LENGTH(expression) <= 220 THEN 1 ELSE 2 END, "
                "ev_score DESC",
                (reg, int(dly)),
            )
            _first_page = _cur_t.fetchmany(800)
            if not _first_page:
                continue
            try:
                from worldquant_brain.catalog_value_prior import (
                    compute_catalog_value_multiplier as _cvm_ti,
                    get_osmosis_scope_boost as _gosb_ti,
                )
                _osmo_boost = float(_gosb_ti(reg, int(dly)) or 1.0)
            except Exception:
                _cvm_ti = None
                _osmo_boost = 1.0
            pool_target = min(160, reg_limit * 16)
            clusters: dict[str, list[dict[str, Any]]] = {}
            total_pool = 0
            local_norms: set[str] = set()
            def _iter_triage_rows(_cursor: Any, _first: list[Any]) -> Any:
                _scanned_local = 0
                _pg = _first
                while _pg and _scanned_local < 15000:
                    _scanned_local += len(_pg)
                    for _r_item in _pg:
                        yield _r_item
                    if _scanned_local >= 15000:
                        break
                    _pg = _cursor.fetchmany(800)
            for _row_t in _iter_triage_rows(_cur_t, _first_page):
                chash_t, tier_t, ds_id_t, ev_t, corr_t, pass_t, bf_t, expr_t = _row_t[:8]
                _row_dec = _row_t[8] if len(_row_t) > 8 else None
                _row_neut = _row_t[9] if len(_row_t) > 9 else None
                _row_trunc = _row_t[10] if len(_row_t) > 10 else None
                eff_decay = int(_row_dec) if _row_dec is not None else int(decay)
                eff_neut = str(_row_neut).strip().upper() if (_row_neut is not None and str(_row_neut).strip()) else neut
                eff_trunc = float(_row_trunc) if _row_trunc is not None else float(trunc)
                ch_t = str(chash_t or "").strip()
                expr = str(expr_t or "").strip()
                if not ch_t or not expr or ch_t in seen_hashes:
                    continue
                expr_l = expr.lower()
                if reg == "GLB" and any(pat in expr_l for pat in _GLB_OOM_VECTOR_PATTERNS):
                    continue
                norm = _canon_norm(expr)
                if norm in local_norms or (exclude_canon_norms and (norm in exclude_canon_norms or (reg, int(dly), norm) in exclude_canon_norms)):
                    continue
                comp_h = _candidate_hash(reg, expr, eff_decay, eff_neut, eff_trunc)
                if comp_h in seen_hashes:
                    continue
                if not _is_gold_safe_expression(expr) or has_nested_turnover_wrapper(expr):
                    continue
                if quarantined_fields:
                    _q_toks = re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b(?!\s*\()", expr)
                    if any((reg, _qt.lower()) in quarantined_fields or ("ALL", _qt.lower()) in quarantined_fields for _qt in _q_toks):
                        continue
                raw_ds = str(ds_id_t or "").strip().lower()
                if quarantined_datasets and ((reg, raw_ds) in quarantined_datasets or ("ALL", raw_ds) in quarantined_datasets):
                    continue
                if field_index is not None:
                    from worldquant_brain.corr_immune import is_expression_region_compatible as _turbo_reg_compat
                    if not _turbo_reg_compat(reg, expr, field_index)[0]:
                        continue
                sett = {
                    "instrumentType": "EQUITY",
                    "region": reg,
                    "universe": univ,
                    "delay": int(dly),
                    "decay": int(eff_decay),
                    "neutralization": eff_neut,
                    "truncation": float(eff_trunc),
                    "pasteurization": "ON",
                    "unitHandling": "VERIFY",
                    "nanHandling": "ON",
                    "maxTrade": max_trade,
                    "language": "FASTEXPR",
                    "visualization": False,
                    "simulationMode": sim_mode,
                    "testPeriod": test_period,
                }
                if not lint_fastexpr(expr, sett, consultant_mode=True).get("ok", False):
                    continue
                cluster_key = _infer_expr_dataset_cluster(expr, raw_ds)
                if quarantined_datasets and ((reg, cluster_key) in quarantined_datasets or ("ALL", cluster_key) in quarantined_datasets):
                    continue
                eff_ds = str(ds_id_t or "").strip() if raw_ds not in _GENERIC_DATASET_IDS else cluster_key
                _val_mult = 1.0
                if callable(_cvm_ti):
                    try:
                        _val_mult = float(
                            _cvm_ti(
                                reg,
                                int(dly),
                                eff_ds,
                                expr,
                                min_mult=0.85,
                                max_mult=1.25,
                                exempt_usa_d0_penalty=True,
                            )
                            or 1.0
                        )
                    except Exception:
                        _val_mult = 1.0
                _ev_f = float(ev_t or 0.0)
                _cr_f = max(0.0, min(1.0, float(corr_t or 0.0)))
                _rank_score = _ev_f * _osmo_boost * _val_mult
                local_norms.add(norm)
                cand_obj = {
                    "expression": expr,
                    "settings": sett,
                    "stage": "AI_TUNED_QUICK" if sim_mode == "QUICK" else "AI_TUNED_RESCUE",
                    "dataset_id": eff_ds or "ai_tuned_pool",
                    "source": "AI_TUNED_TRIAGE_TURBO_P599",
                    "parent_alpha_id": "",
                    "track_hint": "EXPERT_USA_D0" if (reg == "USA" and dly == 0) else "REGULAR",
                    "tuning_rationale": f"triage_turbo_{tier_t}",
                    "ai_tuned_hash": ch_t,
                    "ai_tuned_alt_hash": comp_h,
                    "ai_tuned_batch_id": str(bf_t or "triage_index"),
                    "surrogate_pass_prob": round(float(pass_t or 0.0), 4),
                    "surrogate_corr_risk": round(_cr_f, 4),
                    "ev_score": round(_ev_f, 6),
                    "_turbo_rank_score": round(_rank_score, 6),
                    "triage_tier": str(tier_t or "B"),
                }
                clusters.setdefault(cluster_key, []).append(cand_obj)
                total_pool += 1
                if total_pool >= pool_target:
                    break
            if not clusters:
                continue
            for _c_items in clusters.values():
                _c_items.sort(
                    key=lambda x: (
                        float(x.get("_turbo_rank_score") or 0.0),
                        1 if len(str(x.get("expression") or "")) <= 180 else 0,
                        float(x.get("ev_score") or 0.0),
                    ),
                    reverse=True,
                )
            full_clusters = [items for items in clusters.values() if len(items) >= reg_limit]
            if full_clusters:
                best_cluster = max(
                    full_clusters,
                    key=lambda items: (
                        sum(float(x.get("_turbo_rank_score") or 0.0) for x in items[:reg_limit]),
                        sum(1 for x in items[:reg_limit] if len(str(x.get("expression") or "")) <= 180),
                    ),
                )
                picked = best_cluster[:reg_limit]
            else:
                ranked_clusters = sorted(
                    clusters.values(),
                    key=lambda items: (
                        len(items),
                        sum(float(x.get("_turbo_rank_score") or 0.0) for x in items),
                    ),
                    reverse=True,
                )
                picked = []
                for items in ranked_clusters[:2]:
                    for x in items:
                        picked.append(x)
                        if len(picked) >= reg_limit:
                            break
                    if len(picked) >= reg_limit:
                        break
                if len(picked) < min(reg_limit, 4):
                    for items in ranked_clusters[2:]:
                        for x in items:
                            picked.append(x)
                            if len(picked) >= reg_limit:
                                break
                        if len(picked) >= reg_limit:
                            break
            if len(picked) >= min(reg_limit, 4) or (picked and len(candidate_order) == 1):
                return picked
    return []


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build offline zero-pruning triage index for ai_tuned_alphas")
    parser.add_argument("--pool-dir", type=str, default=None)
    parser.add_argument("--vault-db", type=str, default=None)
    parser.add_argument("--index-path", type=str, default=None)
    parser.add_argument("--report-path", type=str, default=None)
    parser.add_argument("--max-corr-risk", type=float, default=0.88)
    args = parser.parse_args(list(argv) if argv is not None else None)
    rep = build_ai_tuned_triage_index(
        pool_dir=args.pool_dir,
        vault_db_path=args.vault_db,
        index_path=args.index_path,
        report_path=args.report_path,
        base_max_corr_risk=args.max_corr_risk,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
