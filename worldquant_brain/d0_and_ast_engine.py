from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import threading
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
from worldquant_brain.consultant_rules import get_delay_submission_thresholds
from worldquant_brain.expr_kernel import (
    extract_local_vars as _ek_extract_local_vars,
    try_parse_ast as _ek_try_parse_ast,
)

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|[(),=+\-*/<>^]")
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_NUM_RE = re.compile(r"^\d+(?:\.\d+)?$")

_D1_ONLY_BLOCKED_FIELDS: Set[str] = {
    "fnd6_oancf",
    "bookvalue_ps",
    "bonus_share_rate",
    "fnd6_ebit",
    "fnd110_kic",
    "fnd110_calendar_year",
}

_USA_D0_ALLOWED_NEUT: Set[str] = {
    "SUBINDUSTRY",
    "INDUSTRY",
    "CROWDING",
    "STATISTICAL",
    "SLOW_AND_FAST",
    "REVERSION_AND_MOMENTUM",
    "FAST",
    "SLOW",
}

_SMOOTH_OPS: Set[str] = {
    "ts_decay_linear",
    "ts_mean",
    "ts_ema",
    "hump",
    "trade_when",
    "ts_target_tvr_decay",
    "ts_median",
    "ts_av_diff",
}

_BOUND_OPS: Set[str] = {
    "rank",
    "zscore",
    "winsorize",
    "group_rank",
    "group_zscore",
    "group_neutralize",
    "quantile",
    "scale",
    "normalize",
    "signed_power",
}

_KNOWN_OPS: Set[str] = {
    "abs", "add", "arc_cos", "arc_sin", "arc_tan", "bucket", "clamp", "cos",
    "days_from_last_change", "divide", "equal", "exp", "filter", "greater",
    "greater_equal", "group_backfill", "group_cartesian_product", "group_count",
    "group_extra", "group_max", "group_mean", "group_median", "group_min",
    "group_neutralize", "group_normalize", "group_rank", "group_scale",
    "group_std_dev", "group_sum", "group_zscore", "hump", "if_else", "inverse",
    "is_finite", "is_nan", "keep", "kth_element", "last_diff_value", "less",
    "less_equal", "log", "log_diff", "max", "min", "multiply", "nan_mask",
    "nan_out", "negate", "normalize", "not", "not_equal", "or", "and", "power",
    "purify", "quantile", "rank", "rank_by_side", "replace", "reverse", "round",
    "s_log_1p", "scale", "sign", "signed_power", "sin", "sqrt", "subtract",
    "tan", "trade_when", "truncate", "ts_arg_max", "ts_arg_min", "ts_av_diff",
    "ts_backfill", "ts_corr", "ts_count_nans", "ts_covariance", "ts_decay_exp_window",
    "ts_decay_linear", "ts_delay", "ts_delta", "ts_ema", "ts_ir", "ts_kurtosis",
    "ts_max", "ts_max_diff", "ts_mean", "ts_median", "ts_min", "ts_min_diff",
    "ts_min_max_cps", "ts_min_max_diff", "ts_product", "ts_quantile", "ts_rank",
    "ts_regression", "ts_scale", "ts_skewness", "ts_std_dev", "ts_step", "ts_sum",
    "ts_target_tvr_decay", "ts_zscore", "vec_avg", "vec_count", "vec_ir",
    "vec_max", "vec_min", "vec_norm", "vec_range", "vec_stddev", "vec_sum",
    "regression_neut", "sigmoid", "tail", "tanh", "ts_target_tvr_hump",
    "vector_neut", "vector_proj", "winsorize", "zscore",
}

_P613_D0_AST_LOCAL_VAR_AND_OPS_SYNC = True
_ASSIGN_LHS_RE = re.compile(r"(?:^|;)\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)")

_GROUP_IDENTIFIERS: Set[str] = {
    "subindustry", "industry", "sector", "market", "country", "exchange", "currency",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp_path, path)


def _extract_tokens(expr: str) -> List[str]:
    if not isinstance(expr, str):
        return []
    return _TOKEN_RE.findall(expr)


def _extract_ops_and_fields(expr: str) -> Tuple[List[str], List[str]]:
    toks = _extract_tokens(expr)
    expr_s = str(expr or "") if isinstance(expr, str) else ""
    parsed, _ = _ek_try_parse_ast(expr_s)
    local_vars = (
        set(_ek_extract_local_vars(expr_s))
        if parsed is not None
        else ({v.lower() for v in _ASSIGN_LHS_RE.findall(expr_s)} if expr_s else set())
    )
    ops: List[str] = []
    fields: List[str] = []
    n = len(toks)
    for i, tok in enumerate(toks):
        if not _IDENT_RE.match(tok):
            continue
        low = tok.lower()
        nxt = toks[i + 1] if i + 1 < n else ""
        if nxt == "=":
            continue
        if nxt == "(" or low in _KNOWN_OPS:
            ops.append(low)
        elif low in local_vars or low in _GROUP_IDENTIFIERS or low in {"true", "false", "gaussian", "uniform", "cauchy", "nan"}:
            continue
        else:
            fields.append(low)
    return ops, fields


def canonical_ast_skeleton(expr: str) -> str:
    toks = _extract_tokens(expr)
    if not toks:
        return ""
    out: List[str] = []
    n = len(toks)
    for i, tok in enumerate(toks):
        if _NUM_RE.match(tok):
            out.append("<NUM>")
        elif _IDENT_RE.match(tok):
            low = tok.lower()
            nxt = toks[i + 1] if i + 1 < n else ""
            if nxt == "=":
                out.append(low)
            elif nxt == "(" or low in _KNOWN_OPS:
                out.append(low)
            elif low in _GROUP_IDENTIFIERS:
                out.append("<GRP>")
            elif low in {"true", "false", "gaussian", "uniform", "cauchy", "nan"}:
                out.append(low)
            else:
                out.append("<FIELD>")
        else:
            out.append(tok)
    return " ".join(out)


def skeleton_hash(expr: str) -> str:
    skel = canonical_ast_skeleton(expr)
    return hashlib.sha1(skel.encode("utf-8")).hexdigest()[:16]


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return float(inter) / float(union) if union else 0.0


def _cosine_counter(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return float(dot) / (na * nb)


def _bigrams(tokens: Sequence[str]) -> Set[str]:
    if len(tokens) < 2:
        return set(tokens)
    return {f"{tokens[i]}|{tokens[i + 1]}" for i in range(len(tokens) - 1)}


def family_similarity(expr_a: str, expr_b: str) -> float:
    skel_a = canonical_ast_skeleton(expr_a)
    skel_b = canonical_ast_skeleton(expr_b)
    if not skel_a or not skel_b:
        return 0.0
    if skel_a == skel_b:
        return 1.0
    ta = skel_a.split()
    tb = skel_b.split()
    bg_sim = _jaccard(_bigrams(ta), _bigrams(tb))
    ops_a, _ = _extract_ops_and_fields(expr_a)
    ops_b, _ = _extract_ops_and_fields(expr_b)
    op_cos = _cosine_counter(Counter(ops_a), Counter(ops_b))
    return round(0.65 * bg_sim + 0.35 * op_cos, 6)


class ASTFamilyPruner:
    def __init__(self, max_similarity: float = 0.80, max_index_size: int = 1200) -> None:
        self.max_similarity = float(max_similarity)
        self.max_index_size = max(50, int(max_index_size))
        self._entries: List[Tuple[str, str, Set[str], Counter[str]]] = []
        self._exact_hashes: Dict[str, str] = {}

    def _featurize(self, expr: str) -> Tuple[str, str, Set[str], Counter[str]]:
        skel = canonical_ast_skeleton(expr)
        sh = hashlib.sha1(skel.encode("utf-8")).hexdigest()[:16]
        bg = _bigrams(skel.split())
        ops, _ = _extract_ops_and_fields(expr)
        return sh, skel, bg, Counter(ops)

    def add(self, expr: str, item_id: str = "") -> str:
        sh, skel, bg, op_c = self._featurize(expr)
        if not skel:
            return ""
        label = item_id or sh
        if sh not in self._exact_hashes:
            self._exact_hashes[sh] = label
            self._entries.append((label, skel, bg, op_c))
            if len(self._entries) > self.max_index_size:
                old_label, old_skel, _, _ = self._entries.pop(0)
                old_sh = hashlib.sha1(old_skel.encode("utf-8")).hexdigest()[:16]
                if self._exact_hashes.get(old_sh) == old_label:
                    self._exact_hashes.pop(old_sh, None)
        return sh

    def seed_failed(self, expressions: Iterable[str], prefix: str = "FAIL") -> int:
        count = 0
        for idx, expr in enumerate(expressions):
            if isinstance(expr, str) and expr.strip():
                self.add(expr.strip(), item_id=f"{prefix}_{idx}")
                count += 1
        return count

    def check(self, expr: str) -> Tuple[bool, float, str]:
        sh, skel, bg, op_c = self._featurize(expr)
        if not skel:
            return False, 0.0, "EMPTY_EXPR"
        if sh in self._exact_hashes:
            return False, 1.0, self._exact_hashes[sh]
        op_norm = math.sqrt(sum(v * v for v in op_c.values()))
        best_sim = 0.0
        best_id = ""
        for label, _, ref_bg, ref_op_c in self._entries:
            bg_sim = _jaccard(bg, ref_bg)
            if bg_sim + 0.35 < self.max_similarity:
                continue
            ref_norm = math.sqrt(sum(v * v for v in ref_op_c.values()))
            if op_norm > 0.0 and ref_norm > 0.0:
                dot = sum(v * ref_op_c.get(k, 0) for k, v in op_c.items())
                op_cos = float(dot) / (op_norm * ref_norm)
            else:
                op_cos = 0.0
            sim = 0.65 * bg_sim + 0.35 * op_cos
            if sim > best_sim:
                best_sim = sim
                best_id = label
                if best_sim >= self.max_similarity:
                    return False, round(best_sim, 6), best_id
        return True, round(best_sim, 6), best_id

    def prune_batch(self, candidates: Sequence[Dict[str, Any]], register_kept: bool = True) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
        kept: List[Dict[str, Any]] = []
        pruned: List[Dict[str, Any]] = []
        for idx, item in enumerate(candidates):
            expr = str(item.get("expression") or item.get("regular") or "").strip()
            allowed, sim, matched = self.check(expr)
            if allowed:
                kept.append(item)
                if register_kept:
                    self.add(expr, item_id=str(item.get("alpha_id") or item.get("id") or f"KEPT_{idx}"))
            else:
                rec = dict(item)
                rec["prune_reason"] = "AST_FAMILY_SIMILAR"
                rec["ast_max_similarity"] = sim
                rec["ast_matched_id"] = matched
                pruned.append(rec)
        total = len(candidates)
        stats = {
            "total": total,
            "kept": len(kept),
            "pruned": len(pruned),
            "prune_rate": round(float(len(pruned)) / float(total), 4) if total else 0.0,
            "max_similarity_threshold": self.max_similarity,
            "reference_pool_size": len(self._entries),
        }
        return kept, pruned, stats


def _classify_d0_theme(expr: str) -> str:
    _, fields = _extract_ops_and_fields(expr)
    joined = " ".join(fields)
    if any(tok in joined for tok in ("implied_volatility", "pcr_", "breakeven", "option", "iv_")):
        return "option"
    if any(tok in joined for tok in ("cashflow", "assets", "liabilities", "sales", "equity", "ebitda", "debt", "operating_income", "fnd")):
        return "fundamental"
    if any(tok in joined for tok in ("close", "open", "high", "low", "volume", "vwap", "returns", "adv20", "cap")):
        return "pv"
    return "other"


def _d0_safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return float(default)
    try:
        f = float(val)
        return f if math.isfinite(f) else float(default)
    except (TypeError, ValueError, OverflowError):
        return float(default)


def _d0_safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return int(default)
    try:
        f = float(val)
        return int(f) if math.isfinite(f) else int(default)
    except (TypeError, ValueError, OverflowError):
        return int(default)


def validate_usa_d0_expression(expr: str, settings: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = settings if isinstance(settings, dict) else {}
    region = str(cfg.get("region") or "").upper()
    delay = cfg.get("delay")
    decay = _d0_safe_int(cfg.get("decay"), 0)
    _raw_trunc = cfg.get("truncation")
    trunc = 0.05 if _raw_trunc is None else _d0_safe_float(_raw_trunc, float("nan"))
    neut = str(cfg.get("neutralization") or "").upper()

    issues: List[str] = []
    if region != "USA":
        issues.append(f"region_must_be_USA:{region or 'MISSING'}")
    if isinstance(delay, bool) or delay != 0:
        issues.append(f"delay_must_be_0:{delay}")
    ops, fields = _extract_ops_and_fields(expr)
    field_set = set(fields)
    blocked_hits = sorted(field_set & _D1_ONLY_BLOCKED_FIELDS)
    if blocked_hits:
        issues.append("d1_only_blocked_fields:" + ",".join(blocked_hits))
    if not fields:
        issues.append("missing_data_fields")
    if not (set(ops) & _BOUND_OPS):
        issues.append("missing_normalization_or_bounding_op")
    if decay < 2 and not (set(ops) & _SMOOTH_OPS):
        issues.append("requires_decay_ge_2_or_smoothing_op")
    if not math.isfinite(trunc) or trunc <= 0.0 or trunc > 0.05 + 1e-9:
        issues.append(f"truncation_above_0.05:{_raw_trunc}")
    if neut not in _USA_D0_ALLOWED_NEUT:
        issues.append(f"neutralization_not_allowed:{neut or 'MISSING'}")
    if any(bad in ops for bad in ("tail", "pasteurize", "regression_neut")):
        issues.append("gold_locked_operator_used")
    return {
        "ok": len(issues) == 0,
        "theme": _classify_d0_theme(expr),
        "issues": issues,
        "ops_count": len(ops),
        "field_count": len(field_set),
    }


def generate_usa_d0_candidates(limit: int = 18) -> List[Dict[str, Any]]:
    base_settings = lambda neut, decay: {
        "instrumentType": "EQUITY",
        "region": "USA",
        "universe": "TOP3000",
        "delay": 0,
        "decay": decay,
        "neutralization": neut,
        "truncation": 0.03,
        "pasteurization": "ON",
        "unitHandling": "VERIFY",
        "nanHandling": "ON",
        "language": "FASTEXPR",
        "maxTrade": "OFF",
    }
    templates: List[Tuple[str, str, str, str, int]] = [
        ("pv", "pv_d0", "winsorize(zscore(ts_decay_linear(-divide(subtract(close, vwap), ts_std_dev(close, 15)), 5)), std=3.0)", "SUBINDUSTRY", 4),
        ("pv", "pv_d0", "winsorize(rank(ts_decay_linear(-divide(ts_delta(close, 3), add(ts_std_dev(returns, 20), 0.0001)), 6)), std=3.0)", "CROWDING", 4),
        ("pv", "pv_d0", "group_neutralize(winsorize(zscore(-ts_rank(divide(volume, adv20), 10) * ts_zscore(returns, 5)), std=3.0), subindustry)", "STATISTICAL", 3),
        ("pv", "pv_d0", "winsorize(zscore(ts_decay_linear(vector_neut(ts_zscore(subtract(vwap, open), 8), ts_zscore(volume, 20)), 5)), std=3.0)", "INDUSTRY", 4),
        ("pv", "pv_d0", "rank(hump(ts_decay_linear(-divide(subtract(high, low), close), 7), hump=0.003))", "SUBINDUSTRY", 4),
        ("pv", "pv_d0", "winsorize(zscore(ts_decay_linear(-ts_corr(returns, divide(volume, adv20), 12), 6)), std=3.0)", "CROWDING", 4),
        ("fundamental", "fnd_d0", "winsorize(zscore(ts_decay_linear(divide(ts_backfill(cashflow_op, 60), add(ts_backfill(assets, 60), 1.0)), 6)), std=3.0)", "SUBINDUSTRY", 4),
        ("fundamental", "fnd_d0", "group_rank(winsorize(divide(subtract(ts_backfill(cashflow_op, 60), ts_backfill(debt, 60)), add(ts_backfill(equity, 60), 1.0)), std=3.0), industry)", "INDUSTRY", 4),
        ("fundamental", "fnd_d0", "winsorize(zscore(ts_decay_linear(divide(ts_backfill(operating_income, 60), add(ts_backfill(sales, 60), 1.0)), 8)), std=3.0)", "CROWDING", 4),
        ("fundamental", "fnd_d0", "winsorize(zscore(vector_neut(rank(divide(ts_backfill(ebitda, 60), add(ts_backfill(assets, 60), 1.0))), rank(divide(ts_backfill(liabilities, 60), add(ts_backfill(assets, 60), 1.0))))), std=3.0)", "STATISTICAL", 4),
        ("fundamental", "fnd_d0", "winsorize(zscore(ts_decay_linear(divide(subtract(ts_backfill(ebitda, 60), ts_backfill(debt, 60)), add(cap, 1.0)), 6)), std=3.0)", "SUBINDUSTRY", 4),
        ("fundamental", "fnd_d0", "rank(ts_decay_linear(subtract(divide(ts_backfill(cashflow_op, 60), add(ts_backfill(equity, 60), 1.0)), divide(ts_backfill(liabilities, 60), add(ts_backfill(assets, 60), 1.0))), 8))", "INDUSTRY", 4),
        ("option", "opt_d0", "winsorize(zscore(ts_decay_linear(subtract(ts_backfill(implied_volatility_call_30, 60), ts_backfill(implied_volatility_put_30, 60)), 5)), std=3.0)", "SUBINDUSTRY", 4),
        ("option", "opt_d0", "winsorize(zscore(ts_decay_linear(-divide(subtract(ts_backfill(implied_volatility_put_30, 60), ts_backfill(implied_volatility_call_30, 60)), add(ts_backfill(implied_volatility_mean_30, 60), 0.01)), 6)), std=3.0)", "CROWDING", 4),
        ("option", "opt_d0", "group_neutralize(winsorize(zscore(subtract(ts_backfill(implied_volatility_mean_30, 60), ts_backfill(implied_volatility_mean_60, 60))), std=3.0), industry)", "INDUSTRY", 4),
        ("option", "opt_d0", "winsorize(zscore(ts_decay_linear(-ts_zscore(ts_backfill(pcr_vol_30, 60), 20), 6)), std=3.0)", "STATISTICAL", 4),
        ("option", "opt_d0", "winsorize(zscore(ts_decay_linear(subtract(ts_backfill(implied_volatility_call_60, 60), ts_backfill(implied_volatility_put_60, 60)), 7)), std=3.0)", "SUBINDUSTRY", 4),
        ("option", "opt_d0", "rank(hump(ts_decay_linear(-subtract(ts_backfill(pcr_oi_30, 60), ts_mean(ts_backfill(pcr_oi_30, 60), 20)), 6), hump=0.003))", "CROWDING", 4),
        ("pv", "pv_d0", "winsorize(zscore(ts_decay_linear(-divide(subtract(close, open), add(subtract(high, low), 0.0001)), 4)), std=3.0)", "SUBINDUSTRY", 3),
        ("pv", "pv_d0", "group_neutralize(winsorize(zscore(vector_neut(-ts_zscore(returns, 8), ts_rank(adv20, 20))), std=3.0), industry)", "INDUSTRY", 4),
        ("pv", "pv_d0", "winsorize(rank(ts_decay_linear(divide(subtract(vwap, low), add(subtract(high, low), 0.0001)), 6)), std=3.0)", "CROWDING", 2),
        ("pv", "pv_d0", "winsorize(zscore(ts_decay_linear(-ts_zscore(divide(volume, add(adv20, 1.0)), 15) * rank(returns), 5)), std=3.0)", "STATISTICAL", 2),
        ("pv", "pv_d0", "vector_neut(group_rank(-ts_delta(vwap, 5), subindustry), ts_std_dev(returns, 20))", "SLOW_AND_FAST", 3),
        ("pv", "pv_d0", "winsorize(zscore(ts_decay_linear(-ts_corr(close, volume, 10), 5)), std=3.0)", "CROWDING", 2),
        ("fundamental", "fnd_d0", "winsorize(zscore(ts_decay_linear(divide(ts_backfill(ebitda, 60), add(ts_backfill(sales, 60), 1.0)), 6)), std=3.0)", "SUBINDUSTRY", 2),
        ("fundamental", "fnd_d0", "group_neutralize(winsorize(zscore(divide(ts_backfill(operating_income, 60), add(ts_backfill(assets, 60), 1.0))), std=3.0), industry)", "INDUSTRY", 4),
        ("fundamental", "fnd_d0", "winsorize(zscore(vector_neut(rank(divide(ts_backfill(cashflow_op, 60), add(cap, 1.0))), rank(cap))), std=3.0)", "CROWDING", 4),
        ("fundamental", "fnd_d0", "winsorize(rank(ts_decay_linear(divide(subtract(ts_backfill(assets, 60), ts_backfill(liabilities, 60)), add(cap, 1.0)), 6)), std=3.0)", "STATISTICAL", 2),
        ("fundamental", "fnd_d0", "group_rank(winsorize(vector_neut(ts_delta(divide(ts_backfill(sales, 60), add(abs(ts_backfill(assets, 60)), 1.0)), 63), rank(ts_std_dev(returns, 20))), std=3.0), subindustry)", "FAST", 4),
        ("fundamental", "fnd_d0", "winsorize(zscore(ts_decay_linear(divide(subtract(ts_backfill(operating_income, 60), ts_backfill(debt, 60)), add(ts_backfill(assets, 60), 1.0)), 8)), std=3.0)", "CROWDING", 2),
        ("option", "opt_d0", "winsorize(zscore(vector_neut(subtract(ts_backfill(implied_volatility_call_30, 60), ts_backfill(implied_volatility_put_30, 60)), ts_zscore(returns, 20))), std=3.0)", "SUBINDUSTRY", 4),
        ("option", "opt_d0", "group_rank(-divide(subtract(ts_backfill(implied_volatility_put_60, 60), ts_backfill(implied_volatility_call_60, 60)), add(ts_backfill(implied_volatility_mean_60, 60), 0.01)), industry)", "INDUSTRY", 4),
        ("option", "opt_d0", "winsorize(zscore(-ts_delta(ts_backfill(implied_volatility_mean_30, 60), 5)), std=3.0)", "CROWDING", 3),
        ("pv", "pv_d0", "group_neutralize(winsorize(zscore(-ts_zscore(divide(subtract(close, vwap), add(ts_std_dev(close, 10), 0.0001)), 10)), std=3.0), subindustry)", "REVERSION_AND_MOMENTUM", 2),
        ("pv", "pv_d0", "group_rank(ts_decay_linear(-ts_delta(close, 3) / add(ts_std_dev(close, 15), 0.0001), 4), industry)", "FAST", 2),
        ("pv", "pv_d0", "winsorize(zscore(vector_neut(-ts_rank(returns, 10), ts_rank(volume, 10))), std=3.0)", "SLOW", 2),
        ("fundamental", "fnd6_d0", "winsorize(zscore(divide(subtract(ts_backfill(fnd6_che, 60), ts_backfill(fnd6_dlc, 60)), add(abs(ts_backfill(fnd6_ceq, 60)), 1.0))), std=3.0)", "SUBINDUSTRY", 4),
        ("fundamental", "fnd6_d0", "group_neutralize(winsorize(rank(divide(ts_backfill(ebitda, 60), add(abs(ts_backfill(fnd6_ceq, 60)), 1.0))), std=3.0), industry)", "CROWDING", 3),
        ("fundamental", "fnd6_d0", "hump(winsorize(group_zscore(divide(ts_backfill(operating_income, 60), add(abs(ts_backfill(assets, 60)), 1.0)), subindustry), std=3.0), hump=0.003)", "STATISTICAL", 2),
        ("pv", "pv_d0", "hump(group_neutralize(winsorize(rank(ts_regression(close, vwap, 20, lag=0, rettype=0)), std=3.0), subindustry), hump=0.003)", "CROWDING", 2),
        ("pv", "pv_d0", "ts_target_tvr_decay(winsorize(zscore(vector_neut(ts_zscore(divide(close - open, ts_std_dev(close, 15) + 0.0001), 5), rank(adv20))), std=3.0), target_tvr=0.14)", "STATISTICAL", 2),
        ("fundamental", "fnd6_d0", "trade_when(greater(adv20, ts_mean(adv20, 20)), group_neutralize(winsorize(rank(divide(subtract(ts_backfill(cashflow_op, 60), ts_backfill(fnd6_dlc, 60)), add(abs(ts_backfill(assets, 60)), 1.0))), std=3.0), sector), -1)", "INDUSTRY", 4),
        ("pv", "pv_d0", "hump(group_neutralize(winsorize(vector_neut(-ts_zscore(divide(subtract(close, vwap), add(ts_std_dev(close, 30), 0.0001)), 20), rank(ts_std_dev(returns, 20))), std=3.0), subindustry), hump=0.002)", "SUBINDUSTRY", 4),
        ("pv", "pv_d0", "hump(group_neutralize(winsorize(vector_neut(-ts_rank(returns, 25), rank(adv20)), std=3.0), subindustry), hump=0.002)", "CROWDING", 4),
        ("pv", "pv_d0", "group_neutralize(winsorize(ts_decay_linear(vector_neut(-ts_corr(returns, divide(volume, add(adv20, 1.0)), 30), rank(ts_std_dev(returns, 30))), 8), std=3.0), industry)", "STATISTICAL", 3),
        ("pv", "pv_d0", "hump(group_rank(winsorize(ts_decay_linear(-divide(ts_delta(vwap, 20), add(ts_std_dev(close, 40), 0.0001)), 6), std=3.0), subindustry), hump=0.002)", "SLOW_AND_FAST", 4),
        ("pv", "pv_d0", "group_neutralize(winsorize(vector_neut(ts_zscore(divide(subtract(vwap, open), add(subtract(high, low), 0.0001)), 30), rank(ts_std_dev(returns, 20))), std=3.0), subindustry)", "REVERSION_AND_MOMENTUM", 3),
        ("pv", "pv_d0", "hump(winsorize(group_zscore(ts_decay_linear(vector_neut(ts_rank(returns, 40), rank(volume)), 10), subindustry), std=3.0), hump=0.002)", "INDUSTRY", 4),
        ("fundamental", "fnd_d0", "hump(group_neutralize(winsorize(vector_neut(rank(divide(ts_backfill(cashflow_op, 60), add(abs(ts_backfill(assets, 60)), 1.0))), rank(ts_std_dev(returns, 20))), std=3.0), subindustry), hump=0.002)", "SUBINDUSTRY", 4),
        ("fundamental", "fnd_d0", "hump(group_neutralize(winsorize(vector_neut(rank(divide(ts_backfill(operating_income, 60), add(abs(ts_backfill(sales, 60)), 1.0))), rank(adv20)), std=3.0), subindustry), hump=0.002)", "CROWDING", 4),
        ("fundamental", "fnd_d0", "group_neutralize(winsorize(ts_decay_linear(vector_neut(rank(divide(ts_backfill(ebitda, 60), add(abs(ts_backfill(equity, 60)), 1.0))), rank(ts_std_dev(returns, 30))), 8), std=3.0), industry)", "STATISTICAL", 3),
        ("fundamental", "fnd6_d0", "hump(group_neutralize(winsorize(vector_neut(rank(divide(subtract(ts_backfill(fnd6_che, 60), ts_backfill(debt, 60)), add(abs(ts_backfill(assets, 60)), 1.0))), rank(ts_std_dev(returns, 20))), std=3.0), subindustry), hump=0.002)", "SUBINDUSTRY", 4),
        ("fundamental", "fnd6_d0", "group_rank(winsorize(ts_decay_linear(vector_neut(divide(ts_backfill(cashflow_op, 60), add(abs(ts_backfill(fnd6_ceq, 60)), 1.0)), rank(adv20)), 10), std=3.0), industry)", "SLOW_AND_FAST", 4),
        ("fundamental", "fnd_d0", "hump(group_neutralize(winsorize(ts_zscore(divide(ts_backfill(sales, 60), add(abs(ts_backfill(assets, 60)), 1.0)), 60), std=3.0), subindustry), hump=0.002)", "REVERSION_AND_MOMENTUM", 2),
        ("fundamental", "fnd_d0", "hump(group_neutralize(winsorize(vector_neut(group_rank(divide(subtract(ts_backfill(sales, 60), ts_backfill(cogs, 60)), add(abs(ts_backfill(assets, 60)), 1.0)), subindustry), rank(ts_std_dev(returns, 30))), std=3.0), industry), hump=0.002)", "SUBINDUSTRY", 4),
        ("fundamental", "fnd_d0", "hump(group_neutralize(winsorize(vector_neut(ts_zscore(divide(ts_backfill(cashflow_op, 60), add(cap, 1.0)), 60), rank(returns)), std=3.0), subindustry), hump=0.002)", "CROWDING", 4),
        ("fundamental", "fnd_d0", "group_rank(winsorize(ts_decay_linear(vector_neut(divide(ts_delta(ts_backfill(operating_income, 60), 63), add(abs(ts_backfill(assets, 60)), 1.0)), rank(adv20)), 8), std=3.0), subindustry)", "SLOW_AND_FAST", 4),
        ("pv", "pv_d0", "hump(group_neutralize(winsorize(vector_neut(-ts_zscore(divide(subtract(close, open), add(ts_std_dev(close, 20), 0.0001)), 15), rank(divide(volume, add(adv20, 1.0)))), std=3.0), subindustry), hump=0.003)", "REVERSION_AND_MOMENTUM", 3),
        ("pv", "pv_d0", "group_rank(winsorize(ts_decay_linear(vector_neut(-ts_corr(ts_delta(close, 1), ts_delta(volume, 1), 25), rank(ts_std_dev(returns, 20))), 7), std=3.0), industry)", "CROWDING", 4),
        ("pv", "pv_d0", "hump(group_neutralize(winsorize(vector_neut(ts_zscore(divide(subtract(vwap, low), add(subtract(high, low), 0.0001)), 20), rank(cap)), std=3.0), subindustry), hump=0.002)", "STATISTICAL", 3),
        ("pv", "pv_d0", "group_neutralize(vector_neut(-ts_delta(close, 1) / add(subtract(high, low), 0.0001), rank(returns)), subindustry)", "SUBINDUSTRY", 2),
        ("pv", "pv_d0", "group_neutralize(vector_neut(-divide(subtract(close, vwap), add(ts_std_dev(close, 10), 0.0001)), rank(adv20)), subindustry)", "CROWDING", 2),
        ("pv", "pv_d0", "group_rank(vector_neut(-ts_zscore(divide(subtract(close, open), add(close, 0.0001)), 5), rank(ts_std_dev(returns, 20))), industry)", "REVERSION_AND_MOMENTUM", 2),
        ("pv", "pv_d0", "group_neutralize(vector_neut(-divide(subtract(high, close), add(subtract(high, low), 0.0001)) * ts_rank(volume, 5), rank(cap)), subindustry)", "SUBINDUSTRY", 2),
        ("fundamental", "fnd_d0", "group_neutralize(vector_neut(rank(divide(ts_backfill(cashflow_op, 60), add(abs(ts_backfill(cap, 60)), 1.0))), rank(returns)), subindustry)", "SUBINDUSTRY", 2),
        ("fundamental", "fnd_d0", "group_rank(vector_neut(ts_zscore(divide(ts_backfill(operating_income, 60), add(abs(ts_backfill(assets, 60)), 1.0)), 21), rank(ts_std_dev(returns, 20))), industry)", "CROWDING", 2),
        ("fundamental", "fnd_d0", "group_neutralize(vector_neut(rank(divide(subtract(ts_backfill(ebitda, 60), ts_backfill(debt, 60)), add(abs(ts_backfill(assets, 60)), 1.0))), rank(adv20)), subindustry)", "REVERSION_AND_MOMENTUM", 3),
        ("fundamental", "fnd_d0", "group_rank(vector_neut(ts_delta(divide(ts_backfill(sales, 60), add(abs(ts_backfill(assets, 60)), 1.0)), 21), rank(cap)), industry)", "SUBINDUSTRY", 2),
        ("pv", "pv20_x_pv1", "winsorize(zscore(vector_neut(add(rank(ts_rank(eps_projection_8_0, 60)), -0.5 * rank(divide(subtract(close, vwap), add(vwap, 0.0001)))), rank(returns))), std=3.0)", "CROWDING", 2),
        ("pv", "pv173", "winsorize(zscore(vector_neut(ts_decay_linear(ts_rank(vec_avg(pv173_zscores_mt5yzspreadzscore60dsbst), 60), 5), rank(returns))), std=3.0)", "CROWDING", 2),
        ("fundamental", "pv20_x_fundamental2", "group_rank(add(rank(eps_projection_8_0), rank(divide(ts_backfill(deferred_tax_assets_net_value, 60), add(abs(cap), 1.0)))), industry)", "CROWDING", 3),
        ("fundamental", "fundamental2_x_pv1", "vector_neut(group_neutralize(add(rank(divide(ts_backfill(deferred_tax_assets_net_value, 60), add(abs(cap), 1.0))), -0.5 * rank(divide(ts_delta(close, 3), add(ts_std_dev(close, 15), 0.0001)))), industry), rank(returns))", "FAST", 2),
        ("fundamental", "fundamental6", "winsorize(zscore(vector_neut(ts_rank(divide(ts_backfill(fnd6_cogs, 60), add(multiply(abs(ts_backfill(fnd6_csho, 60)), close), 1.0)), 63), rank(returns))), std=3.0)", "REVERSION_AND_MOMENTUM", 3),
        ("fundamental", "fundamental_core", "winsorize(zscore(vector_neut(ts_rank(divide(ts_backfill(sales, 60), add(abs(ts_backfill(assets, 60)), 1.0)), 63), rank(returns))), std=3.0)", "FAST", 4),
        ("pv", "pv_d0_micro", "group_neutralize(winsorize(zscore(ts_decay_linear(vector_neut(-divide(subtract(close, open), add(subtract(high, low), 0.0001)), rank(returns)), 3)), std=3.0), bucket(ts_rank(volume, 120), range='0,1,0.1'))", "CROWDING", 1),
        ("pv", "pv_d0_micro", "group_neutralize(winsorize(zscore(ts_decay_linear(vector_neut(-divide(subtract(open, ts_delay(close, 1)), add(ts_std_dev(close, 20), 0.0001)), rank(adv20)), 4)), std=3.0), subindustry)", "FAST", 0),
        ("pv", "pv_d0_micro", "group_neutralize(winsorize(zscore(ts_decay_linear(multiply(-ts_rank(subtract(close, vwap), 10), divide(volume, add(adv20, 1.0))), 3)), std=3.0), bucket(ts_rank(volume, 120), range='0,1,0.1'))", "REVERSION_AND_MOMENTUM", 1),
        ("pv", "pv_d0_micro", "group_neutralize(winsorize(zscore(vector_neut(ts_decay_linear(subtract(divide(subtract(vwap, low), add(subtract(high, low), 0.0001)), 0.5), 4), rank(ts_std_dev(returns, 20)))), std=3.0), subindustry)", "SUBINDUSTRY", 2),
        ("fundamental", "fnd_d0_p591", "group_neutralize(winsorize(zscore(ts_decay_linear(vector_neut(add(rank(divide(ts_backfill(cashflow_op, 60), add(cap, 1.0))), -0.4 * rank(divide(subtract(close, open), add(open, 0.0001)))), rank(returns)), 3)), std=3.0), subindustry)", "CROWDING", 1),
        ("fundamental", "fnd_d0_p591", "group_neutralize(winsorize(zscore(ts_decay_linear(vector_neut(add(rank(divide(ts_backfill(operating_income, 60), add(abs(ts_backfill(assets, 60)), 1.0))), -0.4 * rank(ts_delta(close, 2))), rank(adv20)), 4)), std=3.0), bucket(ts_rank(volume, 120), range='0,1,0.1'))", "FAST", 1),
        ("fundamental", "fnd_d0_p591", "group_neutralize(winsorize(zscore(ts_decay_linear(vector_neut(add(rank(divide(ts_backfill(ebitda, 60), add(abs(ts_backfill(sales, 60)), 1.0))), -0.35 * rank(divide(subtract(close, vwap), add(vwap, 0.0001)))), rank(ts_std_dev(returns, 20))), 3)), std=3.0), subindustry)", "REVERSION_AND_MOMENTUM", 0),
        ("fundamental", "fnd_d0_p591", "group_neutralize(winsorize(zscore(ts_decay_linear(vector_neut(add(rank(ts_delta(divide(ts_backfill(sales, 60), add(abs(ts_backfill(equity, 60)), 1.0)), 63)), -0.3 * rank(divide(subtract(open, ts_delay(close, 1)), add(ts_delay(close, 1), 0.0001)))), rank(returns)), 4)), std=3.0), subindustry)", "SUBINDUSTRY", 2),
    ]
    by_theme: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for idx, (theme, dataset_id, expr, neut, decay) in enumerate(templates):
        settings = base_settings(neut, decay)
        check = validate_usa_d0_expression(expr, settings)
        by_theme[theme].append({
            "id": f"usa_d0_{theme}_{idx}",
            "theme": theme,
            "dataset_id": dataset_id,
            "region": "USA",
            "delay": 0,
            "expression": expr,
            "settings": settings,
            "validation": check,
            "skeleton_hash": skeleton_hash(expr),
            "source": "WAVE2_USA_D0_ENGINE",
        })
    result: List[Dict[str, Any]] = []
    themes = ["pv", "fundamental", "option"]
    cursor = {t: 0 for t in themes}
    while len(result) < limit:
        added = False
        for t in themes:
            if len(result) >= limit:
                break
            pool = by_theme[t]
            if cursor[t] < len(pool):
                result.append(pool[cursor[t]])
                cursor[t] += 1
                added = True
        if not added:
            break
    return result


def generate_usa_d0_pv_power_pool_batch(limit: int = 40) -> List[Dict[str, Any]]:
    from worldquant_brain.consultant_rules import count_expression_operators
    from worldquant_brain.fastexpr_linter import lint_fastexpr

    core_specs: List[Tuple[str, str, int]] = [
        ("group_neutralize(-rank(ts_delta(close, 1)), subindustry)", "CROWDING", 1),
        ("group_neutralize(-rank(ts_delta(close, 2)), industry)", "FAST", 1),
        ("group_neutralize(-rank(ts_delta(close, 3)), subindustry)", "REVERSION_AND_MOMENTUM", 2),
        ("group_neutralize(-rank(ts_delta(close, 5)), industry)", "SUBINDUSTRY", 2),
        ("group_neutralize(-rank(ts_zscore(close, 10)), subindustry)", "CROWDING", 1),
        ("group_neutralize(-rank(ts_zscore(close, 20)), industry)", "FAST", 2),
        ("group_neutralize(-rank(ts_rank(close, 10)), subindustry)", "REVERSION_AND_MOMENTUM", 1),
        ("group_neutralize(-rank(ts_rank(close, 20)), industry)", "SUBINDUSTRY", 2),
        ("group_neutralize(-rank(ts_delta(vwap, 1)), subindustry)", "CROWDING", 1),
        ("group_neutralize(-rank(ts_delta(vwap, 3)), industry)", "FAST", 2),
        ("group_neutralize(-rank(ts_zscore(vwap, 15)), subindustry)", "REVERSION_AND_MOMENTUM", 2),
        ("group_neutralize(-rank(ts_rank(vwap, 15)), industry)", "SUBINDUSTRY", 1),
        ("group_neutralize(-rank(divide(subtract(close, open), open)), subindustry)", "CROWDING", 0),
        ("group_neutralize(-rank(divide(subtract(close, open), open)), industry)", "FAST", 1),
        ("group_neutralize(-rank(divide(subtract(close, vwap), vwap)), subindustry)", "REVERSION_AND_MOMENTUM", 0),
        ("group_neutralize(-rank(divide(subtract(close, vwap), vwap)), industry)", "SUBINDUSTRY", 1),
        ("group_neutralize(-rank(divide(subtract(vwap, open), open)), subindustry)", "CROWDING", 1),
        ("group_neutralize(-rank(divide(subtract(open, ts_delay(close, 1)), close)), industry)", "FAST", 0),
        ("group_neutralize(-rank(divide(subtract(open, ts_delay(close, 1)), close)), subindustry)", "REVERSION_AND_MOMENTUM", 1),
        ("group_neutralize(-rank(divide(subtract(close, low), subtract(high, low) + 0.0001)), subindustry)", "CROWDING", 1),
        ("group_neutralize(-rank(divide(subtract(high, close), subtract(high, low) + 0.0001)), industry)", "FAST", 1),
        ("group_neutralize(-rank(divide(subtract(vwap, low), subtract(high, low) + 0.0001)), subindustry)", "REVERSION_AND_MOMENTUM", 2),
        ("group_neutralize(-rank(ts_corr(close, volume, 10)), subindustry)", "CROWDING", 2),
        ("group_neutralize(-rank(ts_corr(close, volume, 20)), industry)", "FAST", 2),
        ("group_neutralize(-rank(ts_corr(open, volume, 15)), subindustry)", "REVERSION_AND_MOMENTUM", 2),
        ("group_neutralize(-rank(ts_corr(vwap, volume, 12)), industry)", "SUBINDUSTRY", 2),
        ("group_neutralize(-rank(ts_corr(returns, volume, 10)), subindustry)", "CROWDING", 1),
        ("group_neutralize(-rank(ts_corr(returns, volume, 20)), industry)", "FAST", 2),
        ("group_neutralize(-rank(ts_decay_linear(returns, 3)), subindustry)", "CROWDING", 0),
        ("group_neutralize(-rank(ts_decay_linear(returns, 5)), industry)", "FAST", 1),
        ("group_neutralize(-rank(ts_decay_linear(returns, 8)), subindustry)", "REVERSION_AND_MOMENTUM", 1),
        ("group_neutralize(rank(ts_decay_linear(returns, 20)), industry)", "SUBINDUSTRY", 2),
        ("group_neutralize(-rank(multiply(returns, ts_rank(volume, 10))), subindustry)", "CROWDING", 1),
        ("group_neutralize(-rank(multiply(returns, ts_rank(volume, 20))), industry)", "FAST", 2),
        ("group_neutralize(-rank(multiply(ts_delta(close, 1), divide(volume, adv20 + 1.0))), subindustry)", "REVERSION_AND_MOMENTUM", 1),
        ("group_neutralize(-rank(multiply(ts_delta(vwap, 2), divide(volume, adv20 + 1.0))), industry)", "SUBINDUSTRY", 2),
        ("group_neutralize(-rank(ts_av_diff(close, 10)), subindustry)", "CROWDING", 1),
        ("group_neutralize(-rank(ts_av_diff(vwap, 10)), industry)", "FAST", 2),
        ("group_neutralize(-rank(ts_zscore(divide(volume, adv20 + 1.0), 15)), subindustry)", "REVERSION_AND_MOMENTUM", 2),
        ("group_neutralize(rank(ts_rank(divide(adv20, cap + 1.0), 20)), industry)", "SUBINDUSTRY", 3),
        ("group_neutralize(winsorize(-ts_zscore(returns, 5), std=3.0), subindustry)", "CROWDING", 1),
        ("group_neutralize(winsorize(-ts_zscore(returns, 10), std=3.0), industry)", "FAST", 2),
        ("group_neutralize(winsorize(-ts_corr(ts_delta(close, 1), ts_delta(volume, 1), 15), std=3.0), subindustry)", "REVERSION_AND_MOMENTUM", 2),
        ("group_neutralize(winsorize(ts_mean(returns, 21) - ts_mean(returns, 5), std=3.0), industry)", "SUBINDUSTRY", 2),
        ("group_rank(-ts_delta(close, 1) * ts_rank(volume, 15), subindustry)", "CROWDING", 2),
        ("group_rank(-ts_delta(vwap, 2) * ts_rank(adv20, 20), industry)", "FAST", 2),
        ("group_rank(-divide(subtract(close, open), open + 0.0001), subindustry)", "REVERSION_AND_MOMENTUM", 1),
        ("group_rank(-divide(subtract(close, vwap), vwap + 0.0001), industry)", "SUBINDUSTRY", 1),
    ]
    out: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for idx, (expr, neut, decay) in enumerate(core_specs):
        if len(out) >= limit:
            break
        norm = re.sub(r"\s+", "", expr.lower())
        if norm in seen:
            continue
        sett = {
            "instrumentType": "EQUITY",
            "region": "USA",
            "universe": "TOP3000",
            "delay": 0,
            "decay": int(decay),
            "neutralization": neut,
            "truncation": 0.03,
            "pasteurization": "ON",
            "unitHandling": "VERIFY",
            "nanHandling": "ON",
            "language": "FASTEXPR",
            "maxTrade": "OFF",
            "simulationMode": "QUICK",
            "testPeriod": "P2Y0M",
            "visualization": False,
        }
        ops_cnt = count_expression_operators(expr)
        _, flds = _extract_ops_and_fields(expr)
        fld_set = {f.lower() for f in flds}
        if ops_cnt > 8 or len(fld_set) > 3 or not fld_set:
            continue
        v = validate_usa_d0_expression(expr, sett)
        if not v.get("ok"):
            continue
        lres = lint_fastexpr(expr, sett, consultant_mode=True)
        if not lres.get("ok"):
            continue
        seen.add(norm)
        out.append({
            "id": f"usa_d0_pv_pp_{idx}",
            "parent_alpha_id": f"usa_d0_pv_pp_{idx}",
            "theme": "pv",
            "dataset_id": "pv_d0_pp",
            "region": "USA",
            "delay": 0,
            "expression": expr,
            "settings": sett,
            "operator_count": ops_cnt,
            "field_count": len(fld_set),
            "track_hint": "POWER_POOL_PURE",
            "source": "P592_USA_D0_PV_POWER_POOL_PURE",
            "priority": 190,
        })
    return out


def _estimate_basket_metrics(items: Sequence[Dict[str, Any]], weights: Sequence[float]) -> Dict[str, Any]:
    if not items or not weights or len(items) != len(weights):
        return {
            "count": 0,
            "est_sharpe": 0.0,
            "est_fitness": 0.0,
            "mean_turnover": 0.0,
            "avg_pairwise_overlap": 0.0,
            "hhi": 0.0,
            "region_count": 0,
        }
    total_w = sum(weights)
    ws = [w / total_w for w in weights] if total_w > 0 else [1.0 / len(weights)] * len(weights)
    token_sets = [set(_extract_ops_and_fields(str(it.get("expression") or ""))[1]) for it in items]
    n = len(items)
    mu = 0.0
    fit_weighted = 0.0
    tvr = 0.0
    for it, w in zip(items, ws):
        mu += w * float(it.get("sharpe") or 0.0)
        fit_weighted += w * float(it.get("fitness") or 0.0)
        tvr += w * float(it.get("turnover") or 0.0)
    var = 0.0
    pair_overlaps: List[float] = []
    for i in range(n):
        for j in range(n):
            if i == j:
                rho = 1.0
            else:
                ov = _jaccard(token_sets[i], token_sets[j])
                rho = min(0.85, max(0.08, 0.12 + 0.68 * ov))
                if i < j:
                    pair_overlaps.append(ov)
            var += ws[i] * ws[j] * rho
    port_vol = math.sqrt(max(var, 1e-9))
    est_sharpe = mu / port_vol
    avg_ov = sum(pair_overlaps) / len(pair_overlaps) if pair_overlaps else 0.0
    hhi = sum(w * w for w in ws)
    div_boost = min(1.35, max(1.0, est_sharpe / max(mu, 1e-6))) if mu > 0 else 1.0
    est_fitness = fit_weighted * div_boost
    regions = sorted({str((it.get("settings") or {}).get("region") or it.get("region") or "UNK").upper() for it in items})
    return {
        "count": n,
        "est_sharpe": round(est_sharpe, 4),
        "est_fitness": round(est_fitness, 4),
        "mean_turnover": round(tvr, 4),
        "avg_pairwise_overlap": round(avg_ov, 4),
        "hhi": round(hhi, 4),
        "region_count": len(regions),
        "regions": regions,
    }


def _select_greedy_basket(
    pool: Sequence[Dict[str, Any]],
    basket_size: int = 8,
    max_turnover: float = 0.45,
    max_weight: float = 0.25,
    min_sharpe: float = 1.25,
    min_fitness: float = 0.70,
    exclude_ids: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    excl = exclude_ids or set()
    def _item_passes_floor(it: Dict[str, Any]) -> bool:
        sett = it.get("settings") if isinstance(it.get("settings"), dict) else {}
        dly_i = int(it.get("delay") if it.get("delay") is not None else (sett.get("delay") if sett.get("delay") is not None else 1))
        reg_i = str(it.get("region") or sett.get("region") or "USA").upper()
        req_sh, req_fit = (get_delay_submission_thresholds(reg_i, dly_i) if dly_i == 0 else (min_sharpe, min_fitness))
        return float(it.get("sharpe") or 0.0) >= max(min_sharpe, req_sh) and float(it.get("fitness") or 0.0) >= max(min_fitness, req_fit)
    filtered = [
        it for it in pool
        if str(it.get("alpha_id") or "") not in excl
        and _item_passes_floor(it)
        and float(it.get("turnover") or 0.0) <= max_turnover
        and str(it.get("expression") or "").strip()
    ]
    if not filtered:
        filtered = [
            it for it in pool
            if str(it.get("alpha_id") or "") not in excl
            and float(it.get("sharpe") or 0.0) > 0.8
            and str(it.get("expression") or "").strip()
        ]
    filtered.sort(
        key=lambda it: (
            float(it.get("sharpe") or 0.0) * 0.55
            + float(it.get("fitness") or 0.0) * 0.45
            - 0.35 * max(0.0, float(it.get("turnover") or 0.0) - 0.20)
        ),
        reverse=True,
    )
    baseline_items = filtered[: min(basket_size, len(filtered))]
    baseline_w = [1.0 / len(baseline_items)] * len(baseline_items) if baseline_items else []
    baseline_metrics = _estimate_basket_metrics(baseline_items, baseline_w)

    selected: List[Dict[str, Any]] = []
    sel_tokens: List[Set[str]] = []
    sel_regions: Counter[str] = Counter()
    remaining = list(filtered[:200])
    while remaining and len(selected) < basket_size:
        best_idx = -1
        best_score = -1e9
        for i, cand in enumerate(remaining):
            c_toks = set(_extract_ops_and_fields(str(cand.get("expression") or ""))[1])
            reg = str((cand.get("settings") or {}).get("region") or cand.get("region") or "UNK").upper()
            max_ov = max((_jaccard(c_toks, rt) for rt in sel_tokens), default=0.0)
            reg_penalty = 0.25 * sel_regions[reg]
            base_q = float(cand.get("sharpe") or 0.0) * 0.55 + float(cand.get("fitness") or 0.0) * 0.45
            tvr_pen = 0.40 * max(0.0, float(cand.get("turnover") or 0.0) - 0.20)
            score = base_q - 1.35 * max_ov - reg_penalty - tvr_pen
            if score > best_score:
                best_score = score
                best_idx = i
        if best_idx < 0:
            break
        picked = remaining.pop(best_idx)
        selected.append(picked)
        sel_tokens.append(set(_extract_ops_and_fields(str(picked.get("expression") or ""))[1]))
        reg = str((picked.get("settings") or {}).get("region") or picked.get("region") or "UNK").upper()
        sel_regions[reg] += 1

    raw_w = [
        max(0.05, float(it.get("sharpe") or 0.0) * 0.5 + float(it.get("fitness") or 0.0) * 0.5)
        for it in selected
    ]
    total_raw = sum(raw_w)
    if total_raw > 0:
        weights = [w / total_raw for w in raw_w]
        for _ in range(5):
            capped = [min(w, max_weight) for w in weights]
            rem = 1.0 - sum(capped)
            free_idx = [i for i, w in enumerate(capped) if w < max_weight - 1e-9]
            if rem <= 1e-9 or not free_idx:
                weights = capped
                break
            add_each = rem / len(free_idx)
            for i in free_idx:
                capped[i] += add_each
            weights = capped
        s = sum(weights)
        weights = [w / s for w in weights] if s > 0 else weights
    else:
        weights = []

    opt_metrics = _estimate_basket_metrics(selected, weights)
    members = []
    for it, w in zip(selected, weights):
        cfg = it.get("settings") or {}
        members.append({
            "alpha_id": str(it.get("alpha_id") or ""),
            "region": str(cfg.get("region") or it.get("region") or "UNK").upper(),
            "delay": cfg.get("delay"),
            "sharpe": round(float(it.get("sharpe") or 0.0), 4),
            "fitness": round(float(it.get("fitness") or 0.0), 4),
            "turnover": round(float(it.get("turnover") or 0.0), 4),
            "weight": round(w, 4),
            "skeleton_hash": skeleton_hash(str(it.get("expression") or "")),
        })
    return {
        "baseline": baseline_metrics,
        "optimized": opt_metrics,
        "sharpe_lift": round(opt_metrics["est_sharpe"] - baseline_metrics["est_sharpe"], 4),
        "fitness_lift": round(opt_metrics["est_fitness"] - baseline_metrics["est_fitness"], 4),
        "overlap_reduction": round(baseline_metrics["avg_pairwise_overlap"] - opt_metrics["avg_pairwise_overlap"], 4),
        "members": members,
    }


def build_superalpha_basket_candidates(
    vault_path: Path | str,
    out_path: Optional[Path | str] = None,
    basket_size: int = 10,
    num_baskets: int = 3,
    max_turnover: float = 0.40,
    max_weight: float = 0.25,
    max_pairwise_corr: float = 0.45,
) -> Dict[str, Any]:
    vp = Path(vault_path)
    raw = json.loads(vp.read_text(encoding="utf-8-sig")) if vp.is_file() else {}
    data = raw if isinstance(raw, dict) else {}
    submitted = list(data.get("submitted") or [])
    reserve = list(data.get("consultant_reserve") or [])
    eff_size = max(10, min(20, int(basket_size or 10)))

    cohorts: Dict[tuple[str, str, int], List[Dict[str, Any]]] = {}
    for item in submitted:
        if not isinstance(item, dict):
            continue
        sett = item.get("settings") if isinstance(item.get("settings"), dict) else {}
        reg = str(sett.get("region") or item.get("region") or "USA").strip().upper() or "USA"
        univ = str(sett.get("universe") or ("TOP3000" if reg == "USA" else "TOP500")).strip().upper() or "TOP3000"
        dly = int(sett.get("delay") if sett.get("delay") is not None else 1)
        tv = float(item.get("turnover") or 0.15)
        if not (0.02 <= tv <= float(max_turnover)):
            continue
        cohorts.setdefault((reg, univ, dly), []).append(item)

    target_cohorts = [
        ("USA", "TOP3000", 1),
        ("IND", "TOP500", 1),
        ("GBR", "TOP700", 1),
        ("EUR", "TOP2500", 1),
        ("ASI", "MINVOL1M", 1),
        ("GLB", "TOP3000", 1),
        ("CHN", "TOP2000U", 1),
    ]
    cohort_readiness: Dict[str, Dict[str, Any]] = {}
    baskets: List[Dict[str, Any]] = []
    for key in sorted(set(target_cohorts) | set(cohorts.keys())):
        reg, univ, dly = key
        items = cohorts.get(key, [])
        ck = f"{reg}|{univ}|D{dly}"
        cohort_readiness[ck] = {
            "eligible_submitted": len(items),
            "min_required": 10,
            "deficit_to_10": max(0, 10 - len(items)),
            "ready": len(items) >= 10,
        }
        if len(items) < 10:
            continue
        used_ids: Set[str] = set()
        for b_idx in range(1, max(1, int(num_baskets)) + 1):
            b = _select_greedy_basket(
                items,
                basket_size=min(eff_size, len(items)),
                max_turnover=max_turnover,
                max_weight=max_weight,
                exclude_ids=used_ids,
            )
            members = list(b.get("members") or [])
            if len(members) < 10:
                break
            member_ids = [str(m.get("alpha_id") or "") for m in members if m.get("alpha_id")]
            b["basket_id"] = f"SUPER_{reg}_{univ}_D{dly}_{b_idx}"
            b["cohort"] = ck
            b["ownership"] = "OWN_SUBMITTED_ONLY"
            b["max_pairwise_corr"] = float(max_pairwise_corr)
            b["selection"] = f"in(id, {', '.join(repr(mid) for mid in member_ids)})"
            b["combo"] = "stats = generate_stats(alpha); innerCorr = self_corr(stats.returns, 500); ic = if_else(innerCorr == 1.0, nan, innerCorr); maxCorr = reduce_max(ic); 1 - maxCorr"
            b["settings"] = {
                "instrumentType": "EQUITY",
                "region": reg,
                "universe": univ,
                "delay": dly,
                "decay": 0,
                "neutralization": "INDUSTRY",
                "truncation": 0.05,
                "pasteurization": "ON",
                "unitHandling": "VERIFY",
                "nanHandling": "ON",
                "selectionHandling": "POSITIVE",
                "selectionLimit": len(member_ids),
                "language": "FASTEXPR",
                "visualization": False,
            }
            baskets.append(b)
            used_ids.update(member_ids)

    payload = {
        "schema_version": 2,
        "updated_at_utc": _utc_now_iso(),
        "source_vault": str(vp),
        "ownership_rule": "SUBMITTED_ONLY_SAME_COHORT",
        "ready_cohort_count": sum(1 for v in cohort_readiness.values() if v.get("ready")),
        "pool_counts": {
            "submitted": len(submitted),
            "consultant_reserve_excluded": len(reserve),
        },
        "constraints": {
            "basket_size_min": 10,
            "basket_size_target": eff_size,
            "max_turnover": max_turnover,
            "max_single_weight": max_weight,
            "max_pairwise_corr": max_pairwise_corr,
        },
        "cohort_readiness": cohort_readiness,
        "baskets": baskets,
    }
    if out_path is not None:
        _atomic_write_json(Path(out_path), payload)
    return payload


class SQLiteEVPriorityQueue:
    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS ev_priority_queue (
                queue_id TEXT PRIMARY KEY,
                expression TEXT NOT NULL,
                region TEXT,
                delay INTEGER,
                universe TEXT,
                dataset_id TEXT,
                neutralization TEXT,
                decay INTEGER,
                truncation REAL,
                ev_per_sec REAL NOT NULL,
                pass_prob REAL,
                corr_risk_prob REAL,
                estimated_sec REAL,
                source TEXT,
                skeleton_hash TEXT,
                status TEXT NOT NULL DEFAULT 'PENDING',
                payload_json TEXT,
                created_at_utc TEXT,
                popped_at_utc TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_evq_status_score
                ON ev_priority_queue(status, ev_per_sec DESC);
            CREATE TABLE IF NOT EXISTS negative_hypotheses (
                hyp_id TEXT PRIMARY KEY,
                source TEXT,
                reason TEXT,
                expression TEXT,
                skeleton_hash TEXT,
                region TEXT,
                detail_json TEXT,
                recorded_at_utc TEXT
            );
            """
        )
        self._conn.commit()

    def enqueue_batch(self, items: Sequence[Dict[str, Any]]) -> int:
        now_iso = _utc_now_iso()
        rows = []
        for idx, item in enumerate(items):
            expr = str(item.get("expression") or item.get("regular") or "").strip()
            if not expr:
                continue
            cfg = item.get("settings") if isinstance(item.get("settings"), dict) else {}
            region = str(item.get("region") or cfg.get("region") or "UNK").upper()
            delay = _d0_safe_int(item.get("delay") if item.get("delay") is not None else cfg.get("delay"), 1)
            qid = str(item.get("queue_id") or item.get("id") or "")
            if not qid:
                digest = hashlib.sha1(f"{region}|{delay}|{expr}".encode("utf-8")).hexdigest()[:20]
                qid = f"evq_{digest}"
            pass_prob = max(0.0, min(1.0, _d0_safe_float(item.get("pass_prob"), 0.15)))
            corr_risk = max(0.0, min(1.0, _d0_safe_float(item.get("corr_risk_prob"), 0.30)))
            est_sec = max(1.0, _d0_safe_float(item.get("estimated_sec"), 12.0))
            _raw_evps = item.get("ev_per_sec")
            if _raw_evps is not None:
                ev_per_sec = max(0.0, _d0_safe_float(_raw_evps, (pass_prob * max(0.05, 1.0 - corr_risk)) / est_sec))
            else:
                ev_score = max(0.0, _d0_safe_float(item.get("ev_score"), pass_prob * max(0.05, 1.0 - corr_risk)))
                try:
                    from worldquant_brain.catalog_value_prior import (
                        compute_catalog_value_multiplier as _cvm_evq,
                        get_osmosis_scope_boost as _gosb_evq,
                    )
                    ev_score *= _cvm_evq(
                        region,
                        delay,
                        str(item.get("dataset_id") or ""),
                        expr,
                        min_mult=0.85,
                        max_mult=1.35,
                    )
                    ev_score *= _gosb_evq(region, delay)
                except Exception as _cvm_exc:
                    import logging as _lg_cvm
                    _lg_cvm.getLogger(__name__).debug("catalog_value_prior enqueue skipped: %s", _cvm_exc)
                ev_per_sec = ev_score / est_sec
            rows.append((
                qid,
                expr,
                region,
                delay,
                str(cfg.get("universe") or item.get("universe") or ""),
                str(item.get("dataset_id") or ""),
                str(cfg.get("neutralization") or item.get("neutralization") or ""),
                _d0_safe_int(cfg.get("decay") if cfg.get("decay") is not None else item.get("decay"), 0),
                _d0_safe_float(cfg.get("truncation") if cfg.get("truncation") is not None else item.get("truncation"), 0.05),
                ev_per_sec,
                pass_prob,
                corr_risk,
                est_sec,
                str(item.get("source") or "UNKNOWN"),
                skeleton_hash(expr),
                "PENDING",
                json.dumps(item, ensure_ascii=False),
                now_iso,
            ))
        if not rows:
            return 0
        from datetime import timedelta as _td
        requeue_cutoff = (datetime.now(timezone.utc) - _td(hours=6)).isoformat().replace("+00:00", "Z")
        before_changes = int(self._conn.total_changes)
        self._conn.executemany(
            """
            INSERT INTO ev_priority_queue (
                queue_id, expression, region, delay, universe, dataset_id,
                neutralization, decay, truncation, ev_per_sec, pass_prob,
                corr_risk_prob, estimated_sec, source, skeleton_hash, status,
                payload_json, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(queue_id) DO UPDATE SET
                expression = excluded.expression,
                universe = excluded.universe,
                dataset_id = excluded.dataset_id,
                neutralization = excluded.neutralization,
                decay = excluded.decay,
                truncation = excluded.truncation,
                ev_per_sec = excluded.ev_per_sec,
                pass_prob = excluded.pass_prob,
                corr_risk_prob = excluded.corr_risk_prob,
                estimated_sec = excluded.estimated_sec,
                source = excluded.source,
                skeleton_hash = excluded.skeleton_hash,
                status = 'PENDING',
                payload_json = excluded.payload_json,
                created_at_utc = excluded.created_at_utc
            WHERE ev_priority_queue.status = 'POPPED'
              AND COALESCE(ev_priority_queue.popped_at_utc, ev_priority_queue.created_at_utc) <= ?
            """,
            [(*r, requeue_cutoff) for r in rows],
        )
        self._conn.commit()
        return max(0, int(self._conn.total_changes) - before_changes)

    def recompute_pending_ev_scores(self) -> int:
        rows = self._conn.execute(
            "SELECT queue_id, expression, region, delay, dataset_id, pass_prob, corr_risk_prob, estimated_sec "
            "FROM ev_priority_queue WHERE status = 'PENDING'"
        ).fetchall()
        if not rows:
            return 0
        try:
            from worldquant_brain.catalog_value_prior import (
                compute_catalog_value_multiplier as _cvm_rec,
                get_osmosis_scope_boost as _gosb_rec,
            )
        except Exception:
            return 0
        updates: List[Tuple[float, str]] = []
        for r in rows:
            qid = str(r["queue_id"] or "")
            expr = str(r["expression"] or "")
            reg = str(r["region"] or "USA").upper()
            dly = int(r["delay"] if r["delay"] is not None else 1)
            ds_id = str(r["dataset_id"] or "")
            pp = float(r["pass_prob"] if r["pass_prob"] is not None else 0.15)
            cr = float(r["corr_risk_prob"] if r["corr_risk_prob"] is not None else 0.30)
            est_sec = max(1.0, float(r["estimated_sec"] if r["estimated_sec"] is not None else 12.0))
            ev_s = pp * max(0.05, 1.0 - cr)
            try:
                ev_s *= float(_cvm_rec(reg, dly, ds_id, expr, min_mult=0.85, max_mult=1.35))
                ev_s *= float(_gosb_rec(reg, dly))
            except Exception as _ev_exc:
                import logging as _log_ev
                _log_ev.getLogger(__name__).debug("recompute_pending_ev_scores multiplier skipped: %s", _ev_exc)
            updates.append((round(ev_s / est_sec, 6), qid))
        if updates:
            self._conn.executemany("UPDATE ev_priority_queue SET ev_per_sec = ? WHERE queue_id = ?", updates)
            self._conn.commit()
        return len(updates)

    def pop_top_slots(
        self,
        n_slots: int = 8,
        max_per_region: int = 3,
        *,
        homogeneous_region: bool = False,
        exclude_regions: Optional[Sequence[str]] = None,
    ) -> List[Dict[str, Any]]:
        n_slots = max(1, int(n_slots))
        max_per_region = max(1, int(max_per_region))
        scan_limit = max(n_slots * 20, 2000)
        excl_set = {str(x).strip().upper() for x in (exclude_regions or ()) if str(x).strip()}
        if excl_set:
            placeholders = ",".join("?" for _ in excl_set)
            sql_q = f"""
                SELECT queue_id, expression, region, delay, universe, dataset_id,
                       neutralization, decay, truncation, ev_per_sec, pass_prob,
                       corr_risk_prob, estimated_sec, source, skeleton_hash, payload_json
                FROM ev_priority_queue
                WHERE status = 'PENDING'
                  AND (
                      UPPER(COALESCE(region, 'USA')) NOT IN ({placeholders})
                      OR (UPPER(COALESCE(region, 'USA')) = 'USA' AND COALESCE(delay, 1) = 0)
                  )
                ORDER BY ev_per_sec DESC
                LIMIT ?
            """
            cur = self._conn.execute(sql_q, (*sorted(excl_set), scan_limit))
            rows = cur.fetchall()
        else:
            cur = self._conn.execute(
                """
                SELECT queue_id, expression, region, delay, universe, dataset_id,
                       neutralization, decay, truncation, ev_per_sec, pass_prob,
                       corr_risk_prob, estimated_sec, source, skeleton_hash, payload_json
                FROM ev_priority_queue
                WHERE status = 'PENDING'
                ORDER BY ev_per_sec DESC
                LIMIT ?
                """,
                (scan_limit,),
            )
            rows = cur.fetchall()
        def _row_saved_settings(row_obj: sqlite3.Row) -> Dict[str, Any]:
            raw_pj = row_obj["payload_json"]
            if not raw_pj:
                return {}
            try:
                parsed = json.loads(raw_pj)
                if isinstance(parsed, dict) and isinstance(parsed.get("settings"), dict):
                    return dict(parsed["settings"])
            except (ValueError, TypeError):
                return {}
            return {}
        def _row_sim_mode(row_obj: sqlite3.Row, saved_sett: Dict[str, Any]) -> str:
            sm = str(saved_sett.get("simulationMode") or "").strip().upper()
            if sm == "FULL" or "FIX_OLD_SIM_REFRESH" in str(row_obj["source"] or "").upper():
                return "FULL"
            return "QUICK"
        picked: List[sqlite3.Row] = []
        picked_settings: Dict[str, Dict[str, Any]] = {}
        if homogeneous_region and rows:
            try:
                full_cap = max(1, min(6, int(os.getenv("BRAIN_FULL_SIM_SAFE_BATCH_SIZE", "6") or "6")))
            except (TypeError, ValueError):
                full_cap = 6
            try:
                heavy_cap = max(2, min(10, int(os.getenv("BRAIN_HEAVY_REGION_BATCH_SIZE", "6") or "6")))
            except (TypeError, ValueError):
                heavy_cap = 6
            try:
                glb_cap = max(2, min(heavy_cap, int(os.getenv("BRAIN_GLB_BATCH_SIZE", "4") or "4")))
            except (TypeError, ValueError):
                glb_cap = 4

            buckets: Dict[tuple[str, int, str, str], List[tuple[sqlite3.Row, Dict[str, Any]]]] = {}
            for row in rows:
                r_sett = _row_saved_settings(row)
                r_key = (
                    str(row["region"] or "USA").upper(),
                    int(row["delay"] if row["delay"] is not None else 1),
                    str(row["universe"] or "TOP3000").upper(),
                    _row_sim_mode(row, r_sett),
                )
                buckets.setdefault(r_key, []).append((row, r_sett))

            best_key = None
            best_score = -1.0
            best_cap = n_slots
            for b_key, b_items in buckets.items():
                b_reg, b_dly, _b_univ, b_mode = b_key
                eff_slots = n_slots
                if b_mode == "FULL":
                    eff_slots = min(eff_slots, full_cap)
                elif b_reg == "GLB":
                    eff_slots = min(eff_slots, glb_cap)
                elif b_reg in ("JPN", "ASI", "EUR", "IND", "GBR"):
                    eff_slots = min(eff_slots, heavy_cap)
                top_slice = b_items[:eff_slots]
                batch_ev = sum(max(0.01, float(item[0]["ev_per_sec"] or 0.01)) for item in top_slice)
                if b_reg == "USA" and b_dly == 0:
                    batch_ev *= 1.15
                if batch_ev > best_score:
                    best_score = batch_ev
                    best_key = b_key
                    best_cap = eff_slots

            if best_key is not None:
                for row, r_sett in buckets[best_key][:best_cap]:
                    picked.append(row)
                    picked_settings[str(row["queue_id"])] = r_sett
        else:
            reg_counts: Counter[tuple[str, int]] = Counter()
            for row in rows:
                if len(picked) >= n_slots:
                    break
                reg = str(row["region"] or "UNK").upper()
                dly = int(row["delay"] if row["delay"] is not None else 1)
                rd_key = (reg, dly)
                if reg_counts[rd_key] >= max_per_region:
                    continue
                picked.append(row)
                picked_settings[str(row["queue_id"])] = _row_saved_settings(row)
                reg_counts[rd_key] += 1
            if len(picked) < n_slots:
                picked_ids = {r["queue_id"] for r in picked}
                for row in rows:
                    if len(picked) >= n_slots:
                        break
                    if row["queue_id"] not in picked_ids:
                        picked.append(row)
                        picked_settings[str(row["queue_id"])] = _row_saved_settings(row)
                        picked_ids.add(row["queue_id"])
        now_iso = _utc_now_iso()
        if picked:
            self._conn.executemany(
                "UPDATE ev_priority_queue SET status = 'POPPED', popped_at_utc = ? WHERE queue_id = ?",
                [(now_iso, r["queue_id"]) for r in picked],
            )
            self._conn.commit()
        out: List[Dict[str, Any]] = []
        for r in picked:
            out.append({
                "queue_id": r["queue_id"],
                "expression": r["expression"],
                "region": r["region"],
                "delay": r["delay"],
                "universe": r["universe"],
                "dataset_id": r["dataset_id"],
                "neutralization": r["neutralization"],
                "decay": r["decay"],
                "truncation": r["truncation"],
                "ev_per_sec": round(float(r["ev_per_sec"]), 6),
                "pass_prob": round(float(r["pass_prob"] or 0.0), 6),
                "corr_risk_prob": round(float(r["corr_risk_prob"] or 0.0), 6),
                "estimated_sec": round(float(r["estimated_sec"] or 0.0), 2),
                "source": r["source"],
                "skeleton_hash": r["skeleton_hash"],
                "settings": picked_settings.get(str(r["queue_id"]), {}),
            })
        return out

    def existing_queue_ids(self, cooldown_hours: float | None = None) -> Set[str]:
        if cooldown_hours is not None and float(cooldown_hours) > 0.0:
            from datetime import timedelta as _td
            cutoff = (datetime.now(timezone.utc) - _td(hours=float(cooldown_hours))).isoformat().replace("+00:00", "Z")
            rows = self._conn.execute(
                "SELECT queue_id FROM ev_priority_queue WHERE status = 'PENDING' OR (status = 'POPPED' AND COALESCE(popped_at_utc, '') >= ?)",
                (cutoff,),
            ).fetchall()
        else:
            rows = self._conn.execute("SELECT queue_id FROM ev_priority_queue").fetchall()
        return {str(r[0]) for r in rows if r and r[0]}

    def requeue_ids(self, queue_ids: Sequence[str]) -> int:
        ids = [str(qid).strip() for qid in queue_ids if str(qid or "").strip()]
        if not ids:
            return 0
        placeholders = ",".join("?" for _ in ids)
        cur = self._conn.execute(
            f"UPDATE ev_priority_queue SET status = 'PENDING', popped_at_utc = NULL WHERE queue_id IN ({placeholders}) AND status = 'POPPED'",
            ids,
        )
        self._conn.commit()
        return int(cur.rowcount or 0)

    def record_negative(
        self,
        hyp_id: str,
        source: str,
        reason: str,
        expression: str = "",
        region: str = "",
        detail: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO negative_hypotheses (
                hyp_id, source, reason, expression, skeleton_hash, region, detail_json, recorded_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(hyp_id),
                str(source),
                str(reason),
                str(expression),
                skeleton_hash(expression) if expression else "",
                str(region).upper(),
                json.dumps(detail or {}, ensure_ascii=False),
                _utc_now_iso(),
            ),
        )
        self._conn.commit()

    def stats(self) -> Dict[str, Any]:
        status_rows = self._conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM ev_priority_queue GROUP BY status"
        ).fetchall()
        neg_cnt = self._conn.execute("SELECT COUNT(*) FROM negative_hypotheses").fetchone()[0]
        return {
            "queue_by_status": {r["status"]: int(r["cnt"]) for r in status_rows},
            "negative_hypotheses": int(neg_cnt),
        }

    def close(self) -> None:
        self._conn.close()
