"""Static Pre-Sim 7-Gate Guard for WorldQuant BRAIN candidate screening."""
from __future__ import annotations

from collections import Counter
import json
import logging
import math
import os
from pathlib import Path
import re
import threading
from typing import Any, Mapping

_logger = logging.getLogger(__name__)

_OP_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_TOKEN_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b(?!\s*\()")
_TS_DELTA_SHORT_RE = re.compile(r"\bts_delta\s*\([^()]+,\s*([123])\s*\)", re.IGNORECASE)
_WINDOW_ARG_RE = re.compile(
    r"\b(?:ts_delta|ts_mean|ts_std_dev|ts_sum|ts_zscore|ts_rank|ts_decay_linear|ts_delay|ts_av_diff|ts_scale|ts_skewness|ts_arg_max|ts_arg_min|ts_corr|ts_covariance|ts_regression)\s*\([^;()]+,\s*(\d+)\s*(?:,|\))",
    re.IGNORECASE,
)
_GBR_WINDOW_ARG_RE = re.compile(
    r"\b(?:ts_delta|ts_mean|ts_std_dev|ts_sum|ts_zscore|ts_rank|ts_decay_linear|ts_av_diff|ts_scale|ts_skewness|ts_arg_max|ts_arg_min|ts_corr|ts_covariance|ts_regression)\s*\([^;()]+,\s*(\d+)\s*(?:,|\))",
    re.IGNORECASE,
)
_TS_WINDOW_OPS: tuple[str, ...] = (
    "ts_delta",
    "ts_mean",
    "ts_std_dev",
    "ts_sum",
    "ts_zscore",
    "ts_rank",
    "ts_decay_linear",
    "ts_delay",
    "ts_av_diff",
    "ts_scale",
    "ts_skewness",
    "ts_arg_max",
    "ts_arg_min",
    "ts_corr",
    "ts_covariance",
    "ts_regression",
)
_TS_TWO_ARG_WINDOW_OPS: frozenset[str] = frozenset({
    "ts_corr",
    "ts_covariance",
    "ts_regression",
})

_NORM_OPS: frozenset[str] = frozenset({
    "rank",
    "group_rank",
    "zscore",
    "group_zscore",
    "winsorize",
    "group_neutralize",
    "group_scale",
    "group_normalize",
    "quantile",
    "scale",
    "normalize",
})
_ORTHO_OPS: frozenset[str] = frozenset({
    "vector_neut",
    "regression_neut",
})
_SMOOTH_OPS: frozenset[str] = frozenset({
    "ts_decay_linear",
    "hump",
    "ts_target_tvr_decay",
    "ts_target_tvr_hump",
    "ts_decay_exp_window",
})
_BASE_PV_FIELDS: frozenset[str] = frozenset({
    "open",
    "high",
    "low",
    "close",
    "vwap",
    "volume",
    "returns",
    "adv20",
    "cap",
    "sharesout",
})
_NON_FIELD_LOWER: frozenset[str] = frozenset({
    "open",
    "high",
    "low",
    "close",
    "vwap",
    "volume",
    "returns",
    "adv20",
    "cap",
    "sharesout",
    "industry",
    "subindustry",
    "sector",
    "market",
    "country",
    "exchange",
    "std",
    "driver",
    "gaussian",
    "uniform",
    "cauchy",
    "true",
    "false",
    "nan",
    "hump",
    "target_tvr",
    "lambda_min",
    "lambda_max",
    "lag",
    "rettype",
    "filter",
    "scale",
    "range",
    "buckets",
    "sigma",
    "k",
    "dense",
    "ignore",
    "reverse",
    "strict",
    "weighted",
    "equal",
    "linear",
})

_DEFAULT_VAULT_PATH = Path(__file__).resolve().parents[1] / "data_persistence" / "qualified_alpha_formulas_vault.json"
_DEFAULT_FEEDBACK_PATH = Path(__file__).resolve().parents[1] / "data_persistence" / "failed_checks_feedback.json"


def extract_core_fields(expression: str) -> frozenset[str]:
    s = str(expression or "")
    try:
        from worldquant_brain.expr_kernel import extract_data_fields as _ek_fields, try_parse_ast as _ek_try_parse
        parsed, _ = _ek_try_parse(s)
        if parsed is not None:
            ek_norm = [str(t).strip().lower() for t in _ek_fields(s)]
            ek_f = [t for t in ek_norm if t not in _NON_FIELD_LOWER and not t.isdigit() and len(t) >= 3]
            if ek_f:
                return frozenset(ek_f)
            ek_pv = [t for t in ek_norm if t in _BASE_PV_FIELDS]
            if ek_pv:
                return frozenset(ek_pv)
    except Exception as _ek_exc:
        _logger.debug("extract_core_fields expr_kernel fallback: %s", _ek_exc)
    low = s.lower()
    raw_toks = _TOKEN_RE.findall(low)
    core = {t for t in raw_toks if t not in _NON_FIELD_LOWER and not t.isdigit() and len(t) >= 3}
    if not core:
        core = {t for t in raw_toks if t in _BASE_PV_FIELDS}
    return frozenset(core)


def _safe_int(value: Any, default: int, *, minimum: int | None = None) -> int:
    if value is None or isinstance(value, bool):
        out = default
    else:
        try:
            num = float(value)
            out = int(num) if math.isfinite(num) else default
        except (TypeError, ValueError, OverflowError):
            out = default
    if minimum is not None:
        out = max(minimum, out)
    return out


def _extract_delay(settings: Mapping[str, Any] | None, fallback: Mapping[str, Any] | None = None) -> int:
    raw = settings.get("delay") if isinstance(settings, Mapping) else None
    if (raw is None or isinstance(raw, bool)) and isinstance(fallback, Mapping):
        raw = fallback.get("delay")
    return _safe_int(raw, 1, minimum=0)


def _extract_decay(settings: Mapping[str, Any] | None) -> int:
    raw = settings.get("decay") if isinstance(settings, Mapping) else None
    return _safe_int(raw, 0, minimum=0)


def _extract_truncation(settings: Mapping[str, Any] | None) -> float:
    if not isinstance(settings, Mapping):
        return 0.05
    raw = settings.get("truncation")
    if raw is None or isinstance(raw, bool):
        return 0.05
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError):
        return 0.05
    if not math.isfinite(val) or val < 0.0:
        return 0.05
    return val


class PreSimSevenGateGuard:
    def __init__(
        self,
        *,
        vault_path: str | Path | None = _DEFAULT_VAULT_PATH,
        feedback_path: str | Path | None = _DEFAULT_FEEDBACK_PATH,
        prod_corr_crowd_min_count: int = 2,
    ) -> None:
        self.vault_path = Path(vault_path) if vault_path is not None else None
        self.feedback_path = Path(feedback_path) if feedback_path is not None else None
        self.prod_corr_crowd_min_count = _safe_int(prod_corr_crowd_min_count, 2, minimum=1)
        self._lock = threading.RLock()
        self._vault_sig: tuple[int, int] = (-1, -1)
        self._feedback_sig: tuple[int, int] = (-1, -1)
        self._vault_self_fields: dict[tuple[str, int], set[str]] = {}
        self._feedback_self_fields: dict[tuple[str, int], set[str]] = {}
        self._feedback_prod_counts: dict[tuple[str, int], Counter[str]] = {}
        self.self_corr_fields: dict[tuple[str, int], set[str]] = {}
        self.prod_corr_crowded_fields: dict[tuple[str, int], set[str]] = {}
        self.prod_corr_heavy_fields: dict[tuple[str, int], set[str]] = {}
        self._reload_if_needed()

    def _file_sig(self, p: Path | None) -> tuple[int, int]:
        if p is None:
            return (0, 0)
        try:
            st = p.stat()
            return (int(st.st_mtime_ns), int(st.st_size))
        except OSError:
            return (0, 0)

    def _reload_if_needed(self) -> None:
        with self._lock:
            v_sig = self._file_sig(self.vault_path)
            fb_sig = self._file_sig(self.feedback_path)
            if v_sig == self._vault_sig and fb_sig == self._feedback_sig:
                return

            changed = False
            if v_sig != self._vault_sig:
                if self.vault_path is None or v_sig == (0, 0):
                    self._vault_self_fields = {}
                    self._vault_sig = v_sig
                    changed = True
                else:
                    try:
                        v_raw = json.loads(self.vault_path.read_text(encoding="utf-8-sig"))
                        if not isinstance(v_raw, dict):
                            raise ValueError("vault_root_not_dict")
                        parsed_vault: dict[tuple[str, int], set[str]] = {}
                        sub_rows = v_raw.get("submitted")
                        if isinstance(sub_rows, list):
                            for item in sub_rows:
                                if not isinstance(item, Mapping):
                                    continue
                                expr = str(item.get("expression") or "").strip()
                                sett = item.get("settings") if isinstance(item.get("settings"), Mapping) else {}
                                reg = str(sett.get("region") or item.get("region") or "USA").strip().upper() or "USA"
                                dly = _extract_delay(sett, fallback=item)
                                core = extract_core_fields(expr)
                                if core:
                                    parsed_vault.setdefault((reg, dly), set()).update(core)
                        self._vault_self_fields = parsed_vault
                        self._vault_sig = v_sig
                        changed = True
                    except Exception as exc:
                        _logger.debug("PreSimSevenGateGuard vault load skipped: %s", exc)

            if fb_sig != self._feedback_sig:
                if self.feedback_path is None or fb_sig == (0, 0):
                    self._feedback_self_fields = {}
                    self._feedback_prod_counts = {}
                    self._feedback_sig = fb_sig
                    changed = True
                else:
                    try:
                        fb_raw = json.loads(self.feedback_path.read_text(encoding="utf-8-sig"))
                        if not isinstance(fb_raw, dict):
                            raise ValueError("feedback_root_not_dict")
                        parsed_fb_self: dict[tuple[str, int], set[str]] = {}
                        parsed_prod_counts: dict[tuple[str, int], Counter[str]] = {}
                        rec_rows = fb_raw.get("recent_failures")
                        if isinstance(rec_rows, list):
                            for item in rec_rows:
                                if not isinstance(item, Mapping):
                                    continue
                                expr = str(item.get("expression") or "").strip()
                                sett = item.get("settings") if isinstance(item.get("settings"), Mapping) else {}
                                reg = str(item.get("region") or sett.get("region") or "USA").strip().upper() or "USA"
                                dly = _extract_delay(sett, fallback=item)
                                codes_raw = item.get("failed_codes") or item.get("failure_codes") or []
                                if isinstance(codes_raw, str):
                                    codes_iter = [codes_raw]
                                elif isinstance(codes_raw, (list, tuple, set, frozenset)):
                                    codes_iter = list(codes_raw)
                                else:
                                    codes_iter = []
                                codes = {str(c or "").strip().upper() for c in codes_iter if str(c or "").strip()}
                                raw_rsn = str(item.get("raw_reason") or "").upper()
                                core = extract_core_fields(expr)
                                non_base_core = frozenset(core - _BASE_PV_FIELDS)
                                if not non_base_core:
                                    continue
                                if "SELF_CORRELATION" in codes or "SELF_CORR" in raw_rsn:
                                    parsed_fb_self.setdefault((reg, dly), set()).update(non_base_core)
                                if "PROD_CORRELATION" in codes or "PROD_CORR" in raw_rsn or "CLUSTER_TEST" in codes or "CLUSTER_TEST=FAIL" in raw_rsn:
                                    cnt = parsed_prod_counts.setdefault((reg, dly), Counter())
                                    for fld in non_base_core:
                                        cnt[fld] += 1
                        self._feedback_self_fields = parsed_fb_self
                        self._feedback_prod_counts = parsed_prod_counts
                        self._feedback_sig = fb_sig
                        changed = True
                    except Exception as exc:
                        _logger.debug("PreSimSevenGateGuard feedback load skipped: %s", exc)

            if not changed:
                return

            merged_self: dict[tuple[str, int], set[str]] = {}
            for rk, flds in self._vault_self_fields.items():
                merged_self.setdefault(rk, set()).update(flds)
            for rk, flds in self._feedback_self_fields.items():
                merged_self.setdefault(rk, set()).update(flds)

            self.self_corr_fields = merged_self
            self.prod_corr_crowded_fields = {
                rk: {fld for fld, c in cnt.items() if c >= self.prod_corr_crowd_min_count}
                for rk, cnt in self._feedback_prod_counts.items()
            }
            self.prod_corr_heavy_fields = {
                rk: {fld for fld, c in cnt.items() if c >= 5}
                for rk, cnt in self._feedback_prod_counts.items()
            }

    def evaluate(self, expression: str, settings: Mapping[str, Any] | None = None) -> dict[str, Any]:
        self._reload_if_needed()
        expr = str(expression or "").strip()
        sett = settings if isinstance(settings, Mapping) else {}
        reg = str(sett.get("region") or "USA").strip().upper() or "USA"
        dly = _extract_delay(sett)
        decay = _extract_decay(sett)
        trunc = _extract_truncation(sett)
        ops = {o.lower() for o in _OP_CALL_RE.findall(expr)}
        core = extract_core_fields(expr)

        try:
            from worldquant_brain.corr_immune import has_outer_orthogonalization_ast
            has_outer_ortho = bool(has_outer_orthogonalization_ast(expr))
        except Exception as _ho_exc:
            _logger.warning("has_outer_orthogonalization_ast unavailable: %s", _ho_exc)
            has_outer_ortho = False
        penalty = 0
        occ = self.self_corr_fields.get((reg, dly))
        if core and occ:
            hit_self = sorted(core & occ)
            if hit_self:
                if not has_outer_ortho:
                    return {
                        "passed": False,
                        "blocked_gate": "SELF_CORRELATION",
                        "reason": f"PRE_SIM_SELF_CORR_OVERLAP({reg}_D{dly}:{','.join(hit_self[:3])})",
                        "penalty": 0,
                    }
                penalty -= 3
        heavy = self.prod_corr_heavy_fields.get((reg, dly))
        if core and heavy:
            hit_heavy = sorted(core & heavy)
            if hit_heavy:
                if not has_outer_ortho:
                    return {
                        "passed": False,
                        "blocked_gate": "PROD_CORRELATION_HEAVY",
                        "reason": f"PRE_SIM_PROD_CORR_HEAVY({reg}_D{dly}:{','.join(hit_heavy[:3])})",
                        "penalty": 0,
                    }
                penalty -= 4
        crowded = self.prod_corr_crowded_fields.get((reg, dly))
        if core and crowded:
            hit_prod = sorted(core & crowded)
            if hit_prod:
                if not has_outer_ortho:
                    return {
                        "passed": False,
                        "blocked_gate": "PROD_CORRELATION",
                        "reason": f"PRE_SIM_PROD_CORR_CROWDED({reg}_D{dly}:{','.join(hit_prod[:3])})",
                        "penalty": 0,
                    }
                penalty -= 2

        if not (ops & _NORM_OPS):
            return {
                "passed": False,
                "blocked_gate": "CONCENTRATED_WEIGHT_NAKED",
                "reason": "PRE_SIM_NAKED_FIELD",
                "penalty": 0,
            }

        if trunc > 0.08 + 1e-9:
            return {
                "passed": False,
                "blocked_gate": "CONCENTRATED_WEIGHT_TRUNC",
                "reason": f"PRE_SIM_TRUNCATION_TOO_HIGH({trunc:.4f}>0.08)",
                "penalty": 0,
            }

        try:
            from worldquant_brain.fastexpr_linter import _extract_func_calls, _split_top_args
        except ImportError as _fl_imp_exc:
            _logger.debug("fastexpr_linter helpers unavailable: %s", _fl_imp_exc)
            _extract_func_calls = lambda _e, _op: []
            _split_top_args = lambda _s: []

        _has_short_delta = bool(_TS_DELTA_SHORT_RE.search(expr))
        if not _has_short_delta:
            for _td_call in _extract_func_calls(expr, "ts_delta"):
                _td_args = _split_top_args(_td_call)
                _td_arg1 = _td_args[1].strip() if len(_td_args) >= 2 else ""
                if _td_arg1.isdigit() and int(_td_arg1) in (1, 2, 3):
                    _has_short_delta = True
                    break
        if dly == 1 and decay == 0 and _has_short_delta and not (ops & _SMOOTH_OPS):
            return {
                "passed": False,
                "blocked_gate": "HIGH_TURNOVER_D1_DIFF",
                "reason": "PRE_SIM_HIGH_TVR_D1_SHORT_DIFF",
                "penalty": 0,
            }

        windows = [int(w) for w in _WINDOW_ARG_RE.findall(expr) if int(w) > 0]
        gbr_windows: list[int] = []
        for _w_op in _TS_WINDOW_OPS:
            _w_idx = 2 if _w_op in _TS_TWO_ARG_WINDOW_OPS else 1
            for _w_call in _extract_func_calls(expr, _w_op):
                _w_args = _split_top_args(_w_call)
                _w_tok = _w_args[_w_idx].strip() if len(_w_args) > _w_idx else ""
                if _w_tok.isdigit():
                    _wv = int(_w_tok)
                    if _wv > 0:
                        if _wv not in windows:
                            windows.append(_wv)
                        if _w_op != "ts_delay":
                            gbr_windows.append(_wv)
        if reg == "GBR" and windows:
            if not gbr_windows:
                gbr_windows = [int(w) for w in _GBR_WINDOW_ARG_RE.findall(expr) if int(w) > 0]
            if gbr_windows and max(gbr_windows) < 63:
                return {
                    "passed": False,
                    "blocked_gate": "GBR_SHORT_WINDOW",
                    "reason": f"PRE_SIM_GBR_SHORT_WINDOW(max={max(gbr_windows)}<63)",
                    "penalty": 0,
                }

        if dly == 1 and windows and max(windows) <= 3 and not (ops & _SMOOTH_OPS):
            return {
                "passed": False,
                "blocked_gate": "ULTRA_SHORT_WINDOW",
                "reason": f"PRE_SIM_ULTRA_SHORT_WINDOW(max={max(windows)}<=3)",
                "penalty": 0,
            }

        return {
            "passed": True,
            "blocked_gate": "",
            "reason": "OK",
            "penalty": penalty,
        }


_SHARED_GUARD: PreSimSevenGateGuard | None = None
_SHARED_GUARD_LOCK = threading.RLock()


def get_default_pre_sim_guard() -> PreSimSevenGateGuard:
    global _SHARED_GUARD
    if os.getenv("PYTEST_CURRENT_TEST"):
        return PreSimSevenGateGuard(vault_path=None, feedback_path=None)
    with _SHARED_GUARD_LOCK:
        if _SHARED_GUARD is None:
            _SHARED_GUARD = PreSimSevenGateGuard()
        return _SHARED_GUARD
