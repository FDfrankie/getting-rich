"""
P246 Throughput, Pre-Screen & Daily Sim Budget Pacing Engine.

Provides three lightweight, zero-dependency runtime components:
1. FeedbackCircuitBreaker: Reads `data_persistence/failed_checks_feedback.json` (TTL cached)
   and automatically quarantines/penalizes (region, dataset_id) pairs that repeatedly die
   on official IS-Check / Prod-Correlation gates (e.g. LOW_SUB_UNIVERSE_SHARPE,
   LOW_ASI_JPN_SHARPE, LOW_2Y_SHARPE, LOW_DURATION, PROD_CORRELATION).
2. PreFlightAlphaScreener: Microsecond static screening before burning a BRAIN sim slot
   (rejects nested `ts_target_tvr_decay`, literal `nan`, scores Power Pool <=8 ops / <=3 fields).
3. DailySimBudgetPacer: Smoothly paces Stage-1 exploration to ~8,000 sims/24h rate (~333/hr),
   landing cleanly at the ~5,000 sims active-day ceiling after ~8-9h sleep/standby, while
   NEVER throttling high-conviction `AI_TUNED_RESCUE` or `STAGE2_FULL_PROMOTE` batches.
"""
from __future__ import annotations
import logging
_logger = logging.getLogger(__name__)

import json
import math
import os
import re
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from worldquant_brain.shared_constants import NON_FIELD_TOKENS

FATAL_CHECK_CODES: frozenset[str] = frozenset({
    "LOW_SUB_UNIVERSE_SHARPE",
    "LOW_ASI_JPN_SHARPE",
    "LOW_2Y_SHARPE",
    "LOW_DURATION",
    "LOW_ROBUST_UNIVERSE_SHARPE",
    "LOW_ROBUST_UNIVERSE_RETURNS",
    "IS_LADDER_SHARPE",
    "CONCENTRATED_WEIGHT",
})

_SYNTHETIC_DATASET_LABELS: frozenset[str] = frozenset({
    "ai_tuned_pool",
    "unknown",
    "manual",
    "rescue",
    "stage2",
    "corr_rescue",
    "post_mortem_repair",
    "post_mortem",
    "healer",
})
_SYNTHETIC_DATASET_PREFIXES: tuple[str, ...] = (
    "near_miss_rescue_",
    "stage2_",
    "ai_tuned_",
    "reserve_",
)
_P469_EXPR_DATASET_INFERENCE_BREAKER = True
_EXPR_DS_PREFIX_MAP: dict[str, str] = {
    "fnd": "fundamental",
    "anl": "analyst",
    "mdl": "model",
    "opt": "option",
    "rsk": "risk",
    "oth": "other",
    "mcr": "macro",
    "pv": "pv",
    "snt": "sentiment",
    "nws": "news",
    "ins": "insider",
}
_EXPR_DS_TOKEN_RE = re.compile(r"\b(fnd|anl|mdl|opt|rsk|oth|mcr|pv|snt|nws|ins)(\d+)_[a-z0-9_]+\b", re.I)
_FREE_EXPR_DS_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bprobability_label\d+_\d+quantile_", re.I), "dl_riskfree_returns"),
    (re.compile(r"\b(?:predicted|probability)_(?:first|second|third|fourth|fifth)_quantile_", re.I), "techindi_model"),
)


def _is_synthetic_dataset_label(ds: str) -> bool:
    ds_l = str(ds or "").strip().lower()
    if not ds_l or ds_l in _SYNTHETIC_DATASET_LABELS:
        return True
    return any(ds_l.startswith(pfx) for pfx in _SYNTHETIC_DATASET_PREFIXES)


def _infer_datasets_from_expression(expr: str) -> list[str]:
    expr_s = str(expr or "")
    found: list[str] = []
    seen: set[str] = set()
    for pfx, num in _EXPR_DS_TOKEN_RE.findall(expr_s):
        fam = _EXPR_DS_PREFIX_MAP.get(pfx.lower())
        if not fam:
            continue
        ds_id = f"{fam}{num}"
        if ds_id not in seen:
            seen.add(ds_id)
            found.append(ds_id)
    for pat, free_ds in _FREE_EXPR_DS_PATTERNS:
        if free_ds not in seen and pat.search(expr_s):
            seen.add(free_ds)
            found.append(free_ds)
    return found


def _canonical_dataset_id(dataset_id: str) -> str:
    ds_l = str(dataset_id or "").strip().lower()
    if "_x_" in ds_l:
        parts = sorted(p.strip() for p in ds_l.split("_x_") if p.strip())
        if len(parts) >= 2:
            return "_x_".join(parts)
    return ds_l

CORR_CONGESTION_CODES: frozenset[str] = frozenset({
    "PROD_CORRELATION",
    "SELF_CORRELATION",
    "CLUSTER_TEST",
})

_p374_marker = "P374_PRESCREEN_CORR_CONGESTION_BREAKER"
_P432_PRESCREEN_LADDER_AND_ZERO_WINDOW_GUARD = True
_P635_THROUGHPUT_AND_PRESCREEN_HARDENING = True
_P691_PRESCREEN_PAREN_WINDOW_AND_FEEDBACK_GUARD = True


def _safe_p635_float(val: Any, default: float, minimum: float) -> float:
    if val is None or isinstance(val, bool):
        return max(minimum, default)
    try:
        f = float(val)
    except (TypeError, ValueError):
        return max(minimum, default)
    if not math.isfinite(f):
        return max(minimum, default)
    return max(minimum, f)


def _safe_p635_int(val: Any, default: int, minimum: int) -> int:
    if val is None or isinstance(val, bool):
        return max(minimum, default)
    try:
        f = float(val)
    except (TypeError, ValueError):
        return max(minimum, default)
    if not math.isfinite(f):
        return max(minimum, default)
    return max(minimum, int(f))

INSTANT_BLOCK_CODES: frozenset[str] = frozenset({
    "LOW_ASI_JPN_SHARPE",
    "LOW_DURATION",
})

_OP_CALL_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(")
_IDENT_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\b")
_RESERVED_WORDS: frozenset[str] = NON_FIELD_TOKENS | frozenset({
    "days", "pct", "rate", "usestd", "longscale", "shortscale",
})


def _resolve_default_feedback_path() -> Path:
    env_p = (os.getenv("BRAIN_FAILED_CHECKS_FEEDBACK_PATH") or "").strip()
    if env_p:
        return Path(env_p)
    if os.getenv("PYTEST_CURRENT_TEST"):
        return Path("__pytest_isolated_no_feedback__.json")
    return Path(__file__).resolve().parent.parent / "data_persistence" / "failed_checks_feedback.json"


class FeedbackCircuitBreaker:
    """Live (region, dataset_id) circuit breaker backed by failed_checks_feedback.json."""

    def __init__(
        self,
        feedback_path: str | Path | None = None,
        *,
        ttl_seconds: float = 180.0,
        block_threshold: int = 3,
        instant_block_threshold: int = 2,
        corr_block_threshold: int = 5,
    ) -> None:
        self.feedback_path = Path(feedback_path) if feedback_path else _resolve_default_feedback_path()
        self.ttl_seconds = _safe_p635_float(ttl_seconds, 180.0, 10.0)
        self.block_threshold = _safe_p635_int(block_threshold, 3, 1)
        self.instant_block_threshold = _safe_p635_int(instant_block_threshold, 2, 1)
        self.corr_block_threshold = _safe_p635_int(corr_block_threshold, 5, 1)
        self._lock = threading.RLock()
        self._last_load_ts: float = 0.0
        self._last_mtime: float = -1.0
        self._ds_code_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        self._ds_corr_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        self._blocked_reasons: dict[tuple[str, str], str] = {}

    def refresh(self, *, force: bool = False) -> bool:
        with self._lock:
            now = time.monotonic()
            if not force and (now - self._last_load_ts) < self.ttl_seconds:
                return False
            self._last_load_ts = now
            if not self.feedback_path.exists():
                had_state = bool(self._ds_code_counts or self._ds_corr_counts or self._blocked_reasons)
                self._last_mtime = -1.0
                self._ds_code_counts = defaultdict(Counter)
                self._ds_corr_counts = defaultdict(Counter)
                self._blocked_reasons = {}
                return had_state
            try:
                mtime = self.feedback_path.stat().st_mtime
                if not force and mtime == self._last_mtime:
                    return False
                data = json.loads(self.feedback_path.read_text(encoding="utf-8-sig"))
            except Exception:
                return False

            self._last_mtime = mtime
            counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
            corr_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
            if isinstance(data, list):
                items = data
            elif isinstance(data, Mapping):
                items = data.get("recent_failures") or data.get("failures") or data.get("items") or []
            else:
                items = []
            if isinstance(items, list):
                for rec in items:
                    if not isinstance(rec, Mapping):
                        continue
                    settings_obj = rec.get("settings")
                    settings_reg = settings_obj.get("region") if isinstance(settings_obj, Mapping) else ""
                    reg = str(
                        rec.get("region")
                        or settings_reg
                        or ""
                    ).strip().upper()
                    ds = _canonical_dataset_id(str(rec.get("dataset_id") or ""))
                    if not reg:
                        continue
                    target_datasets = (
                        _infer_datasets_from_expression(str(rec.get("expression") or ""))
                        if _is_synthetic_dataset_label(ds)
                        else [ds]
                    )
                    if not target_datasets:
                        continue
                    codes_raw = (
                        rec.get("failed_codes")
                        or rec.get("failure_codes")
                        or rec.get("failed_checks")
                        or []
                    )
                    if isinstance(codes_raw, str):
                        codes_raw = [codes_raw]
                    elif not isinstance(codes_raw, (list, tuple, set, frozenset)):
                        codes_raw = []
                    raw_reason = str(rec.get("raw_reason") or "").upper()
                    matched_codes: set[str] = set()
                    matched_corr: set[str] = set()
                    for c in codes_raw:
                        cu = str(c or "").strip().upper()
                        if cu in FATAL_CHECK_CODES:
                            matched_codes.add(cu)
                        if cu in CORR_CONGESTION_CODES:
                            matched_corr.add(cu)
                    if not matched_codes and not matched_corr and raw_reason:
                        for fc in FATAL_CHECK_CODES:
                            if fc in raw_reason:
                                matched_codes.add(fc)
                        for cc in CORR_CONGESTION_CODES:
                            if cc in raw_reason:
                                matched_corr.add(cc)
                    for t_ds in target_datasets:
                        for mc in matched_codes:
                            counts[(reg, t_ds)][mc] += 1
                        for cc in matched_corr:
                            corr_counts[(reg, t_ds)][cc] += 1

            blocked: dict[tuple[str, str], str] = {}
            for key, ctr in counts.items():
                total_fatal = sum(ctr.values())
                instant_hits = sum(ctr[c] for c in INSTANT_BLOCK_CODES if c in ctr)
                if instant_hits >= self.instant_block_threshold:
                    top_code, top_n = ctr.most_common(1)[0]
                    blocked[key] = f"{top_code}x{top_n} (instant)"
                elif total_fatal >= self.block_threshold:
                    top_code, top_n = ctr.most_common(1)[0]
                    blocked[key] = f"{top_code}x{top_n} (total={total_fatal})"

            for key, c_ctr in corr_counts.items():
                if key in blocked:
                    continue
                total_corr = sum(c_ctr.values())
                if total_corr >= self.corr_block_threshold:
                    top_code, top_n = c_ctr.most_common(1)[0]
                    blocked[key] = f"{top_code}x{top_n} (corr_congestion={total_corr})"

            self._ds_code_counts = counts
            self._ds_corr_counts = corr_counts
            self._blocked_reasons = blocked
            return True

    def is_blocked(self, region: str, dataset_id: str) -> tuple[bool, str]:
        with self._lock:
            self.refresh()
            reg_u = str(region or "").strip().upper()
            ds_l = _canonical_dataset_id(dataset_id)
            if not reg_u or _is_synthetic_dataset_label(ds_l):
                return False, ""
            reason = self._blocked_reasons.get((reg_u, ds_l))
            if reason:
                return True, reason
            if "_x_" in ds_l:
                for part in ds_l.split("_x_"):
                    part_reason = self._blocked_reasons.get((reg_u, part.strip()))
                    if part_reason:
                        return True, f"parent:{part}:{part_reason}"
            return False, ""

    def penalty_multiplier(self, region: str, dataset_id: str) -> float:
        with self._lock:
            self.refresh()
            reg_u = str(region or "").strip().upper()
            ds_l = _canonical_dataset_id(dataset_id)
            if _is_synthetic_dataset_label(ds_l):
                return 1.0
            if (reg_u, ds_l) in self._blocked_reasons:
                return 0.05
            if "_x_" in ds_l:
                for part in ds_l.split("_x_"):
                    if (reg_u, part.strip()) in self._blocked_reasons:
                        return 0.05
            ctr = self._ds_code_counts.get((reg_u, ds_l))
            c_ctr = self._ds_corr_counts.get((reg_u, ds_l))
            total_fatal = sum(ctr.values()) if ctr else 0
            total_corr = sum(c_ctr.values()) if c_ctr else 0
            if total_fatal == 0 and total_corr == 0:
                return 1.0
            return max(0.25, 1.0 / (1.0 + 0.35 * total_fatal + 0.15 * total_corr))

    def blocked_summary(self) -> dict[str, str]:
        with self._lock:
            self.refresh()
            return {f"{r}:{d}": reason for (r, d), reason in sorted(self._blocked_reasons.items())}


class PreFlightAlphaScreener:
    """Fast static pre-screener to eliminate malformed, nested, or bloated expressions pre-sim."""

    @staticmethod
    def _strip_quoted(expr: str) -> str:
        return re.sub(r'"[^"]*"|\'[^\']*\'', " ", expr)

    @staticmethod
    def _parens_balanced(expr: str) -> bool:
        depth = 0
        quote: str | None = None
        for ch in expr:
            if quote is not None:
                if ch == quote:
                    quote = None
                continue
            if ch in ('"', "'"):
                quote = ch
                continue
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    return False
        return depth == 0 and quote is None

    @staticmethod
    def _has_nonpositive_ts_window(low_stripped: str) -> bool:
        for m in re.finditer(r"\bts_[a-z0-9_]+\s*\(", low_stripped):
            depth = 1
            idx = m.end()
            args: list[str] = []
            cur: list[str] = []
            while idx < len(low_stripped) and depth > 0:
                ch = low_stripped[idx]
                if ch == "(":
                    depth += 1
                    cur.append(ch)
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        args.append("".join(cur).strip())
                        break
                    cur.append(ch)
                elif ch == "," and depth == 1:
                    args.append("".join(cur).strip())
                    cur = []
                else:
                    cur.append(ch)
                idx += 1
            for arg in args[1:]:
                if "=" in arg:
                    continue
                if re.fullmatch(r"-?\d+(?:\.\d+)?", arg):
                    try:
                        if float(arg) <= 0.0:
                            return True
                    except ValueError:
                        pass
        return False

    @staticmethod
    def count_operators_and_fields(expr: str) -> tuple[int, int]:
        s = PreFlightAlphaScreener._strip_quoted(str(expr or "").strip())
        if not s:
            return 0, 0
        ops = _OP_CALL_RE.findall(s)
        op_set = {o.lower() for o in ops}
        all_idents = _IDENT_RE.findall(s)
        fields = {
            tok.lower()
            for tok in all_idents
            if tok.lower() not in op_set and tok.lower() not in _RESERVED_WORDS
        }
        return len(ops), len(fields)

    @classmethod
    def check_expression(cls, expr: str, *, require_power_pool: bool = False) -> tuple[bool, str, dict[str, Any]]:
        s = str(expr or "").strip()
        if not s:
            return False, "EMPTY_EXPR", {"ops": 0, "fields": 0, "power_pool_ready": False}
        low = s.lower()
        low_unquoted = cls._strip_quoted(low)
        if re.search(r"\bnan\b", low_unquoted):
            return False, "LITERAL_NAN_FORBIDDEN", {"ops": 0, "fields": 0, "power_pool_ready": False}
        if re.search(r"\binf\b", low_unquoted):
            return False, "LITERAL_INF_FORBIDDEN", {"ops": 0, "fields": 0, "power_pool_ready": False}
        if low_unquoted.count("ts_target_tvr_decay(") > 1:
            return False, "NESTED_TS_TARGET_TVR_DECAY", {"ops": 0, "fields": 0, "power_pool_ready": False}
        if not cls._parens_balanced(s):
            return False, "UNBALANCED_PARENS", {"ops": 0, "fields": 0, "power_pool_ready": False}
        if cls._has_nonpositive_ts_window(low_unquoted):
            return False, "ZERO_LOOKBACK_WINDOW", {"ops": 0, "fields": 0, "power_pool_ready": False}

        n_ops, n_fields = cls.count_operators_and_fields(s)
        if n_fields == 0:
            return False, "NO_DATA_FIELDS", {"ops": n_ops, "fields": 0, "power_pool_ready": False}
        pp_ready = (1 <= n_ops <= 8) and (1 <= n_fields <= 3)
        meta = {"ops": n_ops, "fields": n_fields, "power_pool_ready": pp_ready}
        if require_power_pool and not pp_ready:
            return False, f"EXCEEDS_POWER_POOL_BUDGET(ops={n_ops},fields={n_fields})", meta
        return True, "OK", meta

    @staticmethod
    def has_fatal_quick_check(failed_checks: Sequence[str] | None, *, track: str = "REGULAR") -> bool:
        if not failed_checks:
            return False
        trk = str(track or "REGULAR").strip().upper()
        if trk == "POWER_POOL_PURE":
            fatal_set = {
                "LOW_SUB_UNIVERSE_SHARPE",
                "LOW_ASI_JPN_SHARPE",
                "LOW_ROBUST_UNIVERSE_SHARPE",
                "LOW_ROBUST_UNIVERSE_RETURNS",
                "LOW_DURATION",
                "HIGH_TURNOVER",
                "LOW_TURNOVER",
            }
        else:
            fatal_set = {
                "LOW_SUB_UNIVERSE_SHARPE",
                "LOW_ASI_JPN_SHARPE",
                "LOW_2Y_SHARPE",
                "LOW_DURATION",
                "LOW_ROBUST_UNIVERSE_SHARPE",
                "LOW_ROBUST_UNIVERSE_RETURNS",
                "IS_LADDER_SHARPE",
                "CONCENTRATED_WEIGHT",
            }
        items = [failed_checks] if isinstance(failed_checks, str) else failed_checks
        for c in items:
            cu = str(c or "").strip().upper()
            if cu in fatal_set:
                return True
        return False


class DailySimBudgetPacer:
    """
    Paces blind Stage-1 exploration to hit ~8,000 sims/24h equivalent rate (~333 sims/hr),
    landing cleanly at ~5,000 sims/day across ~15 active hours (after ~9h sleep/standby),
    while NEVER throttling high-conviction rescues (`AI_TUNED_RESCUE`, `STAGE2_FULL_PROMOTE`).
    """

    @staticmethod
    def _safe_int_env(name: str, default: int, minimum: int) -> int:
        raw = (os.getenv(name) or "").strip()
        if not raw:
            return max(minimum, default)
        try:
            f = float(raw)
            if math.isfinite(f):
                return max(minimum, int(f))
        except (TypeError, ValueError, OverflowError):
            pass
        return max(minimum, default)

    @staticmethod
    def _safe_int_arg(val: Any, default: int, minimum: int) -> int:
        if val is None or isinstance(val, bool):
            return max(minimum, default)
        try:
            f = float(val)
            if math.isfinite(f):
                return max(minimum, int(f))
        except (TypeError, ValueError, OverflowError) as _exc_l380:
            _logger.debug("Suppressed %s at throughput_and_prescreen.py:380: %s", type(_exc_l380).__name__, _exc_l380)
        return max(minimum, default)

    def __init__(
        self,
        *,
        target_rate_24h: int | None = None,
        active_daily_cap: int | None = None,
        burst_allowance: int = 500,
    ) -> None:
        self.target_rate_24h = (
            self._safe_int_arg(target_rate_24h, 28800, 1000)
            if target_rate_24h is not None
            else self._safe_int_env("BRAIN_TARGET_DAILY_SIM_RATE_24H", 28800, 1000)
        )
        self.active_daily_cap = (
            self._safe_int_arg(active_daily_cap, 18000, 500)
            if active_daily_cap is not None
            else self._safe_int_env("BRAIN_ACTIVE_DAILY_SIM_CAP", 18000, 500)
        )
        self.burst_allowance = self._safe_int_arg(burst_allowance, 500, 50)
        self.target_sims_per_hour: float = self.target_rate_24h / 24.0
        self._est_date: str = ""
        self._session_start_mono: float = time.monotonic()
        self._session_base_sims: int = 0

    @staticmethod
    def _safe_mono(now_mono: float | None) -> float:
        if now_mono is not None and not isinstance(now_mono, bool):
            try:
                val = float(now_mono)
                if math.isfinite(val):
                    return val
            except (TypeError, ValueError) as _exc_l414:
                _logger.debug("Suppressed %s at throughput_and_prescreen.py:414: %s", type(_exc_l414).__name__, _exc_l414)
        return time.monotonic()

    @staticmethod
    def _safe_sims_count(val: Any) -> int:
        if val is None or isinstance(val, bool):
            return 0
        try:
            f = float(val)
            if math.isfinite(f):
                return max(0, int(f))
        except (TypeError, ValueError, OverflowError) as _exc_l426:
            _logger.debug("Suppressed %s at throughput_and_prescreen.py:426: %s", type(_exc_l426).__name__, _exc_l426)
        return 0

    def reset_for_day(self, est_date: str, current_daily_sims: int = 0, *, now_mono: float | None = None) -> None:
        self._est_date = str(est_date)
        self._session_start_mono = self._safe_mono(now_mono)
        self._session_base_sims = self._safe_sims_count(current_daily_sims)

    def evaluate(
        self,
        *,
        est_date: str,
        daily_sims_done: int,
        is_high_priority: bool = False,
        now_mono: float | None = None,
    ) -> dict[str, Any]:
        now_m = self._safe_mono(now_mono)
        done = self._safe_sims_count(daily_sims_done)
        if self._est_date != str(est_date):
            self.reset_for_day(est_date, done, now_mono=now_m)
        if is_high_priority:
            return {
                "allow_stage1": True,
                "sleep_sec": 0.0,
                "reason": "HIGH_PRIORITY_BYPASS",
                "daily_sims_done": done,
                "active_daily_cap": self.active_daily_cap,
            }

        if done >= self.active_daily_cap:
            return {
                "allow_stage1": False,
                "sleep_sec": 0.0,
                "reason": f"ACTIVE_DAILY_SIM_CAP_REACHED({done}/{self.active_daily_cap})",
                "daily_sims_done": done,
                "active_daily_cap": self.active_daily_cap,
            }

        elapsed_hr = max(0.05, (now_m - self._session_start_mono) / 3600.0)
        session_sims = max(0, done - self._session_base_sims)
        allowed_so_far = (elapsed_hr * self.target_sims_per_hour) + self.burst_allowance
        if session_sims > allowed_so_far:
            overshoot = session_sims - allowed_so_far
            pace_sleep = min(12.0, max(1.0, (overshoot / max(1.0, self.target_sims_per_hour)) * 360.0))
            return {
                "allow_stage1": True,
                "sleep_sec": round(pace_sleep, 2),
                "reason": f"PACE_SMOOTHING(session={session_sims},target_hr={self.target_sims_per_hour:.1f})",
                "daily_sims_done": done,
                "active_daily_cap": self.active_daily_cap,
            }

        return {
            "allow_stage1": True,
            "sleep_sec": 0.0,
            "reason": "ON_PACE",
            "daily_sims_done": done,
            "active_daily_cap": self.active_daily_cap,
        }


_GLOBAL_CIRCUIT_BREAKER_LOCK = threading.RLock()
_GLOBAL_CIRCUIT_BREAKER: FeedbackCircuitBreaker | None = None


def get_feedback_circuit_breaker(feedback_path: str | Path | None = None) -> FeedbackCircuitBreaker:
    global _GLOBAL_CIRCUIT_BREAKER
    if feedback_path is not None:
        return FeedbackCircuitBreaker(feedback_path)
    with _GLOBAL_CIRCUIT_BREAKER_LOCK:
        if _GLOBAL_CIRCUIT_BREAKER is None:
            _GLOBAL_CIRCUIT_BREAKER = FeedbackCircuitBreaker()
        return _GLOBAL_CIRCUIT_BREAKER
