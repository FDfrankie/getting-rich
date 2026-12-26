"""Shared WorldQuant BRAIN operator, region neutralization, and candidate-gate SSOT constants/helpers."""
from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Mapping

GOLD_UNLOCKED_OPERATORS: frozenset[str] = frozenset({
    "abs", "add", "and", "bucket", "days_from_last_change", "densify", "divide",
    "equal", "greater", "greater_equal", "group_backfill", "group_mean",
    "group_neutralize", "group_rank", "group_scale", "group_zscore", "hump",
    "if_else", "inverse", "is_nan", "kth_element", "last_diff_value", "less",
    "less_equal", "log", "max", "min", "multiply", "normalize", "not",
    "not_equal", "or", "power", "quantile", "rank", "reverse", "scale", "sign",
    "signed_power", "sqrt", "subtract", "trade_when", "ts_arg_max",
    "ts_arg_min", "ts_av_diff", "ts_backfill", "ts_corr", "ts_count_nans",
    "ts_covariance", "ts_decay_linear", "ts_delay", "ts_delta", "ts_mean",
    "ts_product", "ts_quantile", "ts_rank", "ts_regression", "ts_scale",
    "ts_std_dev", "ts_step", "ts_sum", "ts_zscore", "vec_avg", "vec_sum",
    "winsorize", "zscore", "sigmoid", "tanh", "ts_entropy", "ts_min_diff",
    "ts_min_max_cps", "ts_min_max_diff", "ts_skewness", "ts_target_tvr_decay",
    "regression_proj", "vector_neut", "vector_proj", "vec_count", "vec_max",
    "vec_min", "vec_range", "vec_stddev", "group_cartesian_product",
    "group_extra", "inst_pnl",
})

TEMPLATE_ALLOWED_EXTRA_OPERATORS: frozenset[str] = frozenset({
    "tail",
    "pasteurize",
    "group_count",
    "group_max",
    "group_median",
    "group_min",
    "group_std_dev",
})

EXPERT_UNLOCKED_EXTRA_OPERATORS: frozenset[str] = frozenset({
    "regression_neut",
})

POWER_POOL_COUNTED_OP_IGNORE: frozenset[str] = frozenset({
    "ts_backfill",
    "group_backfill",
    "vec_avg",
    "vec_sum",
    "vec_max",
    "vec_min",
    "vec_stddev",
    "vec_count",
})

NON_FIELD_TOKENS: frozenset[str] = frozenset({
    "true", "false", "nan", "inf", "subindustry", "industry", "sector", "market",
    "country", "exchange", "currency", "std", "driver", "hump", "constant",
    "filter", "scale", "range", "buckets", "skip", "dense", "gaussian", "uniform",
    "cauchy", "limit", "mode", "power", "sigma", "threshold", "lower", "upper",
    "newval", "lag", "rettype", "lambda_min", "lambda_max", "target_tvr",
})

UNIVERSAL_PV_FIELDS: frozenset[str] = frozenset({
    "close", "open", "high", "low", "volume", "vwap", "returns", "adv20", "cap", "sharesout",
})

SURVEY_REGION_NEUTRALIZATIONS: dict[str, tuple[str, ...]] = {
    "GLB": ("FAST", "CROWDING", "COUNTRY"),
    "ASI": ("CROWDING", "REVERSION_AND_MOMENTUM", "SUBINDUSTRY"),
    "USA": ("CROWDING", "SLOW_AND_FAST", "SUBINDUSTRY"),
    "EUR": ("COUNTRY", "CROWDING", "SLOW_AND_FAST"),
    "GBR": ("SUBINDUSTRY", "CROWDING", "SLOW_AND_FAST"),
    "DEU": ("CROWDING", "SLOW_AND_FAST", "SUBINDUSTRY"),
    "JPN": ("CROWDING", "REVERSION_AND_MOMENTUM", "SUBINDUSTRY"),
    "IND": ("CROWDING", "SUBINDUSTRY", "INDUSTRY"),
    "AMR": ("CROWDING", "SUBINDUSTRY", "INDUSTRY"),
    "CHN": ("SUBINDUSTRY", "INDUSTRY", "SECTOR"),
    "KOR": ("SUBINDUSTRY", "INDUSTRY", "CROWDING"),
    "TWN": ("SUBINDUSTRY", "INDUSTRY", "CROWDING"),
    "HKG": ("SUBINDUSTRY", "INDUSTRY", "CROWDING"),
}

APAC_MAX_TRADE_REGIONS: frozenset[str] = frozenset({"ASI", "JPN", "CHN", "HKG", "KOR", "TWN"})
NO_SIGN_FLIP_REGIONS: frozenset[str] = frozenset({"TWN", "KOR"})
LOW_TO_DECAY_REGIONS: frozenset[str] = frozenset({"TWN", "ASI", "JPN"})

REGION_CONFIGS: dict[str, dict[str, Any]] = {
    "KOR": {"universe": "TOP600", "maxTrade": "ON", "max_to": 0.55, "neuts": ("SUBINDUSTRY", "INDUSTRY", "SECTOR", "MARKET"), "no_sign_flip": True},
    "TWN": {"universe": "TOP500", "maxTrade": "ON", "max_to": 0.55, "neuts": ("SUBINDUSTRY", "INDUSTRY", "SECTOR", "MARKET"), "no_sign_flip": True},
    "HKG": {"universe": "TOP800", "maxTrade": "ON", "max_to": 0.55, "neuts": ("SUBINDUSTRY", "INDUSTRY", "SECTOR", "MARKET"), "no_sign_flip": False},
    "CHN": {"universe": "TOP2000U", "maxTrade": "ON", "max_to": 0.50, "neuts": ("SECTOR", "INDUSTRY", "SUBINDUSTRY", "MARKET"), "no_sign_flip": True},
    "ASI": {"universe": "MINVOL1M", "maxTrade": "ON", "max_to": 0.55, "neuts": ("CROWDING", "REVERSION_AND_MOMENTUM", "STATISTICAL", "COUNTRY", "SUBINDUSTRY", "INDUSTRY", "SECTOR"), "no_sign_flip": False},
    "EUR": {"universe": "TOP2500", "maxTrade": "OFF", "max_to": 0.55, "neuts": ("CROWDING", "SLOW_AND_FAST", "REVERSION_AND_MOMENTUM", "STATISTICAL", "COUNTRY", "SUBINDUSTRY", "INDUSTRY", "SECTOR"), "no_sign_flip": False},
    "JPN": {"universe": "TOP1600", "maxTrade": "ON", "max_to": 0.55, "neuts": ("SUBINDUSTRY", "INDUSTRY", "CROWDING", "STATISTICAL", "REVERSION_AND_MOMENTUM", "SECTOR", "MARKET"), "no_sign_flip": False},
    "IND": {"universe": "TOP500", "maxTrade": "OFF", "max_to": 0.40, "neuts": ("SUBINDUSTRY", "INDUSTRY", "CROWDING", "REVERSION_AND_MOMENTUM", "STATISTICAL", "SLOW_AND_FAST", "SECTOR", "MARKET"), "no_sign_flip": False},
    "GBR": {"universe": "TOP700", "maxTrade": "OFF", "max_to": 0.55, "neuts": ("SUBINDUSTRY", "INDUSTRY", "CROWDING", "SLOW_AND_FAST", "REVERSION_AND_MOMENTUM", "STATISTICAL", "FAST", "SECTOR", "MARKET"), "no_sign_flip": False},
    "DEU": {"universe": "TOP500", "maxTrade": "OFF", "max_to": 0.55, "neuts": ("SUBINDUSTRY", "INDUSTRY", "CROWDING", "SLOW_AND_FAST", "REVERSION_AND_MOMENTUM", "STATISTICAL", "SECTOR", "MARKET"), "no_sign_flip": False},
    "GLB": {"universe": "TOP3000", "maxTrade": "OFF", "max_to": 0.55, "neuts": ("FAST", "CROWDING", "SLOW_AND_FAST", "REVERSION_AND_MOMENTUM", "STATISTICAL", "COUNTRY", "SUBINDUSTRY", "INDUSTRY", "SECTOR"), "no_sign_flip": False},
    "USA": {"universe": "TOP3000", "maxTrade": "OFF", "max_to": 0.55, "neuts": ("CROWDING", "SLOW_AND_FAST", "REVERSION_AND_MOMENTUM", "FAST", "STATISTICAL", "SUBINDUSTRY", "INDUSTRY", "SECTOR", "SLOW"), "no_sign_flip": False},
    "AMR": {"universe": "TOP600", "maxTrade": "OFF", "max_to": 0.55, "neuts": ("COUNTRY", "CROWDING", "STATISTICAL", "SUBINDUSTRY", "INDUSTRY", "SECTOR"), "no_sign_flip": False},
}

UNLOCKED_CONSULTANT_REGIONS: tuple[str, ...] = (
    "EUR", "GBR", "GLB", "IND", "USA", "DEU", "ASI", "JPN", "CHN", "AMR",
)

VECTOR_PREFIX_RE = re.compile(r"^vec:\s*(.+)$", re.IGNORECASE)
FUNC_CALL_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(")
IDENT_TOKEN_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\b")


_CAPABILITIES_CACHE: dict[str, Any] = {"ts": 0.0, "mtime": -1.0, "ops": None, "has_file": False}


def _load_live_unlocked_operators(root: Path | None = None) -> frozenset[str] | None:
    now = time.monotonic()
    if root is None and (now - float(_CAPABILITIES_CACHE.get("ts") or 0.0)) < 60.0:
        if _CAPABILITIES_CACHE.get("has_file"):
            return _CAPABILITIES_CACHE.get("ops")
        if float(_CAPABILITIES_CACHE.get("ts") or 0.0) > 0.0:
            return None
    base = Path(root) if root else Path(__file__).resolve().parents[1]
    cap_path = base / "data_persistence" / "consultant_platform_capabilities.json"
    if not cap_path.is_file():
        if root is None:
            _CAPABILITIES_CACHE.update({"ts": now, "has_file": False, "ops": None})
        return None
    try:
        mt = float(cap_path.stat().st_mtime)
        if _CAPABILITIES_CACHE.get("mtime") == mt and _CAPABILITIES_CACHE.get("ops") is not None:
            if root is None:
                _CAPABILITIES_CACHE["ts"] = now
                _CAPABILITIES_CACHE["has_file"] = True
            return _CAPABILITIES_CACHE["ops"]
        raw = json.loads(cap_path.read_text(encoding="utf-8", errors="ignore"))
        ops_raw = raw.get("unlocked_operators") or ()
        parsed: set[str] = set()
        for item in ops_raw:
            if isinstance(item, str) and item.strip():
                parsed.add(item.strip().lower())
            elif isinstance(item, Mapping) and str(item.get("name") or "").strip():
                parsed.add(str(item["name"]).strip().lower())
        res = frozenset(parsed) if parsed else None
        if root is None:
            _CAPABILITIES_CACHE.update({"ts": now, "mtime": mt, "ops": res, "has_file": True})
        return res
    except Exception:
        return None


def is_expert_unlocked() -> bool:
    return os.getenv("BRAIN_UNLOCK_EXPERT", "false").strip().lower() in ("1", "true", "yes")


def is_tail_unlocked() -> bool:
    raw = os.getenv("BRAIN_UNLOCK_TAIL", "").strip().lower()
    if raw in ("1", "true", "yes"):
        return True
    if raw in ("0", "false", "no"):
        return False
    if is_expert_unlocked():
        return True
    live_ops = _load_live_unlocked_operators()
    if live_ops is not None:
        return "tail" in live_ops
    return False


def is_pasteurize_unlocked() -> bool:
    raw = os.getenv("BRAIN_UNLOCK_PASTEURIZE", "").strip().lower()
    if raw in ("1", "true", "yes"):
        return True
    if raw in ("0", "false", "no"):
        return False
    if is_expert_unlocked():
        return True
    live_ops = _load_live_unlocked_operators()
    if live_ops is not None:
        return "pasteurize" in live_ops
    return False


def wrap_dispersion_guard(expr: str, *, lower: float = 0.35, upper: float = 0.65, std: float = 3.0) -> str:
    if is_tail_unlocked():
        return f"tail({expr}, lower={lower}, upper={upper}, newval=0)"
    return f"winsorize({expr}, std={std})"


def get_orthogonal_operator() -> str:
    return "regression_neut" if is_expert_unlocked() else "vector_neut"


def get_effective_gold_operators() -> frozenset[str]:
    base = GOLD_UNLOCKED_OPERATORS
    live_ops = _load_live_unlocked_operators()
    if live_ops is not None:
        base = base | ((TEMPLATE_ALLOWED_EXTRA_OPERATORS - {"tail", "pasteurize"}) & live_ops)
    if is_tail_unlocked():
        base = base | {"tail"}
    if is_pasteurize_unlocked():
        base = base | {"pasteurize"}
    if is_expert_unlocked():
        return base | EXPERT_UNLOCKED_EXTRA_OPERATORS
    return base


def unwrap_vector_field(raw_field: str) -> tuple[str, bool]:
    f = str(raw_field or "").strip()
    m = VECTOR_PREFIX_RE.match(f)
    if m:
        return m.group(1).strip(), True
    return f, False


def wrap_field_with_vec_and_backfill(raw_field: str, *, backfill: int = 60, vec_op: str = "vec_avg") -> str:
    base, is_vec = unwrap_vector_field(raw_field)
    if is_vec:
        op = vec_op if vec_op in ("vec_avg", "vec_sum", "vec_stddev", "vec_count", "vec_max", "vec_min") else "vec_avg"
        inner = f"{op}({base})"
    else:
        inner = base
    return f"ts_backfill({inner}, {int(backfill)})" if int(backfill) > 0 else inner


def wrap_chn_limit_guard(expr: str, region: str) -> str:
    if str(region or "").strip().upper() == "CHN" and "0.095" not in str(expr or ""):
        return f"trade_when(and(less(abs(returns), 0.095), greater(volume, 0)), {expr}, -1)"
    return str(expr or "")


def count_power_pool_ops(expr: str) -> int:
    ops = FUNC_CALL_RE.findall(expr or "")
    return sum(1 for op in ops if op.lower() not in POWER_POOL_COUNTED_OP_IGNORE)


def extract_non_keyword_fields(expr: str) -> set[str]:
    op_names = {m.lower() for m in FUNC_CALL_RE.findall(expr or "")}
    tokens = IDENT_TOKEN_RE.findall(expr or "")
    return {
        t.lower()
        for t in tokens
        if t.lower() not in op_names and t.lower() not in NON_FIELD_TOKENS
    }


def _finite_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return float(default)
    try:
        v = float(val)
        return v if math.isfinite(v) else float(default)
    except (TypeError, ValueError):
        return float(default)


def parse_settings_json(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return {}
    return {}


def normalize_turnover_ratio(turnover: Any) -> float:
    val = _finite_float(turnover, 0.0)
    if 2.0 < val <= 100.0:
        return val / 100.0
    return val


def normalize_margin_ratio(margin: Any) -> float | None:
    if margin is None or isinstance(margin, bool):
        return None
    val = _finite_float(margin, float("nan"))
    if not math.isfinite(val):
        return None
    return val / 10000.0 if val > 0.5 else val


OFFICIAL_D0_MIN_SHARPE: float = 2.69
CHN_D0_MIN_SHARPE: float = 3.49


def meets_regular_metric_floor(
    sharpe: Any,
    fitness: Any,
    turnover: Any,
    *,
    region: str = "USA",
    delay: int = 1,
    consultant_mode: bool = True,
    min_fitness: float | None = None,
    max_turnover: float = 0.70,
) -> bool:
    sh = _finite_float(sharpe, 0.0)
    fit = _finite_float(fitness, 0.0)
    to = normalize_turnover_ratio(turnover)
    reg_u = str(region or "USA").strip().upper() or "USA"
    dly = int(delay if delay is not None else 1)
    if dly == 0:
        min_sh = CHN_D0_MIN_SHARPE if reg_u == "CHN" else OFFICIAL_D0_MIN_SHARPE
        req_fit = 1.50 if min_fitness is None else float(min_fitness)
    elif reg_u == "CHN":
        min_sh = 2.08 if consultant_mode else 1.50
        req_fit = 1.00 if min_fitness is None else float(min_fitness)
    else:
        min_sh = 1.58 if consultant_mode else 1.25
        req_fit = (1.00 if consultant_mode else 0.70) if min_fitness is None else float(min_fitness)
    return sh >= min_sh and fit >= req_fit and (0.01 <= to <= float(max_turnover))


def passes_archive_backfill_row(
    sharpe: Any,
    fitness: Any,
    turnover: Any,
    settings_raw: Any,
) -> tuple[bool, str, dict[str, Any]]:
    sett = parse_settings_json(settings_raw)
    mode = str(sett.get("simulationMode") or "FULL").strip().upper()
    if mode == "QUICK":
        return False, "USA", sett
    reg = str(sett.get("region") or "USA").strip().upper() or "USA"
    delay = int(sett.get("delay", 1) if sett.get("delay") is not None else 1)
    ok = meets_regular_metric_floor(
        sharpe,
        fitness,
        turnover,
        region=reg,
        delay=delay,
        consultant_mode=True,
        min_fitness=1.00,
        max_turnover=0.70,
    )
    return ok, reg, sett
