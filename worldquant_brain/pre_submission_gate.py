from __future__ import annotations

import ast
import logging
import math
import os
import re
from dataclasses import asdict, dataclass
from enum import StrEnum
from statistics import NormalDist
from typing import Any, Mapping

from worldquant_brain.consultant_rules import safe_float, safe_int

_logger = logging.getLogger(__name__)


_EULER_MASCHERONI = 0.5772156649015329
_NORM_DIST = NormalDist()


def compute_deflated_sharpe_ratio(
    sharpe: float,
    n_trials: int,
    n_obs: int = 1260,
    skew: float = 0.0,
    kurt: float = 3.0,
    annualization: float = 252.0,
) -> dict[str, float]:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR) probability & benchmark hurdle.

    Converts annualized BRAIN Sharpe to per-observation Sharpe (`sharpe / sqrt(annualization)`) before
    computing the non-normal Sharpe variance across `n_obs` bars and `n_trials` independent trials.
    """
    sr_ann = safe_float(sharpe, 0.0)
    ann_val = max(1.0, safe_float(annualization, 252.0))
    sr = sr_ann / math.sqrt(ann_val)
    trials = max(1, safe_int(n_trials, 1))
    obs = max(30, safe_int(n_obs, 1260))
    skew_val = safe_float(skew, 0.0)
    kurt_val = safe_float(kurt, 3.0)
    sr_var = max(1e-9, 1.0 - skew_val * sr + ((kurt_val - 1.0) / 4.0) * (sr ** 2))
    sr_std = math.sqrt(sr_var / max(1, obs - 1))
    if trials <= 1:
        expected_max_sr = 0.0
    else:
        z1 = _NORM_DIST.inv_cdf(max(1e-6, min(1.0 - 1e-6, 1.0 - 1.0 / trials)))
        z2 = _NORM_DIST.inv_cdf(max(1e-6, min(1.0 - 1e-6, 1.0 - 1.0 / (trials * math.e))))
        expected_max_sr = sr_std * ((1.0 - _EULER_MASCHERONI) * z1 + _EULER_MASCHERONI * z2)
    z_score = (sr - expected_max_sr) / max(1e-9, sr_std)
    dsr_prob = _NORM_DIST.cdf(z_score)
    return {
        "dsr_prob": round(float(dsr_prob), 6),
        "expected_max_sr": round(float(expected_max_sr * math.sqrt(ann_val)), 6),
        "sr_std": round(float(sr_std), 6),
        "z_score": round(float(z_score), 6),
    }


REQUIRED_OVERFIT_4GATES: tuple[str, ...] = (
    "test_period_80_20",
    "rank_robustness",
    "binary_sign_robustness",
    "decay_smooth_neighbor",
)
LEGACY_OVERFIT_4GATES: tuple[str, ...] = (
    "sub_universe_robustness",
    "delay_stability",
    "neutralization_invariance",
    "parameter_perturbation",
)


def resolve_effective_daily_submission_cap(
    base_cap: int | None = None,
    *,
    consultant_mode: bool | None = None,
) -> int:
    """P80 Gradual Submission Rollout Guard: cap daily submissions by BRAIN_ROLLOUT_DAILY_CAP if set."""
    is_cons = (
        os.getenv("BRAIN_CONSULTANT_MODE", "false").strip().lower() in {"1", "true", "yes"}
        if consultant_mode is None
        else bool(consultant_mode)
    )
    default_cap = 4 if is_cons else 2
    if base_cap is None:
        env_max = os.getenv("BRAIN_MAX_DAILY_SUBMISSIONS", "").strip()
        cap = safe_int(env_max, default_cap) if env_max else default_cap
    else:
        cap = safe_int(base_cap, default_cap)
    cap = max(0, cap)
    rollout_raw = os.getenv("BRAIN_ROLLOUT_DAILY_CAP", "").strip()
    if rollout_raw:
        try:
            rollout_cap = int(rollout_raw)
            if rollout_cap >= 0:
                cap = min(cap, rollout_cap)
        except ValueError as _exc:
            _logger.debug("Invalid BRAIN_ROLLOUT_DAILY_CAP ignored (%r): %s", rollout_raw, _exc)
    return cap


def resolve_effective_power_pool_daily_quota(override: int | None = None) -> int:
    if override is not None and not isinstance(override, bool):
        return max(0, safe_int(override, 2))
    raw = os.getenv("BRAIN_POWER_POOL_DAILY_QUOTA", "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError as _exc:
            _logger.debug("Invalid BRAIN_POWER_POOL_DAILY_QUOTA ignored (%r): %s", raw, _exc)
    return 2


def resolve_effective_superalpha_daily_quota(override: int | None = None) -> int:
    if override is not None and not isinstance(override, bool):
        return max(0, safe_int(override, 1))
    raw = os.getenv("BRAIN_SUPERALPHA_DAILY_QUOTA", "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError as _exc:
            _logger.debug("Invalid BRAIN_SUPERALPHA_DAILY_QUOTA ignored (%r): %s", raw, _exc)
    return 1


def verify_four_gate_overfit_probe(record: Mapping[str, Any]) -> tuple[bool, tuple[str, ...]]:
    """Verify all 4 Consultant Overfit Probe gates pass for reserve activation candidates."""
    probes = record.get("overfit_probes") or record.get("overfit_probe_summary") or record.get("overfit_4gate_summary")
    if isinstance(probes, Mapping):
        if probes.get("all_passed") is True:
            return True, ()
        gates = probes.get("gates") if isinstance(probes.get("gates"), Mapping) else probes
        norm_gates = {str(k).strip().lower(): v for k, v in gates.items()}
        gate_set = (
            LEGACY_OVERFIT_4GATES
            if (not any(g in norm_gates for g in REQUIRED_OVERFIT_4GATES) and any(g in norm_gates for g in LEGACY_OVERFIT_4GATES))
            else REQUIRED_OVERFIT_4GATES
        )
        failed: list[str] = []
        for g in gate_set:
            val = norm_gates.get(g)
            passed = val.get("passed") if isinstance(val, Mapping) else val
            if passed is not True:
                failed.append(g)
        return len(failed) == 0, tuple(failed)
    if isinstance(probes, list):
        passed_names = {
            str(p.get("gate") or p.get("probe") or p.get("name") or "").strip().lower()
            for p in probes
            if isinstance(p, Mapping) and p.get("passed") is True
        }
        if all(g in passed_names for g in REQUIRED_OVERFIT_4GATES):
            return True, ()
        if all(g in passed_names for g in LEGACY_OVERFIT_4GATES):
            return True, ()
        gate_set = (
            LEGACY_OVERFIT_4GATES
            if (not (passed_names & set(REQUIRED_OVERFIT_4GATES)) and (passed_names & set(LEGACY_OVERFIT_4GATES)))
            else REQUIRED_OVERFIT_4GATES
        )
        missing = tuple(g for g in gate_set if g not in passed_names)
        return False, missing
    return False, REQUIRED_OVERFIT_4GATES


class GateVerdict(StrEnum):
    PASS = "PASS"
    BLOCK = "BLOCK"
    WAIT = "WAIT"


OFFICIAL_SUBMISSION_CUTOFFS: dict[str, Any] = {
    "non_chn_d1": {
        "sharpe_gt": 1.58,
        "fitness_gt": 1.00,
        "min_turnover": 0.01,
        "max_turnover": 0.70,
        "max_is_weight": 0.10,
        "max_usa_os_weight": 0.08,
        "max_corr": 0.70,
        "sharpe_corr_override_mult": 1.10,
    },
    "non_chn_d0": {
        "sharpe_gt": 2.69,
        "fitness_gt": 1.50,
        "min_turnover": 0.01,
        "max_turnover": 0.70,
    },
    "chn_d1": {
        "sharpe_ge": 2.08,
        "returns_ge": 0.08,
        "fitness_ge": 1.00,
        "robust_retention_ge": 0.40,
    },
    "chn_d0": {
        "sharpe_ge": 3.50,
        "returns_ge": 0.12,
        "fitness_ge": 1.50,
    },
    "glb": {"subregion_sharpe_ge": {"AMER": 1.0, "APAC": 1.0, "EMEA": 1.0}},
    "asi": {"robust_retention_ge": 0.90, "japan_robust_sharpe_ge": 1.0},
}

ATOM_CUTOFFS: dict[str, Any] = {
    "skips_is_ladder": True,
    "last_2y_sharpe_d1": 2.38,
    "last_2y_sharpe_d0": 3.96,
    "low_turnover_threshold": 0.30,
    "low_turnover_multiplier": 0.85,
    "pv1_implicit_ops": ("inst_pnl", "convert"),
}

POWER_POOL_CUTOFFS: dict[str, Any] = {
    "min_sharpe": 1.00,
    "max_total_ops": 8,
    "excluded_operators": ("ts_backfill", "group_backfill"),
    "max_unique_fields": 3,
    "grouping_fields": ("country", "industry", "subindustry", "currency", "market", "sector", "exchange"),
    "max_corr": 0.50,
    "min_description_chars": 100,
}

SUPERALPHA_LIMITS: dict[str, Any] = {
    "min_turnover": 0.02,
    "max_turnover": 0.40,
    "min_selection_limit": 10,
    "max_total_ops": 8000,
    "daily_cap": 1,
}


@dataclass(frozen=True, slots=True)
class SubmissionGatePolicy:
    minimum_sharpe: float = 1.25
    minimum_fitness: float = 1.00
    minimum_turnover: float = 0.01
    maximum_turnover: float = 0.70
    minimum_margin_bps: float = 0.0
    maximum_self_correlation: float = 0.70
    preferred_self_correlation: float = 0.45
    maximum_instrument_weight: float = 0.10
    maximum_usa_os_weight: float = 0.08
    minimum_returns: float = 0.0
    minimum_robust_retention: float = 0.0
    minimum_japan_robust_sharpe: float = 0.0
    minimum_glb_subregion_sharpe: float = 0.0
    strict_sharpe_gt: bool = False
    strict_fitness_gt: bool = False
    require_official_source: bool = True
    require_official_checks: bool = True
    require_good_ready_for_automatic_submit: bool = False


def consultant_submission_policy(
    region: str = "USA",
    *,
    delay: int = 1,
    is_power_pool: bool = False,
    is_superalpha: bool = False,
) -> SubmissionGatePolicy:
    """Official P94 Consultant Submission Tests cutoffs by region, delay, and pool type."""
    reg = str(region or "USA").strip().upper()
    delay_int = int(delay)
    if is_superalpha:
        return SubmissionGatePolicy(
            minimum_sharpe=1.58,
            minimum_fitness=1.00,
            minimum_turnover=SUPERALPHA_LIMITS["min_turnover"],
            maximum_turnover=SUPERALPHA_LIMITS["max_turnover"],
            minimum_margin_bps=5.0,
            maximum_self_correlation=0.70,
            preferred_self_correlation=0.25,
            maximum_instrument_weight=0.10,
            require_official_source=True,
            require_official_checks=True,
        )
    if is_power_pool:
        return SubmissionGatePolicy(
            minimum_sharpe=POWER_POOL_CUTOFFS["min_sharpe"],
            minimum_fitness=1.00,
            minimum_turnover=0.01,
            maximum_turnover=0.70,
            minimum_margin_bps=0.0,
            maximum_self_correlation=POWER_POOL_CUTOFFS["max_corr"],
            preferred_self_correlation=0.30,
            maximum_instrument_weight=0.10,
            require_official_source=True,
            require_official_checks=True,
        )
    if reg == "CHN":
        c_cfg = OFFICIAL_SUBMISSION_CUTOFFS["chn_d0"] if delay_int == 0 else OFFICIAL_SUBMISSION_CUTOFFS["chn_d1"]
        return SubmissionGatePolicy(
            minimum_sharpe=float(c_cfg["sharpe_ge"]),
            minimum_fitness=float(c_cfg["fitness_ge"]),
            minimum_turnover=0.01,
            maximum_turnover=0.70,
            minimum_margin_bps=0.0,
            maximum_self_correlation=0.70,
            preferred_self_correlation=0.45,
            maximum_instrument_weight=0.10,
            minimum_returns=safe_float(c_cfg.get("returns_ge"), 0.0),
            minimum_robust_retention=safe_float(c_cfg.get("robust_retention_ge"), 0.0),
            strict_sharpe_gt=False,
            strict_fitness_gt=False,
            require_official_source=True,
            require_official_checks=True,
        )
    nc_cfg = OFFICIAL_SUBMISSION_CUTOFFS["non_chn_d0"] if delay_int == 0 else OFFICIAL_SUBMISSION_CUTOFFS["non_chn_d1"]
    return SubmissionGatePolicy(
        minimum_sharpe=float(nc_cfg["sharpe_gt"]),
        minimum_fitness=float(nc_cfg["fitness_gt"]),
        minimum_turnover=float(nc_cfg["min_turnover"]),
        maximum_turnover=float(nc_cfg["max_turnover"]),
        minimum_margin_bps=0.0,
        maximum_self_correlation=0.70,
        preferred_self_correlation=0.45,
        maximum_instrument_weight=0.10,
        maximum_usa_os_weight=0.08 if reg == "USA" else 0.10,
        minimum_robust_retention=0.90 if reg == "ASI" else 0.0,
        minimum_japan_robust_sharpe=1.0 if reg == "ASI" else 0.0,
        minimum_glb_subregion_sharpe=1.0 if reg == "GLB" else 0.0,
        strict_sharpe_gt=True,
        strict_fitness_gt=True,
        require_official_source=True,
        require_official_checks=True,
    )


@dataclass(frozen=True, slots=True)
class SubmissionGateResult:
    verdict: GateVerdict
    eligible: bool
    reasons: tuple[str, ...]
    alpha_id: str | None
    simulation_id: str | None
    policy: SubmissionGatePolicy

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _number(record: Mapping[str, Any], key: str) -> float | None:
    value = record.get(key)
    if value is None or isinstance(value, bool):
        return None
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _normalize_turnover(turnover: float | None) -> float | None:
    if turnover is None:
        return None
    return turnover / 100.0 if 2.0 < turnover <= 100.0 else turnover


def _extract_ops_and_fields(expression: str) -> tuple[int, int]:
    expr = str(expression or "").strip()
    if not expr:
        return 0, 0
    excluded_ops = set(POWER_POOL_CUTOFFS["excluded_operators"])
    grouping_fields = set(POWER_POOL_CUTOFFS["grouping_fields"])
    try:
        tree = ast.parse(expr, mode="eval")
        op_count = 0
        fields: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                fn = node.func.id
                if fn not in excluded_ops:
                    op_count += 1
            elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
                op_count += 1
            elif isinstance(node, ast.Compare):
                op_count += 1
            elif isinstance(node, ast.Name):
                fields.add(node.id)
        func_names = {
            node.func.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        keywords = {"True", "False", "None", "nan", "inf"}
        data_fields = {f for f in fields if f not in func_names and f not in grouping_fields and f not in keywords}
        return op_count, len(data_fields)
    except SyntaxError:
        calls = re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", expr)
        counted_calls = [c for c in calls if c not in excluded_ops]
        tokens = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", expr))
        call_set = set(calls)
        data_fields = {t for t in tokens if t not in call_set and t not in grouping_fields}
        return len(counted_calls), len(data_fields)


def is_quick_simulation(record: Mapping[str, Any]) -> bool:
    """Return True if an alpha metadata record came from Quick Simulate (ineligible for BRAIN submission)."""
    if not isinstance(record, Mapping):
        return False
    if record.get("is_quick_sim") is True or record.get("quick_mode") is True:
        return True
    settings = record.get("settings") if isinstance(record.get("settings"), Mapping) else {}
    for raw in (
        record.get("simulationMode"),
        record.get("simulation_mode"),
        settings.get("simulationMode"),
        settings.get("simulation_mode"),
    ):
        if str(raw or "").strip().upper() == "QUICK":
            return True
    for raw_tp in (
        record.get("testPeriod"),
        record.get("test_period"),
        settings.get("testPeriod"),
        settings.get("test_period"),
    ):
        tp_u = str(raw_tp or "").strip().upper()
        if tp_u and tp_u not in ("P0Y0M", "P0Y", "0", "NONE"):
            return True
    return False


def evaluate_atom_submission(record: Mapping[str, Any]) -> dict[str, Any]:
    """Enforce official Consultant Single-Dataset ATOM cutoffs."""
    reasons: list[str] = []
    if is_quick_simulation(record):
        reasons.append("BLOCKED_QUICK_SIM_ONLY")
    delay_val = safe_int(record.get("delay"), 1)
    norm_to = _normalize_turnover(_number(record, "turnover"))
    base_2y = float(
        ATOM_CUTOFFS["last_2y_sharpe_d0"] if delay_val == 0 else ATOM_CUTOFFS["last_2y_sharpe_d1"]
    )
    if norm_to is not None and norm_to < float(ATOM_CUTOFFS["low_turnover_threshold"]):
        req_2y = round(base_2y * float(ATOM_CUTOFFS["low_turnover_multiplier"]), 4)
    else:
        req_2y = base_2y

    last_2y = _number(record, "last_2y_sharpe")
    if last_2y is None or last_2y < req_2y:
        reasons.append("ATOM_LAST_2Y_SHARPE_NOT_PASSED")

    expr = str(record.get("expression") or "")
    has_pv1_ops = bool(re.search(r"\b(inst_pnl|convert)\s*\(", expr))
    raw_ds = record.get("datasets_used") or record.get("datasets") or (
        [record["dataset_id"]] if record.get("dataset_id") else []
    )
    if isinstance(raw_ds, str):
        raw_ds_iter = [raw_ds]
    elif isinstance(raw_ds, (list, tuple, set, frozenset)):
        raw_ds_iter = list(raw_ds)
    else:
        raw_ds_iter = []
    datasets = {str(d).strip().lower() for d in raw_ds_iter if str(d).strip()}
    if len(datasets) > 1:
        reasons.append("ATOM_MULTIPLE_DATASETS")
    if not datasets:
        reasons.append("ATOM_MISSING_DATASET")
    if has_pv1_ops and any(d != "pv1" for d in datasets):
        reasons.append("ATOM_MIXED_WITH_PV1")

    return {
        "eligible": not reasons,
        "reasons": tuple(reasons),
        "skips_is_ladder": bool(ATOM_CUTOFFS["skips_is_ladder"]),
        "required_last_2y_sharpe": req_2y,
        "implicit_pv1": has_pv1_ops,
    }


def evaluate_power_pool_submission(record: Mapping[str, Any]) -> dict[str, Any]:
    """Enforce official Power Pool cutoffs (Sharpe >= 1.0, <=8 ops, <=3 fields, corr < 0.50, desc >= 100)."""
    reasons: list[str] = []
    if is_quick_simulation(record):
        reasons.append("BLOCKED_QUICK_SIM_ONLY")
    sharpe = _number(record, "sharpe")
    if sharpe is None or sharpe < float(POWER_POOL_CUTOFFS["min_sharpe"]):
        reasons.append("POWER_POOL_SHARPE_NOT_PASSED")

    expr = str(record.get("expression") or "").strip()
    if expr:
        op_count, field_count = _extract_ops_and_fields(expr)
    else:
        op_count = safe_int(record.get("operator_count"), 0)
        field_count = safe_int(record.get("unique_field_count"), 0)

    if op_count > int(POWER_POOL_CUTOFFS["max_total_ops"]):
        reasons.append("POWER_POOL_TOO_MANY_OPS")
    if field_count > int(POWER_POOL_CUTOFFS["max_unique_fields"]):
        reasons.append("POWER_POOL_TOO_MANY_FIELDS")

    self_corr = _number(record, "self_correlation")
    if self_corr is None:
        reasons.append("SELF_CORRELATION_NOT_VERIFIED")
    elif self_corr >= float(POWER_POOL_CUTOFFS["max_corr"]):
        reasons.append("POWER_POOL_CORR_NOT_PASSED")

    desc = str(record.get("description") or "").strip()
    if len(desc) < int(POWER_POOL_CUTOFFS["min_description_chars"]):
        reasons.append("POWER_POOL_DESCRIPTION_TOO_SHORT")

    return {
        "eligible": not reasons,
        "reasons": tuple(reasons),
        "operator_count": op_count,
        "unique_field_count": field_count,
        "description_length": len(desc),
    }


def evaluate_superalpha_submission(record: Mapping[str, Any]) -> dict[str, Any]:
    """Enforce official SuperAlpha limits (2%-40% turnover, >=10 selections, <=8000 ops, daily cap=1)."""
    reasons: list[str] = []
    if is_quick_simulation(record):
        reasons.append("BLOCKED_QUICK_SIM_ONLY")
    norm_to = _normalize_turnover(_number(record, "turnover"))
    if (
        norm_to is None
        or norm_to < float(SUPERALPHA_LIMITS["min_turnover"])
        or norm_to > float(SUPERALPHA_LIMITS["max_turnover"])
    ):
        reasons.append("SUPERALPHA_TURNOVER_NOT_PASSED")

    sel_limit = _number(record, "selection_limit")
    if sel_limit is None or sel_limit < float(SUPERALPHA_LIMITS["min_selection_limit"]):
        reasons.append("SUPERALPHA_SELECTION_LIMIT_NOT_PASSED")

    total_ops = _number(record, "total_ops")
    if total_ops is None:
        total_ops = _number(record, "total_operators")
    if total_ops is not None and total_ops > float(SUPERALPHA_LIMITS["max_total_ops"]):
        reasons.append("SUPERALPHA_TOTAL_OPS_EXCEEDED")

    daily_cap = _number(record, "daily_cap")
    daily_used = _number(record, "daily_submissions_used")
    if daily_cap is not None and int(daily_cap) != int(SUPERALPHA_LIMITS["daily_cap"]):
        reasons.append("SUPERALPHA_DAILY_CAP_INVALID")
    if daily_used is not None and int(daily_used) >= int(SUPERALPHA_LIMITS["daily_cap"]):
        reasons.append("SUPERALPHA_DAILY_CAP_EXCEEDED")

    return {
        "eligible": not reasons,
        "reasons": tuple(reasons),
        "daily_cap": int(SUPERALPHA_LIMITS["daily_cap"]),
    }


def evaluate_pre_submission(
    record: Mapping[str, Any],
    *,
    policy: SubmissionGatePolicy | None = None,
    automatic: bool = False,
) -> SubmissionGateResult:
    _sett_map = record.get("settings") if isinstance(record.get("settings"), Mapping) else {}
    _raw_delay = record.get("delay")
    if _raw_delay is None:
        _raw_delay = _sett_map.get("delay")
    delay_val = safe_int(_raw_delay, 1)

    _reg = str(
        record.get("region")
        or _sett_map.get("region")
        or "USA"
    ).strip().upper() or "USA"
    is_power_pool = bool(record.get("is_power_pool"))
    is_superalpha = bool(record.get("is_superalpha"))
    is_cons = os.getenv("BRAIN_CONSULTANT_MODE", "false").strip().lower() in {"1", "true", "yes"}
    if policy is not None:
        p = policy
    elif is_cons:
        p = consultant_submission_policy(
            region=_reg,
            delay=delay_val,
            is_power_pool=is_power_pool,
            is_superalpha=is_superalpha,
        )
    elif delay_val == 0:
        p = SubmissionGatePolicy(
            minimum_sharpe=2.69,
            minimum_fitness=1.50,
            strict_sharpe_gt=True,
            strict_fitness_gt=True,
        )
    else:
        p = SubmissionGatePolicy()
    reasons: list[str] = []
    if is_quick_simulation(record):
        reasons.append("BLOCKED_QUICK_SIM_ONLY")
    alpha_id = str(record.get("brain_alpha_id") or record.get("alpha_id") or "").strip() or None
    simulation_id = str(record.get("official_simulation_id") or record.get("simulation_id") or "").strip() or None

    if record.get("submitted_at") or str(record.get("status") or "").upper() == "SUBMITTED":
        reasons.append("ALREADY_SUBMITTED")
    if not alpha_id:
        reasons.append("MISSING_BRAIN_ALPHA_ID")
    if not simulation_id:
        reasons.append("MISSING_OFFICIAL_SIMULATION_ID")
    if p.require_official_source and record.get("metrics_source") != "WORLDQUANT_BRAIN":
        reasons.append("UNVERIFIED_METRICS_SOURCE")
    if record.get("duplicate_expression") or record.get("duplicate"):
        reasons.append("DUPLICATE_EXPRESSION")

    sharpe = _number(record, "sharpe")
    fitness = _number(record, "fitness")
    turnover = _number(record, "turnover")
    self_corr = _number(record, "self_correlation")
    prod_corr = _number(record, "production_correlation")
    if prod_corr is None:
        prod_corr = _number(record, "prod_correlation")
    max_weight = _number(record, "max_instrument_weight")

    if delay_val == 0 and not is_power_pool:
        _d0_sharpe = 3.50 if _reg == "CHN" else 2.69
        min_sharpe = max(p.minimum_sharpe, _d0_sharpe)
        min_fitness = max(p.minimum_fitness, 1.50)
    else:
        min_sharpe = p.minimum_sharpe
        min_fitness = p.minimum_fitness

    if sharpe is None or (sharpe <= min_sharpe if p.strict_sharpe_gt else sharpe < min_sharpe):
        reasons.append("SHARPE_NOT_PASSED")
    if p.minimum_margin_bps > 0.0:
        _m = _number(record, "margin_bps")
        if _m is None:
            _m_raw = _number(record, "margin")
            _m = (_m_raw * 10_000.0) if (_m_raw is not None and abs(_m_raw) < 0.5) else _m_raw
        if _m is None or _m < p.minimum_margin_bps:
            reasons.append("MARGIN_BELOW_VALUE_FACTOR_FLOOR")
    if fitness is None or (fitness <= min_fitness if p.strict_fitness_gt else fitness < min_fitness):
        reasons.append("FITNESS_NOT_PASSED")
    if turnover is None:
        reasons.append("TURNOVER_NOT_PASSED")
    else:
        norm_to = _normalize_turnover(turnover)
        if norm_to is None or not (p.minimum_turnover <= norm_to <= p.maximum_turnover):
            reasons.append("TURNOVER_NOT_PASSED")

    corr_cap = 0.50 if is_power_pool else p.maximum_self_correlation
    corr_alpha_sh = _number(record, "correlated_alpha_sharpe")
    if corr_alpha_sh is None:
        corr_alpha_sh = _number(record, "max_correlated_sharpe")
    override_allowed = (not is_power_pool) and (
        (corr_alpha_sh is not None and sharpe is not None and sharpe >= corr_alpha_sh * 1.10)
        or (bool(record.get("sharpe_corr_override_allowed")) and sharpe is not None and sharpe >= min_sharpe * 1.10)
    )
    if self_corr is None:
        reasons.append("SELF_CORRELATION_NOT_VERIFIED")
    elif self_corr >= corr_cap and not override_allowed:
        reasons.append("SELF_CORRELATION_NOT_PASSED")
    if prod_corr is not None and prod_corr >= 0.70:
        corr_prod_sh = _number(record, "correlated_prod_sharpe")
        if corr_prod_sh is None:
            corr_prod_sh = corr_alpha_sh
        prod_override = (not is_power_pool) and (
            (corr_prod_sh is not None and sharpe is not None and sharpe >= corr_prod_sh * 1.10)
            or (bool(record.get("sharpe_corr_override_allowed")) and sharpe is not None and sharpe >= min_sharpe * 1.10)
        )
        if not prod_override:
            reasons.append("PROD_CORRELATION_NOT_PASSED")

    official_checks_verified = bool(
        record.get("is_checks_passed") is True or str(record.get("is_check_status") or "").upper() == "PASS"
    )
    if max_weight is None:
        if not official_checks_verified:
            reasons.append("MAX_WEIGHT_NOT_VERIFIED")
    elif max_weight >= p.maximum_instrument_weight:
        reasons.append("MAX_WEIGHT_NOT_PASSED")

    os_weight = _number(record, "os_max_instrument_weight")
    if os_weight is not None and os_weight >= p.maximum_usa_os_weight:
        reasons.append("USA_OS_MAX_WEIGHT_NOT_PASSED")

    if p.minimum_returns > 0.0:
        returns_val = _number(record, "returns")
        if returns_val is None or returns_val < p.minimum_returns:
            reasons.append("RETURNS_NOT_PASSED")

    if p.minimum_robust_retention > 0.0:
        retention = _number(record, "robust_retention")
        if retention is None:
            retention = _number(record, "robust_sharpe_retention")
        if retention is not None and retention > 1.5:
            retention = retention / 100.0
        if retention is None or retention < p.minimum_robust_retention:
            reasons.append("ROBUST_RETENTION_NOT_PASSED")

    if p.minimum_japan_robust_sharpe > 0.0:
        jpn_sh = _number(record, "japan_robust_sharpe")
        if jpn_sh is None or jpn_sh < p.minimum_japan_robust_sharpe:
            reasons.append("ASI_JAPAN_ROBUST_SHARPE_NOT_PASSED")

    if p.minimum_glb_subregion_sharpe > 0.0:
        sub_map = record.get("subregion_sharpes") or record.get("glb_subregion_sharpes")
        if not isinstance(sub_map, Mapping):
            reasons.append("GLB_SUBREGION_SHARPE_MISSING")
        else:
            for sub_reg in ("AMER", "APAC", "EMEA"):
                sub_val = _number(sub_map, sub_reg)
                if sub_val is None or sub_val < p.minimum_glb_subregion_sharpe:
                    reasons.append("GLB_SUBREGION_SHARPE_NOT_PASSED")
                    break

    if p.require_official_checks and not official_checks_verified:
        for key, code in (
            ("weight_test_passed", "WEIGHT_TEST_NOT_PASSED"),
            ("sub_universe_passed", "SUB_UNIVERSE_TEST_NOT_PASSED"),
            ("bias_test_passed", "BIAS_TEST_NOT_PASSED"),
        ):
            if record.get(key) is not True:
                reasons.append(code)

    if bool(record.get("is_atom")):
        atom_res = evaluate_atom_submission(record)
        reasons.extend(atom_res["reasons"])

    if is_power_pool:
        pp_res = evaluate_power_pool_submission(record)
        reasons.extend(pp_res["reasons"])

    if is_superalpha:
        sa_res = evaluate_superalpha_submission(record)
        reasons.extend(sa_res["reasons"])

    is_reserve_activation = bool(record.get("is_consultant_reserve")) or (
        str(record.get("source") or "").strip().upper() == "CONSULTANT_RESERVE_LADDER"
    )
    if is_reserve_activation:
        probe_ok, missing_gates = verify_four_gate_overfit_probe(record)
        if not probe_ok:
            reasons.append("OVERFIT_4GATE_PROBE_NOT_PASSED:" + ",".join(missing_gates))

    dsr_info = compute_deflated_sharpe_ratio(
        sharpe=safe_float(sharpe, 0.0),
        n_trials=max(1, safe_int(record.get("n_trials") if record.get("n_trials") is not None else record.get("family_trial_count"), 1)),
        n_obs=max(30, safe_int(record.get("n_obs"), 1260)),
        skew=safe_float(record.get("skew"), 0.0),
        kurt=safe_float(record.get("kurt"), 3.0),
    )
    min_dsr = _number(record, "minimum_dsr_prob")
    if min_dsr is not None and dsr_info["dsr_prob"] < float(min_dsr):
        reasons.append(f"DSR_BELOW_THRESHOLD({dsr_info['dsr_prob']:.3f}<{float(min_dsr):.3f})")

    if automatic:
        if not bool(record.get("submit_ready")):
            reasons.append("SUBMIT_READY_FALSE")
        if p.require_good_ready_for_automatic_submit and not bool(record.get("good_ready")):
            reasons.append("GOOD_READY_FALSE")

    eligible = not reasons
    return SubmissionGateResult(
        verdict=GateVerdict.PASS if eligible else GateVerdict.BLOCK,
        eligible=eligible,
        reasons=tuple(dict.fromkeys(reasons)),
        alpha_id=alpha_id,
        simulation_id=simulation_id,
        policy=p,
    )


def guarded_submit(
    record: Mapping[str, Any],
    submit_fn,
    *,
    policy: SubmissionGatePolicy | None = None,
    automatic: bool = False,
) -> dict[str, Any]:
    from quant_core.settings import is_auto_submit_enabled
    if not is_auto_submit_enabled():
        return {
            "success": False,
            "status": "SUBMISSION_FROZEN",
            "error": "BRAIN_AUTO_SUBMIT_ENABLED != true (SUBMISSION_FROZEN)",
        }
    gate = evaluate_pre_submission(record, policy=policy, automatic=automatic)
    if not gate.eligible:
        return {"success": False, "status": "BLOCKED", "error": "PRE_SUBMISSION_GATE_FAILED", "gate": gate.to_dict()}
    raw_resp = submit_fn(gate.alpha_id)
    response = dict(raw_resp) if isinstance(raw_resp, Mapping) else {"raw": raw_resp}
    accepted = bool(response.get("success")) or str(response.get("status") or "").upper() in {"SUBMITTED", "SUCCESS"}
    return {"success": accepted, "status": "SUBMITTED" if accepted else "SUBMISSION_FAILED", "brain_alpha_id": gate.alpha_id, "simulation_id": gate.simulation_id, "gate": gate.to_dict(), "raw_response": response}
