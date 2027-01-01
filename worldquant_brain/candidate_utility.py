"""Transparent cold-start Utility V1 scoring for WorldQuant BRAIN Alpha candidates."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Mapping

UTILITY_MODEL_VERSION = "utility-v1.0"


def finite_number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _parse_bool_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        num = float(value)
        return math.isfinite(num) and num != 0.0
    if isinstance(value, str):
        token = value.strip().lower()
        if token in {"1", "true", "yes", "on", "y", "t"}:
            return True
        if token in {"", "0", "false", "no", "off", "n", "f", "none", "null"}:
            return False
        return False
    return bool(value)


def _has_nonempty_text(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return False
    if isinstance(value, str):
        token = value.strip()
        return bool(token) and token.lower() not in {"none", "null", "false", "0"}
    return True


def clip(value: Any, lower: float = 0.0, upper: float = 1.0) -> float:
    lo = finite_number(lower)
    hi = finite_number(upper)
    lo_f = lo if lo is not None else 0.0
    hi_f = hi if hi is not None else 1.0
    if hi_f < lo_f:
        lo_f, hi_f = hi_f, lo_f
    num = finite_number(value)
    if num is None:
        return lo_f
    return max(lo_f, min(hi_f, num))


@dataclass(frozen=True)
class UtilityResult:
    sharpe_score: float
    fitness_score: float
    novelty_score: float
    margin_score: float
    turnover_quality: float
    stability_score: float
    exploration_score: float

    correlation_penalty: float
    missing_evidence_penalty: float
    complexity_penalty: float
    duplicate_penalty: float

    gross_utility: float
    submission_utility: float

    eligible: bool
    decision: str
    reasons: tuple[str, ...]
    model_version: str
    calculated_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def turnover_quality_score(
    turnover: float | None,
    ideal_turnover: float = 0.20,
    sigma: float = 0.65,
) -> float:
    turnover_value = finite_number(turnover)
    if turnover_value is None or turnover_value <= 0:
        return 0.0
    if turnover_value > 1.5:
        turnover_value = turnover_value / 100.0
    if turnover_value <= 0:
        return 0.0
    ideal_val = finite_number(ideal_turnover)
    if ideal_val is None or ideal_val <= 0.0:
        ideal_val = 0.20
    sigma_val = finite_number(sigma)
    if sigma_val is None or sigma_val <= 0.0:
        sigma_val = 0.65
    distance = math.log(turnover_value) - math.log(ideal_val)
    return clip(math.exp(-(distance * distance) / (2.0 * sigma_val * sigma_val)))


def correlation_penalty(maximum_correlation: float | None) -> float:
    corr = finite_number(maximum_correlation)
    if corr is None:
        return 0.0
    corr = abs(corr)
    if corr < 0.70:
        return 0.0
    if corr >= 0.90:
        return 20.0
    return 20.0 * (corr - 0.70) / 0.20


def normalize_margin_bps(candidate: Mapping[str, Any]) -> float | None:
    if not isinstance(candidate, Mapping):
        return None
    margin_bps = finite_number(candidate.get("margin_bps"))
    if margin_bps is not None:
        return margin_bps
    margin = finite_number(candidate.get("margin"))
    if margin is None:
        return None
    unit = str(candidate.get("margin_unit") or "").strip().lower()
    if unit == "bps":
        return margin
    if unit in {"fraction", "return_fraction"}:
        return margin * 10_000.0
    if abs(margin) <= 0.1:
        return margin * 10_000.0
    return margin


def evaluate_candidate(candidate: Mapping[str, Any]) -> UtilityResult:
    if not isinstance(candidate, Mapping):
        candidate = {}
    reasons: list[str] = []

    raw_hash = candidate.get("expression_hash")
    expression_hash = raw_hash.strip() if isinstance(raw_hash, str) else raw_hash
    duplicate_expression = _parse_bool_flag(candidate.get("duplicate_expression"))
    already_submitted = _parse_bool_flag(candidate.get("already_submitted")) or _has_nonempty_text(
        candidate.get("submitted_at")
    )

    duplicate_penalty = 0.0
    if duplicate_expression:
        duplicate_penalty = 100.0
        reasons.append("EXACT_EXPRESSION_DUPLICATE")
    if already_submitted:
        duplicate_penalty = 100.0
        reasons.append("ALREADY_SUBMITTED")
    if not expression_hash:
        reasons.append("EXPRESSION_HASH_MISSING")

    sharpe = finite_number(candidate.get("sharpe"))
    fitness = finite_number(candidate.get("fitness"))
    turnover = finite_number(candidate.get("turnover"))

    sharpe_score = clip((sharpe - 1.0) / 1.5) if sharpe is not None else 0.0
    fitness_score = clip((fitness - 0.7) / 1.3) if fitness is not None else 0.0

    corr_candidates = [
        finite_number(candidate.get("maximum_correlation")),
        finite_number(candidate.get("self_correlation")),
        finite_number(candidate.get("self_corr")),
        finite_number(candidate.get("production_correlation")),
        finite_number(candidate.get("prod_correlation")),
        finite_number(candidate.get("prod_corr")),
    ]
    finite_corrs = [abs(c) for c in corr_candidates if c is not None]
    max_corr = max(finite_corrs) if finite_corrs else None
    prod_corr_val = finite_number(candidate.get("production_correlation"))
    if prod_corr_val is None:
        prod_corr_val = finite_number(candidate.get("prod_correlation"))
    if prod_corr_val is None:
        prod_corr_val = finite_number(candidate.get("prod_corr"))

    if max_corr is None:
        novelty_score = 0.30
        missing_correlation_penalty = 5.0
        reasons.append("CORRELATION_MISSING")
    else:
        novelty_score = clip(1.0 - abs(max_corr))
        missing_correlation_penalty = 0.0
        if prod_corr_val is not None and abs(prod_corr_val) >= 0.70:
            reasons.append("HIGH_PROD_CORRELATION")

    margin_bps = normalize_margin_bps(candidate)
    if margin_bps is None:
        margin_score = 0.30
        missing_margin_penalty = 5.0
        reasons.append("MARGIN_MISSING")
    else:
        margin_score = clip((margin_bps - 5.0) / 20.0)
        missing_margin_penalty = 0.0

    turnover_quality = turnover_quality_score(turnover)

    supplied_stability = finite_number(candidate.get("stability_score"))
    if supplied_stability is None:
        components = [
            finite_number(candidate.get("subperiod_stability")),
            finite_number(candidate.get("regime_stability")),
            finite_number(candidate.get("setting_stability")),
            finite_number(candidate.get("family_persistence")),
        ]
        defaults = [value if value is not None else 0.30 for value in components]
        stability_score = clip(
            0.35 * defaults[0] + 0.25 * defaults[1] + 0.20 * defaults[2] + 0.20 * defaults[3]
        )
    else:
        stability_score = clip(supplied_stability)

    exploration_score = clip(finite_number(candidate.get("exploration_score")) or 0.0)

    missing_is_penalty = 0.0
    raw_is_status = candidate.get("is_check_status")
    is_passed = (raw_is_status is True) or (
        isinstance(raw_is_status, str) and raw_is_status.strip().upper() in {"PASS", "PASSED"}
    )
    if not is_passed:
        missing_is_penalty = 8.0
        reasons.append("IS_CHECK_NOT_PASSED")

    maximum_corr_penalty = correlation_penalty(max_corr)
    if max_corr is not None and abs(max_corr) >= 0.90:
        reasons.append("VERY_HIGH_CORRELATION")
    elif max_corr is not None and abs(max_corr) >= 0.70:
        reasons.append("HIGH_CORRELATION")

    complexity = finite_number(candidate.get("expression_complexity"))
    if complexity is None or complexity <= 20:
        complexity_penalty = 0.0
    elif complexity >= 80:
        complexity_penalty = 10.0
    else:
        complexity_penalty = 10.0 * (complexity - 20.0) / 60.0

    near_duplicate_penalty = clip(finite_number(candidate.get("near_duplicate_score")) or 0.0) * 25.0

    subperiod_only_penalty = 15.0 if _parse_bool_flag(candidate.get("one_subperiod_only")) else 0.0
    if subperiod_only_penalty > 0:
        reasons.append("ONE_SUBPERIOD_ONLY")

    missing_evidence_penalty = (
        missing_correlation_penalty + missing_margin_penalty + missing_is_penalty + subperiod_only_penalty
    )

    gross_utility = 100.0 * (
        0.30 * sharpe_score
        + 0.22 * fitness_score
        + 0.18 * novelty_score
        + 0.12 * margin_score
        + 0.08 * turnover_quality
        + 0.07 * stability_score
        + 0.03 * exploration_score
    )

    total_penalty = (
        maximum_corr_penalty
        + missing_evidence_penalty
        + complexity_penalty
        + near_duplicate_penalty
        + duplicate_penalty
    )
    final_utility = max(0.0, gross_utility - total_penalty)
    has_blocking_corr = (max_corr is not None and abs(max_corr) >= 0.70)
    is_failed = (raw_is_status is False) or (
        isinstance(raw_is_status, str) and raw_is_status.strip().upper() in {"FAIL", "FAILED", "ERROR"}
    )
    eligible = not (duplicate_expression or already_submitted or has_blocking_corr or is_failed)

    if duplicate_expression or already_submitted or is_failed:
        decision = "REJECT_DUPLICATE"
    elif has_blocking_corr:
        decision = "NEAR_MISS_CORRELATION"
    elif not eligible:
        decision = "REJECT_DUPLICATE"
    elif missing_is_penalty > 0:
        decision = "WAIT_FOR_IS_CHECK"
    elif final_utility >= 70:
        decision = "SUBMIT_HIGH_PRIORITY"
    elif final_utility >= 50:
        decision = "SUBMIT_STANDARD"
    elif exploration_score >= 0.70:
        decision = "EXPLORE"
    else:
        decision = "HOLD"

    return UtilityResult(
        sharpe_score=round(sharpe_score, 6),
        fitness_score=round(fitness_score, 6),
        novelty_score=round(novelty_score, 6),
        margin_score=round(margin_score, 6),
        turnover_quality=round(turnover_quality, 6),
        stability_score=round(stability_score, 6),
        exploration_score=round(exploration_score, 6),
        correlation_penalty=round(maximum_corr_penalty, 6),
        missing_evidence_penalty=round(missing_evidence_penalty, 6),
        complexity_penalty=round(complexity_penalty + near_duplicate_penalty, 6),
        duplicate_penalty=round(duplicate_penalty, 6),
        gross_utility=round(gross_utility, 6),
        submission_utility=round(final_utility, 6),
        eligible=eligible,
        decision=decision,
        reasons=tuple(reasons),
        model_version=UTILITY_MODEL_VERSION,
        calculated_at=datetime.now(timezone.utc).isoformat(),
    )
