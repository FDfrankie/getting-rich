"""Canonical Alpha lifecycle and fail-closed transition rules."""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping


class AlphaState(str, Enum):
    GENERATED = "GENERATED"
    SYNTAX_VALIDATED = "SYNTAX_VALIDATED"
    DEDUPED = "DEDUPED"
    SIMULATION_QUEUED = "SIMULATION_QUEUED"
    SIMULATION_RUNNING = "SIMULATION_RUNNING"
    BRAIN_COMPLETE = "BRAIN_COMPLETE"
    IS_CHECK_PASSED = "IS_CHECK_PASSED"
    CORRELATION_PASSED = "CORRELATION_PASSED"
    SUBMISSION_CANDIDATE = "SUBMISSION_CANDIDATE"
    SUBMITTING = "SUBMITTING"
    SUBMITTED = "SUBMITTED"
    SUBMIT_FAILED = "SUBMIT_FAILED"
    ELIGIBLE = "ELIGIBLE"
    REJECTED = "REJECTED"
    ARCHIVED = "ARCHIVED"
    LOCAL_VERIFIED = "LOCAL_VERIFIED"


DISCOVERED_STATES = {
    AlphaState.BRAIN_COMPLETE,
    AlphaState.IS_CHECK_PASSED,
    AlphaState.CORRELATION_PASSED,
    AlphaState.SUBMISSION_CANDIDATE,
    AlphaState.SUBMITTING,
    AlphaState.SUBMITTED,
}

_ALLOWED: dict[AlphaState, set[AlphaState]] = {
    AlphaState.GENERATED: {AlphaState.SYNTAX_VALIDATED, AlphaState.REJECTED},
    AlphaState.SYNTAX_VALIDATED: {AlphaState.DEDUPED, AlphaState.REJECTED},
    AlphaState.DEDUPED: {AlphaState.SIMULATION_QUEUED, AlphaState.ARCHIVED, AlphaState.REJECTED},
    AlphaState.SIMULATION_QUEUED: {AlphaState.SIMULATION_RUNNING, AlphaState.REJECTED},
    AlphaState.SIMULATION_RUNNING: {AlphaState.BRAIN_COMPLETE, AlphaState.REJECTED},
    AlphaState.BRAIN_COMPLETE: {AlphaState.IS_CHECK_PASSED, AlphaState.REJECTED, AlphaState.ARCHIVED},
    AlphaState.IS_CHECK_PASSED: {AlphaState.CORRELATION_PASSED, AlphaState.REJECTED},
    AlphaState.CORRELATION_PASSED: {AlphaState.SUBMISSION_CANDIDATE, AlphaState.REJECTED},
    AlphaState.SUBMISSION_CANDIDATE: {AlphaState.SUBMITTING, AlphaState.REJECTED, AlphaState.ARCHIVED},
    AlphaState.SUBMITTING: {AlphaState.SUBMITTED, AlphaState.SUBMIT_FAILED, AlphaState.SUBMISSION_CANDIDATE, AlphaState.REJECTED},
    AlphaState.SUBMIT_FAILED: {AlphaState.ELIGIBLE, AlphaState.SUBMISSION_CANDIDATE, AlphaState.ARCHIVED, AlphaState.REJECTED},
    AlphaState.ELIGIBLE: {AlphaState.SUBMISSION_CANDIDATE, AlphaState.SUBMITTING, AlphaState.ARCHIVED, AlphaState.REJECTED},
    AlphaState.SUBMITTED: {AlphaState.ARCHIVED},
    AlphaState.LOCAL_VERIFIED: {AlphaState.SIMULATION_QUEUED, AlphaState.ARCHIVED, AlphaState.REJECTED},
    AlphaState.REJECTED: {AlphaState.ARCHIVED},
    AlphaState.ARCHIVED: set(),
}


def normalize_legacy_state(value: Any, *, has_official_simulation: bool = False) -> AlphaState:
    if isinstance(value, AlphaState):
        return value
    raw = ("" if value is None else str(value)).strip().upper()
    if raw == "VERIFIED":
        return AlphaState.BRAIN_COMPLETE if has_official_simulation else AlphaState.LOCAL_VERIFIED
    if raw in {"COMPLETE", "COMPLETED"}:
        return AlphaState.BRAIN_COMPLETE
    try:
        return AlphaState(raw)
    except ValueError:
        return AlphaState.GENERATED


def can_transition(current: AlphaState, target: AlphaState) -> bool:
    return target == current or target in _ALLOWED[current]


def require_transition(current: AlphaState, target: AlphaState) -> None:
    if not can_transition(current, target):
        raise ValueError(f"Invalid Alpha lifecycle transition: {current.value} -> {target.value}")


def is_discovered(alpha: Mapping[str, Any]) -> bool:
    if not isinstance(alpha, Mapping):
        return False
    sim_id = str(alpha.get("brain_simulation_id") or alpha.get("simulation_id") or "").strip()
    state = normalize_legacy_state(
        alpha.get("status"),
        has_official_simulation=bool(sim_id),
    )
    return state in DISCOVERED_STATES


@dataclass(frozen=True)
class SubmissionEligibility:
    ready: bool
    reasons: tuple[str, ...]


def _finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _is_check_passed(value: Any) -> bool:
    if value is True:
        return True
    if isinstance(value, str):
        return value.strip().upper() in {"PASS", "PASSED"}
    return False


def _has_nonempty_text(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    return bool(value)


def submission_eligibility(alpha: Mapping[str, Any]) -> SubmissionEligibility:
    """Evaluate formal submission readiness without using a daily quota."""
    if not isinstance(alpha, Mapping):
        return SubmissionEligibility(False, ("INVALID_ALPHA_PAYLOAD",))
    reasons: list[str] = []
    state = normalize_legacy_state(alpha.get("status"), has_official_simulation=True)
    if state != AlphaState.SUBMISSION_CANDIDATE:
        reasons.append("STATUS_NOT_SUBMISSION_CANDIDATE")
    for key, threshold in (("sharpe", 1.25), ("fitness", 1.0)):
        value = _finite_float(alpha.get(key))
        if value is None or value < threshold:
            reasons.append(f"{key.upper()}_GATE_FAILED")
    turnover = _finite_float(alpha.get("turnover"))
    if turnover is None or not 0.01 <= turnover <= 0.70:
        reasons.append("TURNOVER_GATE_FAILED")
    margin_bps = _finite_float(alpha.get("margin_bps"))
    if margin_bps is None:
        raw_margin = _finite_float(alpha.get("margin"))
        if raw_margin is not None:
            margin_bps = raw_margin * 10_000.0 if 0.0 <= raw_margin <= 0.1 else raw_margin
    if margin_bps is None or margin_bps < 5.0:
        reasons.append("MARGIN_GATE_FAILED")
    drawdown = _finite_float(alpha.get("drawdown"))
    if drawdown is None or abs(drawdown) >= 0.10:
        reasons.append("DRAWDOWN_GATE_FAILED")
    if not _is_check_passed(alpha.get("is_check_status")):
        reasons.append("IS_CHECK_NOT_PASSED")
    corr = _finite_float(alpha.get("self_correlation"))
    if corr is None or abs(corr) >= 0.70:
        reasons.append("CORRELATION_GATE_FAILED")
    raw_prod = (
        alpha.get("production_correlation")
        if alpha.get("production_correlation") is not None
        else alpha.get("prod_correlation")
    )
    if raw_prod is not None:
        prod_corr = _finite_float(raw_prod)
        if prod_corr is None or abs(prod_corr) >= 0.70:
            reasons.append("PROD_CORRELATION_GATE_FAILED")
    if not str(alpha.get("brain_simulation_id") or "").strip():
        reasons.append("SIMULATION_ID_MISSING")
    if _has_nonempty_text(alpha.get("submitted_at")) or state == AlphaState.SUBMITTED:
        reasons.append("ALREADY_SUBMITTED")
    if _has_nonempty_text(alpha.get("rejection_code")):
        reasons.append("REJECTED")
    return SubmissionEligibility(not reasons, tuple(reasons))


class QualityStage(str, Enum):
    CANDIDATE = "CANDIDATE"
    SIMULATED = "SIMULATED"
    SUBMIT_READY = "SUBMIT_READY"
    BRAIN_GOOD = "BRAIN_GOOD"
    ROBUST_GOOD = "ROBUST_GOOD"
    PORTFOLIO_GOOD = "PORTFOLIO_GOOD"
    PROMOTION_READY = "PROMOTION_READY"


_QUALITY_STAGE_ORDER: tuple[QualityStage, ...] = (
    QualityStage.CANDIDATE,
    QualityStage.SIMULATED,
    QualityStage.SUBMIT_READY,
    QualityStage.BRAIN_GOOD,
    QualityStage.ROBUST_GOOD,
    QualityStage.PORTFOLIO_GOOD,
    QualityStage.PROMOTION_READY,
)


def derive_quality_stage(
    *,
    officially_simulated: bool,
    submit_ready: bool,
    brain_good: bool,
    robust_good: bool,
    portfolio_good: bool = False,
) -> QualityStage:
    """Stage 7: Strict non-skipping QualityStage derivation from verified official evidence & evaluators only."""
    if not officially_simulated:
        return QualityStage.CANDIDATE
    if not submit_ready:
        return QualityStage.SIMULATED
    if not brain_good:
        return QualityStage.SUBMIT_READY
    if not robust_good:
        return QualityStage.BRAIN_GOOD
    if not portfolio_good:
        return QualityStage.ROBUST_GOOD
    return QualityStage.PROMOTION_READY


def require_quality_stage_progression(current: QualityStage, target: QualityStage) -> None:
    """Enforce sequential stage progression without skipping intermediate gates."""
    cur_idx = _QUALITY_STAGE_ORDER.index(current)
    tgt_idx = _QUALITY_STAGE_ORDER.index(target)
    if tgt_idx > cur_idx + 1:
        raise ValueError(f"Cannot skip quality stages: {current.value} -> {target.value}")
