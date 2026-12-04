from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any, Mapping


REQUIRED_OVERFIT_4GATES: tuple[str, ...] = (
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
        cap = int(env_max) if env_max else default_cap
    else:
        cap = int(base_cap)
    cap = max(0, cap)
    rollout_raw = os.getenv("BRAIN_ROLLOUT_DAILY_CAP", "").strip()
    if rollout_raw:
        try:
            rollout_cap = int(rollout_raw)
            if rollout_cap >= 0:
                cap = min(cap, rollout_cap)
        except ValueError:
            pass
    return cap


def verify_four_gate_overfit_probe(record: Mapping[str, Any]) -> tuple[bool, tuple[str, ...]]:
    """Verify all 4 Consultant Overfit Probe gates pass for reserve activation candidates."""
    probes = record.get("overfit_probes") or record.get("overfit_probe_summary") or record.get("overfit_4gate_summary")
    if isinstance(probes, Mapping):
        if probes.get("all_passed") is True:
            return True, ()
        failed: list[str] = []
        gates = probes.get("gates") if isinstance(probes.get("gates"), Mapping) else probes
        for g in REQUIRED_OVERFIT_4GATES:
            val = gates.get(g)
            passed = val.get("passed") if isinstance(val, Mapping) else val
            if passed is not True:
                failed.append(g)
        return len(failed) == 0, tuple(failed)
    if isinstance(probes, list) and len(probes) >= 4:
        passed_names = {
            str(p.get("gate") or p.get("name") or "").strip().lower()
            for p in probes
            if isinstance(p, Mapping) and p.get("passed") is True
        }
        if all(g in passed_names for g in REQUIRED_OVERFIT_4GATES) or len(
            [p for p in probes if isinstance(p, Mapping) and p.get("passed") is True]
        ) >= 4:
            return True, ()
    return False, REQUIRED_OVERFIT_4GATES


class GateVerdict(StrEnum):
    PASS = "PASS"
    BLOCK = "BLOCK"
    WAIT = "WAIT"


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
    require_official_source: bool = True
    require_official_checks: bool = True
    require_good_ready_for_automatic_submit: bool = False


def consultant_submission_policy(region: str = "USA", *, delay: int = 1, is_power_pool: bool = False) -> SubmissionGatePolicy:
    """P78: Official Consultant Value-Factor & Regional SubmissionGatePolicy."""
    reg = str(region or "USA").strip().upper()
    max_to = 0.40 if reg == "IND" else 0.30
    min_sh = 1.00 if is_power_pool else (2.00 if int(delay) == 0 else 1.58)
    max_corr = 0.50 if is_power_pool else 0.70
    return SubmissionGatePolicy(
        minimum_sharpe=min_sh,
        minimum_fitness=1.00,
        minimum_turnover=0.01,
        maximum_turnover=max_to,
        minimum_margin_bps=5.0,
        maximum_self_correlation=max_corr,
        preferred_self_correlation=0.30 if is_power_pool else 0.45,
        maximum_instrument_weight=0.10,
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
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def evaluate_pre_submission(
    record: Mapping[str, Any],
    *,
    policy: SubmissionGatePolicy | None = None,
    automatic: bool = False,
) -> SubmissionGateResult:
    if policy is not None:
        p = policy
    elif str(record.get("delay", "")).strip() == "0" or record.get("delay") == 0:
        p = SubmissionGatePolicy(minimum_sharpe=2.0, minimum_fitness=1.30)
    else:
        p = SubmissionGatePolicy()
    reasons: list[str] = []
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
    try:
        delay_val = int(record.get("delay", 1))
    except (TypeError, ValueError):
        delay_val = 1
    min_sharpe = max(p.minimum_sharpe, 2.00) if delay_val == 0 else p.minimum_sharpe

    if sharpe is None or sharpe < min_sharpe:
        reasons.append("SHARPE_NOT_PASSED")
    if p.minimum_margin_bps > 0.0:
        _m = _number(record, "margin_bps")
        if _m is None:
            _m_raw = _number(record, "margin")
            _m = (_m_raw * 10_000.0) if (_m_raw is not None and 0.0 <= _m_raw <= 0.1) else _m_raw
        if _m is None or _m < p.minimum_margin_bps:
            reasons.append("MARGIN_BELOW_VALUE_FACTOR_FLOOR")
    if fitness is None or fitness < p.minimum_fitness:
        reasons.append("FITNESS_NOT_PASSED")
    if turnover is None:
        reasons.append("TURNOVER_NOT_PASSED")
    else:
        norm_to = turnover / 100.0 if 2.0 < turnover <= 70.0 else turnover
        if not (p.minimum_turnover <= norm_to <= p.maximum_turnover):
            reasons.append("TURNOVER_NOT_PASSED")
    corr_cap = 0.50 if bool(record.get("is_power_pool")) else p.maximum_self_correlation
    if self_corr is None:
        reasons.append("SELF_CORRELATION_NOT_VERIFIED")
    elif self_corr >= corr_cap:
        reasons.append("SELF_CORRELATION_NOT_PASSED")
    if prod_corr is not None and prod_corr >= 0.70:
        reasons.append("PROD_CORRELATION_NOT_PASSED")

    official_checks_verified = bool(
        record.get("is_checks_passed") is True or str(record.get("is_check_status") or "").upper() == "PASS"
    )
    if max_weight is None:
        if not official_checks_verified:
            reasons.append("MAX_WEIGHT_NOT_VERIFIED")
    elif max_weight >= p.maximum_instrument_weight:
        reasons.append("MAX_WEIGHT_NOT_PASSED")

    if p.require_official_checks and not official_checks_verified:
        for key, code in (
            ("weight_test_passed", "WEIGHT_TEST_NOT_PASSED"),
            ("sub_universe_passed", "SUB_UNIVERSE_TEST_NOT_PASSED"),
            ("bias_test_passed", "BIAS_TEST_NOT_PASSED"),
        ):
            if record.get(key) is not True:
                reasons.append(code)

    is_reserve_activation = bool(record.get("is_consultant_reserve")) or (
        str(record.get("source") or "").strip().upper() == "CONSULTANT_RESERVE_LADDER"
    )
    if is_reserve_activation:
        probe_ok, missing_gates = verify_four_gate_overfit_probe(record)
        if not probe_ok:
            reasons.append("OVERFIT_4GATE_PROBE_NOT_PASSED:" + ",".join(missing_gates))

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
    gate = evaluate_pre_submission(record, policy=policy, automatic=automatic)
    if not gate.eligible:
        return {"success": False, "status": "BLOCKED", "error": "PRE_SUBMISSION_GATE_FAILED", "gate": gate.to_dict()}
    response = dict(submit_fn(gate.alpha_id))
    accepted = bool(response.get("success")) or str(response.get("status") or "").upper() in {"SUBMITTED", "SUCCESS"}
    return {"success": accepted, "status": "SUBMITTED" if accepted else "SUBMISSION_FAILED", "brain_alpha_id": gate.alpha_id, "simulation_id": gate.simulation_id, "gate": gate.to_dict(), "raw_response": response}
