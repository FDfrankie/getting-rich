from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass
from enum import StrEnum
from statistics import NormalDist
from typing import Any, Mapping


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
    sr_ann = float(sharpe)
    sr = sr_ann / math.sqrt(max(1.0, float(annualization)))
    trials = max(1, int(n_trials))
    obs = max(30, int(n_obs))
    sr_var = max(1e-9, 1.0 - float(skew) * sr + ((float(kurt) - 1.0) / 4.0) * (sr ** 2))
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
        "expected_max_sr": round(float(expected_max_sr * math.sqrt(max(1.0, float(annualization)))), 6),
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
    delay_int = int(delay)
    min_sh = 1.00 if is_power_pool else (2.00 if delay_int == 0 else 1.58)
    min_fit = 1.30 if delay_int == 0 else 1.00
    max_corr = 0.50 if is_power_pool else 0.70
    return SubmissionGatePolicy(
        minimum_sharpe=min_sh,
        minimum_fitness=min_fit,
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
    _raw_delay = record.get("delay")
    if _raw_delay is None and isinstance(record.get("settings"), Mapping):
        _raw_delay = record["settings"].get("delay")
    try:
        delay_val = int(_raw_delay) if _raw_delay is not None else 1
    except (TypeError, ValueError):
        delay_val = 1

    is_cons = os.getenv("BRAIN_CONSULTANT_MODE", "false").strip().lower() in {"1", "true", "yes"}
    if policy is not None:
        p = policy
    elif is_cons:
        _reg = str(
            record.get("region")
            or (record.get("settings") or {}).get("region")
            or "USA"
        ).strip().upper() or "USA"
        p = consultant_submission_policy(
            region=_reg,
            delay=delay_val,
            is_power_pool=bool(record.get("is_power_pool")),
        )
    elif delay_val == 0:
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
    min_sharpe = max(p.minimum_sharpe, 2.00) if delay_val == 0 else p.minimum_sharpe
    min_fitness = max(p.minimum_fitness, 1.30) if delay_val == 0 else p.minimum_fitness

    if sharpe is None or sharpe < min_sharpe:
        reasons.append("SHARPE_NOT_PASSED")
    if p.minimum_margin_bps > 0.0:
        _m = _number(record, "margin_bps")
        if _m is None:
            _m_raw = _number(record, "margin")
            _m = (_m_raw * 10_000.0) if (_m_raw is not None and abs(_m_raw) < 0.5) else _m_raw
        if _m is None or _m < p.minimum_margin_bps:
            reasons.append("MARGIN_BELOW_VALUE_FACTOR_FLOOR")
    if fitness is None or fitness < min_fitness:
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

    # P81: Bailey & Lopez de Prado DSR check (optional minimum_dsr_prob threshold)
    dsr_info = compute_deflated_sharpe_ratio(
        sharpe=float(sharpe or 0.0),
        n_trials=int(record.get("n_trials") or record.get("family_trial_count") or 1),
        n_obs=int(record.get("n_obs") or 1260),
        skew=float(record.get("skew") or 0.0),
        kurt=float(record.get("kurt") or 3.0),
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
    response = dict(submit_fn(gate.alpha_id))
    accepted = bool(response.get("success")) or str(response.get("status") or "").upper() in {"SUBMITTED", "SUCCESS"}
    return {"success": accepted, "status": "SUBMITTED" if accepted else "SUBMISSION_FAILED", "brain_alpha_id": gate.alpha_id, "simulation_id": gate.simulation_id, "gate": gate.to_dict(), "raw_response": response}
