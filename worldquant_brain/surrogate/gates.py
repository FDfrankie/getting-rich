from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from worldquant_brain.surrogate.contracts import NumericGuard


def normalize_regional_metrics(meta: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not isinstance(meta, Mapping):
        return {}
    raw = (
        meta.get("corr_region_delay_metrics")
        if isinstance(meta.get("corr_region_delay_metrics"), Mapping) and meta.get("corr_region_delay_metrics")
        else (meta.get("regional_delay_metrics") if isinstance(meta.get("regional_delay_metrics"), Mapping) else {})
    )
    return {str(k): dict(v) for k, v in raw.items() if isinstance(v, Mapping)}


def check_slice_collapse(
    prev_slices: Mapping[str, Any] | None,
    new_slices: Mapping[str, Any] | None,
    *,
    min_n: int = 15,
    prev_auc_floor: float = 0.55,
    new_auc_floor: float = 0.45,
) -> tuple[bool, list[str]]:
    if not isinstance(prev_slices, Mapping) or not isinstance(new_slices, Mapping):
        return False, []
    collapsed: list[str] = []
    for sk, prev_sm in prev_slices.items():
        if not isinstance(prev_sm, Mapping):
            continue
        new_sm = new_slices.get(sk)
        if not isinstance(new_sm, Mapping):
            continue
        sn = int(NumericGuard.finite_float(new_sm.get("n"), 0.0))
        p_sauc = prev_sm.get("auc")
        n_sauc = new_sm.get("auc")
        if sn >= int(min_n) and p_sauc is not None and n_sauc is not None:
            if NumericGuard.is_finite(p_sauc) and NumericGuard.is_finite(n_sauc):
                if float(p_sauc) >= float(prev_auc_floor) and float(n_sauc) < float(new_auc_floor):
                    collapsed.append(str(sk))
    return bool(collapsed), collapsed


@dataclass(frozen=True)
class CorrGateDecision:
    accepted: bool
    reason: str
    slice_collapsed: bool
    collapsed_slices: tuple[str, ...]


def evaluate_corr_promotion(
    *,
    corr_auc: float,
    corr_brier: float,
    corr_ece: float,
    corr_within_auc: float | None,
    corr_train_n: int,
    corr_estimator_kind: str,
    corr_rd_metrics: Mapping[str, Any] | None,
    prev_meta: Mapping[str, Any] | None,
) -> CorrGateDecision:
    if not (NumericGuard.is_finite(corr_auc) and NumericGuard.is_finite(corr_brier) and NumericGuard.is_finite(corr_ece)):
        return CorrGateDecision(False, "non_finite_metric", False, ())
    if corr_within_auc is not None and not NumericGuard.is_finite(corr_within_auc):
        return CorrGateDecision(False, "non_finite_within_region_auc", False, ())
    auc_f = float(corr_auc)
    brier_f = float(corr_brier)
    ece_f = float(corr_ece)
    if auc_f < 0.65 or ece_f > 0.18:
        return CorrGateDecision(False, "below_floor_or_high_ece", False, ())
    if not isinstance(prev_meta, Mapping) or not prev_meta:
        return CorrGateDecision(True, "no_prev_meta", False, ())

    prev_ece_raw = prev_meta.get("corr_ece")
    prev_ece = float(prev_ece_raw) if prev_ece_raw is not None and NumericGuard.is_finite(prev_ece_raw) else None
    prev_brier_raw = prev_meta.get("corr_brier")
    prev_brier = float(prev_brier_raw) if prev_brier_raw is not None and NumericGuard.is_finite(prev_brier_raw) else None
    prev_est = str(prev_meta.get("estimator_kind") or "")
    prev_auc_raw = prev_meta.get("corr_auc")
    prev_auc = float(prev_auc_raw) if prev_auc_raw is not None and NumericGuard.is_finite(prev_auc_raw) else 0.0
    prev_tr_n = int(NumericGuard.finite_float(prev_meta.get("corr_train_rows"), 0.0))
    prev_wr_raw = prev_meta.get("within_region_corr_auc")
    prev_wr = float(prev_wr_raw) if prev_wr_raw is not None and NumericGuard.is_finite(prev_wr_raw) else None

    imp_ece = (prev_ece is not None) and (ece_f <= (prev_ece - 0.005))
    imp_brier = (prev_brier is not None) and (brier_f <= (prev_brier - 0.005))
    imp_auc_brier = (auc_f >= (prev_auc + 0.005)) and (prev_brier is None or brier_f <= prev_brier - 0.002)
    no_reg_ece = (prev_ece is None) or (ece_f <= (prev_ece + 0.015))
    no_reg_brier = (prev_brier is None) or (brier_f <= (prev_brier + 0.010))
    no_reg_wr = (prev_wr is None) or (corr_within_auc is None) or (float(corr_within_auc) >= prev_wr - 0.02)

    prev_rd_m = normalize_regional_metrics(prev_meta)
    slice_collapsed, collapsed = check_slice_collapse(prev_rd_m, corr_rd_metrics)
    if slice_collapsed:
        return CorrGateDecision(False, f"slice_collapsed:{','.join(collapsed)}", True, tuple(collapsed))

    fresh_non_regress = (
        int(corr_train_n) > prev_tr_n
        and auc_f >= prev_auc - 0.02
        and no_reg_ece
        and no_reg_brier
        and no_reg_wr
    )
    v5_upgrade = (
        prev_est in ("", "xgb_prior_shift", "xgb_lr_smooth_eb")
        and corr_estimator_kind in ("xgb_raw", "xgb_lr_blend_raw", "xgb_lgb_lr_blend_raw")
        and auc_f >= prev_auc - 0.04
        and ece_f <= 0.10
        and (prev_brier is None or brier_f <= prev_brier + 0.015)
        and no_reg_wr
        and (
            (prev_ece is None or ece_f <= prev_ece - 0.003)
            or (prev_wr is not None and corr_within_auc is not None and float(corr_within_auc) >= prev_wr + 0.05)
        )
    )
    auc_jump_upgrade = (
        int(corr_train_n) > prev_tr_n
        and corr_estimator_kind in ("xgb_raw", "xgb_lr_blend_raw", "xgb_lgb_lr_blend_raw")
        and auc_f >= prev_auc + 0.03
        and ece_f <= 0.10
        and no_reg_wr
    )
    if (prev_ece is None and prev_brier is None) and auc_f >= prev_auc - 0.01:
        return CorrGateDecision(True, "first_calibrated_model", False, ())
    if v5_upgrade:
        return CorrGateDecision(True, "v5_upgrade", False, ())
    if auc_jump_upgrade:
        return CorrGateDecision(True, "auc_jump_upgrade", False, ())
    if fresh_non_regress:
        return CorrGateDecision(True, "fresh_non_regress", False, ())
    if (imp_ece or imp_brier or imp_auc_brier) and no_reg_ece and no_reg_brier and no_reg_wr:
        return CorrGateDecision(True, "metric_improved", False, ())
    return CorrGateDecision(False, "no_improvement", False, ())
