from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping


_P665_SURROGATE_CONTRACTS_HARDENING = True


class NumericGuard:
    @staticmethod
    def is_finite(val: Any) -> bool:
        if val is None or isinstance(val, bool):
            return False
        try:
            f = float(val)
        except (TypeError, ValueError, OverflowError):
            return False
        return math.isfinite(f)

    @staticmethod
    def finite_float(val: Any, default: float = 0.0) -> float:
        if val is None or isinstance(val, bool):
            return float(default)
        try:
            f = float(val)
        except (TypeError, ValueError, OverflowError):
            return float(default)
        return f if math.isfinite(f) else float(default)

    @staticmethod
    def finite_prob(val: Any, default: float = 0.5) -> float:
        p = NumericGuard.finite_float(val, default)
        if p < 0.0:
            return 0.0
        if p > 1.0:
            return 1.0
        return p


@dataclass(frozen=True)
class SliceMetrics:
    key: str
    n: int
    pos_rate: float
    auc: float | None
    brier: float
    ece: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": max(0, int(NumericGuard.finite_float(self.n, 0.0))),
            "pos_rate": round(NumericGuard.finite_prob(self.pos_rate, 0.0), 4),
            "auc": round(float(self.auc), 4) if NumericGuard.is_finite(self.auc) else None,
            "brier": round(NumericGuard.finite_float(self.brier, 1.0), 4),
            "ece": round(NumericGuard.finite_float(self.ece, 1.0), 4),
        }


def verify_estimator_kind(corr_model: Any, estimator_kind: str) -> tuple[bool, str]:
    kind = str(estimator_kind or "").strip().lower()
    if corr_model is None:
        return (False, "corr_model is None") if kind else (True, "empty")
    if kind in ("xgb_lr_blend_raw", "xgb_lr_smooth_eb", "xgb_lgb_lr_blend_raw"):
        if not isinstance(corr_model, Mapping):
            return False, f"expected Mapping for {kind}, got {type(corr_model).__name__}"
        required = ("xgb", "lr", "w_xgb") if "lgb" not in kind else ("xgb", "lgb", "lr", "w_xgb", "w_lgb")
        missing = [k for k in required if k not in corr_model or corr_model.get(k) is None]
        if missing:
            return False, f"{kind} missing keys: {missing}"
        w_keys = ("w_xgb",) if "lgb" not in kind else ("w_xgb", "w_lgb")
        w_sum = 0.0
        for wk in w_keys:
            wv = corr_model.get(wk)
            if not NumericGuard.is_finite(wv):
                return False, f"{kind} non-finite weight {wk}: {wv!r}"
            wf = float(wv)
            if wf < 0.0 or wf > 1.0:
                return False, f"{kind} out-of-range weight {wk}: {wf}"
            w_sum += wf
        if w_sum > 1.0 + 1e-6:
            return False, f"{kind} blend weight sum exceeds 1.0: {w_sum:.4f}"
        return True, "ok"
    if kind in ("xgb_raw", "xgb_prior_shift"):
        tname = type(corr_model).__name__.lower()
        if "logistic" in tname:
            return False, f"claimed {kind} but got {type(corr_model).__name__}"
        if "xgb" not in tname and "booster" not in tname and "pipeline" not in tname:
            return False, f"claimed {kind} but got unexpected {type(corr_model).__name__}"
        return True, "ok"
    if kind in ("lgb_raw", "lightgbm_raw"):
        tname = type(corr_model).__name__.lower()
        if "lgbm" not in tname and "lightgbm" not in tname and "booster" not in tname:
            return False, f"claimed {kind} but got {type(corr_model).__name__}"
        return True, "ok"
    if kind.startswith("logistic"):
        tname = type(corr_model).__name__.lower()
        if "logistic" not in tname and "pipeline" not in tname and "calibrated" not in tname:
            return False, f"claimed {kind} but got {type(corr_model).__name__}"
        return True, "ok"
    return True, "unconstrained"


@dataclass(frozen=True)
class SurrogateArtifact:
    estimator_kind: str
    calibrator_kind: str
    corr_auc: float
    corr_brier: float
    corr_ece: float
    within_region_corr_auc: float | None
    corr_train_rows: int
    regional_delay_metrics: dict[str, dict[str, Any]]
    model_verified: bool
    verification_note: str

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any] | None, corr_model: Any = None) -> "SurrogateArtifact":
        p = payload if isinstance(payload, Mapping) else {}
        est = str(p.get("estimator_kind") or "")
        cal = str(p.get("calibrator_kind") or "")
        raw_rd = (
            p.get("corr_region_delay_metrics")
            if isinstance(p.get("corr_region_delay_metrics"), Mapping) and p.get("corr_region_delay_metrics")
            else (p.get("regional_delay_metrics") if isinstance(p.get("regional_delay_metrics"), Mapping) else {})
        )
        rd_copy: dict[str, dict[str, Any]] = {
            str(k): dict(v) for k, v in raw_rd.items() if isinstance(v, Mapping)
        }
        wr_raw = p.get("within_region_corr_auc")
        wr_val = NumericGuard.finite_float(wr_raw, float("nan")) if wr_raw is not None else None
        if wr_val is not None and not math.isfinite(wr_val):
            wr_val = None
        ok, note = verify_estimator_kind(corr_model, est) if corr_model is not None else (True, "meta_only")
        return cls(
            estimator_kind=est,
            calibrator_kind=cal,
            corr_auc=NumericGuard.finite_float(p.get("corr_auc"), 0.0),
            corr_brier=NumericGuard.finite_float(p.get("corr_brier"), 1.0),
            corr_ece=NumericGuard.finite_float(p.get("corr_ece"), 1.0),
            within_region_corr_auc=wr_val,
            corr_train_rows=max(0, int(NumericGuard.finite_float(p.get("corr_train_rows"), 0.0))),
            regional_delay_metrics=rd_copy,
            model_verified=ok,
            verification_note=note,
        )
