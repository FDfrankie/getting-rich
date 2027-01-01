from __future__ import annotations

from worldquant_brain.surrogate.calibration import (
    EmpiricalBayesSliceCalibrator,
    MonotonicTemperatureCalibrator,
    compute_brier_and_ece,
    extract_fold_safe_crowding_features,
)
from worldquant_brain.surrogate.contracts import (
    NumericGuard,
    SliceMetrics,
    SurrogateArtifact,
    verify_estimator_kind,
)
from worldquant_brain.surrogate.features import (
    AST_CORR_FEATURE_NAMES,
    build_ast_feature_matrix,
    extract_ast_corr_features,
)
from worldquant_brain.surrogate.gates import (
    CorrGateDecision,
    check_slice_collapse,
    evaluate_corr_promotion,
    normalize_regional_metrics,
)

__all__ = [
    "AST_CORR_FEATURE_NAMES",
    "CorrGateDecision",
    "EmpiricalBayesSliceCalibrator",
    "MonotonicTemperatureCalibrator",
    "NumericGuard",
    "SliceMetrics",
    "SurrogateArtifact",
    "build_ast_feature_matrix",
    "check_slice_collapse",
    "compute_brier_and_ece",
    "evaluate_corr_promotion",
    "extract_ast_corr_features",
    "extract_fold_safe_crowding_features",
    "normalize_regional_metrics",
    "verify_estimator_kind",
]
