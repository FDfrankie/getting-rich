"""Stepwise Cauchy Combination Multiple Testing (JFEC 2025) for BRAIN Alpha & Crypto Grid FWER Control."""
from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Sequence

_P676_MULTIPLE_TESTING_OVERFLOW_AND_DOMAIN_GUARD = True


def cauchy_combination_pvalue(pvalues: Sequence[float], weights: Sequence[float] | None = None) -> float:
    """Liu & Xie (2020) / JFEC (2025) Cauchy Combination Test valid under arbitrary dependence."""
    _p337_marker = "P337_MULTIPLE_TESTING_SERIES_WEIGHTS_GUARD"
    _p384_marker = "P384_MULTIPLE_TESTING_NULL_ITERABLE_GUARD"
    _p411_marker = "P411_MULTIPLE_TESTING_STR_AND_WEIGHT_OVERFLOW_GUARD"
    if pvalues is None or isinstance(pvalues, (str, bytes, bytearray, Mapping)):
        return 1.0
    try:
        pvals_list = list(pvalues)
    except TypeError:
        return 1.0
    if weights is None or isinstance(weights, (str, bytes, bytearray, Mapping)):
        weights_list = None
    else:
        try:
            weights_list = list(weights)
        except TypeError:
            weights_list = None
    use_weights = weights_list is not None and len(weights_list) == len(pvals_list)
    pairs: list[tuple[float, float]] = []
    for idx, p in enumerate(pvals_list):
        if p is None or isinstance(p, bool):
            continue
        try:
            pf = float(p)
        except (TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(pf) or pf < -1e-12 or pf > 1.0 + 1e-12:
            continue
        p_clamped = min(max(pf, 1e-15), 1.0 - 1e-3)
        wf = 1.0
        if use_weights:
            w_item = weights_list[idx]
            if isinstance(w_item, bool):
                wf = 0.0
            else:
                try:
                    w_raw = float(w_item)
                    wf = max(0.0, w_raw) if math.isfinite(w_raw) else 0.0
                except (TypeError, ValueError, OverflowError):
                    wf = 0.0
        pairs.append((p_clamped, wf))
    if not pairs:
        return 1.0
    _p411_w_marker = "P411_MULTIPLE_TESTING_WEIGHT_SCALE_GUARD"
    n = len(pairs)
    max_w = max(w for _, w in pairs) if use_weights else 0.0
    if use_weights and math.isfinite(max_w) and max_w > 0.0:
        scaled_w = [w / max_w for _, w in pairs]
        w_sum = sum(scaled_w)
        norm_w = [sw / w_sum for sw in scaled_w] if (math.isfinite(w_sum) and w_sum > 0.0) else [1.0 / n] * n
    else:
        norm_w = [1.0 / n] * n
    t_stat = sum(wi * math.tan((0.5 - pi) * math.pi) for wi, (pi, _) in zip(norm_w, pairs))
    if not math.isfinite(t_stat):
        return 0.0 if t_stat > 0.0 else 1.0
    return max(0.0, min(1.0, 0.5 - math.atan(t_stat) / math.pi))


def stepwise_cauchy_fwer(pvalues: Sequence[float], *, alpha: float = 0.05) -> list[int]:
    """Step-down Cauchy FWER procedure returning indices of hypotheses surviving at family-wise level alpha."""
    if isinstance(alpha, bool):
        return []
    try:
        alpha_f = float(alpha)
    except (TypeError, ValueError, OverflowError):
        return []
    if not math.isfinite(alpha_f) or alpha_f <= 0.0:
        return []
    alpha_f = min(alpha_f, 1.0)
    _p384_step_marker = "P384_STEPWISE_CAUCHY_NULL_ITERABLE_GUARD"
    _p411_step_marker = "P411_STEPWISE_CAUCHY_STR_GUARD"
    if pvalues is None or isinstance(pvalues, (str, bytes, bytearray, Mapping)):
        return []
    try:
        pvals_list = list(pvalues)
    except TypeError:
        return []
    indexed: list[tuple[int, float]] = []
    for i, p in enumerate(pvals_list):
        if p is None or isinstance(p, bool):
            continue
        try:
            pf = float(p)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(pf) and -1e-12 <= pf <= 1.0 + 1e-12:
            indexed.append((i, min(max(pf, 1e-15), 1.0 - 1e-3)))
    indexed.sort(key=lambda kv: kv[1])
    n_idx = len(indexed)
    if n_idx == 0:
        return []
    tan_vals = [math.tan((0.5 - p) * math.pi) for _, p in indexed]
    suffix_sums = [0.0] * n_idx
    running = 0.0
    for k in range(n_idx - 1, -1, -1):
        running += tan_vals[k]
        suffix_sums[k] = running

    accepted: list[int] = []
    for k in range(n_idx):
        t_stat = suffix_sums[k] / float(n_idx - k)
        if not math.isfinite(t_stat):
            comb_p = 0.0 if t_stat > 0.0 else 1.0
        else:
            comb_p = max(0.0, min(1.0, 0.5 - math.atan(t_stat) / math.pi))
        if comb_p <= alpha_f:
            accepted.append(indexed[k][0])
        else:
            break
    return sorted(accepted)


__all__ = ["cauchy_combination_pvalue", "stepwise_cauchy_fwer"]
