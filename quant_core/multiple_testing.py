"""Stepwise Cauchy Combination Multiple Testing (JFEC 2025) for BRAIN Alpha & Crypto Grid FWER Control."""
from __future__ import annotations

import math
from typing import Sequence


def cauchy_combination_pvalue(pvalues: Sequence[float], weights: Sequence[float] | None = None) -> float:
    """Liu & Xie (2020) / JFEC (2025) Cauchy Combination Test valid under arbitrary dependence."""
    use_weights = weights is not None and len(weights) == len(pvalues)
    pairs: list[tuple[float, float]] = []
    for idx, p in enumerate(pvalues):
        if p is None:
            continue
        try:
            pf = float(p)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(pf):
            continue
        p_clamped = min(max(pf, 1e-15), 1.0 - 1e-15)
        wf = 1.0
        if use_weights:
            try:
                w_raw = float(weights[idx])  # type: ignore[index]
                wf = max(0.0, w_raw) if math.isfinite(w_raw) else 0.0
            except (TypeError, ValueError):
                wf = 0.0
        pairs.append((p_clamped, wf))
    if not pairs:
        return 1.0
    n = len(pairs)
    w_sum = sum(w for _, w in pairs)
    norm_w = [w / w_sum for _, w in pairs] if (use_weights and w_sum > 0.0) else [1.0 / n] * n
    t_stat = sum(wi * math.tan((0.5 - pi) * math.pi) for wi, (pi, _) in zip(norm_w, pairs))
    if not math.isfinite(t_stat):
        return 0.0 if t_stat > 0.0 else 1.0
    return max(0.0, min(1.0, 0.5 - math.atan(t_stat) / math.pi))


def stepwise_cauchy_fwer(pvalues: Sequence[float], *, alpha: float = 0.05) -> list[int]:
    """Step-down Cauchy FWER procedure returning indices of hypotheses surviving at family-wise level alpha."""
    try:
        alpha_f = float(alpha)
    except (TypeError, ValueError):
        return []
    if not math.isfinite(alpha_f) or alpha_f <= 0.0:
        return []
    alpha_f = min(alpha_f, 1.0)
    indexed: list[tuple[int, float]] = []
    for i, p in enumerate(pvalues):
        if p is None:
            continue
        try:
            pf = float(p)
        except (TypeError, ValueError):
            continue
        if math.isfinite(pf):
            indexed.append((i, min(max(pf, 1e-15), 1.0 - 1e-15)))
    indexed.sort(key=lambda kv: kv[1])
    accepted: list[int] = []
    for k in range(len(indexed)):
        rem_p = [p for _, p in indexed[k:]]
        comb_p = cauchy_combination_pvalue(rem_p)
        if comb_p <= alpha_f:
            accepted.append(indexed[k][0])
        else:
            break
    return sorted(accepted)


__all__ = ["cauchy_combination_pvalue", "stepwise_cauchy_fwer"]
