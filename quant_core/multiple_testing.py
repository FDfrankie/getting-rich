"""Stepwise Cauchy Combination Multiple Testing (JFEC 2025) for BRAIN Alpha & Crypto Grid FWER Control."""
from __future__ import annotations

import math
from typing import Sequence


def cauchy_combination_pvalue(pvalues: Sequence[float], weights: Sequence[float] | None = None) -> float:
    """Liu & Xie (2020) / JFEC (2025) Cauchy Combination Test valid under arbitrary dependence."""
    clean = [min(max(float(p), 1e-15), 1.0 - 1e-15) for p in pvalues if p is not None and math.isfinite(float(p))]
    if not clean:
        return 1.0
    n = len(clean)
    if weights is None or len(weights) != n:
        w = [1.0 / n] * n
    else:
        w_sum = sum(max(0.0, float(x)) for x in weights)
        w = [max(0.0, float(x)) / w_sum for x in weights] if w_sum > 0 else [1.0 / n] * n
    t_stat = sum(wi * math.tan((0.5 - pi) * math.pi) for wi, pi in zip(w, clean))
    return max(0.0, min(1.0, 0.5 - math.atan(t_stat) / math.pi))


def stepwise_cauchy_fwer(pvalues: Sequence[float], *, alpha: float = 0.05) -> list[int]:
    """Step-down Cauchy FWER procedure returning indices of hypotheses surviving at family-wise level alpha."""
    indexed = [
        (i, min(max(float(p), 1e-15), 1.0 - 1e-15))
        for i, p in enumerate(pvalues)
        if p is not None and math.isfinite(float(p))
    ]
    indexed.sort(key=lambda kv: kv[1])
    accepted: list[int] = []
    for k in range(len(indexed)):
        rem_p = [p for _, p in indexed[k:]]
        comb_p = cauchy_combination_pvalue(rem_p)
        if comb_p <= alpha:
            accepted.append(indexed[k][0])
        else:
            break
    return sorted(accepted)


__all__ = ["cauchy_combination_pvalue", "stepwise_cauchy_fwer"]
