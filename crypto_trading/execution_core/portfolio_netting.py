from __future__ import annotations

import math
from typing import Any, Mapping

_P618_PORTFOLIO_NETTING = True


def compute_regime_adaptive_deadband(
    regime_name: str,
    *,
    trend_deadband: float = 0.04,
    transition_deadband: float = 0.06,
    chop_deadband: float = 0.08,
) -> float:
    reg = str(regime_name or "TRANSITION").strip().upper()
    if reg == "CHOP_RANGE":
        return max(0.0, float(chop_deadband))
    if "TREND" in reg:
        return max(0.0, float(trend_deadband))
    return max(0.0, float(transition_deadband))


def apply_chop_regime_dampening(
    net_weights: Mapping[str, float],
    regime_name: str,
    *,
    chop_scale: float = 0.70,
    max_same_side_gross_in_chop: float = 0.60,
) -> tuple[dict[str, float], dict[str, Any]]:
    clean: dict[str, float] = {}
    for sym, w in (net_weights or {}).items():
        if isinstance(w, bool) or w is None:
            continue
        try:
            fv = float(w)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(fv) and abs(fv) > 1e-9:
            clean[str(sym)] = fv
    reg = str(regime_name or "TRANSITION").strip().upper()
    meta: dict[str, Any] = {
        "regime": reg,
        "chop_dampening_applied": False,
        "scale_factor": 1.0,
        "rebalance_deadband": compute_regime_adaptive_deadband(reg),
        "long_gross": round(sum(v for v in clean.values() if v > 0.0), 6),
        "short_gross": round(sum(abs(v) for v in clean.values() if v < 0.0), 6),
    }
    if reg != "CHOP_RANGE" or not clean:
        return clean, meta
    safe_scale = min(1.0, max(0.1, float(chop_scale)))
    scaled = {s: v * safe_scale for s, v in clean.items()}
    eff_scale = safe_scale
    long_g = sum(v for v in scaled.values() if v > 0.0)
    short_g = sum(abs(v) for v in scaled.values() if v < 0.0)
    same_side_cap = max(0.1, float(max_same_side_gross_in_chop))
    dominant = max(long_g, short_g)
    if dominant > same_side_cap and dominant > 1e-9:
        conc_scale = same_side_cap / dominant
        scaled = {s: round(v * conc_scale, 6) for s, v in scaled.items()}
        eff_scale *= conc_scale
        meta["concentration_capped"] = True
    else:
        scaled = {s: round(v, 6) for s, v in scaled.items()}
        meta["concentration_capped"] = False
    meta["chop_dampening_applied"] = True
    meta["scale_factor"] = round(eff_scale, 4)
    meta["long_gross"] = round(sum(v for v in scaled.values() if v > 0.0), 6)
    meta["short_gross"] = round(sum(abs(v) for v in scaled.values() if v < 0.0), 6)
    return scaled, meta
