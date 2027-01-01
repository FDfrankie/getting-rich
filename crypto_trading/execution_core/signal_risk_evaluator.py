from __future__ import annotations

import math
from typing import Any

from crypto_trading.execution_core.contracts import RebalanceDecision


def _safe_finite_float(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return float(default)
    try:
        fv = float(value)
    except (TypeError, ValueError):
        return float(default)
    return fv if math.isfinite(fv) else float(default)


def evaluate_rebalance_decision(
    *,
    action: str,
    current_weight: float,
    target_weight: float,
    equity_usdt: float,
    mark_price: float,
    reason: str = "",
) -> RebalanceDecision:
    eq = finite_positive(equity_usdt, 0.0)
    px = finite_positive(mark_price, 0.0)
    cur_w = _safe_finite_float(current_weight, 0.0)
    tgt_w = _safe_finite_float(target_weight, 0.0)
    cur_n = cur_w * eq
    tgt_n = tgt_w * eq
    dw = tgt_w - cur_w
    qty = (abs(dw) * eq / px) if (eq > 0.0 and px > 0.0) else 0.0
    if not math.isfinite(qty) or qty <= 0.0:
        qty = 0.0
        side = ""
    else:
        side = "BUY" if dw > 0.0 else ("SELL" if dw < 0.0 else "")
    return RebalanceDecision(
        action=str(action or "HOLD"),
        side=side,
        qty=float(qty),
        reason=str(reason or ""),
        target_notional=float(tgt_n),
        current_notional=float(cur_n),
    )


def finite_positive(value: Any, default: float = 0.0) -> float:
    fallback = _safe_finite_float(default, 0.0)
    if fallback < 0.0:
        fallback = 0.0
    if value is None or isinstance(value, bool):
        return fallback
    try:
        fv = float(value)
    except (TypeError, ValueError):
        return fallback
    return fv if (math.isfinite(fv) and fv > 0.0) else fallback
