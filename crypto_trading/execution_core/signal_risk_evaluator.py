from __future__ import annotations

import math
from typing import Any

from crypto_trading.execution_core.contracts import RebalanceDecision


def evaluate_rebalance_decision(
    *,
    action: str,
    current_weight: float,
    target_weight: float,
    equity_usdt: float,
    mark_price: float,
    reason: str = "",
) -> RebalanceDecision:
    eq = float(equity_usdt) if math.isfinite(float(equity_usdt)) else 0.0
    px = float(mark_price) if math.isfinite(float(mark_price)) else 0.0
    cur_w = float(current_weight) if math.isfinite(float(current_weight)) else 0.0
    tgt_w = float(target_weight) if math.isfinite(float(target_weight)) else 0.0
    cur_n = cur_w * eq
    tgt_n = tgt_w * eq
    dw = tgt_w - cur_w
    side = "BUY" if dw > 0.0 else ("SELL" if dw < 0.0 else "")
    qty = (abs(dw) * eq / px) if px > 0.0 else 0.0
    return RebalanceDecision(
        action=str(action or "HOLD"),
        side=side,
        qty=float(qty),
        reason=str(reason or ""),
        target_notional=float(tgt_n),
        current_notional=float(cur_n),
    )


def finite_positive(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return float(default)
    try:
        fv = float(value)
    except (TypeError, ValueError):
        return float(default)
    return fv if (math.isfinite(fv) and fv > 0.0) else float(default)
