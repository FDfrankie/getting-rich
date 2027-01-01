from __future__ import annotations

import math
from typing import Any

from crypto_trading.execution_core.contracts import (
    BoundedEventLog,
    CancelResult,
    InstrumentSpec,
    OrderIntent,
    OrderState,
)


def _finite_float_strict(value: Any, *, name: str) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(num):
        raise ValueError(f"{name} must be a finite number")
    return num


def _safe_nonneg_float(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return max(0.0, num)


def _safe_optional_nonneg_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return max(0.0, num)


def _safe_positive_int(value: Any, default: int = 1000) -> int:
    if value is None or isinstance(value, bool):
        return max(1, default)
    try:
        num = float(value)
    except (TypeError, ValueError):
        return max(1, default)
    if not math.isfinite(num):
        return max(1, default)
    return max(1, int(num))


def build_core_order_intent(
    *,
    symbol: str,
    side: str,
    qty: float,
    price: float | None = None,
    reduce_only: bool = False,
    post_only: bool = True,
    tag: str = "",
) -> OrderIntent:
    clean_qty = _finite_float_strict(qty, name="qty")
    clean_price = _finite_float_strict(price, name="price") if price is not None else None
    return OrderIntent(
        symbol=str(symbol or "").strip(),
        side=str(side or "").strip(),
        qty=clean_qty,
        price=clean_price,
        reduce_only=bool(reduce_only),
        post_only=bool(post_only),
        tag=str(tag or "").strip(),
    )


def build_core_order_state(
    *,
    order_id: str,
    symbol: str,
    side: str,
    target_qty: float,
    filled_qty: float = 0.0,
    remaining_qty: float | None = None,
    status: str = "NEW",
    created_at: float = 0.0,
) -> OrderState:
    clean_status = str(status or "").strip() or "NEW"
    return OrderState(
        order_id=str(order_id or "").strip(),
        symbol=str(symbol or "").strip(),
        side=str(side or "").strip(),
        target_qty=_safe_nonneg_float(target_qty, 0.0),
        filled_qty=_safe_nonneg_float(filled_qty, 0.0),
        remaining_qty=_safe_optional_nonneg_float(remaining_qty),
        status=clean_status,
        created_at=_safe_nonneg_float(created_at, 0.0),
    )


def build_core_cancel_result(
    *,
    success: bool,
    order_id: str,
    status: str = "",
    reason: str = "",
) -> CancelResult:
    return CancelResult(
        success=bool(success),
        order_id=str(order_id or "").strip(),
        status=str(status or "").strip(),
        reason=str(reason or "").strip(),
    )


def round_qty_for_spec(spec: InstrumentSpec, qty: float) -> float:
    clean_qty = _safe_nonneg_float(qty, 0.0)
    if spec is None or not hasattr(spec, "round_qty"):
        return clean_qty
    return _safe_nonneg_float(spec.round_qty(clean_qty), 0.0)


def make_event_log(maxlen: int = 1000) -> BoundedEventLog[dict[str, Any]]:
    return BoundedEventLog(maxlen=_safe_positive_int(maxlen, 1000))
