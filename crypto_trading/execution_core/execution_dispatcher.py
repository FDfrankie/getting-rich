from __future__ import annotations

from typing import Any

from crypto_trading.execution_core.contracts import (
    BoundedEventLog,
    CancelResult,
    InstrumentSpec,
    OrderIntent,
    OrderState,
)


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
    return OrderIntent(
        symbol=str(symbol or ""),
        side=str(side or ""),
        qty=float(qty),
        price=float(price) if price is not None else None,
        reduce_only=bool(reduce_only),
        post_only=bool(post_only),
        tag=str(tag or ""),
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
    return OrderState(
        order_id=str(order_id or ""),
        symbol=str(symbol or ""),
        side=str(side or ""),
        target_qty=float(target_qty),
        filled_qty=float(filled_qty),
        remaining_qty=remaining_qty,
        status=str(status or "NEW"),
        created_at=float(created_at),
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
        order_id=str(order_id or ""),
        status=str(status or ""),
        reason=str(reason or ""),
    )


def round_qty_for_spec(spec: InstrumentSpec, qty: float) -> float:
    return spec.round_qty(qty)


def make_event_log(maxlen: int = 1000) -> BoundedEventLog[dict[str, Any]]:
    return BoundedEventLog(maxlen=maxlen)
