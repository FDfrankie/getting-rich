from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Generic, TypeVar

T = TypeVar("T")


def _finite_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return float(default)
    try:
        f = float(val)
    except (TypeError, ValueError):
        return float(default)
    return f if math.isfinite(f) else float(default)


@dataclass(frozen=True)
class InstrumentSpec:
    symbol: str
    tick_size: float
    step_size: float
    min_quantity: float
    min_notional: float = 5.0

    @property
    def min_qty(self) -> float:
        return self.min_quantity

    def round_price(self, price: float) -> float:
        p = max(0.0, _finite_float(price, 0.0))
        tick = _finite_float(self.tick_size, 0.0)
        if tick <= 0.0:
            return p
        return round(round(p / tick) * tick, 10)

    def round_qty(self, qty: float) -> float:
        q = max(0.0, _finite_float(qty, 0.0))
        step = _finite_float(self.step_size, 0.0)
        if step <= 0.0:
            return q
        return round(math.floor((q + 1e-12) / step) * step, 10)


@dataclass(frozen=True)
class OrderIntent:
    symbol: str
    side: str
    qty: float
    price: float | None = None
    reduce_only: bool = False
    post_only: bool = True
    tag: str = ""

    def __post_init__(self) -> None:
        sym = str(self.symbol or "").strip()
        if not sym:
            raise ValueError(f"OrderIntent symbol must be non-empty, got {self.symbol!r}")
        object.__setattr__(self, "symbol", sym)
        s = str(self.side or "").strip().upper()
        if s not in ("BUY", "SELL"):
            raise ValueError(f"Invalid order side: {self.side!r}")
        object.__setattr__(self, "side", s)
        q = _finite_float(self.qty, -1.0)
        if q < 0.0:
            raise ValueError(f"OrderIntent qty must be finite >= 0, got {self.qty!r}")
        object.__setattr__(self, "qty", q)
        if self.price is not None:
            p = _finite_float(self.price, -1.0)
            if p <= 0.0:
                raise ValueError(f"OrderIntent price must be finite > 0, got {self.price!r}")
            object.__setattr__(self, "price", p)


@dataclass
class OrderState:
    order_id: str
    symbol: str
    side: str
    target_qty: float
    filled_qty: float = 0.0
    remaining_qty: float | None = None
    status: str = "NEW"
    created_at: float = 0.0

    def __post_init__(self) -> None:
        self.side = str(self.side or "").strip().upper()
        self.target_qty = max(0.0, _finite_float(self.target_qty, 0.0))
        self.filled_qty = max(0.0, _finite_float(self.filled_qty, 0.0))
        self.status = str(self.status or "NEW").strip().upper()
        self.created_at = max(0.0, _finite_float(self.created_at, 0.0))
        if self.remaining_qty is None:
            if self.status in ("FILLED", "CANCELLED", "EXPIRED"):
                self.remaining_qty = 0.0
            else:
                self.remaining_qty = max(0.0, self.target_qty - self.filled_qty)
        else:
            self.remaining_qty = max(0.0, _finite_float(self.remaining_qty, 0.0))


@dataclass(frozen=True)
class RebalanceDecision:
    action: str
    side: str
    qty: float
    reason: str
    target_notional: float
    current_notional: float

    def __post_init__(self) -> None:
        act = str(self.action or "HOLD").strip().upper()
        object.__setattr__(self, "action", act)
        sd = str(self.side or "").strip().upper()
        object.__setattr__(self, "side", sd)
        for fld in ("qty", "target_notional", "current_notional"):
            v = getattr(self, fld)
            if isinstance(v, bool):
                raise ValueError(f"RebalanceDecision.{fld} must be finite numeric, got {v!r}")
            try:
                fv = float(v)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"RebalanceDecision.{fld} must be finite numeric, got {v!r}") from exc
            if not math.isfinite(fv):
                raise ValueError(f"RebalanceDecision.{fld} must be finite, got {v!r}")
            if fld == "qty" and fv < 0.0:
                raise ValueError(f"RebalanceDecision.qty must be >= 0, got {v!r}")
            object.__setattr__(self, fld, fv)
        if act == "SOFT_UNWIND":
            cur = float(self.current_notional)
            if abs(cur) > 1e-12:
                expected_side = "SELL" if cur > 0.0 else "BUY"
                if sd and sd != expected_side:
                    raise ValueError(f"SOFT_UNWIND side mismatch: current={cur}, side={sd}")


@dataclass(frozen=True)
class CancelResult:
    success: bool
    order_id: str
    status: str = ""
    reason: str = ""


class BoundedEventLog(Generic[T]):
    def __init__(self, maxlen: int = 1000) -> None:
        lim = int(_finite_float(maxlen, 1000.0))
        self._buf: Deque[T] = deque(maxlen=max(1, lim))

    def append(self, item: T) -> None:
        self._buf.append(item)

    def snapshot(self) -> list[T]:
        return list(self._buf)

    def __len__(self) -> int:
        return len(self._buf)
