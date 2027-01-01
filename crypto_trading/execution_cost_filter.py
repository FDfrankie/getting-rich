"""Crypto Cost-Aware Decision Filter, Central Rate-Limit Budget, and Timeout-Safe Order FSM.

Implements three P0 execution safeguards:
  1. Cost-Aware No-Trade Barrier (`CostEstimate`, `evaluate_cost_barrier`):
     Separates model forecast from trade decision so gross-positive but
     cost-negative signals are rejected before hitting the exchange.
  2. Timeout-Safe Order FSM (`OrderState`, `OrderStateMachine`):
     Enforces `UNKNOWN -> RECONCILING` on `-1007 TIMEOUT` / network timeout,
     strictly preventing duplicate `create_order` retries.
  3. Central Rate-Limit Budget (`CentralRateLimitBudget`):
     Shared per-exchange weight tracker honoring HTTP 429 Retry-After and
     HTTP 418 IP-ban windows across all workers.
"""
from __future__ import annotations
import logging
_logger = logging.getLogger(__name__)

import math
import threading
import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


@dataclass(frozen=True)
class CostEstimate:
    gross_edge: float
    explicit_fee: float
    spread_cost: float
    slippage: float
    market_impact: float
    funding: float
    borrow: float
    uncertainty_buffer: float

    @property
    def estimated_total_cost(self) -> float:
        return (
            abs(self.explicit_fee)
            + abs(self.spread_cost)
            + abs(self.slippage)
            + abs(self.market_impact)
            + max(0.0, self.funding)
            + abs(self.borrow)
        )

    @property
    def net_edge(self) -> float:
        return self.gross_edge - self.estimated_total_cost - abs(self.uncertainty_buffer)


@dataclass(frozen=True)
class TradeGateDecision:
    trade_allowed: bool
    cost_estimate: CostEstimate
    minimum_edge_multiple: float
    required_net_edge: float
    reason: str


def _safe_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


def evaluate_cost_barrier(
    *,
    expected_return: float,
    explicit_fee: float = 0.0012,
    spread_cost: float = 0.0001,
    slippage: float = 0.0002,
    market_impact: float = 0.0,
    funding: float = 0.0001,
    borrow: float = 0.0,
    uncertainty_buffer: float = 0.0002,
    minimum_edge_multiple: float = 1.25,
) -> TradeGateDecision:
    """Only allow trade if expected_net_edge exceeds `minimum_edge_multiple * total_cost`."""
    parsed = {
        "expected_return": _safe_finite_float(expected_return),
        "explicit_fee": _safe_finite_float(explicit_fee),
        "spread_cost": _safe_finite_float(spread_cost),
        "slippage": _safe_finite_float(slippage),
        "market_impact": _safe_finite_float(market_impact),
        "funding": _safe_finite_float(funding),
        "borrow": _safe_finite_float(borrow),
        "uncertainty_buffer": _safe_finite_float(uncertainty_buffer),
        "minimum_edge_multiple": _safe_finite_float(minimum_edge_multiple),
    }
    if any(v is None for v in parsed.values()):
        est = CostEstimate(
            gross_edge=parsed["expected_return"] or 0.0,
            explicit_fee=parsed["explicit_fee"] or 0.0,
            spread_cost=parsed["spread_cost"] or 0.0,
            slippage=parsed["slippage"] or 0.0,
            market_impact=parsed["market_impact"] or 0.0,
            funding=parsed["funding"] or 0.0,
            borrow=parsed["borrow"] or 0.0,
            uncertainty_buffer=parsed["uncertainty_buffer"] or 0.0,
        )
        return TradeGateDecision(
            trade_allowed=False,
            cost_estimate=est,
            minimum_edge_multiple=parsed["minimum_edge_multiple"] or 0.0,
            required_net_edge=float("inf"),
            reason="NO_TRADE_NON_FINITE_INPUT",
        )

    mult = parsed["minimum_edge_multiple"]
    assert mult is not None
    est = CostEstimate(
        gross_edge=parsed["expected_return"],
        explicit_fee=parsed["explicit_fee"],
        spread_cost=parsed["spread_cost"],
        slippage=parsed["slippage"],
        market_impact=parsed["market_impact"],
        funding=parsed["funding"],
        borrow=parsed["borrow"],
        uncertainty_buffer=parsed["uncertainty_buffer"],
    )
    if mult < 0.0:
        return TradeGateDecision(
            trade_allowed=False,
            cost_estimate=est,
            minimum_edge_multiple=mult,
            required_net_edge=float("inf"),
            reason="NO_TRADE_NEGATIVE_EDGE_MULTIPLE",
        )
    req = mult * est.estimated_total_cost
    allowed = est.net_edge > req
    reason = "EDGE_CLEARS_COST_BARRIER" if allowed else f"NO_TRADE_COST_BARRIER(net={est.net_edge:.5f}<=req={req:.5f})"
    return TradeGateDecision(
        trade_allowed=allowed,
        cost_estimate=est,
        minimum_edge_multiple=mult,
        required_net_edge=req,
        reason=reason,
    )


class OrderState(StrEnum):
    CREATED = "CREATED"
    SENT = "SENT"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCEL_PENDING = "CANCEL_PENDING"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"
    UNKNOWN = "UNKNOWN"
    RECONCILING = "RECONCILING"


_ALLOWED_TRANSITIONS: dict[OrderState, frozenset[OrderState]] = {
    OrderState.CREATED: frozenset({OrderState.SENT, OrderState.REJECTED, OrderState.CANCELLED, OrderState.UNKNOWN}),
    OrderState.SENT: frozenset({OrderState.ACKNOWLEDGED, OrderState.PARTIALLY_FILLED, OrderState.FILLED, OrderState.REJECTED, OrderState.EXPIRED, OrderState.UNKNOWN}),
    OrderState.ACKNOWLEDGED: frozenset({OrderState.PARTIALLY_FILLED, OrderState.FILLED, OrderState.CANCEL_PENDING, OrderState.CANCELLED, OrderState.EXPIRED, OrderState.UNKNOWN}),
    OrderState.PARTIALLY_FILLED: frozenset({OrderState.PARTIALLY_FILLED, OrderState.FILLED, OrderState.CANCEL_PENDING, OrderState.CANCELLED, OrderState.EXPIRED, OrderState.UNKNOWN}),
    OrderState.CANCEL_PENDING: frozenset({OrderState.CANCELLED, OrderState.FILLED, OrderState.EXPIRED, OrderState.UNKNOWN}),
    OrderState.UNKNOWN: frozenset({OrderState.RECONCILING}),
    OrderState.RECONCILING: frozenset({OrderState.ACKNOWLEDGED, OrderState.PARTIALLY_FILLED, OrderState.FILLED, OrderState.CANCELLED, OrderState.REJECTED, OrderState.EXPIRED, OrderState.UNKNOWN}),
    OrderState.EXPIRED: frozenset({OrderState.UNKNOWN}),
    OrderState.FILLED: frozenset(),
    OrderState.CANCELLED: frozenset(),
    OrderState.REJECTED: frozenset(),
}


@dataclass
class OrderRecord:
    client_order_id: str
    symbol: str
    side: str
    qty: float
    state: OrderState = OrderState.CREATED
    exchange_order_id: str | None = None
    history: list[str] = field(default_factory=list)

    def transition(self, target: OrderState | str, note: str = "") -> None:
        if isinstance(target, str) and not isinstance(target, OrderState):
            try:
                target = OrderState(target.strip().upper())
            except ValueError as exc:
                raise ValueError(f"Illegal order transition {self.state.value} -> {target!r} ({note})") from exc
        if target not in _ALLOWED_TRANSITIONS[self.state]:
            raise ValueError(f"Illegal order transition {self.state.value} -> {target.value} ({note})")
        self.history.append(f"{self.state.value}->{target.value}:{note}")
        self.state = target

    def on_timeout(self, error_code: str = "-1007") -> None:
        """Handle Binance -1007 TIMEOUT / network timeout safely without retrying create_order."""
        if self.state == OrderState.UNKNOWN:
            self.history.append(f"UNKNOWN->UNKNOWN:timeout:{error_code}")
            return
        if self.state in (OrderState.FILLED, OrderState.CANCELLED, OrderState.REJECTED):
            self.history.append(f"{self.state.value}->{self.state.value}:ignored_late_timeout:{error_code}")
            return
        self.transition(OrderState.UNKNOWN, f"timeout:{error_code}")

    def begin_reconciliation(self) -> None:
        if self.state == OrderState.RECONCILING:
            self.history.append("RECONCILING->RECONCILING:query_order_or_user_stream")
            return
        self.transition(OrderState.RECONCILING, "query_order_or_user_stream")

    @property
    def can_create_replacement_order(self) -> bool:
        """Never allow creating a replacement order while original is UNKNOWN or RECONCILING."""
        return self.state in (OrderState.REJECTED, OrderState.CANCELLED, OrderState.EXPIRED)


class CentralRateLimitBudget:
    """Thread-safe shared API weight & 429/418 backoff budget per exchange."""

    def __init__(self, exchange: str, weight_limit_per_min: int = 1200) -> None:
        self.exchange = str(exchange or "UNKNOWN").strip().upper() or "UNKNOWN"
        parsed_limit = 1200
        if not isinstance(weight_limit_per_min, bool):
            try:
                _wl = float(weight_limit_per_min)
                if math.isfinite(_wl):
                    parsed_limit = max(1, int(_wl))
            except (TypeError, ValueError, OverflowError):
                parsed_limit = 1200
        self.weight_limit = parsed_limit
        self._lock = threading.Lock()
        self.used_weight: int = 0
        self._window_start: float | None = None
        self.retry_after_until: float = 0.0
        self.banned_until: float = 0.0

    def _rollover_window_locked(self, t: float) -> None:
        if self._window_start is None:
            self._window_start = t
        elif (t - self._window_start) >= 60.0:
            self.used_weight = 0
            self._window_start = t

    def can_spend(self, weight: int = 1, *, now: float | None = None, reserve: bool = True) -> tuple[bool, float]:
        t = time.monotonic()
        if now is not None and not isinstance(now, bool):
            try:
                cand_t = float(now)
                if math.isfinite(cand_t):
                    t = cand_t
            except (TypeError, ValueError) as _exc_l243:
                _logger.debug("Suppressed %s at execution_cost_filter.py:243: %s", type(_exc_l243).__name__, _exc_l243)
        wf = _safe_finite_float(weight)
        if wf is None or wf < 0.0:
            _logger.debug("Rejected invalid rate-limit weight=%r for %s", weight, self.exchange)
            return False, 1.0
        w = int(math.ceil(wf)) if wf > 0.0 else 0
        with self._lock:
            self._rollover_window_locked(t)
            if t < self.banned_until:
                return False, self.banned_until - t
            if t < self.retry_after_until:
                return False, self.retry_after_until - t
            if self.used_weight + w > self.weight_limit:
                raw_rem = 60.0 - (t - self._window_start) if self._window_start is not None else 5.0
                wait_sec = max(0.1, min(60.0, raw_rem))
                return False, wait_sec
            if reserve and w > 0:
                self.used_weight += w
            return True, 0.0

    def reserve(self, weight: int = 1, *, now: float | None = None) -> tuple[bool, float]:
        """Atomically check and deduct API weight from the current 60s window."""
        return self.can_spend(weight, now=now, reserve=True)

    def record_response(
        self,
        *,
        status_code: int,
        used_weight_header: int | str | None = None,
        retry_after_seconds: float | None = None,
        now: float | None = None,
    ) -> None:
        t = time.monotonic()
        if now is not None and not isinstance(now, bool):
            try:
                _cand_t = float(now)
                if math.isfinite(_cand_t):
                    t = _cand_t
            except (TypeError, ValueError) as _exc_l285:
                _logger.debug("Suppressed %s at execution_cost_filter.py:285: %s", type(_exc_l285).__name__, _exc_l285)
        ra = _safe_finite_float(retry_after_seconds)
        parsed_weight: int | None = None
        if used_weight_header is not None and not isinstance(used_weight_header, bool):
            try:
                fw = float(used_weight_header)
                if math.isfinite(fw):
                    parsed_weight = max(0, int(fw))
            except (TypeError, ValueError, OverflowError):
                parsed_weight = None
        parsed_status = 0
        if not isinstance(status_code, bool) and status_code is not None:
            try:
                st_f = float(status_code)
                if math.isfinite(st_f):
                    parsed_status = int(st_f)
            except (TypeError, ValueError, OverflowError):
                parsed_status = 0
        with self._lock:
            self._rollover_window_locked(t)
            if parsed_weight is not None:
                self.used_weight = max(self.used_weight, parsed_weight)
            if parsed_status == 429:
                wait = max(1.0, ra if (ra is not None and ra > 0.0) else 30.0)
                self.retry_after_until = max(self.retry_after_until, t + wait)
            elif parsed_status == 418:
                wait = max(120.0, ra if (ra is not None and ra > 0.0) else 300.0)
                self.banned_until = max(self.banned_until, t + wait)


BITUNIX_STATUS_MAP: dict[str, OrderState] = {
    "INIT": OrderState.CREATED,
    "NEW": OrderState.ACKNOWLEDGED,
    "PART_FILLED": OrderState.PARTIALLY_FILLED,
    "PARTIALLY_FILLED": OrderState.PARTIALLY_FILLED,
    "PART_FILLED_CANCELED": OrderState.CANCELLED,
    "PARTIALLY_CANCELED": OrderState.CANCELLED,
    "CANCELED": OrderState.CANCELLED,
    "CANCELLED": OrderState.CANCELLED,
    "REJECTED": OrderState.REJECTED,
    "FILLED": OrderState.FILLED,
    "EXPIRED": OrderState.EXPIRED,
}


def map_bitunix_order_status(raw_status: str) -> OrderState:
    return BITUNIX_STATUS_MAP.get(str(raw_status or "").upper().strip(), OrderState.UNKNOWN)


USDT_M_MAKER_FEE_ONE_WAY = 0.0002
USDT_M_TAKER_FEE_ONE_WAY = 0.0005
USDT_M_BNB_DISCOUNT_MULT = 0.90

BITUNIX_MAKER_FEE_ONE_WAY = 0.0002
BITUNIX_TAKER_FEE_ONE_WAY = 0.0006
EXCHANGE_FEE_TABLE: dict[str, dict[str, float]] = {
    "binance": {"maker": USDT_M_MAKER_FEE_ONE_WAY, "taker": USDT_M_TAKER_FEE_ONE_WAY},
    "bitunix": {"maker": BITUNIX_MAKER_FEE_ONE_WAY, "taker": BITUNIX_TAKER_FEE_ONE_WAY},
}


def estimate_usdt_roundtrip_fee(
    *,
    entry_mode: str = "maker",
    exit_mode: str = "maker",
    use_bnb_discount: bool = True,
    exchange: str = "binance",
) -> float:
    """Return total round-trip explicit fee ratio for Binance/Bitunix USDT-M perpetuals."""
    ex_key = str(exchange or "binance").strip().lower()
    fees = EXCHANGE_FEE_TABLE.get(ex_key, EXCHANGE_FEE_TABLE["binance"])
    e_fee = fees["maker"] if str(entry_mode or "").strip().lower() == "maker" else fees["taker"]
    x_fee = fees["maker"] if str(exit_mode or "").strip().lower() == "maker" else fees["taker"]
    total = e_fee + x_fee
    if use_bnb_discount and ex_key == "binance":
        total *= USDT_M_BNB_DISCOUNT_MULT
    return round(total, 8)


def recommend_execution_mode(
    *,
    is_urgent_exit: bool = False,
    is_stop_loss: bool = False,
    spread_bps: float | None = None,
    expected_return: float | None = None,
) -> tuple[str, bool, str]:
    """Select Maker Post-Only (LIMIT/GTX) for non-urgent orders; IOC MARKET only on urgent exits."""
    if is_urgent_exit or is_stop_loss:
        return "MARKET", False, "IOC"
    sp = _safe_finite_float(spread_bps)
    er = _safe_finite_float(expected_return)
    if sp is not None and 0.0 <= sp <= 1.0 and er is not None and er >= 0.0080:
        return "MARKET", False, "IOC"
    return "LIMIT", True, "GTX"


_P430_COST_BARRIER_FEE_CAP_AND_REGIME_SCALE = True
_P634_EXECUTION_COST_FILTER_HARDENING = True
_P693_COST_FILTER_REGIME_AND_FSM_HARDENING = True


def evaluate_usdt_cost_barrier(
    *,
    expected_return: float,
    entry_mode: str = "maker",
    exit_mode: str = "maker",
    use_bnb_discount: bool = False,
    spread_cost: float | None = None,
    slippage: float | None = None,
    funding: float = 0.0001,
    uncertainty_buffer: float = 0.00015,
    minimum_edge_multiple: float = 1.25,
    exchange: str = "binance",
    max_fee_to_gross_ratio: float | None = 0.35,
    regime_edge_multiplier: float = 1.0,
) -> TradeGateDecision:
    """USDT-M fee-calibrated no-trade barrier (Maker 4 bps RT vs Taker 10-12 bps RT)."""
    rt_fee = estimate_usdt_roundtrip_fee(
        entry_mode=entry_mode,
        exit_mode=exit_mode,
        use_bnb_discount=use_bnb_discount,
        exchange=exchange,
    )
    is_maker_entry = str(entry_mode or "").strip().lower() == "maker"
    is_maker_exit = str(exit_mode or "").strip().lower() == "maker"
    is_both_maker = is_maker_entry and is_maker_exit
    eff_spread = 0.00005 if (spread_cost is None and is_both_maker) else (0.00015 if spread_cost is None else spread_cost)
    eff_slip = 0.00005 if (slippage is None and is_both_maker) else (0.00030 if slippage is None else slippage)
    raw_regime_mult = _safe_finite_float(regime_edge_multiplier)
    if raw_regime_mult is None or raw_regime_mult <= 0.0:
        est = CostEstimate(
            gross_edge=_safe_finite_float(expected_return) or 0.0,
            explicit_fee=rt_fee,
            spread_cost=_safe_finite_float(eff_spread) or 0.0,
            slippage=_safe_finite_float(eff_slip) or 0.0,
            market_impact=0.0,
            funding=_safe_finite_float(funding) or 0.0,
            borrow=0.0,
            uncertainty_buffer=_safe_finite_float(uncertainty_buffer) or 0.0,
        )
        return TradeGateDecision(
            trade_allowed=False,
            cost_estimate=est,
            minimum_edge_multiple=_safe_finite_float(minimum_edge_multiple) or 0.0,
            required_net_edge=float("inf"),
            reason="NO_TRADE_INVALID_REGIME_MULTIPLIER",
        )
    eff_regime_mult = raw_regime_mult if raw_regime_mult > 1.0 else 1.0
    parsed_min_mult = _safe_finite_float(minimum_edge_multiple)
    eff_edge_multiple = (parsed_min_mult * eff_regime_mult) if parsed_min_mult is not None else float("nan")
    dec = evaluate_cost_barrier(
        expected_return=expected_return,
        explicit_fee=rt_fee,
        spread_cost=eff_spread,
        slippage=eff_slip,
        funding=funding,
        uncertainty_buffer=uncertainty_buffer,
        minimum_edge_multiple=eff_edge_multiple,
    )
    if dec.trade_allowed and max_fee_to_gross_ratio is not None:
        cap_ratio = _safe_finite_float(max_fee_to_gross_ratio)
        gross_val = _safe_finite_float(expected_return)
        if cap_ratio is None or cap_ratio <= 0.0:
            return TradeGateDecision(
                trade_allowed=False,
                cost_estimate=dec.cost_estimate,
                minimum_edge_multiple=dec.minimum_edge_multiple,
                required_net_edge=float("inf"),
                reason="NO_TRADE_INVALID_FEE_CAP",
            )
        if gross_val is not None and gross_val > 0.0:
            fee_ratio = abs(dec.cost_estimate.explicit_fee) / gross_val
            if fee_ratio > cap_ratio:
                return TradeGateDecision(
                    trade_allowed=False,
                    cost_estimate=dec.cost_estimate,
                    minimum_edge_multiple=dec.minimum_edge_multiple,
                    required_net_edge=dec.required_net_edge,
                    reason=f"NO_TRADE_FEE_TO_GROSS_RATIO({fee_ratio:.2%}>{cap_ratio:.0%})",
                )
    return dec
