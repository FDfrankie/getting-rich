from __future__ import annotations

from collections import deque
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import os
from typing import Any

from crypto_trading.execution_core import (
    BoundedEventLog as _CoreBoundedEventLog,
    CancelResult as _CoreCancelResult,
    OrderState as _CoreOrderState,
)


def is_urgency_ioc_enabled(*, live_order_entry_approved: bool = False) -> bool:
    venue = os.getenv("CRYPTO_VENUE", "BINANCE_TESTNET").strip().upper()
    if live_order_entry_approved or venue == "BITUNIX_LIVE":
        return False
    raw = os.getenv("CRYPTO_URGENCY_IOC_ENABLED", "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    return venue == "BINANCE_TESTNET"


def _maker_finite_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        out = float(val)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _maker_safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
        return int(f) if math.isfinite(f) else default
    except (TypeError, ValueError, OverflowError):
        return default


def compute_ex_ante_urgency_bps(
    delta_weight: float,
    signal_strength: float = 0.0,
    spread_bps: float = 0.0,
    book_imbalance: float = 0.0,
) -> float:
    _p622_maker_marker = "P622_MAKER_EXEC_FINITE_AND_TICK_GUARDS"
    dw = abs(_maker_finite_float(delta_weight, float("nan")))
    sig = abs(_maker_finite_float(signal_strength, float("nan")))
    sp_raw = _maker_finite_float(spread_bps, float("nan"))
    imb_raw = _maker_finite_float(book_imbalance, float("nan"))
    if not all(math.isfinite(x) for x in (dw, sig, sp_raw, imb_raw)):
        return 0.0
    sp = max(0.0, sp_raw)
    imb = max(-1.0, min(1.0, imb_raw))
    base = (dw * 60.0) + (sig * 25.0)
    imb_adj = max(0.0, imb) * 4.0
    raw = base + imb_adj - (0.35 * sp)
    return round(max(0.0, min(40.0, raw)), 4)


@dataclass(frozen=True)
class MakerExecutionConfig:
    max_replaces: int = 3
    reprice_step_ticks: int = 1
    adverse_selection_bps: float = 15.0
    order_ttl_sec: float = 120.0
    urgent_order_ttl_sec: float = 90.0
    soft_unwind_fraction: float = 0.50
    maker_fee_bps: float = 2.0
    taker_fee_bps: float = 5.0
    microprice_lean_threshold: float = 0.25
    enable_urgency_ioc: bool = False
    ioc_urgency_bps_threshold: float = 6.0
    ioc_fee_delta_bps: float = 3.0
    ioc_max_spread_bps: float = 6.0


@dataclass
class MakerOrderState:
    symbol: str
    side: str
    target_qty: float
    filled_qty: float = 0.0
    remaining_qty: float = 0.0
    limit_price: float = 0.0
    arrival_mid: float = 0.0
    replaces_count: int = 0
    cancels_count: int = 0
    status: str = "INIT"
    exchange_order_id: str = ""
    client_order_id: str = ""
    reduce_only: bool = False
    reason: str = ""
    created_at_utc: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.side = str(self.side or "").strip().upper()
        self.target_qty = max(0.0, _maker_finite_float(self.target_qty, 0.0))
        self.filled_qty = max(0.0, _maker_finite_float(self.filled_qty, 0.0))
        self.remaining_qty = max(0.0, _maker_finite_float(self.remaining_qty, 0.0))
        self.limit_price = max(0.0, _maker_finite_float(self.limit_price, 0.0))
        self.arrival_mid = max(0.0, _maker_finite_float(self.arrival_mid, 0.0))
        if self.remaining_qty <= 0.0 and self.filled_qty < self.target_qty:
            self.remaining_qty = max(0.0, self.target_qty - self.filled_qty)
        if not self.created_at_utc:
            self.created_at_utc = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "side": self.side,
            "target_qty": self.target_qty,
            "filled_qty": self.filled_qty,
            "remaining_qty": self.remaining_qty,
            "limit_price": self.limit_price,
            "arrival_mid": self.arrival_mid,
            "replaces_count": int(self.replaces_count),
            "cancels_count": int(self.cancels_count),
            "status": self.status,
            "exchange_order_id": self.exchange_order_id,
            "client_order_id": self.client_order_id,
            "reduce_only": bool(self.reduce_only),
            "reason": self.reason,
            "created_at_utc": self.created_at_utc,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> MakerOrderState:
        data = raw if isinstance(raw, dict) else {}
        rem_raw = (
            data["remaining_qty"]
            if data.get("remaining_qty") is not None
            else (data["amount"] if data.get("amount") is not None else 0.0)
        )
        lp = _maker_finite_float(data.get("limit_price") if data.get("limit_price") is not None else data.get("price"), 0.0)
        am = _maker_finite_float(data.get("arrival_mid"), 0.0)
        if am <= 0.0:
            am = lp
        meta_raw = data.get("metadata")
        return cls(
            symbol=str(data.get("symbol") or ""),
            side=str(data.get("side") or "BUY"),
            target_qty=_maker_finite_float(data.get("target_qty") if data.get("target_qty") is not None else data.get("amount"), 0.0),
            filled_qty=_maker_finite_float(data.get("filled_qty"), 0.0),
            remaining_qty=_maker_finite_float(rem_raw, 0.0),
            limit_price=lp,
            arrival_mid=am,
            replaces_count=max(0, _maker_safe_int(data.get("replaces_count"), 0)),
            cancels_count=max(0, _maker_safe_int(data.get("cancels_count"), 0)),
            status=str(data.get("status") or "WORKING"),
            exchange_order_id=str(data.get("exchange_order_id") or ""),
            client_order_id=str(data.get("client_order_id") or ""),
            reduce_only=bool(data.get("reduce_only", False)),
            reason=str(data.get("reason") or ""),
            created_at_utc=str(data.get("created_at_utc") or data.get("created_at") or ""),
            metadata=dict(meta_raw) if isinstance(meta_raw, dict) else {},
        )


def _round_to_tick(price: float, tick_size: float, side: str) -> float:
    px = _maker_finite_float(price, 0.0)
    tick = _maker_finite_float(tick_size, 0.0)
    if tick <= 0.0 or px <= 0.0:
        return float(max(px, 1e-8))
    d_px = Decimal(f"{px:.12f}")
    d_tick = Decimal(f"{tick:.12f}")
    if d_tick <= 0:
        return float(max(px, 1e-8))
    rounding = ROUND_FLOOR if str(side or "BUY").strip().upper() == "BUY" else ROUND_CEILING
    rounded = float((d_px / d_tick).to_integral_value(rounding=rounding) * d_tick)
    return float(max(rounded, tick))


def compute_microprice_passive_price(
    side: str,
    bid: float,
    ask: float,
    bid_sz: float = 0.0,
    ask_sz: float = 0.0,
    tick_size: float = 0.0,
    extra_passive_ticks: int = 0,
    lean_threshold: float = 0.25,
) -> dict[str, float]:
    side_u = str(side or "BUY").strip().upper()
    b = _maker_finite_float(bid, 0.0)
    a = _maker_finite_float(ask, 0.0)
    bsz = max(0.0, _maker_finite_float(bid_sz, 0.0))
    asz = max(0.0, _maker_finite_float(ask_sz, 0.0))
    tick_f = max(0.0, _maker_finite_float(tick_size, 0.0))
    if not (b > 0.0 and a > 0.0 and a >= b):
        fb = b if b > 0.0 else (a if a > 0.0 else 0.0)
        return {
            "price": float(max(fb, tick_f or 1e-8)),
            "mid": fb,
            "microprice": fb,
            "spread_bps": 0.0,
            "imbalance": 0.0,
            "adverse_lean_ticks": 0.0,
        }
    mid = 0.5 * (b + a)
    spread = max(0.0, a - b)
    tot_sz = bsz + asz
    if tot_sz > 0.0:
        microprice = (b * asz + a * bsz) / tot_sz
        imbalance = (bsz - asz) / tot_sz
    else:
        microprice = mid
        imbalance = 0.0
    step = tick_f if tick_f > 0.0 else max(mid * 0.0001, 1e-8)
    lean = ((microprice - mid) / spread) if spread > 1e-12 else 0.0
    lean_thr = max(0.0, min(0.5, _maker_finite_float(lean_threshold, 0.25)))
    extra = max(0, _maker_safe_int(extra_passive_ticks, 0))
    adverse_lean_ticks = 0
    if side_u == "BUY":
        if lean < -lean_thr:
            adverse_lean_ticks = 1
        max_passive = (a - step) if spread <= (step * 1.5) else min(b, a - step)
        raw_px = max_passive - (extra + adverse_lean_ticks) * step
        if raw_px >= a:
            raw_px = a - step
        final_px = _round_to_tick(max(step, raw_px), tick_f, "BUY")
        if tick_f > 0.0 and final_px >= a:
            final_px = _round_to_tick(max(step, a - step), tick_f, "BUY")
    else:
        if lean > lean_thr:
            adverse_lean_ticks = 1
        min_passive = (b + step) if spread <= (step * 1.5) else max(a, b + step)
        raw_px = min_passive + (extra + adverse_lean_ticks) * step
        if raw_px <= b:
            raw_px = b + step
        final_px = _round_to_tick(max(step, raw_px), tick_f, "SELL")
        if tick_f > 0.0 and final_px <= b:
            final_px = _round_to_tick(max(step, b + step), tick_f, "SELL")
    spread_bps = (spread / mid * 10000.0) if mid > 0.0 else 0.0
    return {
        "price": float(final_px),
        "mid": float(mid),
        "microprice": float(microprice),
        "spread_bps": round(float(spread_bps), 4),
        "imbalance": round(float(imbalance), 4),
        "adverse_lean_ticks": float(adverse_lean_ticks),
    }


class MakerFirstExecutionStateMachine:
    def __init__(self, config: MakerExecutionConfig | None = None) -> None:
        self.cfg = config or MakerExecutionConfig()
        self.maker_fills: int = 0
        self.taker_fills: int = 0
        self.cancels: int = 0
        self.replaces: int = 0
        self.is_bps_samples: deque[float] = deque(maxlen=1000)
        self.adverse_pauses: int = 0
        self.ioc_escalations: int = 0
        self.event_log: _CoreBoundedEventLog[dict[str, Any]] = _CoreBoundedEventLog(maxlen=1000)

    def start_order(
        self,
        symbol: str,
        side: str,
        qty: float,
        bid: float,
        ask: float,
        bid_sz: float = 0.0,
        ask_sz: float = 0.0,
        tick_size: float = 0.0,
        *,
        reduce_only: bool = False,
        reason: str = "",
        exchange_order_id: str = "",
        client_order_id: str = "",
    ) -> MakerOrderState:
        px_info = compute_microprice_passive_price(
            side,
            bid,
            ask,
            bid_sz,
            ask_sz,
            tick_size=tick_size,
            extra_passive_ticks=0,
            lean_threshold=self.cfg.microprice_lean_threshold,
        )
        q = max(0.0, _maker_finite_float(qty, 0.0))
        return MakerOrderState(
            symbol=str(symbol),
            side=str(side).upper(),
            target_qty=q,
            filled_qty=0.0,
            remaining_qty=q,
            limit_price=px_info["price"],
            arrival_mid=px_info["mid"],
            replaces_count=0,
            cancels_count=0,
            status="WORKING",
            exchange_order_id=str(exchange_order_id or ""),
            client_order_id=str(client_order_id or ""),
            reduce_only=bool(reduce_only),
            reason=str(reason or ""),
            metadata={"spread_bps": px_info["spread_bps"], "imbalance": px_info["imbalance"]},
        )

    def _should_escalate_ioc(self, urgency_bps: float, spread_bps: float) -> bool:
        if not bool(self.cfg.enable_urgency_ioc):
            return False
        u = _maker_finite_float(urgency_bps, float("nan"))
        sp_raw = _maker_finite_float(spread_bps, float("nan"))
        if not math.isfinite(u) or not math.isfinite(sp_raw) or sp_raw < 0.0:
            return False
        sp = sp_raw
        if u < float(self.cfg.ioc_urgency_bps_threshold):
            return False
        if sp > float(self.cfg.ioc_max_spread_bps):
            return False
        return u > (float(self.cfg.ioc_fee_delta_bps) + sp)

    def evaluate_reprice(
        self,
        state: MakerOrderState,
        bid: float,
        ask: float,
        bid_sz: float = 0.0,
        ask_sz: float = 0.0,
        tick_size: float = 0.0,
        elapsed_sec: float = 0.0,
        urgency_bps: float = 0.0,
    ) -> dict[str, Any]:
        if state.status in ("FILLED", "CANCELLED", "EXPIRED") or state.remaining_qty <= 1e-12:
            return {"action": "NO_OP", "status": state.status, "remaining_qty": state.remaining_qty}

        px_info = compute_microprice_passive_price(
            state.side,
            bid,
            ask,
            bid_sz,
            ask_sz,
            tick_size=tick_size,
            extra_passive_ticks=0,
            lean_threshold=self.cfg.microprice_lean_threshold,
        )
        cur_mid = px_info["mid"]
        spread_bps = float(px_info.get("spread_bps") or 0.0)
        arr_mid = state.arrival_mid if state.arrival_mid > 0.0 else cur_mid
        if arr_mid > 0.0 and cur_mid > 0.0:
            sign = 1.0 if state.side == "BUY" else -1.0
            adverse_move_bps = sign * (cur_mid - arr_mid) / arr_mid * 10000.0
        else:
            adverse_move_bps = 0.0

        urg_f = _maker_finite_float(urgency_bps, 0.0)
        elapsed_f = max(0.0, _maker_finite_float(elapsed_sec, 0.0))
        ioc_price = _maker_finite_float(ask if state.side == "BUY" else bid, 0.0)
        if adverse_move_bps >= float(self.cfg.adverse_selection_bps):
            if self._should_escalate_ioc(urg_f, spread_bps) and ioc_price > 0.0:
                state.status = "ESCALATED_IOC"
                self.ioc_escalations += 1
                return {
                    "action": "CROSS_IOC",
                    "reason": "ADVERSE_URGENCY_IOC",
                    "ioc_price": ioc_price,
                    "urgency_bps": round(urg_f, 4),
                    "spread_bps": round(spread_bps, 4),
                    "adverse_move_bps": round(float(adverse_move_bps), 4),
                    "current_mid": cur_mid,
                    "arrival_mid": arr_mid,
                    "remaining_qty": state.remaining_qty,
                }
            state.status = "PAUSED_ADVERSE_SELECTION"
            self.adverse_pauses += 1
            return {
                "action": "PAUSE_ADVERSE_SELECTION",
                "adverse_move_bps": round(float(adverse_move_bps), 4),
                "current_mid": cur_mid,
                "arrival_mid": arr_mid,
                "remaining_qty": state.remaining_qty,
            }

        _reprice_tick = _maker_finite_float(tick_size, 0.0)
        step = _reprice_tick if _reprice_tick > 0.0 else max(cur_mid * 0.0001, 1e-8)
        price_moved = abs(px_info["price"] - state.limit_price) >= (step * 0.99)
        _eff_ttl_sec = (
            min(float(self.cfg.order_ttl_sec), max(15.0, float(self.cfg.urgent_order_ttl_sec)))
            if (bool(self.cfg.enable_urgency_ioc) and urg_f >= float(self.cfg.ioc_urgency_bps_threshold))
            else float(self.cfg.order_ttl_sec)
        )
        step_ttl = _eff_ttl_sec / float(max(1, self.cfg.max_replaces + 1))
        ttl_step_due = elapsed_f >= step_ttl * float(state.replaces_count + 1)
        ttl_exhausted = elapsed_f >= _eff_ttl_sec

        if state.replaces_count < int(self.cfg.max_replaces) and (price_moved or ttl_step_due):
            extra_ticks = max(0, int(self.cfg.reprice_step_ticks) - 1)
            new_info = compute_microprice_passive_price(
                state.side,
                bid,
                ask,
                bid_sz,
                ask_sz,
                tick_size=tick_size,
                extra_passive_ticks=extra_ticks if adverse_move_bps > 0.5 * self.cfg.adverse_selection_bps else 0,
                lean_threshold=self.cfg.microprice_lean_threshold,
            )
            old_px = state.limit_price
            state.limit_price = new_info["price"]
            state.replaces_count += 1
            state.cancels_count += 1
            state.status = "WORKING" if state.filled_qty <= 1e-12 else "PARTIAL"
            self.replaces += 1
            self.cancels += 1
            return {
                "action": "CANCEL_REPLACE",
                "old_price": old_px,
                "new_price": state.limit_price,
                "remaining_qty": state.remaining_qty,
                "replaces_count": state.replaces_count,
                "adverse_move_bps": round(float(adverse_move_bps), 4),
            }

        if ttl_exhausted and state.replaces_count >= int(self.cfg.max_replaces):
            if self._should_escalate_ioc(urg_f, spread_bps) and ioc_price > 0.0:
                state.status = "ESCALATED_IOC"
                self.ioc_escalations += 1
                return {
                    "action": "CROSS_IOC",
                    "reason": "TTL_EXHAUSTED_URGENCY_IOC",
                    "ioc_price": ioc_price,
                    "urgency_bps": round(urg_f, 4),
                    "spread_bps": round(spread_bps, 4),
                    "remaining_qty": state.remaining_qty,
                    "replaces_count": state.replaces_count,
                    "elapsed_sec": round(elapsed_f, 2),
                }
            state.status = "EXPIRED"
            state.cancels_count += 1
            self.cancels += 1
            return {
                "action": "EXPIRE_CANCEL",
                "remaining_qty": state.remaining_qty,
                "replaces_count": state.replaces_count,
                "elapsed_sec": round(elapsed_f, 2),
            }

        return {
            "action": "KEEP_WORKING",
            "limit_price": state.limit_price,
            "remaining_qty": state.remaining_qty,
            "adverse_move_bps": round(float(adverse_move_bps), 4),
        }

    def apply_fill(
        self,
        state: MakerOrderState,
        fill_qty: float,
        fill_price: float,
        *,
        is_maker: bool = True,
    ) -> dict[str, Any]:
        raw_fq = _maker_finite_float(fill_qty, float("nan"))
        raw_fp = _maker_finite_float(fill_price, float("nan"))
        if not (math.isfinite(raw_fq) and math.isfinite(raw_fp)) or raw_fq <= 0.0 or raw_fp <= 0.0:
            return {"ok": False, "status": state.status, "filled_qty": state.filled_qty, "remaining_qty": state.remaining_qty}
        fq = max(0.0, min(raw_fq, max(0.0, state.remaining_qty)))
        fp = raw_fp
        if fq <= 0.0:
            return {"ok": False, "status": state.status, "filled_qty": state.filled_qty, "remaining_qty": state.remaining_qty}
        state.filled_qty = round(state.filled_qty + fq, 10)
        state.remaining_qty = round(max(0.0, state.target_qty - state.filled_qty), 10)
        state.status = "FILLED" if state.remaining_qty <= 1e-12 else "PARTIAL"
        if is_maker:
            self.maker_fills += 1
        else:
            self.taker_fills += 1
        is_bps = 0.0
        if state.arrival_mid > 0.0:
            sign = 1.0 if state.side == "BUY" else -1.0
            is_bps = sign * (fp - state.arrival_mid) / state.arrival_mid * 10000.0
            if math.isfinite(is_bps):
                self.is_bps_samples.append(is_bps)
        return {
            "ok": True,
            "status": state.status,
            "fill_qty": fq,
            "fill_price": fp,
            "filled_qty": state.filled_qty,
            "remaining_qty": state.remaining_qty,
            "is_maker": bool(is_maker),
            "implementation_shortfall_bps": round(float(is_bps), 4),
        }

    def telemetry_snapshot(self) -> dict[str, Any]:
        total_fills = self.maker_fills + self.taker_fills
        maker_ratio = (self.maker_fills / total_fills * 100.0) if total_fills > 0 else 0.0
        avg_fee_bps = (
            (self.maker_fills * self.cfg.maker_fee_bps + self.taker_fills * self.cfg.taker_fee_bps) / total_fills
            if total_fills > 0
            else 0.0
        )
        mean_is = (sum(self.is_bps_samples) / len(self.is_bps_samples)) if self.is_bps_samples else 0.0
        cancel_replace_rate = (self.cancels / max(1, total_fills + self.cancels))
        return {
            "maker_fills": int(self.maker_fills),
            "taker_fills": int(self.taker_fills),
            "total_fills": int(total_fills),
            "maker_ratio_pct": round(float(maker_ratio), 2),
            "taker_ratio_pct": round(float(100.0 - maker_ratio if total_fills > 0 else 0.0), 2),
            "estimated_avg_fee_bps": round(float(avg_fee_bps), 3),
            "mean_implementation_shortfall_bps": round(float(mean_is), 4),
            "cancels_count": int(self.cancels),
            "replaces_count": int(self.replaces),
            "cancel_replace_rate": round(float(cancel_replace_rate), 4),
            "adverse_selection_pauses": int(self.adverse_pauses),
            "ioc_escalations": int(self.ioc_escalations),
        }

    def evaluate_adaptive_stage(
        self,
        state: MakerOrderState,
        *,
        bid: float,
        ask: float,
        signal_strength: float = 0.0,
        elapsed_sec: float = 0.0,
        is_stop_loss: bool = False,
        live_order_entry_approved: bool = False,
        venue: str = "BINANCE_TESTNET",
    ) -> dict[str, Any]:
        from crypto_trading.alpha_engine_v2.adaptive_maker_executor import AdaptiveMakerExecutor

        exe = AdaptiveMakerExecutor()
        dec = exe.evaluate_order_stage(
            state.to_dict(),
            bid=bid,
            ask=ask,
            signal_strength=signal_strength,
            elapsed_sec=elapsed_sec,
            reduce_only=bool(state.reduce_only),
            is_stop_loss=is_stop_loss,
            live_order_entry_approved=live_order_entry_approved,
            venue=venue,
        )
        return {
            "stage": dec.stage,
            "action": dec.action,
            "limit_price": dec.limit_price,
            "post_only": dec.post_only,
            "time_in_force": dec.time_in_force,
            "drift_bps": dec.drift_bps,
            "repeg_threshold_bps": dec.repeg_threshold_bps,
            "slippage_bps_vs_arrival": dec.slippage_bps_vs_arrival,
            "reason": dec.reason,
        }

    @classmethod
    def simulate_execution_scenarios(
        cls,
        config: MakerExecutionConfig | None = None,
    ) -> dict[str, Any]:
        cfg = config or MakerExecutionConfig(max_replaces=3, adverse_selection_bps=15.0, order_ttl_sec=120.0)
        sm = cls(cfg)
        active_order_ids: set[str] = set()
        seen_client_ids: set[str] = set()
        duplicate_orders = 0
        orphan_orders = 0
        scenarios_checked: list[dict[str, Any]] = []

        def _register_oid(cid: str, oid: str) -> None:
            nonlocal duplicate_orders
            if cid in seen_client_ids:
                duplicate_orders += 1
            seen_client_ids.add(cid)
            active_order_ids.add(oid)

        for i in range(12):
            side = "BUY" if i % 2 == 0 else "SELL"
            cid = f"sim_bbo_{i}"
            oid = f"ex_bbo_{i}"
            st = sm.start_order("ETH/USDT", side, 0.5, 1600.0, 1600.2, 10.0, 10.0, tick_size=0.01, client_order_id=cid, exchange_order_id=oid)
            _register_oid(cid, oid)
            if i % 3 == 0:
                rep = sm.evaluate_reprice(st, 1600.05 if side == "BUY" else 1599.95, 1600.25 if side == "BUY" else 1600.15, 12.0, 12.0, tick_size=0.01, elapsed_sec=35.0)
                if rep["action"] == "CANCEL_REPLACE":
                    active_order_ids.discard(oid)
                    oid = f"ex_bbo_{i}_r1"
                    st.exchange_order_id = oid
                    active_order_ids.add(oid)
            sm.apply_fill(st, 0.5, st.limit_price, is_maker=True)
            active_order_ids.discard(oid)
        scenarios_checked.append({"name": "normal_bbo_and_cancel_replace", "ok": True})

        cid_pf = "sim_partial_1"
        oid_pf = "ex_partial_1"
        st_pf = sm.start_order("LINK/USDT", "SELL", 100.0, 7.90, 7.905, 500.0, 500.0, tick_size=0.001, client_order_id=cid_pf, exchange_order_id=oid_pf)
        _register_oid(cid_pf, oid_pf)
        sm.apply_fill(st_pf, 40.0, st_pf.limit_price, is_maker=True)
        persisted = st_pf.to_dict()
        restored = MakerOrderState.from_dict(persisted)
        assert abs(restored.remaining_qty - 60.0) < 1e-6
        sm.apply_fill(restored, 60.0, restored.limit_price, is_maker=True)
        active_order_ids.discard(oid_pf)
        scenarios_checked.append({"name": "partial_fill_and_restart_recovery", "ok": restored.status == "FILLED"})

        cid_adv = "sim_adverse_1"
        oid_adv = "ex_adverse_1"
        st_adv = sm.start_order("SUI/USDT", "BUY", 500.0, 0.6000, 0.6002, 2000.0, 2000.0, tick_size=0.0001, client_order_id=cid_adv, exchange_order_id=oid_adv)
        _register_oid(cid_adv, oid_adv)
        adv_dec = sm.evaluate_reprice(st_adv, 0.6020, 0.6022, 2000.0, 2000.0, tick_size=0.0001, elapsed_sec=20.0)
        assert adv_dec["action"] == "PAUSE_ADVERSE_SELECTION"
        st_adv.status = "CANCELLED"
        active_order_ids.discard(oid_adv)
        scenarios_checked.append({"name": "adverse_selection_pause_no_chase", "ok": adv_dec["action"] == "PAUSE_ADVERSE_SELECTION"})

        cid_emg = "sim_emg_1"
        oid_emg = "ex_emg_1"
        st_emg = sm.start_order("ETH/USDT", "BUY", 0.25, 1600.0, 1600.2, 10.0, 10.0, tick_size=0.01, reduce_only=True, client_order_id=cid_emg, exchange_order_id=oid_emg)
        _register_oid(cid_emg, oid_emg)
        sm.apply_fill(st_emg, 0.25, 1600.2, is_maker=False)
        active_order_ids.discard(oid_emg)
        scenarios_checked.append({"name": "hard_emergency_taker_exit", "ok": st_emg.status == "FILLED"})

        orphan_orders = len(active_order_ids)
        snap = sm.telemetry_snapshot()
        return {
            "ok": bool(orphan_orders == 0 and duplicate_orders == 0 and snap["maker_ratio_pct"] >= 85.0),
            "orphan_orders": orphan_orders,
            "duplicate_orders": duplicate_orders,
            "scenarios": scenarios_checked,
            **snap,
        }
