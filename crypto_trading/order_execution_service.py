"""Single OrderExecutionService choke point and stateful EmergencyFlattenWorkflow."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from crypto_trading.execution_cost_filter import recommend_execution_mode
from crypto_trading.instruments import BTC_USDT_BINANCE_TESTNET, InstrumentSpec, get_instrument_spec
from crypto_trading.manual_controller import ManualPositionController
from crypto_trading.order_manager import OrderManager
from crypto_trading.risk_manager import RiskManager


@dataclass(frozen=True, slots=True)
class OrderIntent:
    symbol: str
    side: str
    order_type: str
    quantity: Decimal | float | str
    price: Decimal | float | str | None = None
    reduce_only: bool = False
    client_tag: str = ""
    caller: str = "API"
    post_only: bool | None = None
    urgent: bool = False
    time_in_force: str | None = None
    is_ioc: bool = False

    def to_core_intent(self) -> Any:
        from crypto_trading.execution_core import OrderIntent as _CoreOrderIntent
        if isinstance(self.quantity, bool):
            raise ValueError(f"Invalid boolean quantity: {self.quantity!r}")
        if isinstance(self.price, bool):
            raise ValueError(f"Invalid boolean price: {self.price!r}")
        norm_otype = str(self.order_type or "").strip().upper()
        norm_tif = str(self.time_in_force or "").strip().upper()
        non_post_only = (norm_otype != "LIMIT") or bool(self.is_ioc) or (norm_tif in ("IOC", "FOK"))
        if non_post_only:
            eff_post_only = False
        elif self.post_only is not None:
            eff_post_only = bool(self.post_only)
        else:
            eff_post_only = (not bool(self.urgent)) and (not bool(self.reduce_only))
        return _CoreOrderIntent(
            symbol=self.symbol,
            side=self.side,
            qty=float(self.quantity),
            price=float(self.price) if self.price is not None else None,
            reduce_only=bool(self.reduce_only),
            post_only=eff_post_only,
            tag=self.client_tag,
        )


class OrderExecutionService:
    """Single choke point for all order submissions (Bot, UI manual, Partial Reduce, Flatten)."""

    def __init__(
        self,
        risk_manager: RiskManager | None = None,
        order_manager: OrderManager | None = None,
        manual_controller: ManualPositionController | None = None,
        instrument: InstrumentSpec | None = None,
    ) -> None:
        self.risk_manager = risk_manager or RiskManager()
        self.order_manager = order_manager or OrderManager()
        self.manual_controller = manual_controller or ManualPositionController()
        self._explicit_instrument: InstrumentSpec | None = instrument
        self.instrument = instrument or BTC_USDT_BINANCE_TESTNET

    def _resolve_instrument(self, symbol: str) -> InstrumentSpec:
        if self._explicit_instrument is not None:
            return self._explicit_instrument
        return get_instrument_spec(symbol)

    def submit(
        self,
        intent: OrderIntent,
        client: Any,
        *,
        mark_price: float,
        risk_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        norm_side = str(intent.side or "").strip().upper()
        if norm_side not in ("BUY", "SELL"):
            return {"success": False, "status": "INVALID_SIDE", "error": f"Invalid order side: {intent.side!r}"}
        norm_otype = str(intent.order_type or "").strip().upper()
        if not norm_otype:
            return {"success": False, "status": "INVALID_ORDER_TYPE", "error": f"Invalid order type: {intent.order_type!r}"}
        spec = self._resolve_instrument(intent.symbol)
        if str(intent.caller or "").strip().upper() == "BOT" and (
            self.manual_controller.is_symbol_locked(intent.symbol)
            or self.manual_controller.is_symbol_locked(spec.display_symbol)
        ):
            return {
                "success": False,
                "status": "BLOCKED_BY_MANUAL_OVERRIDE",
                "error": f"{spec.display_symbol} is locked by manual_override",
            }

        from decimal import InvalidOperation

        try:
            raw_qty = Decimal(str(intent.quantity))
        except (InvalidOperation, ValueError, TypeError):
            return {"success": False, "status": "INVALID_QUANTITY", "error": f"Invalid quantity: {intent.quantity!r}"}
        if not raw_qty.is_finite() or raw_qty <= 0:
            return {"success": False, "status": "INVALID_QUANTITY", "error": f"Invalid quantity: {intent.quantity!r}"}
        norm_qty = spec.normalize_quantity(raw_qty)
        raw_px = intent.price if intent.price is not None else mark_price
        try:
            ref_price = Decimal(str(raw_px))
        except (InvalidOperation, ValueError, TypeError):
            return {"success": False, "status": "INVALID_PRICE", "error": f"Invalid reference price: {raw_px!r}"}
        if not ref_price.is_finite() or ref_price <= 0:
            return {"success": False, "status": "INVALID_PRICE", "error": f"Invalid reference price: {raw_px!r}"}
        norm_price = spec.normalize_price(ref_price)
        if norm_qty <= 0:
            return {"success": False, "status": "INVALID_QUANTITY", "error": "Normalized quantity must be > 0"}
        if not intent.reduce_only:
            try:
                spec.validate_order(norm_qty, norm_price)
            except Exception as exc:
                return {"success": False, "status": "INVALID_ORDER", "error": str(exc)}

        ctx = dict(risk_context or {})
        ctx.setdefault("data_source", "ORDER_EXECUTION_SERVICE")
        ctx.setdefault("data_timestamp", datetime.now(timezone.utc).isoformat())
        ctx.setdefault("data_quality_passed", True)
        ctx.setdefault("reconciliation_fresh", True)
        ctx.setdefault("has_unknown_orders", False)
        ctx.setdefault("exchange_connected", client is not None)
        ctx.setdefault("step_size", float(spec.quantity_step))
        ctx.setdefault("tick_size", float(spec.price_tick))
        ctx.setdefault("min_notional", float(spec.min_notional))

        decision = self.risk_manager.evaluate_order(
            symbol=intent.symbol,
            side=norm_side,
            order_type=norm_otype,
            amount=float(norm_qty),
            price=float(norm_price),
            is_reduce_only=intent.reduce_only,
            context=ctx,
        )
        if not decision.allowed:
            return {
                "success": False,
                "status": "RISK_REJECTED",
                "action": decision.action.value,
                "reasons": decision.reasons,
            }

        if intent.post_only is not None:
            eff_post_only = bool(intent.post_only) and (norm_otype == "LIMIT")
        elif norm_otype == "LIMIT" and not intent.urgent and not intent.reduce_only:
            _, eff_post_only, _ = recommend_execution_mode(
                is_urgent_exit=bool(intent.urgent),
                is_stop_loss=False,
                expected_return=ctx.get("expected_edge"),
            )
        else:
            eff_post_only = False

        exec_kwargs: dict[str, Any] = {
            "client": client,
            "symbol": intent.symbol,
            "side": norm_side,
            "order_type": norm_otype,
            "amount": float(norm_qty),
            "price": float(norm_price) if norm_otype == "LIMIT" else None,
            "client_tag": intent.client_tag,
            "reduce_only": bool(intent.reduce_only),
        }
        _want_ioc = (norm_otype == "LIMIT") and (intent.is_ioc or str(intent.time_in_force or "").strip().upper() == "IOC")
        if _want_ioc:
            exec_kwargs["post_only"] = False
            exec_kwargs["time_in_force"] = "IOC"
        elif eff_post_only:
            exec_kwargs["post_only"] = True
            exec_kwargs["time_in_force"] = "GTX"
        elif norm_otype == "LIMIT" and intent.time_in_force:
            exec_kwargs["time_in_force"] = str(intent.time_in_force).strip().upper()
        try:
            return self.order_manager.execute_with_idempotency(**exec_kwargs)
        except TypeError:
            if _want_ioc:
                raise
            exec_kwargs.pop("post_only", None)
            exec_kwargs.pop("time_in_force", None)
            return self.order_manager.execute_with_idempotency(**exec_kwargs)

    def emergency_flatten(self, client: Any, symbol: str | None = None) -> dict[str, Any]:
        """Stateful flatten workflow: FETCH_REMOTE_POSITIONS -> GENERATE_REDUCE_ONLY -> SUBMIT -> COMPLETE/PARTIAL/FAILED."""
        if client is None or not hasattr(client, "fetch_positions"):
            return {"status": "FAILED", "closed": [], "failed": ["CLIENT_UNAVAILABLE"]}
        try:
            positions = client.fetch_positions() or []
        except Exception as exc:
            return {"status": "FAILED", "closed": [], "failed": [f"FETCH_POSITIONS_FAILED:{type(exc).__name__}"]}
        target_display = self._resolve_instrument(symbol).display_symbol if symbol is not None else None
        targets: list[tuple[dict[str, Any], float, InstrumentSpec]] = []
        _p372_tag = "P372_EXEC_FLATTEN_DICT_GUARD"
        for p in positions:
            if not isinstance(p, dict):
                continue
            raw_amt = p.get("contracts")
            if raw_amt is None:
                raw_amt = p.get("qty")
            if raw_amt is None:
                raw_amt = p.get("positionAmt")
            if isinstance(raw_amt, bool):
                continue
            try:
                contracts_val = float(raw_amt if raw_amt is not None else 0.0)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(contracts_val) or abs(contracts_val) <= 0:
                continue
            raw_sym = str(p.get("symbol") or symbol or "BTC/USDT")
            spec = self._resolve_instrument(raw_sym)
            if symbol is not None and p.get("symbol") != symbol and spec.display_symbol != target_display:
                continue
            targets.append((p, contracts_val, spec))
        if not targets:
            return {"status": "COMPLETE", "closed": [], "failed": [], "message": "No open positions to flatten"}

        closed = []
        failed = []
        for pos, contracts_val, spec in targets:
            sym = spec.display_symbol
            qty = abs(Decimal(str(contracts_val)))
            raw_side = str(pos.get("side", "") or "").upper()
            is_short = contracts_val < 0 or raw_side in {"SHORT", "SELL"}
            side = "BUY" if is_short else "SELL"
            try:
                norm_q = spec.normalize_quantity(qty)
                if norm_q <= 0:
                    failed.append({"symbol": sym, "error": "DUST_QUANTITY_ZERO_AFTER_STEP"})
                    continue
                res = self.order_manager.execute_with_idempotency(
                    client=client,
                    symbol=sym,
                    side=side,
                    order_type="MARKET",
                    amount=float(norm_q),
                    price=None,
                    client_tag=f"flatten_{sym.replace('/', '').replace(':', '')}_{side}_{int(datetime.now(timezone.utc).timestamp() // 5)}",
                    reduce_only=True,
                )
                if res.get("success"):
                    closed.append({"symbol": sym, "quantity": str(norm_q), "order_id": res.get("exchange_order_id")})
                else:
                    failed.append({"symbol": sym, "error": res.get("error", "REJECTED")})
            except Exception as exc:
                failed.append({"symbol": sym, "error": type(exc).__name__})

        final_status = "COMPLETE" if (closed and not failed) else ("PARTIAL" if closed else "FAILED")
        return {"status": final_status, "closed": closed, "failed": failed}


CONDITIONAL_ORDER_TYPES: frozenset[str] = frozenset({
    "STOP_MARKET",
    "TAKE_PROFIT_MARKET",
    "STOP",
    "TAKE_PROFIT",
    "TRAILING_STOP_MARKET",
})

EXCHANGE_RISK_ORDER_PREFIXES: tuple[str, ...] = (
    "autoclose-",
    "adl_autoclose",
    "settlement_autoclose-",
    "delivery_autoclose-",
)


def build_binance_futures_order_params(
    *,
    symbol: str,
    side: str,
    order_type: str,
    quantity: float,
    price: float | None = None,
    reduce_only: bool = False,
    hedge_mode: bool = False,
    closing_position_side: str | None = None,
    post_only: bool = False,
    time_in_force: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Return (endpoint_path, params) compliant with Binance USD-M 2025-12+ Algo Order & Hedge Mode rules."""
    if isinstance(quantity, bool):
        raise ValueError(f"quantity must be positive, got {quantity!r}")
    try:
        qty_f = float(quantity)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"quantity must be positive, got {quantity!r}") from exc
    if not math.isfinite(qty_f) or qty_f <= 0.0:
        raise ValueError(f"quantity must be positive, got {quantity}")
    clean_side = str(side or "").strip().upper()
    if clean_side not in ("BUY", "SELL"):
        raise ValueError(f"side must be BUY or SELL, got {side!r}")
    otype = str(order_type or "").strip().upper()
    if not otype:
        raise ValueError(f"order_type must be non-empty, got {order_type!r}")
    endpoint = "/fapi/v1/algoOrder" if otype in CONDITIONAL_ORDER_TYPES else "/fapi/v1/order"
    clean_symbol = str(symbol).split(":", 1)[0].replace("/", "").replace("-", "").strip().upper()
    if not clean_symbol:
        raise ValueError(f"symbol must be non-empty, got {symbol!r}")
    params: dict[str, Any] = {
        "symbol": clean_symbol,
        "side": clean_side,
        "type": otype,
        "quantity": qty_f,
        "selfTradePreventionMode": "EXPIRE_MAKER",
    }
    _p340_marker = "P340_LIMIT_CONDITIONAL_AND_POS_SIDE"
    if otype in ("LIMIT", "STOP", "TAKE_PROFIT"):
        if price is None or isinstance(price, bool):
            raise ValueError(f"{otype} order requires finite positive price, got {price!r}")
        try:
            px_f = float(price)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{otype} order requires finite positive price, got {price!r}") from exc
        if not (math.isfinite(px_f) and px_f > 0.0):
            raise ValueError(f"{otype} order requires finite positive price, got {price!r}")
        params["price"] = px_f
        _req_tif = str(time_in_force or "").strip().upper()
        if otype == "LIMIT" and _req_tif in ("IOC", "FOK", "GTX", "GTC"):
            params["timeInForce"] = _req_tif
        else:
            params["timeInForce"] = "GTX" if (post_only and otype == "LIMIT") else "GTC"
    if hedge_mode:
        if closing_position_side is not None and str(closing_position_side).strip():
            pos_side = str(closing_position_side).strip().upper()
            if pos_side not in ("LONG", "SHORT"):
                raise ValueError(f"closing_position_side must be LONG or SHORT, got {closing_position_side!r}")
        elif reduce_only:
            pos_side = "LONG" if clean_side == "SELL" else "SHORT"
        else:
            pos_side = "LONG" if clean_side == "BUY" else "SHORT"
        params["positionSide"] = pos_side
    elif reduce_only:
        params["reduceOnly"] = "true"
    return endpoint, params


def is_exchange_risk_event_order(client_order_id: str | None) -> bool:
    """Identify Binance liquidation / ADL / settlement system orders."""
    cid = str(client_order_id or "")
    return cid.startswith(EXCHANGE_RISK_ORDER_PREFIXES)
