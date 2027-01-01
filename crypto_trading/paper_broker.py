"""Dedicated MarketDataService, PaperBroker, and sign-safe PnL calculation."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import logging
import math
import time
import uuid
from typing import Any

_logger = logging.getLogger(__name__)

from crypto_trading.trading_snapshot import (
    AccountSnapshot,
    PositionSnapshot,
    ReconciliationSnapshot,
)


def calculate_pnl(side: str, quantity: Decimal | str | float, entry_price: Decimal | str | float, mark_price: Decimal | str | float) -> Decimal:
    """Sign-safe PnL: always uses abs(quantity) so negative short quantities never invert profit."""
    try:
        abs_qty = abs(Decimal(str(quantity)))
        entry_d = Decimal(str(entry_price))
        mark_d = Decimal(str(mark_price))
    except (InvalidOperation, ValueError, TypeError):
        return Decimal("0")
    if not (abs_qty.is_finite() and entry_d.is_finite() and mark_d.is_finite()):
        return Decimal("0")
    norm_side = str(side or "").strip().upper()
    if norm_side == "LONG":
        return (mark_d - entry_d) * abs_qty
    if norm_side == "SHORT":
        return (entry_d - mark_d) * abs_qty
    return Decimal("0")


@dataclass(frozen=True, slots=True)
class MarketTick:
    symbol: str
    price: Decimal | None
    source: str
    venue: str
    event_time: datetime | None
    receive_time: datetime
    timestamp_source: str


class MarketDataService:
    """Fetches public market ticks without coupling Local Paper to authenticated Testnet account state."""

    def __init__(self, public_adapter: Any | None = None) -> None:
        self.public_adapter = public_adapter

    def get_latest_tick(self, symbol: str, now: datetime | None = None) -> MarketTick:
        recv_now = now or datetime.now(timezone.utc)
        if self.public_adapter is None:
            return MarketTick(symbol, None, "UNAVAILABLE", "NONE", None, recv_now, "UNAVAILABLE")
        try:
            is_mock = bool(getattr(self.public_adapter, "mock_mode", False))
            if is_mock:
                return MarketTick(symbol, None, "UNAVAILABLE", "MOCK_REJECTED", None, recv_now, "UNAVAILABLE")
            raw = self.public_adapter.fetch_ticker(symbol)
            last_val = raw.get("last") if isinstance(raw, dict) else None
            if last_val is None or isinstance(last_val, bool):
                return MarketTick(symbol, None, "UNAVAILABLE", "BINANCE", None, recv_now, "UNAVAILABLE")
            last_f = float(last_val)
            if not math.isfinite(last_f) or last_f <= 0.0:
                return MarketTick(symbol, None, "UNAVAILABLE", "BINANCE", None, recv_now, "UNAVAILABLE")
            ts_ms = raw.get("timestamp")
            ev_time = recv_now
            ts_src = "RECEIVE_TIME"
            if ts_ms is not None and not isinstance(ts_ms, bool):
                ts_f = float(ts_ms)
                if math.isfinite(ts_f) and ts_f > 0.0:
                    ev_time = datetime.fromtimestamp(ts_f / 1000.0, tz=timezone.utc)
                    ts_src = "EXCHANGE_EVENT"
            return MarketTick(
                symbol=symbol,
                price=Decimal(str(last_val)),
                source="EXCHANGE_PUBLIC_REST",
                venue="BINANCE",
                event_time=ev_time,
                receive_time=recv_now,
                timestamp_source=ts_src,
            )
        except Exception:
            return MarketTick(symbol, None, "UNAVAILABLE", "BINANCE", None, recv_now, "UNAVAILABLE")


class PaperBroker:
    """Provides truthful positions, open orders, mark-to-market account, and reconciliation for LOCAL_PAPER."""

    def __init__(self, bot: Any) -> None:
        self.bot = bot
        self._last_reconciled_at: datetime | None = None

    @staticmethod
    def _safe_decimal(val: Any, default: Decimal = Decimal("0")) -> Decimal:
        if val is None:
            return default
        try:
            d = Decimal(str(val))
            return d if d.is_finite() else default
        except (InvalidOperation, ValueError, TypeError):
            return default

    def fetch_positions(self, mark_price: Decimal | None, now: datetime | None = None) -> tuple[PositionSnapshot, ...]:
        ts = now or datetime.now(timezone.utc)
        raw_qty = self._safe_decimal(getattr(self.bot, "position", 0.0), Decimal("0"))
        if raw_qty == 0:
            return ()
        entry_raw = self._safe_decimal(getattr(self.bot, "entry_price", 0.0), Decimal("0"))
        entry_p = entry_raw if entry_raw > 0 else None
        side = str(getattr(self.bot, "position_side", "LONG" if raw_qty > 0 else "SHORT")).upper()
        if side not in {"LONG", "SHORT"}:
            side = "LONG" if raw_qty > 0 else "SHORT"
        safe_mark = (
            mark_price
            if (isinstance(mark_price, Decimal) and mark_price.is_finite() and mark_price > 0)
            else None
        )
        upnl = calculate_pnl(side, raw_qty, entry_p, safe_mark) if (entry_p is not None and safe_mark is not None) else None
        symbol = str(getattr(self.bot, "symbol", "BTC/USDT"))
        return (
            PositionSnapshot(
                canonical_symbol=symbol,
                venue_symbol=symbol,
                side=side,
                position_mode="ONE_WAY",
                quantity=abs(raw_qty),
                contract_size=Decimal("1"),
                entry_price=entry_p,
                mark_price=safe_mark,
                leverage=Decimal("1"),
                liquidation_price=None,
                unrealized_pnl=upnl,
                realized_pnl=Decimal("0"),
                fees=Decimal("0"),
                funding=Decimal("0"),
                source="LOCAL_PAPER_BROKER",
                timestamp=ts,
            ),
        )

    def fetch_open_orders(self) -> tuple[dict[str, Any], ...]:
        orders = getattr(self.bot, "open_orders", ()) or ()
        return tuple(orders)

    def account_snapshot(self, positions: tuple[PositionSnapshot, ...], now: datetime | None = None) -> AccountSnapshot:
        ts = now or datetime.now(timezone.utc)
        wallet = self._safe_decimal(getattr(self.bot, "balance_usdt", 10000.0), Decimal("10000.0"))
        if any(p.unrealized_pnl is None or not p.unrealized_pnl.is_finite() for p in positions):
            return AccountSnapshot(wallet, None, None, wallet, None, None, None, "USDT", source="LOCAL_PAPER_BROKER", timestamp=ts)
        upnl = sum((p.unrealized_pnl for p in positions if p.unrealized_pnl is not None), Decimal("0"))
        eq = wallet + upnl
        return AccountSnapshot(wallet, upnl, eq, wallet, None, None, None, "USDT", source="LOCAL_PAPER_BROKER", timestamp=ts)

    def reconcile(self, now: datetime | None = None) -> ReconciliationSnapshot:
        ts = now or datetime.now(timezone.utc)
        self._last_reconciled_at = ts
        return ReconciliationSnapshot("OK", 0, ts, ())


class PaperBrokerMixin:
    """LOCAL_PAPER accounting, fee computation, funding settlement, and mark-to-market equity."""

    def _accrue_paper_funding_if_due(self, bar_ts: Any, current_price: float, curr_row: Any = None) -> float:
        """Causal 8h perpetual funding settlement for LOCAL_PAPER positions across UTC 00/08/16 boundaries."""
        if self.exchange_adapter is not None or self.position_side not in ("LONG", "SHORT"):
            return 0.0
        try:
            pos_f = float(self.position)
            px_f = float(current_price)
        except (TypeError, ValueError):
            return 0.0
        if not (math.isfinite(pos_f) and pos_f > 0.0 and math.isfinite(px_f) and px_f > 0.0):
            return 0.0

        dt_utc: datetime | None = None
        try:
            if hasattr(bar_ts, "to_pydatetime"):
                dt_utc = bar_ts.to_pydatetime()
            elif isinstance(bar_ts, datetime):
                dt_utc = bar_ts
            elif isinstance(bar_ts, bool):
                return 0.0
            elif isinstance(bar_ts, (int, float)):
                ts_num = float(bar_ts)
                if not math.isfinite(ts_num) or ts_num <= 0.0:
                    return 0.0
                if ts_num > 1e12:
                    ts_num /= 1000.0
                dt_utc = datetime.fromtimestamp(ts_num, tz=timezone.utc)
            elif bar_ts is not None:
                s_ts = str(bar_ts).strip()
                if s_ts.endswith("Z"):
                    s_ts = s_ts[:-1] + "+00:00"
                dt_utc = datetime.fromisoformat(s_ts)
        except Exception as exc:
            _logger.debug("Funding bar timestamp parse skipped (%r): %s", bar_ts, exc)
            return 0.0

        if dt_utc is None:
            return 0.0
        if dt_utc.tzinfo is None:
            dt_utc = dt_utc.replace(tzinfo=timezone.utc)
        else:
            dt_utc = dt_utc.astimezone(timezone.utc)

        slot = int(dt_utc.timestamp() // (8 * 3600))
        prev_slot = getattr(self, "_last_funding_slot", None)
        if prev_slot is None:
            self._last_funding_slot = slot
            return 0.0
        if slot <= prev_slot:
            return 0.0

        n_periods = slot - prev_slot
        rate = 0.0001
        if curr_row is not None:
            for col in ("FUNDING_RATE_8H", "funding_rate", "fundingRate"):
                try:
                    raw_val = curr_row.get(col) if hasattr(curr_row, "get") else curr_row[col]
                except (KeyError, IndexError, TypeError, AttributeError):
                    raw_val = None
                if raw_val is not None:
                    try:
                        f_val = float(raw_val)
                        if math.isfinite(f_val):
                            rate = f_val
                            break
                    except (TypeError, ValueError) as exc:
                        _logger.debug("Invalid funding column %s=%r: %s", col, raw_val, exc)

        notional = float(self.position) * float(current_price)
        funding_pnl = (-notional * rate * n_periods) if self.position_side == "LONG" else (notional * rate * n_periods)
        self.balance_usdt += funding_pnl
        self.total_funding_usdt = float(getattr(self, "total_funding_usdt", 0.0)) + funding_pnl
        self._last_funding_slot = slot
        self.log(
            f"💸 [模擬合約資金費率結算] {self.symbol} ({self.position_side}) x{n_periods}期 rate={rate:+.5f} | 結算: {funding_pnl:+.4f} USDT | 餘額: {self.balance_usdt:.2f}"
        )
        return funding_pnl

    def _compute_order_fee(self, notional: float, *, order_type: str, post_only: bool) -> float:
        """Calculate USDT-M Futures fee: 0.02% Maker (LIMIT+post_only) vs 0.05% Taker (MARKET)."""
        if isinstance(notional, bool):
            return 0.0
        try:
            not_f = float(notional)
        except (TypeError, ValueError, OverflowError):
            return 0.0
        if not math.isfinite(not_f) or not_f <= 0.0:
            return 0.0
        if "USDC" in self.symbol.upper():
            return 0.0 if (order_type.upper() == "LIMIT" and post_only) else not_f * 0.0004
        rate = self.maker_fee_pct if (order_type.upper() == "LIMIT" and post_only) else self.taker_fee_pct
        return not_f * rate

    def execute_paper_order(
        self,
        side: str,
        amount: float,
        current_price: float,
        reason: str,
        reduce_only: bool = False,
        prefer_maker: bool = True,
    ) -> bool:
        """執行合約保證金模擬訂單撮合 (支援 USDT Maker 0.02% / Taker 0.05% 手續費與淨損益入帳)"""
        if isinstance(amount, bool) or isinstance(current_price, bool):
            return False
        try:
            amount = float(amount)
            current_price = float(current_price)
        except (TypeError, ValueError, OverflowError):
            return False
        if not (math.isfinite(amount) and math.isfinite(current_price) and amount > 0.0 and current_price > 0.0):
            return False
        _ot = "LIMIT" if prefer_maker else "MARKET"
        order_side = str(side or "").strip().upper()
        if order_side not in ("BUY", "SELL"):
            return False

        def _safe_nonneg_fee(v: Any) -> float:
            if v is None or isinstance(v, bool):
                return 0.0
            try:
                f = float(v)
                return f if (math.isfinite(f) and f >= 0.0) else 0.0
            except (TypeError, ValueError, OverflowError):
                return 0.0

        side_reduces_pos = (
            (self.position_side == "LONG" and order_side == "SELL")
            or (self.position_side == "SHORT" and order_side == "BUY")
        )

        if side_reduces_pos and self.position > 0:
            close_amount = min(self.position, amount)
            cost = close_amount * current_price
            fee = self._compute_order_fee(cost, order_type=_ot, post_only=prefer_maker)
            close_ratio = close_amount / max(self.position, close_amount)
            _cur_entry_fee = _safe_nonneg_fee(getattr(self, "entry_fee_usdt", 0.0))
            closed_entry_fee = _cur_entry_fee * close_ratio
            if self.entry_price > 0.0:
                gross_pnl = (
                    (current_price - self.entry_price) * close_amount
                    if self.position_side == "LONG"
                    else (self.entry_price - current_price) * close_amount
                )
            else:
                gross_pnl = 0.0
            pnl = gross_pnl - fee - closed_entry_fee
            pnl_pct = (
                ((current_price - self.entry_price) / self.entry_price * 100.0)
                if (self.entry_price > 0 and self.position_side == "LONG")
                else (((self.entry_price - current_price) / self.entry_price * 100.0) if self.entry_price > 0 else 0.0)
            )

            self.balance_usdt += gross_pnl - fee
            if hasattr(self, "risk_manager") and hasattr(self.risk_manager, "record_realized_pnl"):
                self.risk_manager.record_realized_pnl(pnl)
            self.log(
                f"🔴 [模擬合約平倉] {close_amount:.4f} {self.symbol} ({self.position_side}) @ {current_price:.2f} | 損益: {pnl:+.2f} USDT (手續費: {fee:.2f}) | 原因: {reason}"
            )

            self.sync.record_order(
                symbol=self.symbol,
                side=order_side,
                order_type=_ot,
                price=current_price,
                amount=close_amount,
                status="FILLED",
                exchange_order_id=f"PAPER_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}",
                cost=cost,
                fee=fee,
                reason=reason,
            )
            self.sync.record_trade_log(
                symbol=self.symbol,
                action="CLOSE",
                side=order_side,
                price=current_price,
                amount=close_amount,
                pnl=pnl,
                pnl_pct=pnl_pct,
                reason=reason,
            )

            if pnl < 0:
                self.sync.record_post_mortem(
                    symbol=self.symbol,
                    entry_price=self.entry_price,
                    exit_price=current_price,
                    loss_amount=pnl,
                    loss_pct=pnl_pct,
                    cause_analysis=f"平倉觸發原因: {reason}",
                )

            self.position = max(0.0, self.position - close_amount)
            self.entry_fee_usdt = max(0.0, _cur_entry_fee - closed_entry_fee)
            if self.position <= 1e-12:
                self._reset_flat_state()
            self.sync.update_position_record(
                symbol=self.symbol,
                side=self.position_side,
                contracts=self.position,
                entry_price=self.entry_price,
            )
            return True
        elif reduce_only:
            self.log(f"⚠️ [模擬減倉略過] {self.symbol} 無對應反向持倉可減倉 (side={order_side}, pos_side={self.position_side}, reduce_only=True)")
            return False
        else:
            cost = amount * current_price
            fee = self._compute_order_fee(cost, order_type=_ot, post_only=prefer_maker)
            self.balance_usdt -= fee
            new_side = "LONG" if order_side == "BUY" else "SHORT"
            if self.position > 0 and self.position_side == new_side and self.entry_price > 0:
                new_total = self.position + amount
                self.entry_price = (self.position * self.entry_price + amount * current_price) / new_total
                self.entry_fee_usdt = _safe_nonneg_fee(getattr(self, "entry_fee_usdt", 0.0)) + fee
                self.position = new_total
            else:
                self.position += amount
                self.position_side = new_side
                self.entry_price = current_price
                self.entry_fee_usdt = fee
                self.partial_tp_taken = False
                self.pyramided = False
            self.log(
                f"🟢 [模擬合約開倉] {order_side} {amount:.4f} {self.symbol} @ {current_price:.2f} | 名義價值: {cost:.2f} USDT (手續費: {fee:.2f}) | 原因: {reason}"
            )

            self.sync.record_order(
                symbol=self.symbol,
                side=order_side,
                order_type=_ot,
                price=current_price,
                amount=amount,
                status="FILLED",
                exchange_order_id=f"PAPER_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}",
                cost=cost,
                fee=fee,
                reason=reason,
            )
            self.sync.update_position_record(
                symbol=self.symbol,
                side=self.position_side,
                contracts=self.position,
                entry_price=self.entry_price,
            )
            self.sync.record_trade_log(
                symbol=self.symbol,
                action="OPEN",
                side=order_side,
                price=current_price,
                amount=amount,
                reason=reason,
            )
            return True

    def get_equity(self, current_price: float) -> float:
        """合約淨值計算：equity = wallet_balance + unrealized_pnl"""
        _p372_pb_tag = "P372_PAPER_EQUITY_HURDLE_GUARD"
        def _fin_attr(v: Any) -> float:
            if v is None or isinstance(v, bool):
                return 0.0
            try:
                f = float(v)
                return f if math.isfinite(f) else 0.0
            except (TypeError, ValueError, OverflowError):
                return 0.0
        bal = _fin_attr(self.balance_usdt)
        if isinstance(current_price, bool):
            return bal
        try:
            px = float(current_price)
        except (TypeError, ValueError, OverflowError):
            return bal
        if not (math.isfinite(px) and px > 0.0):
            return bal
        ep = _fin_attr(self.entry_price)
        pos = abs(_fin_attr(self.position))
        if self.position_side == "LONG" and ep > 0.0:
            unrealized_pnl = (px - ep) * pos
        elif self.position_side == "SHORT" and ep > 0.0:
            unrealized_pnl = (ep - px) * pos
        else:
            unrealized_pnl = 0.0
        return bal + unrealized_pnl


def passes_net_edge_hurdle(
    expected_edge_bps: float,
    round_trip_cost_bps: float,
    *,
    hurdle_mult: float = 2.5,
) -> bool:
    """P98 Profit-Max: Require expected edge >= 2.5x round-trip fee+slippage before entry."""
    if any(isinstance(v, bool) for v in (expected_edge_bps, round_trip_cost_bps, hurdle_mult)):
        return False
    try:
        edge = float(expected_edge_bps)
        cost = float(round_trip_cost_bps)
        mult = float(hurdle_mult)
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(edge) and math.isfinite(cost) and math.isfinite(mult)):
        return False
    if cost < 0.0 or mult <= 0.0:
        return False
    return edge >= cost * mult
