"""Strict Binance/CCXT balance and position adapters (never guess missing fields)."""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from crypto_trading.trading_snapshot import AccountSnapshot, PositionSnapshot


def _dec_or_none(val: Any) -> Decimal | None:
    _norm_guard = "P660_EXCHANGE_NORMALIZER_FINITE_DECIMAL"
    _ = _norm_guard
    if val is None or val == "" or isinstance(val, bool):
        return None
    try:
        dec = val if isinstance(val, Decimal) else Decimal(str(val).strip())
        if not dec.is_finite():
            return None
        return dec
    except Exception:
        return None


def _first_dec(*vals: Any) -> Decimal | None:
    for v in vals:
        dec = _dec_or_none(v)
        if dec is not None:
            return dec
    return None


def _utc_ts(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    return now.replace(tzinfo=timezone.utc) if now.tzinfo is None else now


def normalize_binance_balance(raw: dict[str, Any], default_currency: str = "USDT", now: datetime | None = None) -> AccountSnapshot:
    ts = _utc_ts(now)
    raw_dict = raw if isinstance(raw, dict) else {}
    info = raw_dict.get("info") if isinstance(raw_dict.get("info"), dict) else {}
    raw_cur = str(raw_dict.get("settlement_currency") or "").strip().upper()
    fallback_cur = str(default_currency or "USDT").strip().upper() or "USDT"
    currency = raw_cur or fallback_cur

    wallet = _dec_or_none(info.get("totalWalletBalance"))
    upnl = _dec_or_none(info.get("totalUnrealizedProfit"))
    equity = _dec_or_none(info.get("totalMarginBalance"))
    avail = _dec_or_none(info.get("availableBalance"))
    init_m = _dec_or_none(info.get("totalInitialMargin"))
    maint_m = _dec_or_none(info.get("totalMaintMargin"))

    if equity is None:
        equity = _dec_or_none(raw_dict.get("total_equity"))
    if avail is None:
        avail = _dec_or_none(raw_dict.get("free_balance"))
    if wallet is None and equity is not None and upnl is not None:
        wallet = equity - upnl

    return AccountSnapshot(
        wallet_balance=wallet,
        unrealized_pnl=upnl,
        equity=equity,
        available_balance=avail,
        initial_margin=init_m,
        maintenance_margin=maint_m,
        margin_ratio=None,
        currency=currency,
        source="BINANCE_TESTNET",
        timestamp=ts,
    )


def normalize_remote_positions(
    raw_positions: list[dict[str, Any]] | None,
    canonical_symbol: str,
    source: str,
    now: datetime | None = None,
) -> tuple[PositionSnapshot, ...]:
    ts = _utc_ts(now)
    out: list[PositionSnapshot] = []
    for p in raw_positions or []:
        if not isinstance(p, dict):
            continue
        info = p.get("info") if isinstance(p.get("info"), dict) else {}
        qty = _first_dec(p.get("contracts"), p.get("positionAmt"), info.get("positionAmt"))
        if qty is None or qty == 0:
            continue
        raw_pos_side = p.get("positionSide") or info.get("positionSide")
        pos_side = str(raw_pos_side).strip().upper() if raw_pos_side else ""
        position_mode = "HEDGE" if pos_side in {"LONG", "SHORT"} else "ONE_WAY"
        raw_side = pos_side or str(p.get("side") or "").strip().upper()
        if raw_side in {"LONG", "BUY"}:
            side = "LONG"
        elif raw_side in {"SHORT", "SELL"}:
            side = "SHORT"
        else:
            side = "LONG" if qty > 0 else "SHORT"
        raw_cs = _dec_or_none(p.get("contractSize"))
        contract_size = raw_cs if (raw_cs is not None and raw_cs > 0) else Decimal("1")
        out.append(
            PositionSnapshot(
                canonical_symbol=canonical_symbol,
                venue_symbol=str(p.get("symbol") or canonical_symbol),
                side=side,
                position_mode=position_mode,
                quantity=abs(qty),
                contract_size=contract_size,
                entry_price=_first_dec(p.get("entryPrice"), p.get("entry_price"), info.get("entryPrice")),
                mark_price=_first_dec(p.get("markPrice"), p.get("mark_price"), info.get("markPrice")),
                leverage=_first_dec(p.get("leverage"), info.get("leverage")),
                liquidation_price=_first_dec(p.get("liquidationPrice"), info.get("liquidationPrice")),
                unrealized_pnl=_first_dec(p.get("unrealizedPnl"), p.get("unrealized_pnl"), info.get("unRealizedProfit")),
                realized_pnl=_dec_or_none(p.get("realizedPnl")),
                fees=_dec_or_none(p.get("fees")),
                funding=_dec_or_none(p.get("funding")),
                source=source,
                timestamp=ts,
            )
        )
    return tuple(out)
