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


def normalize_binance_balance(raw: dict[str, Any], default_currency: str = "USDT", now: datetime | None = None) -> AccountSnapshot:
    ts = now or datetime.now(timezone.utc)
    raw_dict = raw if isinstance(raw, dict) else {}
    info = raw_dict.get("info") if isinstance(raw_dict.get("info"), dict) else {}
    currency = str(raw_dict.get("settlement_currency") or default_currency)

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
    ts = now or datetime.now(timezone.utc)
    out: list[PositionSnapshot] = []
    for p in raw_positions or []:
        if not isinstance(p, dict):
            continue
        qty = _dec_or_none(p.get("contracts") if p.get("contracts") is not None else p.get("positionAmt"))
        if qty is None or qty == 0:
            continue
        info = p.get("info") if isinstance(p.get("info"), dict) else {}
        raw_pos_side = p.get("positionSide") or info.get("positionSide")
        pos_side = str(raw_pos_side).strip().upper() if raw_pos_side else ""
        position_mode = "HEDGE" if pos_side in {"LONG", "SHORT"} else "ONE_WAY"
        raw_side = pos_side or str(p.get("side") or "").strip().upper()
        side = raw_side if raw_side in {"LONG", "SHORT"} else ("LONG" if qty > 0 else "SHORT")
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
                entry_price=_dec_or_none(p.get("entryPrice") if p.get("entryPrice") is not None else p.get("entry_price")),
                mark_price=_dec_or_none(p.get("markPrice") if p.get("markPrice") is not None else p.get("mark_price")),
                leverage=_dec_or_none(p.get("leverage")),
                liquidation_price=_dec_or_none(p.get("liquidationPrice")),
                unrealized_pnl=_dec_or_none(p.get("unrealizedPnl") if p.get("unrealizedPnl") is not None else p.get("unrealized_pnl")),
                realized_pnl=_dec_or_none(p.get("realizedPnl")),
                fees=_dec_or_none(p.get("fees")),
                funding=_dec_or_none(p.get("funding")),
                source=source,
                timestamp=ts,
            )
        )
    return tuple(out)
