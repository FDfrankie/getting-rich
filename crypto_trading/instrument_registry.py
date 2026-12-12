"""
Instrument and InstrumentRegistry module.
Provides canonical instrument identity, standardizing symbols across venues
and avoiding string-based guesswork like '"BTC" in close_df'.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace  # P216_VENUE_FIX
from decimal import Decimal, ROUND_DOWN


@dataclass(frozen=True)
class Instrument:
    symbol: str  # e.g., "BTC/USDT"
    base_asset: str  # e.g., "BTC"
    quote_asset: str  # e.g., "USDT"
    settlement_asset: str  # e.g., "USDT" or "USDC"
    venue: str = "binance"
    is_perpetual: bool = True
    min_order_qty: float = 0.001
    price_precision: int = 2
    qty_precision: int = 3

    @property
    def canonical_id(self) -> str:
        return f"{self.venue.upper()}:{self.base_asset}/{self.quote_asset}:{self.settlement_asset}"


class InstrumentRegistry:
    """Registry maintaining active and known trading instruments."""

    def __init__(self):
        self._instruments: dict[str, Instrument] = {}
        self._register_defaults()

    def _register_defaults(self):
        defaults = [
            Instrument("BTC/USDT", "BTC", "USDT", "USDT"),
            Instrument("BTC/USDC", "BTC", "USDC", "USDC"),
            Instrument("ETH/USDT", "ETH", "USDT", "USDT"),
            Instrument("ETH/USDC", "ETH", "USDC", "USDC"),
            Instrument("SOL/USDT", "SOL", "USDT", "USDT"),
            Instrument("SOL/USDC", "SOL", "USDC", "USDC"),
            Instrument("BNB/USDT", "BNB", "USDT", "USDT"),
        ]
        for inst in defaults:
            self.register(inst)

    def register(self, instrument: Instrument) -> None:
        self._instruments[instrument.symbol.upper()] = instrument
        # Also index by base_asset if not present
        if instrument.base_asset.upper() not in self._instruments:
            self._instruments[instrument.base_asset.upper()] = instrument

    def get(self, key: str | None) -> Instrument | None:
        return self._instruments.get(str(key or "").strip().upper())

    def resolve_base_asset(self, key: str | None) -> str:
        inst = self.get(key)
        if inst:
            return inst.base_asset
        # Fallback parsing
        clean = str(key or "").strip().split("/")[0].split(":")[0].upper()
        for suffix in ("USDT", "USDC", "USD"):
            if clean.endswith(suffix) and len(clean) > len(suffix):
                return clean[: -len(suffix)]
        return clean

    def has_instrument(self, key: str | None) -> bool:
        return str(key or "").strip().upper() in self._instruments

    def list_symbols(self) -> set[str]:
        return {inst.symbol for inst in self._instruments.values()}


_DEFAULT_REGISTRY: InstrumentRegistry | None = None


def get_instrument_registry() -> InstrumentRegistry:
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None:
        _DEFAULT_REGISTRY = InstrumentRegistry()
    return _DEFAULT_REGISTRY


@dataclass(frozen=True, slots=True)
class InstrumentSpec:
    canonical_id: str
    display_symbol: str
    venue_symbol: str
    venue: str
    market_type: str
    base_asset: str
    quote_asset: str
    settlement_asset: str
    contract_size: Decimal
    price_tick: Decimal
    quantity_step: Decimal
    min_quantity: Decimal
    min_notional: Decimal

    @staticmethod
    def _parse_positive_finite(value: Decimal | str | float, field_name: str) -> Decimal:
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{field_name} must be finite, got {value!r}")
        try:
            dec = value if isinstance(value, Decimal) else Decimal(str(value))
        except Exception as exc:
            raise ValueError(f"invalid {field_name}: {value!r}") from exc
        if not dec.is_finite() or dec <= 0:
            raise ValueError(f"{field_name} must be finite and positive, got {value!r}")
        return dec

    def normalize_price(self, value: Decimal | str | float) -> Decimal:
        price = self._parse_positive_finite(value, "price")
        normalized = (price / self.price_tick).to_integral_value(rounding=ROUND_DOWN) * self.price_tick
        if normalized <= 0:
            raise ValueError(f"price {value!r} truncated to non-positive under tick {self.price_tick}")
        return normalized

    def normalize_quantity(self, value: Decimal | str | float) -> Decimal:
        quantity = self._parse_positive_finite(value, "quantity")
        normalized = (quantity / self.quantity_step).to_integral_value(rounding=ROUND_DOWN) * self.quantity_step
        if normalized <= 0:
            raise ValueError(f"quantity {value!r} truncated to non-positive under step {self.quantity_step}")
        return normalized

    def validate_order(self, quantity: Decimal, price: Decimal) -> None:
        if quantity < self.min_quantity:
            raise ValueError(f"quantity {quantity} is below min_quantity {self.min_quantity}")
        notional = quantity * price * self.contract_size
        if notional < self.min_notional:
            raise ValueError(f"notional {notional} is below min_notional {self.min_notional}")


BTC_USDT_BINANCE_TESTNET = InstrumentSpec(
    canonical_id="BINANCE_TESTNET:BTCUSDT:PERPETUAL",
    display_symbol="BTC/USDT",
    venue_symbol="BTC/USDT:USDT",
    venue="BINANCE_TESTNET",
    market_type="PERPETUAL",
    base_asset="BTC",
    quote_asset="USDT",
    settlement_asset="USDT",
    contract_size=Decimal("1"),
    price_tick=Decimal("0.1"),
    quantity_step=Decimal("0.001"),
    min_quantity=Decimal("0.001"),
    min_notional=Decimal("5"),
)

ETH_USDT_BINANCE_TESTNET = InstrumentSpec(
    canonical_id="BINANCE_TESTNET:ETHUSDT:PERPETUAL",
    display_symbol="ETH/USDT",
    venue_symbol="ETH/USDT:USDT",
    venue="BINANCE_TESTNET",
    market_type="PERPETUAL",
    base_asset="ETH",
    quote_asset="USDT",
    settlement_asset="USDT",
    contract_size=Decimal("1"),
    price_tick=Decimal("0.01"),
    quantity_step=Decimal("0.001"),
    min_quantity=Decimal("0.001"),
    min_notional=Decimal("5"),
)

SOL_USDT_BINANCE_TESTNET = InstrumentSpec(
    canonical_id="BINANCE_TESTNET:SOLUSDT:PERPETUAL",
    display_symbol="SOL/USDT",
    venue_symbol="SOL/USDT:USDT",
    venue="BINANCE_TESTNET",
    market_type="PERPETUAL",
    base_asset="SOL",
    quote_asset="USDT",
    settlement_asset="USDT",
    contract_size=Decimal("1"),
    price_tick=Decimal("0.01"),
    quantity_step=Decimal("0.01"),
    min_quantity=Decimal("0.01"),
    min_notional=Decimal("5"),
)

BNB_USDT_BINANCE_TESTNET = InstrumentSpec(
    canonical_id="BINANCE_TESTNET:BNBUSDT:PERPETUAL",
    display_symbol="BNB/USDT",
    venue_symbol="BNB/USDT:USDT",
    venue="BINANCE_TESTNET",
    market_type="PERPETUAL",
    base_asset="BNB",
    quote_asset="USDT",
    settlement_asset="USDT",
    contract_size=Decimal("1"),
    price_tick=Decimal("0.01"),
    quantity_step=Decimal("0.01"),
    min_quantity=Decimal("0.01"),
    min_notional=Decimal("5"),
)

XRP_USDT_BINANCE_TESTNET = InstrumentSpec(
    canonical_id="BINANCE_TESTNET:XRPUSDT:PERPETUAL",
    display_symbol="XRP/USDT",
    venue_symbol="XRP/USDT:USDT",
    venue="BINANCE_TESTNET",
    market_type="PERPETUAL",
    base_asset="XRP",
    quote_asset="USDT",
    settlement_asset="USDT",
    contract_size=Decimal("1"),
    price_tick=Decimal("0.0001"),
    quantity_step=Decimal("0.1"),
    min_quantity=Decimal("0.1"),
    min_notional=Decimal("5"),
)

DOGE_USDT_BINANCE_TESTNET = InstrumentSpec(
    canonical_id="BINANCE_TESTNET:DOGEUSDT:PERPETUAL",
    display_symbol="DOGE/USDT",
    venue_symbol="DOGE/USDT:USDT",
    venue="BINANCE_TESTNET",
    market_type="PERPETUAL",
    base_asset="DOGE",
    quote_asset="USDT",
    settlement_asset="USDT",
    contract_size=Decimal("1"),
    price_tick=Decimal("0.00001"),
    quantity_step=Decimal("1"),
    min_quantity=Decimal("1"),
    min_notional=Decimal("5"),
)

AVAX_USDT_BINANCE_TESTNET = InstrumentSpec(
    canonical_id="BINANCE_TESTNET:AVAXUSDT:PERPETUAL",
    display_symbol="AVAX/USDT",
    venue_symbol="AVAX/USDT:USDT",
    venue="BINANCE_TESTNET",
    market_type="PERPETUAL",
    base_asset="AVAX",
    quote_asset="USDT",
    settlement_asset="USDT",
    contract_size=Decimal("1"),
    price_tick=Decimal("0.001"),
    quantity_step=Decimal("1"),
    min_quantity=Decimal("1"),
    min_notional=Decimal("5"),
)

LINK_USDT_BINANCE_TESTNET = InstrumentSpec(
    canonical_id="BINANCE_TESTNET:LINKUSDT:PERPETUAL",
    display_symbol="LINK/USDT",
    venue_symbol="LINK/USDT:USDT",
    venue="BINANCE_TESTNET",
    market_type="PERPETUAL",
    base_asset="LINK",
    quote_asset="USDT",
    settlement_asset="USDT",
    contract_size=Decimal("1"),
    price_tick=Decimal("0.001"),
    quantity_step=Decimal("0.01"),
    min_quantity=Decimal("0.01"),
    min_notional=Decimal("5"),
)

APT_USDT_BINANCE_TESTNET = InstrumentSpec(
    canonical_id="BINANCE_TESTNET:APTUSDT:PERPETUAL",
    display_symbol="APT/USDT",
    venue_symbol="APT/USDT:USDT",
    venue="BINANCE_TESTNET",
    market_type="PERPETUAL",
    base_asset="APT",
    quote_asset="USDT",
    settlement_asset="USDT",
    contract_size=Decimal("1"),
    price_tick=Decimal("0.0001"),
    quantity_step=Decimal("0.1"),
    min_quantity=Decimal("0.1"),
    min_notional=Decimal("5"),
)

ADA_USDT_BINANCE_TESTNET = InstrumentSpec(
    canonical_id="BINANCE_TESTNET:ADAUSDT:PERPETUAL",
    display_symbol="ADA/USDT",
    venue_symbol="ADA/USDT:USDT",
    venue="BINANCE_TESTNET",
    market_type="PERPETUAL",
    base_asset="ADA",
    quote_asset="USDT",
    settlement_asset="USDT",
    contract_size=Decimal("1"),
    price_tick=Decimal("0.0001"),
    quantity_step=Decimal("1"),
    min_quantity=Decimal("1"),
    min_notional=Decimal("5"),
)

UNI_USDT_BINANCE_TESTNET = InstrumentSpec(
    canonical_id="BINANCE_TESTNET:UNIUSDT:PERPETUAL",
    display_symbol="UNI/USDT",
    venue_symbol="UNI/USDT:USDT",
    venue="BINANCE_TESTNET",
    market_type="PERPETUAL",
    base_asset="UNI",
    quote_asset="USDT",
    settlement_asset="USDT",
    contract_size=Decimal("1"),
    price_tick=Decimal("0.001"),
    quantity_step=Decimal("1"),
    min_quantity=Decimal("1"),
    min_notional=Decimal("5"),
)

NEAR_USDT_BINANCE_TESTNET = InstrumentSpec(
    canonical_id="BINANCE_TESTNET:NEARUSDT:PERPETUAL",
    display_symbol="NEAR/USDT",
    venue_symbol="NEAR/USDT:USDT",
    venue="BINANCE_TESTNET",
    market_type="PERPETUAL",
    base_asset="NEAR",
    quote_asset="USDT",
    settlement_asset="USDT",
    contract_size=Decimal("1"),
    price_tick=Decimal("0.001"),
    quantity_step=Decimal("1"),
    min_quantity=Decimal("1"),
    min_notional=Decimal("5"),
)

SUI_USDT_BINANCE_TESTNET = InstrumentSpec(
    canonical_id="BINANCE_TESTNET:SUIUSDT:PERPETUAL",
    display_symbol="SUI/USDT",
    venue_symbol="SUI/USDT:USDT",
    venue="BINANCE_TESTNET",
    market_type="PERPETUAL",
    base_asset="SUI",
    quote_asset="USDT",
    settlement_asset="USDT",
    contract_size=Decimal("1"),
    price_tick=Decimal("0.0001"),
    quantity_step=Decimal("0.1"),
    min_quantity=Decimal("0.1"),
    min_notional=Decimal("5"),
)

ARB_USDT_BINANCE_TESTNET = InstrumentSpec(
    canonical_id="BINANCE_TESTNET:ARBUSDT:PERPETUAL",
    display_symbol="ARB/USDT",
    venue_symbol="ARB/USDT:USDT",
    venue="BINANCE_TESTNET",
    market_type="PERPETUAL",
    base_asset="ARB",
    quote_asset="USDT",
    settlement_asset="USDT",
    contract_size=Decimal("1"),
    price_tick=Decimal("0.0001"),
    quantity_step=Decimal("0.1"),
    min_quantity=Decimal("0.1"),
    min_notional=Decimal("5"),
)

DOT_USDT_BINANCE_TESTNET = InstrumentSpec(
    canonical_id="BINANCE_TESTNET:DOTUSDT:PERPETUAL",
    display_symbol="DOT/USDT",
    venue_symbol="DOT/USDT:USDT",
    venue="BINANCE_TESTNET",
    market_type="PERPETUAL",
    base_asset="DOT",
    quote_asset="USDT",
    settlement_asset="USDT",
    contract_size=Decimal("1"),
    price_tick=Decimal("0.0001"),
    quantity_step=Decimal("0.1"),
    min_quantity=Decimal("0.1"),
    min_notional=Decimal("5"),
)

LTC_USDT_BINANCE_TESTNET = InstrumentSpec(
    canonical_id="BINANCE_TESTNET:LTCUSDT:PERPETUAL",
    display_symbol="LTC/USDT",
    venue_symbol="LTC/USDT:USDT",
    venue="BINANCE_TESTNET",
    market_type="PERPETUAL",
    base_asset="LTC",
    quote_asset="USDT",
    settlement_asset="USDT",
    contract_size=Decimal("1"),
    price_tick=Decimal("0.01"),
    quantity_step=Decimal("0.001"),
    min_quantity=Decimal("0.001"),
    min_notional=Decimal("5"),
)

INSTRUMENT_SPECS: dict[str, InstrumentSpec] = {
    "BTC/USDT": BTC_USDT_BINANCE_TESTNET,
    "BTCUSDT": BTC_USDT_BINANCE_TESTNET,
    "ETH/USDT": ETH_USDT_BINANCE_TESTNET,
    "ETHUSDT": ETH_USDT_BINANCE_TESTNET,
    "SOL/USDT": SOL_USDT_BINANCE_TESTNET,
    "SOLUSDT": SOL_USDT_BINANCE_TESTNET,
    "BNB/USDT": BNB_USDT_BINANCE_TESTNET,
    "BNBUSDT": BNB_USDT_BINANCE_TESTNET,
    "XRP/USDT": XRP_USDT_BINANCE_TESTNET,
    "XRPUSDT": XRP_USDT_BINANCE_TESTNET,
    "DOGE/USDT": DOGE_USDT_BINANCE_TESTNET,
    "DOGEUSDT": DOGE_USDT_BINANCE_TESTNET,
    "AVAX/USDT": AVAX_USDT_BINANCE_TESTNET,
    "AVAXUSDT": AVAX_USDT_BINANCE_TESTNET,
    "LINK/USDT": LINK_USDT_BINANCE_TESTNET,
    "LINKUSDT": LINK_USDT_BINANCE_TESTNET,
    "APT/USDT": APT_USDT_BINANCE_TESTNET,
    "APTUSDT": APT_USDT_BINANCE_TESTNET,
    "ADA/USDT": ADA_USDT_BINANCE_TESTNET,
    "ADAUSDT": ADA_USDT_BINANCE_TESTNET,
    "UNI/USDT": UNI_USDT_BINANCE_TESTNET,
    "UNIUSDT": UNI_USDT_BINANCE_TESTNET,
    "NEAR/USDT": NEAR_USDT_BINANCE_TESTNET,
    "NEARUSDT": NEAR_USDT_BINANCE_TESTNET,
    "SUI/USDT": SUI_USDT_BINANCE_TESTNET,
    "SUIUSDT": SUI_USDT_BINANCE_TESTNET,
    "ARB/USDT": ARB_USDT_BINANCE_TESTNET,
    "ARBUSDT": ARB_USDT_BINANCE_TESTNET,
    "DOT/USDT": DOT_USDT_BINANCE_TESTNET,
    "DOTUSDT": DOT_USDT_BINANCE_TESTNET,
    "LTC/USDT": LTC_USDT_BINANCE_TESTNET,
    "LTCUSDT": LTC_USDT_BINANCE_TESTNET,
}


def get_instrument_spec(symbol: str, venue: str = "BINANCE_TESTNET") -> InstrumentSpec:
    """Resolve an InstrumentSpec by display or venue symbol, with safe generic fallback."""
    req_venue = str(venue or "BINANCE_TESTNET").strip().upper() or "BINANCE_TESTNET"
    key = (symbol or "BTC/USDT").strip().upper().replace(":USDT", "").replace(":USDC", "")
    spec = INSTRUMENT_SPECS.get(key)
    norm = key.replace("_", "/")
    if spec is None:
        if "/" not in norm and norm.endswith("USDT") and len(norm) > 4:
            norm = f"{norm[:-4]}/USDT"
        elif "/" not in norm and norm.endswith("USDC") and len(norm) > 4:
            norm = f"{norm[:-4]}/USDC"
        spec = INSTRUMENT_SPECS.get(norm)
    if spec is not None:
        if spec.venue.upper() != req_venue:
            return replace(
                spec,
                venue=req_venue,
                canonical_id=f"{req_venue}:{spec.base_asset}{spec.quote_asset}:{spec.market_type}",
            )
        return spec
    base, quote = (norm.split("/", 1) + ["USDT"])[:2]
    return InstrumentSpec(
        canonical_id=f"{req_venue}:{base}{quote}:PERPETUAL",
        display_symbol=f"{base}/{quote}",
        venue_symbol=f"{base}/{quote}:{quote}",
        venue=req_venue,
        market_type="PERPETUAL",
        base_asset=base,
        quote_asset=quote,
        settlement_asset=quote,
        contract_size=Decimal("1"),
        price_tick=Decimal("0.01"),
        quantity_step=Decimal("0.01"),
        min_quantity=Decimal("0.01"),
        min_notional=Decimal("5"),
    )
