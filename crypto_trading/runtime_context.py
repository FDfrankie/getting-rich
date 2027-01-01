"""Immutable runtime context for one trading execution session."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Mapping
from uuid import uuid4

from crypto_trading.settings import TradingMode

_P689_RUNTIME_CONTEXT_PAPER_ESCALATION_AND_UTC_GUARD = True


class ConnectionState(str, Enum):
    UNINITIALIZED = "UNINITIALIZED"
    CONNECTING = "CONNECTING"
    AUTHENTICATED = "AUTHENTICATED"
    AUTH_FAILED = "AUTH_FAILED"
    UNREACHABLE = "UNREACHABLE"
    DEGRADED = "DEGRADED"


@dataclass(frozen=True, slots=True)
class RuntimeTradingContext:
    requested_mode: TradingMode
    effective_mode: TradingMode
    environment_id: str
    account_id: str
    venue: str
    connection_state: ConnectionState = ConnectionState.UNINITIALIZED
    degraded: bool = False
    degrade_reason: str | None = None
    runtime_session_id: str = field(default_factory=lambda: uuid4().hex)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        from types import MappingProxyType as _MappingProxyType
        _rt_guard = "P663_RUNTIME_CONTEXT_LIVE_ESCALATION_GUARD"
        _ = _rt_guard
        if not isinstance(self.requested_mode, TradingMode) or not isinstance(self.effective_mode, TradingMode):
            raise TypeError("requested_mode and effective_mode must be TradingMode instances")
        if not isinstance(self.connection_state, ConnectionState):
            raise TypeError("connection_state must be a ConnectionState instance")
        if isinstance(self.created_at, datetime) and self.created_at.tzinfo is None:
            object.__setattr__(self, "created_at", self.created_at.replace(tzinfo=timezone.utc))
        if self.metadata is None:
            object.__setattr__(self, "metadata", _MappingProxyType({}))
        elif not isinstance(self.metadata, _MappingProxyType):
            object.__setattr__(self, "metadata", _MappingProxyType(dict(self.metadata)))
        if self.degraded and not str(self.degrade_reason or "").strip():
            raise ValueError("degrade_reason is required when degraded=True")
        if self.requested_mode == TradingMode.LOCAL_PAPER and self.effective_mode != TradingMode.LOCAL_PAPER:
            raise ValueError("Cannot escalate LOCAL_PAPER requested_mode to a remote execution mode")
        if self.effective_mode == TradingMode.BITUNIX_LIVE and self.requested_mode != TradingMode.BITUNIX_LIVE:
            raise ValueError("Cannot escalate non-live requested_mode to BITUNIX_LIVE")
        if self.effective_mode == TradingMode.BITUNIX_LIVE and self.degraded:
            raise ValueError("Degraded runtime context cannot operate in BITUNIX_LIVE")
        if self.requested_mode == TradingMode.BITUNIX_LIVE and self.effective_mode != TradingMode.BITUNIX_LIVE:
            if not self.degraded:
                raise ValueError("A live-mode mismatch must be explicitly degraded")
        if self.effective_mode == TradingMode.BITUNIX_LIVE and self.connection_state != ConnectionState.AUTHENTICATED:
            raise ValueError("BITUNIX_LIVE requires an authenticated connection")

    @property
    def remote_account_claim_allowed(self) -> bool:
        return (
            not self.degraded
            and self.connection_state == ConnectionState.AUTHENTICATED
            and self.effective_mode in {TradingMode.BINANCE_TESTNET, TradingMode.BITUNIX_LIVE}
            and bool(str(self.account_id or "").strip())
            and bool(str(self.venue or "").strip())
        )

    @classmethod
    def local_paper(cls, *, account_id: str = "paper-default") -> "RuntimeTradingContext":
        return cls(
            requested_mode=TradingMode.LOCAL_PAPER,
            effective_mode=TradingMode.LOCAL_PAPER,
            environment_id="local",
            account_id=account_id,
            venue="LOCAL",
            connection_state=ConnectionState.AUTHENTICATED,
        )

    @classmethod
    def degraded_from_remote(
        cls,
        requested_mode: TradingMode,
        *,
        account_id: str,
        venue: str,
        reason: str,
        connection_state: ConnectionState,
    ) -> "RuntimeTradingContext":
        if requested_mode == TradingMode.LOCAL_PAPER:
            raise ValueError("LOCAL_PAPER cannot degrade from a remote mode")
        return cls(
            requested_mode=requested_mode,
            effective_mode=TradingMode.LOCAL_PAPER,
            environment_id="degraded-local",
            account_id=account_id,
            venue=venue,
            connection_state=connection_state,
            degraded=True,
            degrade_reason=reason,
        )
