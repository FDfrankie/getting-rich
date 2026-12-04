"""Unified strategy protocol for Crypto Trading strategies."""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import pandas as pd


@runtime_checkable
class StrategyProtocol(Protocol):
    """Canonical strategy contract ensuring all strategies support causal signal generation."""

    def generate_signals(
        self,
        df: pd.DataFrame,
        *,
        btc_df: pd.DataFrame | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame: ...


__all__ = ["StrategyProtocol"]
