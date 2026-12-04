"""PEP 562 lazy-export package init for crypto_trading.strategies.

Avoids importing heavy optional dependencies (torch, lightgbm, sklearn) at package
import time when running fast numpy/pandas strategies such as fib_condprob_3m.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str, bool]] = {
    "BaseStrategy": ("crypto_trading.strategies.momentum_breakout", "BaseStrategy", False),
    "MomentumBreakoutStrategy": ("crypto_trading.strategies.momentum_breakout", "MomentumBreakoutStrategy", False),
    "StatisticalArbitrageStrategy": ("crypto_trading.strategies.statistical_arbitrage", "StatisticalArbitrageStrategy", False),
    "ConditionalProbTechStrategy": ("crypto_trading.strategies.conditional_prob_strategy", "ConditionalProbTechStrategy", False),
    "BrainAlphaCryptoStrategy": ("crypto_trading.strategies.brain_alpha_strategy", "BrainAlphaCryptoStrategy", False),
    "PerpCarryBasisStrategy": ("crypto_trading.strategies.perp_carry_basis_strategy", "PerpCarryBasisStrategy", False),
    "ConditionalProbRLStrategy": ("crypto_trading.strategies.conditional_prob_rl_strategy", "ConditionalProbRLStrategy", False),
    "DonchianTrend4hStrategy": ("crypto_trading.strategies.donchian_trend_4h_strategy", "DonchianTrend4hStrategy", False),
    "MLAlphaStrategy": ("crypto_trading.strategies.ml_strategy", "MLAlphaStrategy", True),
    "RLAlphaStrategy": ("crypto_trading.strategies.rl_strategy", "RLAlphaStrategy", True),
}

ACTIVE_STRATEGIES: tuple[str, ...] = (
    "DonchianTrend4hStrategy",
    "FibCondProbKLineStrategy",
    "ConditionalProbRLStrategy",
    "InstitutionalAlphaRouter",
)
LEGACY_STRATEGIES: tuple[str, ...] = (
    "MomentumBreakoutStrategy",
    "StatisticalArbitrageStrategy",
    "MLAlphaStrategy",
    "RLAlphaStrategy",
)

__all__ = [
    "BaseStrategy",
    "BrainAlphaCryptoStrategy",
    "PerpCarryBasisStrategy",
    "ConditionalProbTechStrategy",
    "DonchianTrend4hStrategy",
    "MLAlphaStrategy",
    "MomentumBreakoutStrategy",
    "RLAlphaStrategy",
    "StatisticalArbitrageStrategy",
    "ConditionalProbRLStrategy",
]


def __getattr__(name: str) -> Any:
    spec = _LAZY_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name, optional = spec
    try:
        mod = importlib.import_module(mod_name)
        val = getattr(mod, attr_name)
    except Exception:
        if optional:
            val = None
        else:
            raise
    globals()[name] = val
    return val
