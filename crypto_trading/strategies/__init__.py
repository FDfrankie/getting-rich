"""PEP 562 lazy-export package init for crypto_trading.strategies.

Avoids importing heavy optional dependencies (torch, lightgbm, sklearn) at package
import time when running fast numpy/pandas strategies such as fib_condprob_3m.

Active (live/paper-eligible) strategies:
- ``DonchianTrend4hStrategy``: 4h CTA Donchian breakout + pullback limit engine.
- ``FibCondProbKLineStrategy``: Multi-timeframe Fibonacci ambush + empirical-Bayes K-line engine.
- ``CrossSectionalCryptoAlpha``: Beta-neutral residual momentum + funding/OI crowding factor engine.
- ``ConditionalProbRLStrategy``: Causal Bayesian conditional probability + contextual RL policy.

Archived (``ARCHIVED = True`` — quarantined from active exports and live deployment):
- ``InstitutionalAlphaRouter`` (OOS negative net return quarantine)
- ``BrainAlphaCryptoStrategy``
- ``PerpCarryBasisStrategy``
- ``NativeCryptoEnsembleStrategy``
- ``RegimeAdaptiveRouter``
- ``StatisticalArbitrageStrategy``
- ``MLAlphaStrategy``
- ``RLAlphaStrategy``
"""

from __future__ import annotations

import importlib
import json
import logging
import os
from pathlib import Path
from typing import Any

_logger = logging.getLogger(__name__)

_LAZY_EXPORTS: dict[str, tuple[str, str, bool]] = {
    "BaseStrategy": ("crypto_trading.strategies.momentum_breakout", "BaseStrategy", False),
    "StrategyProtocol": ("crypto_trading.strategies.base", "StrategyProtocol", False),
    "DonchianTrend4hStrategy": ("crypto_trading.strategies.donchian_trend_4h_strategy", "DonchianTrend4hStrategy", False),
    "FibCondProbKLineStrategy": ("crypto_trading.strategies.fib_condprob_kline_strategy", "FibCondProbKLineStrategy", False),
    "CrossSectionalCryptoAlpha": ("crypto_trading.strategies.cross_sectional_crypto_alpha", "CrossSectionalCryptoAlpha", False),
    "ConditionalProbRLStrategy": ("crypto_trading.strategies.conditional_prob_rl_strategy", "ConditionalProbRLStrategy", False),
    "VolSqueezeFundingStrategy": ("crypto_trading.strategies.vol_squeeze_funding_strategy", "VolSqueezeFundingStrategy", False),
    "VolTargetTSMOMStrategy": ("crypto_trading.strategies.vol_target_tsmom_strategy", "VolTargetTSMOMStrategy", False),
    "ConditionalProbTechStrategy": ("crypto_trading.strategies.conditional_prob_strategy", "ConditionalProbTechStrategy", False),
    "MomentumBreakoutStrategy": ("crypto_trading.strategies.momentum_breakout", "MomentumBreakoutStrategy", False),
    "StatisticalArbitrageStrategy": ("crypto_trading.strategies.statistical_arbitrage", "StatisticalArbitrageStrategy", False),
    "BrainAlphaCryptoStrategy": ("crypto_trading.strategies.brain_alpha_strategy", "BrainAlphaCryptoStrategy", False),
    "PerpCarryBasisStrategy": ("crypto_trading.strategies.perp_carry_basis_strategy", "PerpCarryBasisStrategy", False),
    "MLAlphaStrategy": ("crypto_trading.strategies.ml_strategy", "MLAlphaStrategy", True),
    "RLAlphaStrategy": ("crypto_trading.strategies.rl_strategy", "RLAlphaStrategy", True),
}

ACTIVE_STRATEGIES: tuple[str, ...] = (
    "DonchianTrend4hStrategy",
    "FibCondProbKLineStrategy",
    "CrossSectionalCryptoAlpha",
    "ConditionalProbRLStrategy",
    "VolSqueezeFundingStrategy",
    "VolTargetTSMOMStrategy",
)

ARCHIVED_STRATEGIES: tuple[str, ...] = (
    "InstitutionalAlphaRouter",
    "BrainAlphaCryptoStrategy",
    "PerpCarryBasisStrategy",
    "NativeCryptoEnsembleStrategy",
    "RegimeAdaptiveRouter",
    "StatisticalArbitrageStrategy",
    "MLAlphaStrategy",
    "RLAlphaStrategy",
)

LEGACY_STRATEGIES: tuple[str, ...] = (
    "MomentumBreakoutStrategy",
    "StatisticalArbitrageStrategy",
    "MLAlphaStrategy",
    "RLAlphaStrategy",
)

__all__ = [
    "ACTIVE_STRATEGIES",
    "ARCHIVED_STRATEGIES",
    "LEGACY_STRATEGIES",
    "BaseStrategy",
    "StrategyProtocol",
    "DonchianTrend4hStrategy",
    "FibCondProbKLineStrategy",
    "CrossSectionalCryptoAlpha",
    "ConditionalProbRLStrategy",
    "VolSqueezeFundingStrategy",
    "ConditionalProbTechStrategy",
    "MomentumBreakoutStrategy",
    "load_crypto_kb_runtime_rules",
]


def load_crypto_kb_runtime_rules(
    path: str | Path | None = None,
    *,
    pillar: str | None = None,
) -> dict[str, Any]:
    """Load distilled crypto KB rules from ``data_persistence/crypto_kb_runtime_rules.json``.

    Respects explicit ``path``, then ``CRYPTO_KB_RUNTIME_RULES_PATH``, then ``DATA_DIR``,
    falling back to ``<repo_root>/data_persistence/crypto_kb_runtime_rules.json``.
    """
    if path is not None:
        target = Path(path)
    else:
        env_file = os.getenv("CRYPTO_KB_RUNTIME_RULES_PATH", "").strip()
        if env_file:
            target = Path(env_file)
        else:
            data_dir = os.getenv("DATA_DIR", "").strip()
            base_dir = Path(data_dir) if data_dir else (Path(__file__).resolve().parents[2] / "data_persistence")
            target = base_dir / "crypto_kb_runtime_rules.json"

    if not target.exists():
        return {"actionable_rules": [], "pillar_counts": {}, "source_path": str(target)}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except Exception as exc:
        _logger.warning("Failed loading crypto KB runtime rules from %s: %s", target, exc)
        return {"actionable_rules": [], "pillar_counts": {}, "source_path": str(target)}
    if not isinstance(raw, dict):
        return {"actionable_rules": [], "pillar_counts": {}, "source_path": str(target)}

    result = dict(raw)
    rules = raw.get("actionable_rules")
    if not isinstance(rules, list):
        rules = []
    if pillar:
        norm_pillar = str(pillar).strip().lower()
        rules = [
            r for r in rules
            if isinstance(r, dict) and str(r.get("pillar") or "").strip().lower() == norm_pillar
        ]
    result["actionable_rules"] = rules
    result["source_path"] = str(target)
    return result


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
