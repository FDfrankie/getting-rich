"""Unified core infrastructure for Antigravity Quant Engine (settings, DB, shared primitives)."""
from __future__ import annotations

from quant_core.db import (
    is_cloud_sync_path,
    is_transient_sqlite_error,
    managed_connection,
    open_managed_connection,
)
from quant_core.settings import (
    QuantSettings,
    get_bool_env,
    get_env,
    get_float_env,
    get_int_env,
    get_settings,
    is_auto_submit_enabled,
    is_consultant_mode_enabled,
    is_multi_region_enabled,
    is_reserve_protect_enabled,
    load_quant_dotenv,
    resolve_quant_env_path,
)

__all__ = [
    "QuantSettings",
    "causal_mtf_align",
    "emit_brain_cusum_trade_when",
    "get_bool_env",
    "get_env",
    "get_float_env",
    "get_int_env",
    "get_settings",
    "hump_deadband",
    "is_auto_submit_enabled",
    "is_cloud_sync_path",
    "is_consultant_mode_enabled",
    "is_multi_region_enabled",
    "is_reserve_protect_enabled",
    "is_transient_sqlite_error",
    "load_quant_dotenv",
    "managed_connection",
    "open_managed_connection",
    "regime_split_sharpe_gate",
    "resolve_quant_env_path",
    "trade_when_mask",
    "triple_barrier_outcomes",
    "ts_decay_linear",
    "turnover_kink_penalty",
    "vol_regime_damper",
    "vol_scaled_decay",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "hump_deadband": ("quant_core.turnover_control", "hump_deadband"),
    "trade_when_mask": ("quant_core.turnover_control", "trade_when_mask"),
    "turnover_kink_penalty": ("quant_core.turnover_control", "turnover_kink_penalty"),
    "emit_brain_cusum_trade_when": ("quant_core.turnover_control", "emit_brain_cusum_trade_when"),
    "ts_decay_linear": ("quant_core.regime_overlay", "ts_decay_linear"),
    "vol_scaled_decay": ("quant_core.regime_overlay", "vol_scaled_decay"),
    "causal_mtf_align": ("quant_core.regime_overlay", "causal_mtf_align"),
    "vol_regime_damper": ("quant_core.regime_overlay", "vol_regime_damper"),
    "triple_barrier_outcomes": ("quant_core.pre_screen", "triple_barrier_outcomes"),
    "regime_split_sharpe_gate": ("quant_core.pre_screen", "regime_split_sharpe_gate"),
}


def __getattr__(name: str):
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    mod = importlib.import_module(target[0])
    val = getattr(mod, target[1])
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
