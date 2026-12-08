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
    "get_bool_env",
    "get_env",
    "get_float_env",
    "get_int_env",
    "get_settings",
    "is_auto_submit_enabled",
    "is_cloud_sync_path",
    "is_consultant_mode_enabled",
    "is_multi_region_enabled",
    "is_reserve_protect_enabled",
    "is_transient_sqlite_error",
    "load_quant_dotenv",
    "managed_connection",
    "open_managed_connection",
    "resolve_quant_env_path",
]

from quant_core.turnover_control import hump_deadband, trade_when_mask, turnover_kink_penalty, emit_brain_cusum_trade_when
from quant_core.regime_overlay import ts_decay_linear, vol_scaled_decay, causal_mtf_align, vol_regime_damper
from quant_core.pre_screen import triple_barrier_outcomes, regime_split_sharpe_gate
