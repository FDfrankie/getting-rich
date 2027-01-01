"""
Trading settings and environment validation module.
Supports validated TradingMode: LOCAL_PAPER, BINANCE_TESTNET, BITUNIX_LIVE.
"""

from __future__ import annotations
import logging
from pathlib import Path
try:
    from data_persistence.env_loader import load_quant_dotenv
    load_quant_dotenv(Path(__file__).resolve().parents[1], override=False)
except ImportError as _env_exc:
    logging.getLogger(__name__).debug("env_loader unavailable: %s", _env_exc)

import math
import os
import warnings
from enum import Enum

_P664_SETTINGS_HARDENING = True
_P690_SETTINGS_ENV_AND_RISK_CAP_GUARD = True


def _has_control_chars(val: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in val)


class TradingMode(str, Enum):
    LOCAL_PAPER = "LOCAL_PAPER"
    BINANCE_TESTNET = "BINANCE_TESTNET"
    BITUNIX_LIVE = "BITUNIX_LIVE"


class Settings:
    """
    Validated application settings.
    Enforces strict risk management, credentials checking, and trading mode verification.
    """

    EXPECTED_OPERATOR_ACK_VERSION = "2026.1"

    def __init__(self, env: dict | None = None):
        self._env = env if env is not None else os.environ

        raw_mode = self._env_str("TRADING_MODE", TradingMode.LOCAL_PAPER.value).strip().upper()
        try:
            self.trading_mode = TradingMode(raw_mode)
        except ValueError:
            raise ValueError(f"Invalid TRADING_MODE: '{raw_mode}'. Must be one of {[m.value for m in TradingMode]}")

        if "PAPER_TRADING" in self._env:
            warnings.warn(
                "PAPER_TRADING is deprecated; use TRADING_MODE instead.",
                DeprecationWarning,
                stacklevel=2,
            )

        raw_binance_main_key = self._env_str("BINANCE_API_KEY", "").strip()
        raw_binance_main_secret = self._env_str("BINANCE_API_SECRET", "").strip()
        raw_binance_test_key = self._env_str("BINANCE_TESTNET_API_KEY", "").strip()
        raw_binance_test_secret = self._env_str("BINANCE_TESTNET_API_SECRET", "").strip()
        if self.trading_mode == TradingMode.BINANCE_TESTNET:
            self.binance_api_key = raw_binance_test_key or raw_binance_main_key
            self.binance_api_secret = raw_binance_test_secret or raw_binance_main_secret
        else:
            self.binance_api_key = raw_binance_main_key or raw_binance_test_key
            self.binance_api_secret = raw_binance_main_secret or raw_binance_test_secret
        self.bitunix_api_key = self._env_str("BITUNIX_API_KEY", "").strip()
        self.bitunix_api_secret = self._env_str("BITUNIX_API_SECRET", "").strip()

        self.enable_live_trading = self._env_str("ENABLE_LIVE_TRADING", "").strip()
        self.live_operator_ack_version = self._env_str("LIVE_OPERATOR_ACK_VERSION", "").strip()
        self.allow_manual_testnet_order = self._env_str("ALLOW_MANUAL_TESTNET_ORDER", "").strip().upper()

        self.max_order_notional_usdt = self._parse_finite_float(
            "MAX_ORDER_NOTIONAL_USDT", self._env.get("MAX_ORDER_NOTIONAL_USDT", "0")
        )
        self.max_total_exposure_usdt = self._parse_finite_float(
            "MAX_TOTAL_EXPOSURE_USDT", self._env.get("MAX_TOTAL_EXPOSURE_USDT", "0")
        )
        self.max_daily_loss_usdt = self._parse_finite_float(
            "MAX_DAILY_LOSS_USDT", self._env.get("MAX_DAILY_LOSS_USDT", "0")
        )
        self.max_leverage = self._parse_finite_float("MAX_LEVERAGE", self._env.get("MAX_LEVERAGE", "0"))

        self.brain_simulation_enabled = self._env_str("BRAIN_SIMULATION_ENABLED", "false").strip().lower() in ("true", "1", "yes", "on")
        self.brain_auto_submit_enabled = self._env_str("BRAIN_AUTO_SUBMIT_ENABLED", "false").strip().lower() in ("true", "1", "yes", "on")

        self._validate()

    @staticmethod
    def _float_or_zero(val: str) -> float:
        try:
            f = float(val)
            return f if math.isfinite(f) else 0.0
        except (ValueError, TypeError):
            return 0.0

    def _env_str(self, key: str, default: str = "") -> str:
        raw = self._env.get(key, default)
        if raw is None:
            return default
        return str(raw)

    @staticmethod
    def _parse_finite_float(name: str, val: str | float | int | None) -> float:
        if isinstance(val, bool):
            raise ValueError(f"Invalid boolean numeric setting for {name}: {val!r}")
        if val is None or (isinstance(val, str) and not val.strip()):
            return 0.0
        try:
            f = float(val)
        except (ValueError, TypeError):
            return 0.0
        if not math.isfinite(f):
            raise ValueError(f"Invalid non-finite numeric setting for {name}: {val!r}")
        if f < 0.0:
            raise ValueError(f"Invalid negative numeric setting for {name}: {val!r}")
        return f

    @property
    def is_live(self) -> bool:
        return self.trading_mode == TradingMode.BITUNIX_LIVE

    @property
    def live_trading_unlocked(self) -> bool:
        return (
            self.is_live
            and self.enable_live_trading == "I_UNDERSTAND_THE_RISK"
            and self.live_operator_ack_version == self.EXPECTED_OPERATOR_ACK_VERSION
        )

    def _validate(self) -> None:
        for attr_name in (
            "max_order_notional_usdt",
            "max_total_exposure_usdt",
            "max_daily_loss_usdt",
            "max_leverage",
        ):
            val = getattr(self, attr_name, 0.0)
            if isinstance(val, bool) or not math.isfinite(float(val)) or float(val) < 0.0:
                raise ValueError(f"Settings.{attr_name} must be a non-negative finite number, got {val!r}")

        raw_main_key = self._env_str("BINANCE_API_KEY", "").strip()
        raw_test_key = self._env_str("BINANCE_TESTNET_API_KEY", "").strip()
        raw_test_secret = self._env_str("BINANCE_TESTNET_API_SECRET", "").strip()
        testnet_flags = [
            k
            for k in ("TESTNET", "USE_TESTNET", "BINANCE_TESTNET", "BITUNIX_TESTNET")
            if str(self._env.get(k, "")).strip().lower() in ("true", "1", "yes", "on")
        ]

        if self.trading_mode == TradingMode.BITUNIX_LIVE:
            if testnet_flags:
                raise ValueError(f"BITUNIX_LIVE cannot be combined with testnet flags: {testnet_flags}")
            bitunix_url = self._env_str("BITUNIX_BASE_URL", "").strip().lower()
            if bitunix_url:
                if not bitunix_url.startswith("https://"):
                    raise ValueError("BITUNIX_LIVE BITUNIX_BASE_URL must use https://")
                if any(tok in bitunix_url for tok in ("testnet", "sandbox", "paper", "demo", "localhost", "127.0.0.1")):
                    raise ValueError("BITUNIX_LIVE cannot use a testnet, sandbox, or local BITUNIX_BASE_URL")
            raw_test_key_clean = self._env_str("BINANCE_TESTNET_API_KEY", "").strip()
            raw_test_secret_clean = self._env_str("BINANCE_TESTNET_API_SECRET", "").strip()
            if self.bitunix_api_key and raw_test_key_clean and self.bitunix_api_key == raw_test_key_clean:
                raise ValueError("BITUNIX_LIVE cannot reuse BINANCE_TESTNET_API_KEY")
            if self.bitunix_api_secret and raw_test_secret_clean and self.bitunix_api_secret == raw_test_secret_clean:
                raise ValueError("BITUNIX_LIVE cannot reuse BINANCE_TESTNET_API_SECRET")
            if self.enable_live_trading != "I_UNDERSTAND_THE_RISK":
                raise ValueError("BITUNIX_LIVE requires ENABLE_LIVE_TRADING='I_UNDERSTAND_THE_RISK'")
            if not self.bitunix_api_key or not self.bitunix_api_secret:
                raise ValueError("BITUNIX_LIVE requires non-empty BITUNIX_API_KEY and BITUNIX_API_SECRET")
            if _has_control_chars(self.bitunix_api_key) or _has_control_chars(self.bitunix_api_secret):
                raise ValueError("BITUNIX_LIVE credentials must not contain control characters")
            if self.live_operator_ack_version != self.EXPECTED_OPERATOR_ACK_VERSION:
                raise ValueError(
                    f"BITUNIX_LIVE requires LIVE_OPERATOR_ACK_VERSION='{self.EXPECTED_OPERATOR_ACK_VERSION}', got '{self.live_operator_ack_version}'"
                )
            if self.max_order_notional_usdt <= 0:
                raise ValueError("BITUNIX_LIVE requires MAX_ORDER_NOTIONAL_USDT > 0")
            if self.max_total_exposure_usdt <= 0:
                raise ValueError("BITUNIX_LIVE requires MAX_TOTAL_EXPOSURE_USDT > 0")
            if self.max_order_notional_usdt > self.max_total_exposure_usdt:
                raise ValueError("BITUNIX_LIVE requires MAX_ORDER_NOTIONAL_USDT <= MAX_TOTAL_EXPOSURE_USDT")
            if self.max_daily_loss_usdt <= 0:
                raise ValueError("BITUNIX_LIVE requires MAX_DAILY_LOSS_USDT > 0")
            if self.max_leverage <= 0:
                raise ValueError("BITUNIX_LIVE requires MAX_LEVERAGE > 0")
        elif self.trading_mode == TradingMode.BINANCE_TESTNET:
            if str(self._env.get("BINANCE_MAINNET", "")).strip().lower() in ("true", "1", "yes", "on"):
                raise ValueError("BINANCE_TESTNET cannot be combined with BINANCE_MAINNET=true")
            if _has_control_chars(self.binance_api_key) or _has_control_chars(self.binance_api_secret):
                raise ValueError("BINANCE_TESTNET credentials must not contain control characters")
            if raw_main_key and not raw_test_key:
                warnings.warn(
                    "BINANCE_TESTNET is falling back to BINANCE_API_KEY because BINANCE_TESTNET_API_KEY is unset; verify key is not a mainnet key.",
                    UserWarning,
                    stacklevel=3,
                )
            elif raw_main_key and raw_test_key and raw_main_key == raw_test_key:
                warnings.warn(
                    "BINANCE_API_KEY matches BINANCE_TESTNET_API_KEY; verify mainnet and testnet credentials are separated.",
                    UserWarning,
                    stacklevel=3,
                )


_DEFAULT_SETTINGS: Settings | None = None


def get_settings() -> Settings:
    global _DEFAULT_SETTINGS
    if _DEFAULT_SETTINGS is None:
        _DEFAULT_SETTINGS = Settings()
    return _DEFAULT_SETTINGS


def reset_settings(new_settings: Settings | None = None) -> Settings:
    global _DEFAULT_SETTINGS
    if new_settings is not None and not isinstance(new_settings, Settings):
        raise TypeError("new_settings must be a Settings instance or None")
    _DEFAULT_SETTINGS = new_settings
    return get_settings()


EXCHANGE_NAME = "binance"
API_KEY = os.getenv("CRYPTO_API_KEY", "")
API_SECRET = os.getenv("CRYPTO_API_SECRET", "")

BINANCE_TESTNET_API_KEY = os.getenv("BINANCE_TESTNET_API_KEY", "")
BINANCE_TESTNET_API_SECRET = os.getenv("BINANCE_TESTNET_API_SECRET", "")

BITUNIX_API_KEY = os.getenv("BITUNIX_API_KEY", "")
BITUNIX_API_SECRET = os.getenv("BITUNIX_API_SECRET", "")

DEFAULT_SYMBOL = "BTC/USDT"
DEFAULT_SETTLEMENT_CURRENCY = "USDT"
DEFAULT_TIMEFRAME = "1h"

PAPER_TRADING = True
INITIAL_BALANCE_USDT = 10000.0

USDT_M_MAKER_FEE_PCT = 0.0002
USDT_M_TAKER_FEE_PCT = 0.0005
USDT_M_BNB_MAKER_FEE_PCT = 0.00018
USDT_M_BNB_TAKER_FEE_PCT = 0.00045

RISK_PARAMS = {
    "max_risk_per_trade_pct": 0.02,
    "max_drawdown_stop_pct": 0.08,
    "max_stop_loss_pct": 0.035,
    "atr_stop_multiplier": 2.0,
    "atr_take_profit_multiplier": 3.0,
    "max_open_positions": 3,
    "slippage_bps": 3,
    "maker_fee_pct": USDT_M_MAKER_FEE_PCT,
    "taker_fee_pct": USDT_M_TAKER_FEE_PCT,
    "preferred_order_type": "LIMIT_POST_ONLY",
}

STRATEGY_PARAMS = {
    "bollinger_window": 20,
    "bollinger_std": 2.0,
    "zscore_entry_threshold": 2.0,
    "zscore_exit_threshold": 0.5,
    "rsi_period": 14,
    "fast_ema": 12,
    "slow_ema": 26,
    "signal_ema": 9,
}
