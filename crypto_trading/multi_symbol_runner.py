"""Multi-symbol bot manager with PortfolioRiskAllocator integration."""
from __future__ import annotations

import logging
import os
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Mapping, Sequence
from typing import Any, Callable

import pandas as pd
import numpy as np

from crypto_trading.bot_runner import CryptoTradingBot
from crypto_trading.execution_core.heartbeat_reporter import sync_sqlite_bot_state as _ec_sync_sqlite_bot_state
from crypto_trading.execution_core.portfolio_netting import apply_chop_regime_dampening as _ec_apply_chop_dampening
from crypto_trading.instruments import get_instrument_spec
from crypto_trading.strategies.momentum_breakout import BaseStrategy
from portfolio.risk_allocator import PortfolioAllocationDecision, PortfolioRiskAllocator

_logger = logging.getLogger(__name__)


DEFAULT_CRYPTO_SYMBOLS: tuple[str, ...] = ("ETH/USDT", "XRP/USDT")
DEFAULT_SYMBOL_TIMEFRAMES: dict[str, str] = {
    "ETH/USDT": "4h",
    "XRP/USDT": "4h",
}
TREND_SLEEVE_SYMBOLS: tuple[str, ...] = ("ETH/USDT", "BNB/USDT", "LINK/USDT", "SUI/USDT", "BTC/USDT")
TREND_SLEEVE_DEFAULT_WEIGHT: float = 0.75
VSF_ANCHOR_SYMBOL: str = "XRP/USDT"


def _daily_risk_state_path() -> Path | None:
    override = os.getenv("CRYPTO_DAILY_RISK_STATE_PATH", "").strip()
    if override:
        return Path(override)
    if os.getenv("PYTEST_CURRENT_TEST"):
        return None
    local_dir = os.getenv("QUANT_LOCAL_STATE_DIR", "").strip() or r"C:\quant_envs\state"
    return Path(local_dir) / "crypto_daily_risk_state.json"


_LAST_SAVED_DAILY_RISK_KEY: tuple[Any, ...] | None = None


def _load_daily_risk_state() -> dict[str, Any]:
    p = _daily_risk_state_path()
    if p is None:
        return {}
    candidates = [p]
    if not os.getenv("CRYPTO_DAILY_RISK_STATE_PATH", "").strip():
        legacy = Path(__file__).resolve().parents[1] / "data_persistence" / "crypto_daily_risk_state.json"
        if legacy != p:
            candidates.append(legacy)
    for cand in candidates:
        if not cand.is_file():
            continue
        try:
            data = json.loads(cand.read_text(encoding="utf-8-sig"))
            if isinstance(data, dict):
                return data
        except Exception as exc:
            _logger.debug("load daily risk state skipped (%s): %s", cand, exc)
    return {}


def _save_daily_risk_state(state: dict[str, Any]) -> None:
    global _LAST_SAVED_DAILY_RISK_KEY
    p = _daily_risk_state_path()
    if p is None:
        return
    key = (state.get("daily_eq_day"), state.get("daily_eq_peak"), state.get("dd_breaker_until_ts"))
    if key == _LAST_SAVED_DAILY_RISK_KEY and p.is_file():
        return
    try:
        from quant_core.io_utils import atomic_replace_with_retry
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes((json.dumps(state, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
        atomic_replace_with_retry(tmp, p)
        _LAST_SAVED_DAILY_RISK_KEY = key
    except Exception as exc:
        _logger.debug("save daily risk state skipped: %s", exc)


def _resolve_trend_sleeve_symbols() -> tuple[str, ...]:
    raw = os.getenv("CRYPTO_TREND_SLEEVE_SYMBOLS", "").strip()
    if raw:
        parsed = [_normalize_usdt_symbol(s) for s in raw.split(",") if s.strip()]
        if parsed:
            return tuple(dict.fromkeys(parsed))
    return TREND_SLEEVE_SYMBOLS


def compute_covariance_risk_parity_weights(
    returns_df: pd.DataFrame,
    signals: dict[str, float],
    *,
    target_portfolio_vol: float = 0.40,
    bars_per_year: float = 2190.0,
    ewma_halflife_bars: int = 90,
    shrinkage_alpha: float = 0.25,
    max_gross_leverage: float = 1.5,
) -> dict[str, float]:
    import math as _m
    import numpy as _np

    def _safe_fin(raw_val: Any, default: float) -> float:
        if raw_val is None or isinstance(raw_val, bool):
            return float(default)
        try:
            fv = float(raw_val)
            return fv if _m.isfinite(fv) else float(default)
        except (TypeError, ValueError, OverflowError):
            return float(default)

    if returns_df is None or returns_df.empty or not signals:
        return {k: 0.0 for k in signals}
    clean_signals: dict[str, float] = {}
    for sym, s_val in signals.items():
        if sym not in returns_df.columns or s_val is None or isinstance(s_val, bool):
            continue
        try:
            sf = float(s_val)
        except (TypeError, ValueError, OverflowError):
            continue
        if _m.isfinite(sf) and abs(sf) > 1e-8:
            clean_signals[sym] = sf
    active_syms = list(clean_signals.keys())
    if not active_syms:
        return {k: 0.0 for k in signals}
    eff_target_vol = max(0.01, _safe_fin(target_portfolio_vol, 0.40))
    eff_max_lev = max(0.0, _safe_fin(max_gross_leverage, 1.5))
    sub = returns_df[active_syms].apply(pd.to_numeric, errors="coerce").replace([_np.inf, -_np.inf], _np.nan).dropna()
    out: dict[str, float] = {k: 0.0 for k in signals}
    if eff_max_lev <= 1e-12:
        return out
    if len(sub) < 10:
        n_act = len(active_syms)
        eq_b = 1.0 / float(n_act)
        raw_w = _np.array([max(-1.0, min(1.0, clean_signals[s])) * eq_b for s in active_syms], dtype=float)
        gross = float(_np.sum(_np.abs(raw_w)))
        scale = min(1.0, eff_max_lev / max(gross, 1e-8))
        for s, wv in zip(active_syms, raw_w * scale):
            out[s] = round(float(wv), 6)
        return out
    vals = sub.to_numpy(dtype=float)
    n_t, n_k = vals.shape
    hl = max(5.0, float(ewma_halflife_bars))
    lam = _m.exp(-_m.log(2.0) / hl)
    wts = _np.array([lam ** (n_t - 1 - i) for i in range(n_t)], dtype=float)
    wts /= max(float(_np.sum(wts)), 1e-12)
    mu = wts @ vals
    centered = vals - mu
    cov_ewma = (centered * wts[:, None]).T @ centered
    cov_ann = cov_ewma * max(1.0, float(bars_per_year))
    diag_mat = _np.diag(_np.maximum(_np.diag(cov_ann), 1e-6))
    alpha = max(0.0, min(1.0, float(shrinkage_alpha)))
    sigma = (1.0 - alpha) * cov_ann + alpha * diag_mat
    diag_v = _np.maximum(_np.diag(sigma), 1e-6)
    std_v = _np.sqrt(diag_v)
    corr_m = sigma / _np.outer(std_v, std_v)
    corr_m = _np.clip(corr_m, -1.0, 1.0)
    base_b = _np.zeros(n_k, dtype=float)
    for i in range(n_k):
        pos_corr_sum = sum(max(0.0, float(corr_m[i, j])) for j in range(n_k) if j != i)
        base_b[i] = 1.0 / _m.sqrt(float(diag_v[i]) * (1.0 + pos_corr_sum))
    b_sum = float(_np.sum(base_b))
    if b_sum <= 1e-12:
        base_b = _np.full(n_k, 1.0 / n_k, dtype=float)
    else:
        base_b /= b_sum
    sig_vec = _np.array([max(-1.0, min(1.0, clean_signals[s])) for s in active_syms], dtype=float)
    w_tilde = sig_vec * base_b
    port_var = float(w_tilde @ sigma @ w_tilde)
    port_vol = _m.sqrt(max(port_var, 1e-8))
    gross_tilde = float(_np.sum(_np.abs(w_tilde)))
    vol_scale = eff_target_vol / max(port_vol, 1e-8)
    lev_cap_scale = eff_max_lev / max(gross_tilde, 1e-8)
    eff_scale = min(vol_scale, lev_cap_scale)
    w_final = w_tilde * eff_scale
    for s, wv in zip(active_syms, w_final):
        out[s] = round(float(wv), 6)
    return out


def allocate_trend_sleeve_risk_bucket(
    *,
    total_equity_usdt: float,
    sleeve_budget_ratio: float = TREND_SLEEVE_DEFAULT_WEIGHT,
    sleeve_weights: dict[str, float] | None = None,
    max_gross_leverage: float = 1.0,
    active_symbols: list[str] | tuple[str, ...] | set[str] | None = None,
) -> dict[str, Any]:
    import math as _m

    def _safe_nonneg(raw_val: Any, default: float = 0.0) -> float:
        if raw_val is None or isinstance(raw_val, bool):
            return float(default)
        try:
            fv = float(raw_val)
            return max(0.0, fv) if _m.isfinite(fv) else float(default)
        except (TypeError, ValueError, OverflowError):
            return float(default)

    eq = _safe_nonneg(total_equity_usdt, 0.0)
    ratio = max(0.10, min(0.85, _safe_nonneg(sleeve_budget_ratio, TREND_SLEEVE_DEFAULT_WEIGHT)))
    lev = max(0.25, min(2.0, _safe_nonneg(max_gross_leverage, 1.0)))
    syms = [_normalize_usdt_symbol(s) for s in _resolve_trend_sleeve_symbols()]
    eff_syms = syms
    if active_symbols is not None:
        _act_set = {_normalize_usdt_symbol(s) for s in active_symbols if s}
        _inter = [s for s in syms if s in _act_set]
        if _inter:
            eff_syms = _inter
    if sleeve_weights:
        raw_w = {s: _safe_nonneg(sleeve_weights.get(s, sleeve_weights.get(s.replace("/", ""), 0.0)), 0.0) for s in eff_syms}
        w_sum = sum(raw_w.values())
        norm_w = {s: (raw_w[s] / w_sum) for s in eff_syms} if (w_sum > 1e-12 and _m.isfinite(w_sum)) else {s: 1.0 / len(eff_syms) for s in eff_syms}
    else:
        norm_w = {s: 1.0 / len(eff_syms) for s in eff_syms}
    sleeve_notional = eq * ratio * lev
    vsf_notional = eq * (1.0 - ratio) * lev
    return {
        "live_order_entry_approved": False,
        "sleeve_budget_ratio": round(ratio, 4),
        "vsf_budget_ratio": round(1.0 - ratio, 4),
        "sleeve_max_notional_usdt": round(sleeve_notional, 4),
        "vsf_max_notional_usdt": round(vsf_notional, 4),
        "active_sleeve_count": len(eff_syms),
        "sleeve_symbol_weights": {s: round(w, 6) for s, w in norm_w.items()},
        "sleeve_symbol_caps_usdt": {s: round(sleeve_notional * w, 4) for s, w in norm_w.items()},
    }


def _normalize_usdt_symbol(symbol: str) -> str:
    sym_norm = str(symbol or "").strip().upper()
    if "/" not in sym_norm and sym_norm.endswith("USDT") and len(sym_norm) > 4:
        sym_norm = f"{sym_norm[:-4]}/USDT"
    return sym_norm


def parse_symbol_profiles_from_env(raw: str | None = None) -> dict[str, tuple[str, str]]:
    """Parse per-symbol optimal strategy & timeframe overrides from CRYPTO_SYMBOL_PROFILES."""
    text = raw if raw is not None else os.getenv("CRYPTO_SYMBOL_PROFILES", "")
    out: dict[str, tuple[str, str]] = {}
    for entry in str(text or "").split(","):
        parts = [p.strip() for p in entry.split(":") if p.strip()]
        if len(parts) >= 2:
            sym_norm = _normalize_usdt_symbol(parts[0])
            prof = parts[1].lower()
            tf = parts[2].lower() if len(parts) >= 3 else ""
            if sym_norm and prof:
                out[sym_norm] = (prof, tf)
    return out


def resolve_symbol_timeframe(symbol: str, default_tf: str | None = None) -> str | None:
    """Resolve per-symbol execution timeframe from CRYPTO_SYMBOL_TIMEFRAMES / CRYPTO_SYMBOL_PROFILES or defaults."""
    if default_tf:
        return str(default_tf).strip().lower()
    sym_norm = _normalize_usdt_symbol(symbol)
    prof_map = parse_symbol_profiles_from_env()
    if sym_norm in prof_map and prof_map[sym_norm][1]:
        return prof_map[sym_norm][1]
    raw_map = os.getenv("CRYPTO_SYMBOL_TIMEFRAMES", "").strip()
    overrides: dict[str, str] = {}
    for entry in raw_map.split(","):
        if ":" in entry:
            k, v = entry.split(":", 1)
            k_norm = _normalize_usdt_symbol(k)
            if k_norm and v.strip():
                overrides[k_norm] = v.strip().lower()
    return overrides.get(sym_norm) or DEFAULT_SYMBOL_TIMEFRAMES.get(sym_norm)


def parse_configured_symbols(raw: str | None = None) -> list[str]:
    text = raw if raw is not None else os.getenv("CRYPTO_BOT_SYMBOLS", "")
    if not text.strip():
        return list(DEFAULT_CRYPTO_SYMBOLS)
    seen: set[str] = set()
    out: list[str] = []
    for part in text.split(","):
        sym = part.strip().upper()
        if not sym:
            continue
        if "/" not in sym and sym.endswith("USDT") and len(sym) > 4:
            sym = f"{sym[:-4]}/USDT"
        if sym not in seen:
            seen.add(sym)
            out.append(sym)
    return out or list(DEFAULT_CRYPTO_SYMBOLS)


def attach_bot_safety_context(bot: CryptoTradingBot, reconciliation_service: Any | None = None) -> CryptoTradingBot:
    """Ensure reconciliation_service and per-symbol InstrumentSpec are attached to a CryptoTradingBot."""
    if reconciliation_service is not None:
        bot.reconciliation_service = reconciliation_service
    spec = get_instrument_spec(getattr(bot, "symbol", "BTC/USDT"))
    bot.instrument_spec = spec
    return bot


def _btc_benchmark_ttl_sec(timeframe: str) -> float:
    tf = str(timeframe or "").strip().lower()
    if tf in {"1h", "2h", "4h", "6h", "12h", "1d"}:
        return 180.0
    if tf in {"15m", "30m"}:
        return 60.0
    if tf in {"1m", "3m", "5m"}:
        return 30.0
    return 60.0


class PassiveNeutralSleeveStrategy(BaseStrategy):
    def __init__(self, timeframe: str = "4h") -> None:
        self.timeframe = str(timeframe or "4h").strip().lower()
        self.preferred_timeframe = self.timeframe
        self.name = "passive_neutral_sleeve_c"
        self.min_history_bars = 30
        self.enable_pyramiding = False
        self.bypass_external_regime_filter = True

    def generate_signals(
        self,
        df: pd.DataFrame,
        btc_df: pd.DataFrame | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        del btc_df, kwargs
        out = df.copy()
        if out.empty:
            out["signal"] = 0.0
            out["raw_signal"] = 0.0
            out["target_weight"] = 0.0
            out["signal_dir"] = 0
            out["ann_vol"] = 0.0
            out["momentum_ret"] = 0.0
            return out
        h_col = "High" if "High" in out.columns else ("high" if "high" in out.columns else "")
        l_col = "Low" if "Low" in out.columns else ("low" if "low" in out.columns else "")
        c_col = "Close" if "Close" in out.columns else ("close" if "close" in out.columns else "")
        if h_col and l_col and c_col:
            high_s = pd.to_numeric(out[h_col], errors="coerce")
            low_s = pd.to_numeric(out[l_col], errors="coerce")
            close_s = pd.to_numeric(out[c_col], errors="coerce")
            prev_c = close_s.shift(1)
            tr = pd.concat(
                [(high_s - low_s).abs(), (high_s - prev_c).abs(), (low_s - prev_c).abs()],
                axis=1,
            ).max(axis=1)
            atr_s = tr.rolling(14, min_periods=5).mean().fillna(0.0)
            out["ATR"] = atr_s
            out["ATR_PCT"] = (atr_s / close_s.replace(0.0, np.nan)).fillna(0.0)
        out["signal"] = 0.0
        out["raw_signal"] = 0.0
        out["target_weight"] = 0.0
        out["signal_dir"] = 0
        out["ann_vol"] = 0.0
        out["momentum_ret"] = 0.0
        return out


class MultiSymbolBotManager:
    """Coordinates independent CryptoTradingBot instances with portfolio-level risk allocation."""

    def __init__(
        self,
        symbols: list[str] | None = None,
        *,
        strategy_factory: Callable[[str], BaseStrategy] | None = None,
        exchange_adapter: Any | None = None,
        reconciliation_service: Any | None = None,
        exec_timeframe: str | None = None,
        portfolio_allocator: PortfolioRiskAllocator | None = None,
        secondary_profiles: list[dict[str, Any]] | None = None,
    ) -> None:
        self.symbols = parse_configured_symbols(",".join(symbols) if symbols else None)
        self.exchange_adapter = exchange_adapter
        self.reconciliation_service = reconciliation_service
        self.portfolio_allocator = portfolio_allocator
        self.bots: dict[str, CryptoTradingBot] = {}
        self._secondary_last_step_ts: dict[str, float] = {}
        self._btc_df_ttl_cache: dict[str, tuple[float, Any]] = {}
        for sym in self.symbols:
            strat = strategy_factory(sym) if callable(strategy_factory) else None
            sym_tf = resolve_symbol_timeframe(sym, exec_timeframe)
            bot = CryptoTradingBot(
                symbol=sym,
                strategy=strat,
                exchange_adapter=exchange_adapter,
                exec_timeframe=sym_tf,
            )
            attach_bot_safety_context(bot, reconciliation_service)
            self.bots[sym] = bot

        for prof in (secondary_profiles or []):
            if not isinstance(prof, dict):
                continue
            p_sym = _normalize_usdt_symbol(str(prof.get("symbol") or ""))
            p_tf = str(prof.get("timeframe") or "4h").strip().lower()
            p_strat_name = str(prof.get("strategy") or "cta_trend_4h").strip().lower()
            if not p_sym:
                continue
            slot_key = f"{p_sym}@{p_tf}:{p_strat_name}"
            if slot_key in self.bots:
                continue
            p_strat = None
            try:
                from crypto_trading.prejudge_gate import build_strategy_for_profile
                p_strat = build_strategy_for_profile(p_strat_name, timeframe=p_tf, symbol=p_sym, use_meta_filter=True)[0]
            except Exception as _strat_exc:
                _logger.error("FAIL_CLOSED build_strategy_for_profile failed for %s (%s/%s): %s", p_sym, p_strat_name, p_tf, _strat_exc)
                raise ValueError(f"UNMAPPED_STRATEGY_PROFILE:{p_sym}:{p_strat_name}@{p_tf}") from _strat_exc
            sec_bot = CryptoTradingBot(
                symbol=p_sym,
                strategy=p_strat,
                exchange_adapter=exchange_adapter,
                exec_timeframe=p_tf,
            )
            attach_bot_safety_context(sec_bot, reconciliation_service)
            self.bots[slot_key] = sec_bot
        self.statarb_symbols: set[str] = set()
        if os.getenv("CROSS_SECTIONAL_STATARB_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on"):
            try:
                from crypto_trading.strategies.cross_sectional_crypto_alpha import STATARB_ALT_UNIVERSE
                _managed_syms = {_normalize_usdt_symbol(str(getattr(b, "symbol", s)).split(":")[0]) for s, b in self.bots.items()}
                self.statarb_symbols = {
                    _normalize_usdt_symbol(s)
                    for s in STATARB_ALT_UNIVERSE
                    if _normalize_usdt_symbol(s) not in _managed_syms
                }
            except Exception:
                self.statarb_symbols = set()
        self.sleeve_c_symbols: set[str] = set()
        if (
            os.getenv("CRYPTO_MULTI_SLEEVE_NETTING_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")
            and os.getenv("CRYPTO_SLEEVE_C_FULL_UNIVERSE", "false").strip().lower() in ("1", "true", "yes", "on")
            and os.getenv("CRYPTO_VENUE", "BINANCE_TESTNET").strip().upper() != "BITUNIX_LIVE"
        ):
            try:
                from crypto_trading.leg3_shadow_observer import SYMBOLS_12
                _existing_syms = {_normalize_usdt_symbol(str(getattr(b, "symbol", k)).split(":")[0]) for k, b in self.bots.items()}
                for _s12 in SYMBOLS_12:
                    _s_norm = _normalize_usdt_symbol(str(_s12))
                    if not _s_norm or _s_norm in _existing_syms:
                        continue
                    _c_bot = CryptoTradingBot(
                        symbol=_s_norm,
                        strategy=PassiveNeutralSleeveStrategy(timeframe="4h"),
                        exchange_adapter=exchange_adapter,
                        exec_timeframe="4h",
                    )
                    _c_bot.strategy_execution_mode = "CONTINUOUS_REBALANCE_MAKER"
                    _c_bot._continuous_rebalance_meta = {
                        "execution_mode": "CONTINUOUS_REBALANCE_MAKER",
                        "deadband": 0.05,
                        "emergency_atr_mult": 4.5,
                        "max_weight": 0.35,
                        "sleeve_c_passive": True,
                    }
                    attach_bot_safety_context(_c_bot, reconciliation_service)
                    self.bots[_s_norm] = _c_bot
                    self.sleeve_c_symbols.add(_s_norm)
                    _existing_syms.add(_s_norm)
            except Exception as _sc_init_exc:
                _logger.warning("Sleeve C 12-symbol passive bot expansion skipped: %s", _sc_init_exc)
        if self.portfolio_allocator is None:
            _env_max_pos = int(os.getenv("CRYPTO_MAX_OPEN_POSITIONS", "4") or 4)
            _eff_max_pos = max(_env_max_pos, len(self.bots)) if self.sleeve_c_symbols else max(1, min(_env_max_pos, max(2, len(self.bots))))
            self.portfolio_allocator = PortfolioRiskAllocator(max_open_positions=_eff_max_pos)
        _alloc_max_pos = int(getattr(self.portfolio_allocator, "max_open_positions", 0) or 0)
        if _alloc_max_pos > 0:
            for _sync_bot in self.bots.values():
                _sync_rm = getattr(_sync_bot, "risk_manager", None)
                if _sync_rm is not None and hasattr(_sync_rm, "max_open_positions"):
                    if int(getattr(_sync_rm, "max_open_positions", 0) or 0) < _alloc_max_pos:
                        _sync_rm.max_open_positions = _alloc_max_pos

    def seed_external_positions_from_remote(self, remote_positions: Sequence[Mapping[str, Any]] | None) -> dict[str, float]:
        if remote_positions is None:
            return dict(getattr(self, "external_positions_notional", None) or {})
        managed = {_normalize_usdt_symbol(str(getattr(b, "symbol", s)).split(":")[0]) for s, b in self.bots.items()}
        ext: dict[str, float] = {}
        for pos in remote_positions:
            if not isinstance(pos, Mapping):
                continue
            raw_sym = str(pos.get("symbol") or "").split(":")[0]
            norm_sym = _normalize_usdt_symbol(raw_sym)
            if not norm_sym or norm_sym in managed:
                continue
            qty = float(pos.get("contracts") or pos.get("qty") or pos.get("size") or pos.get("positionAmt") or 0.0)
            px = float(pos.get("markPrice") or pos.get("mark_price") or pos.get("entryPrice") or pos.get("entry_price") or 0.0)
            notional = abs(qty * px)
            if notional > 0.0:
                side = str(pos.get("side") or ("SHORT" if qty < 0 else "LONG")).upper()
                ext[norm_sym] = (-notional if side == "SHORT" else notional)
        self.external_positions_notional = ext
        self._last_ext_sync_ts = time.monotonic()
        return ext

    def sync_external_positions(self, force: bool = False) -> dict[str, float]:
        """Sync exchange positions for symbols NOT managed by self.bots into external_positions_notional."""
        adapter = self.exchange_adapter
        if adapter is None:
            return dict(getattr(self, "external_positions_notional", None) or {})
        now_m = time.monotonic()
        if not force and (now_m - float(getattr(self, "_last_ext_sync_ts", 0.0))) < 90.0:
            return dict(getattr(self, "external_positions_notional", None) or {})
        self._last_ext_sync_ts = now_m
        adapter = self.exchange_adapter
        if adapter is None:
            return dict(getattr(self, "external_positions_notional", None) or {})
        getter = getattr(adapter, "get_open_positions", None) or getattr(adapter, "fetch_positions", None)
        if not callable(getter):
            return dict(getattr(self, "external_positions_notional", None) or {})
        managed = {_normalize_usdt_symbol(str(getattr(b, "symbol", s)).split(":")[0]) for s, b in self.bots.items()}
        ext: dict[str, float] = {}
        try:
            for pos in (getter() or []):
                raw_sym = str(pos.get("symbol") or "").split(":")[0]
                norm_sym = _normalize_usdt_symbol(raw_sym)
                if not norm_sym or norm_sym in managed:
                    continue
                qty = float(pos.get("contracts") or pos.get("qty") or pos.get("size") or pos.get("positionAmt") or 0.0)
                px = float(pos.get("markPrice") or pos.get("mark_price") or pos.get("entryPrice") or pos.get("entry_price") or 0.0)
                notional = abs(qty * px)
                if notional > 0.0:
                    side = str(pos.get("side") or ("SHORT" if qty < 0 else "LONG")).upper()
                    ext[norm_sym] = (-notional if side == "SHORT" else notional)
        except Exception as exc:
            _logger.warning("sync_external_positions failed: %s", exc)
            return dict(getattr(self, "external_positions_notional", None) or {})
        self.external_positions_notional = ext
        if ext:
            if any(abs(v) >= 20.0 for v in ext.values()):
                _logger.warning("Detected %d unmanaged external exchange positions: %s", len(ext), sorted(ext.keys()))
            else:
                _logger.debug("Ignoring sub-$20 external exchange dust positions: %s", sorted(ext.keys()))
        return ext

    @property
    def primary_symbol(self) -> str:
        return self.symbols[0]

    @property
    def primary_bot(self) -> CryptoTradingBot:
        return self.bots[self.primary_symbol]

    def get_bot(self, symbol: str) -> CryptoTradingBot | None:
        norm = symbol.strip().upper()
        if norm in self.bots:
            return self.bots[norm]
        spec = get_instrument_spec(norm)
        return self.bots.get(spec.display_symbol)

    def active_positions_notional(self, mark_prices: dict[str, float] | None = None) -> dict[str, float]:
        from portfolio.risk_allocator import DEFAULT_DUST_NOTIONAL_USDT

        out: dict[str, float] = {}
        mp = mark_prices or {}
        for sym, bot in self.bots.items():
            real_sym = str(getattr(bot, "symbol", sym))
            pos = float(getattr(bot, "position", 0.0) or 0.0)
            px = float(mp.get(real_sym) or mp.get(sym) or getattr(bot, "last_price", 0.0) or getattr(bot, "entry_price", 0.0) or 0.0)
            notional = abs(pos * px)
            if notional >= DEFAULT_DUST_NOTIONAL_USDT:
                side = str(getattr(bot, "position_side", "LONG") or "LONG").upper()
                sign = -1.0 if side == "SHORT" else 1.0
                prev = out.get(real_sym)
                if prev is None:
                    out[real_sym] = sign * notional
                else:
                    out[real_sym] = prev + sign * notional
        for ext_sym, ext_notional in (getattr(self, "external_positions_notional", None) or {}).items():
            if abs(float(ext_notional or 0.0)) >= DEFAULT_DUST_NOTIONAL_USDT and ext_sym not in out:
                out[str(ext_sym)] = float(ext_notional)
        return out

    @staticmethod
    def _bot_mark_equity(bot: Any, mark_prices: dict[str, float] | None = None) -> float:
        mp = mark_prices or {}
        sym = str(getattr(bot, "symbol", "") or "")
        px = float(mp.get(sym) or getattr(bot, "last_price", 0.0) or getattr(bot, "entry_price", 0.0) or 0.0)
        if hasattr(bot, "get_equity") and px > 0:
            try:
                return float(bot.get_equity(px))
            except Exception as _eq_exc:
                _logger.debug("Failed computing mark equity for %s: %s", sym, _eq_exc)
        return float(getattr(bot, "balance_usdt", 0.0) or 0.0)

    def _compute_portfolio_equity(self, mark_prices: dict[str, float] | None = None) -> float:
        _bots_vals = list(self.bots.values())
        if not _bots_vals:
            return 0.0
        _n_bots = len(_bots_vals)
        if self.exchange_adapter is None and _n_bots > 1:
            _init_anchor = float(getattr(getattr(_bots_vals[0], "risk_manager", None), "initial_capital", 0.0) or getattr(_bots_vals[0], "balance_usdt", 0.0) or 0.0)
            if _init_anchor > 0.0:
                return max(0.0, _init_anchor + sum(self._bot_mark_equity(b, mark_prices) - _init_anchor for b in _bots_vals))
            return sum(self._bot_mark_equity(b, mark_prices) for b in _bots_vals) / _n_bots
        if _n_bots > 1:
            _shared_bal = sum(float(getattr(b, "balance_usdt", 0.0) or 0.0) for b in _bots_vals) / _n_bots
            _total_unrl = sum(
                self._bot_mark_equity(b, mark_prices) - float(getattr(b, "balance_usdt", 0.0) or 0.0)
                for b in _bots_vals
            )
            return max(0.0, _shared_bal + _total_unrl)
        return self._bot_mark_equity(_bots_vals[0], mark_prices)

    def evaluate_portfolio_gate(
        self,
        symbol: str,
        requested_notional_usdt: float,
        *,
        is_reduce_only: bool = False,
        mark_prices: dict[str, float] | None = None,
        realized_ann_vol: float | None = None,
        target_ann_vol: float = 0.40,
        proposed_side: str = "LONG",
        above_principal: bool = False,
        allow_pyramid_leverage: bool = False,
        slot_key: str | None = None,
        daily_drawdown_pct: float | None = None,
        max_daily_dd_pct: float = 0.03,
        avg_pairwise_corr: float | None = None,
        corr_matrix: dict[str, dict[str, float]] | None = None,
        execution_drift_summary: dict[str, Any] | None = None,
    ) -> PortfolioAllocationDecision:
        _avg_eq = self._compute_portfolio_equity(mark_prices)
        _sym_bot = (self.bots.get(slot_key) if slot_key else None) or self.bots.get(symbol)
        total_eq = max(_avg_eq, self._bot_mark_equity(_sym_bot, mark_prices)) if (allow_pyramid_leverage and _sym_bot is not None) else _avg_eq
        self.portfolio_allocator.update_equity(total_eq)
        if not is_reduce_only and daily_drawdown_pct is not None and float(daily_drawdown_pct) >= float(max_daily_dd_pct):
            return PortfolioAllocationDecision(
                allowed=False,
                symbol=symbol,
                approved_notional_usdt=0.0,
                reason=f"DAILY_DD_BREAKER({float(daily_drawdown_pct):.4f}>={float(max_daily_dd_pct):.4f})",
            )
        scaled_req = float(requested_notional_usdt)
        if not is_reduce_only:
            try:
                from quant_core.continuous_feedback_engine import load_symbol_feedback_multiplier
                scaled_req *= load_symbol_feedback_multiplier(symbol)
            except Exception as _fb_exc:
                _logger.debug("continuous feedback multiplier skipped for %s: %s", symbol, _fb_exc)
            _active_pos_now = self.active_positions_notional(mark_prices)
            _other_open_cnt = sum(
                1 for _ok, _ov in _active_pos_now.items()
                if abs(float(_ov or 0.0)) > 1e-8 and _normalize_usdt_symbol(_ok) != _normalize_usdt_symbol(symbol)
            )
            if avg_pairwise_corr is not None and _other_open_cnt >= 1 and float(avg_pairwise_corr) >= 0.75:
                scaled_req *= 0.60
                _logger.info("[CORR_SPIKE_DELEVERAGE] %s other_open=%d avg_corr=%.3f -> 0.60x", symbol, _other_open_cnt, float(avg_pairwise_corr))
            _drift = execution_drift_summary
            if _drift is None and not os.getenv("PYTEST_CURRENT_TEST"):
                try:
                    import json as _json
                    from pathlib import Path as _Path
                    _now_dc = time.monotonic()
                    _dc_hit = getattr(self, "_drift_report_cache", None)
                    if isinstance(_dc_hit, tuple) and len(_dc_hit) == 2 and (_now_dc - float(_dc_hit[0])) < 60.0:
                        _drift = _dc_hit[1]
                    else:
                        _dp_p = _Path(__file__).resolve().parents[1] / "data_persistence" / "execution_drift_report.json"
                        if _dp_p.is_file():
                            _raw_dr = _json.loads(_dp_p.read_text(encoding="utf-8"))
                            _dr_outer = _raw_dr.get("implementation_shortfall") or {}
                            _is_blk = _dr_outer.get("implementation_shortfall") or {}
                            _drift = {
                                "mean_bps": _is_blk.get("mean_bps", 0.0),
                                "p95_bps": _is_blk.get("p95_bps", 0.0),
                                "avg_fee_bps": _dr_outer.get("avg_fee_bps", 0.0),
                                "total_exec_drag_bps": _dr_outer.get("total_exec_drag_bps", 0.0),
                            }
                        self._drift_report_cache = (_now_dc, _drift)
                except Exception as _dr_exc:
                    _logger.debug("execution_drift_report read skipped: %s", _dr_exc)
            if isinstance(_drift, dict):
                _d_mean = float(_drift.get("mean_bps") or 0.0)
                _d_p95 = float(_drift.get("p95_bps") or 0.0)
                _d_fee = float(_drift.get("avg_fee_bps") or 0.0)
                _d_drag = float(_drift.get("total_exec_drag_bps") or 0.0)
                if _d_mean > 10.0 or _d_p95 > 30.0 or _d_fee > 6.0 or _d_drag > 10.0:
                    scaled_req *= 0.75
                    _logger.info(
                        "[EXEC_DRIFT_GUARD] %s mean_bps=%.2f p95_bps=%.2f avg_fee_bps=%.2f drag_bps=%.2f -> 0.75x Maker-tight",
                        symbol, _d_mean, _d_p95, _d_fee, _d_drag,
                    )
        _strat_obj = getattr(_sym_bot, "strategy", None) if _sym_bot is not None else None
        _strat_already_vol_targeted = bool(
            _sym_bot is not None
            and (
                hasattr(_strat_obj, "target_ann_vol")
                or str(getattr(_sym_bot, "strategy_execution_mode", "") or "").upper() == "CONTINUOUS_REBALANCE_MAKER"
            )
        )
        if not is_reduce_only and (not _strat_already_vol_targeted) and realized_ann_vol is not None and realized_ann_vol > 1e-6:
            vol_mult = max(0.25, min(1.50, float(target_ann_vol) / float(realized_ann_vol)))
            scaled_req *= vol_mult
        _sleeve_syms = _resolve_trend_sleeve_symbols()
        _sleeve_c_syms = getattr(self, "sleeve_c_symbols", None) or set()
        if (
            not is_reduce_only
            and os.getenv("CRYPTO_TREND_SLEEVE_TESTNET_ENABLED", "false").strip().lower() in ("1", "true", "yes")
            and _normalize_usdt_symbol(symbol) in _sleeve_syms
            and _normalize_usdt_symbol(symbol) not in _sleeve_c_syms
        ):
            _raw_sleeve_lev = float(getattr(self.portfolio_allocator, "max_total_exposure_pct", getattr(self.portfolio_allocator, "max_gross_leverage", 1.0)) or 1.0)
            _env_sleeve_lev = os.getenv("CRYPTO_TREND_SLEEVE_MAX_GROSS_LEV")
            if _env_sleeve_lev is not None and str(_env_sleeve_lev).strip():
                _raw_sleeve_lev = float(_env_sleeve_lev)
            _clamped_sleeve_lev = min(1.0, max(0.25, _raw_sleeve_lev))
            _active_map = self.active_positions_notional(mark_prices)
            _sym_norm = _normalize_usdt_symbol(symbol)
            _active_sleeve_syms: set[str] = {_sym_norm}
            for _ak, _av in _active_map.items():
                _an = _normalize_usdt_symbol(_ak)
                if _an in _sleeve_syms and abs(float(_av or 0.0)) > 1e-8:
                    _active_sleeve_syms.add(_an)
            for _bk, _bv in self.bots.items():
                _bn = _normalize_usdt_symbol(getattr(_bv, "symbol", _bk))
                if _bn in _sleeve_syms and int(getattr(_bv, "_last_signal_dir", 0) or 0) != 0:
                    _active_sleeve_syms.add(_bn)
            _bucket = allocate_trend_sleeve_risk_bucket(
                total_equity_usdt=total_eq,
                sleeve_budget_ratio=float(os.getenv("CRYPTO_TREND_SLEEVE_BUDGET_RATIO", str(TREND_SLEEVE_DEFAULT_WEIGHT)) or TREND_SLEEVE_DEFAULT_WEIGHT),
                max_gross_leverage=_clamped_sleeve_lev,
                active_symbols=tuple(sorted(_active_sleeve_syms)),
            )
            _sleeve_used = sum(abs(float(v or 0.0)) for k, v in _active_map.items() if _normalize_usdt_symbol(k) in _sleeve_syms)
            _sleeve_rem = max(0.0, float(_bucket["sleeve_max_notional_usdt"]) - _sleeve_used)
            _same_side_cap_pct = min(1.0, max(0.10, float(os.getenv("CRYPTO_TREND_SLEEVE_SAME_SIDE_NET_CAP_PCT", "0.60") or 0.60)))
            _same_side_cap_usdt = total_eq * _same_side_cap_pct
            _prop_sign = 1.0 if str(proposed_side or "").upper() == "LONG" else (-1.0 if str(proposed_side or "").upper() == "SHORT" else 0.0)
            _sleeve_signed_net = sum(float(v or 0.0) for k, v in _active_map.items() if _normalize_usdt_symbol(k) in _sleeve_syms)
            _same_side_rem = _same_side_cap_usdt if _prop_sign == 0.0 else max(0.0, _same_side_cap_usdt - (_prop_sign * _sleeve_signed_net))
            _sym_cap = float(_bucket["sleeve_symbol_caps_usdt"].get(_sym_norm, 0.0))
            _sym_used = abs(float(_active_map.get(symbol) or _active_map.get(_sym_norm) or 0.0))
            _sym_rem = max(0.0, _sym_cap - _sym_used)
            _bucket_allow = min(_sleeve_rem, _sym_rem, _same_side_rem)
            if _bucket_allow <= 1e-6:
                return PortfolioAllocationDecision(
                    allowed=False,
                    symbol=symbol,
                    approved_notional_usdt=0.0,
                    reason=f"TREND_SLEEVE_BUCKET_CAP(used={_sleeve_used:.2f}/{_bucket['sleeve_max_notional_usdt']:.2f},same_side_rem={_same_side_rem:.2f})",
                )
            scaled_req = min(scaled_req, _bucket_allow)
        _sa_exempt = (getattr(self, "statarb_symbols", None) or set()) | (getattr(self, "sleeve_c_symbols", None) or set())
        _alloc_kwargs: dict[str, Any] = {
            "symbol": symbol,
            "requested_notional_usdt": scaled_req,
            "active_positions_notional": self.active_positions_notional(mark_prices),
            "is_reduce_only": is_reduce_only,
            "proposed_side": proposed_side,
            "above_principal": above_principal,
            "allow_pyramid_leverage": allow_pyramid_leverage,
            "slot_exempt_symbols": _sa_exempt,
        }
        if daily_drawdown_pct is not None:
            _alloc_kwargs["current_drawdown_pct"] = float(daily_drawdown_pct)
        _eff_cm = corr_matrix if corr_matrix is not None else getattr(self, "_last_corr_matrix", None)
        if _eff_cm:
            _alloc_kwargs["corr_matrix"] = _eff_cm
        try:
            return self.portfolio_allocator.evaluate_allocation(**_alloc_kwargs)
        except TypeError:
            _alloc_kwargs.pop("corr_matrix", None)
            _alloc_kwargs.pop("current_drawdown_pct", None)
            try:
                return self.portfolio_allocator.evaluate_allocation(**_alloc_kwargs)
            except TypeError:
                _alloc_kwargs.pop("slot_exempt_symbols", None)
                return self.portfolio_allocator.evaluate_allocation(**_alloc_kwargs)

    def set_exchange_adapter(self, adapter: Any | None) -> None:
        self.exchange_adapter = adapter
        for bot in self.bots.values():
            bot.exchange_adapter = adapter

    def switch_strategy_all(self, strategy_factory: Callable[[str], BaseStrategy]) -> None:
        for sym, bot in self.bots.items():
            bot.strategy = strategy_factory(sym)

    def step_all(self, mark_prices: dict[str, float] | None = None) -> dict[str, dict[str, Any]]:
        _t_cycle_start = time.perf_counter()
        _fetch_ms = 0.0
        _compute_ms = 0.0
        _exec_ms = 0.0
        self._step_cycle_count = int(getattr(self, "_step_cycle_count", 0) or 0) + 1
        _t_f0 = time.perf_counter()
        _sync_pos_ms = 0.0
        _ohlcv_ms = 0.0
        _book_ticker_ms = 0.0
        _open_orders_ms = 0.0
        self.sync_external_positions()
        _sync_pos_ms = (time.perf_counter() - _t_f0) * 1000.0
        if (
            len(self.bots) >= 2
            and not os.getenv("PYTEST_CURRENT_TEST")
            and getattr(self, "exchange_adapter", None) is not None
        ):
            try:
                from concurrent.futures import ThreadPoolExecutor
                from crypto_trading.data_loader import CryptoDataLoader
                _needed_tfs: set[str] = set()
                for _sb in self.bots.values():
                    _btf = str(getattr(_sb, "exec_timeframe", "4h") or "4h")
                    _ce = self._btc_df_ttl_cache.get(_btf)
                    if _ce is None or (time.monotonic() - _ce[0]) >= _btc_benchmark_ttl_sec(_btf):
                        _needed_tfs.add(_btf)
                _btc_bot_avail = next(
                    (
                        _bb for _bb in self.bots.values()
                        if str(getattr(_bb, "symbol", "")).upper() == "BTC/USDT"
                    ),
                    None,
                )
                _btc_ldr = getattr(self, "_cached_btc_loader", None)
                if _btc_ldr is None:
                    _btc_ldr = CryptoDataLoader("BTC/USDT")
                    self._cached_btc_loader = _btc_ldr
                _shared_ex = getattr(self, "_shared_prefetch_executor", None)
                if _shared_ex is None:
                    _shared_ex = ThreadPoolExecutor(max_workers=12)
                    self._shared_prefetch_executor = _shared_ex
                def _prefetch_btc(_tf: str) -> tuple[str, Any]:
                    try:
                        _ce_b = self._btc_df_ttl_cache.get(_tf)
                        _prev_bdf = _ce_b[1] if _ce_b is not None else None
                        if _prev_bdf is not None and len(_prev_bdf) >= 950 and _tf in ("4h", "1d"):
                            _inc_df = _btc_ldr.fetch_ohlcv(limit=5, timeframe=_tf, allow_synthetic=False, allow_cache=True)
                            if _inc_df is not None and not getattr(_inc_df, "empty", False):
                                _merged_b = pd.concat([_prev_bdf, _inc_df])
                                _merged_b = _merged_b[~_merged_b.index.duplicated(keep="last")].sort_index().tail(1000)
                                return (_tf, _merged_b)
                            return (_tf, _prev_bdf)
                        _df = _btc_ldr.fetch_ohlcv(limit=1000, timeframe=_tf, allow_synthetic=False, allow_cache=True)
                        return (_tf, _df)
                    except Exception:
                        _ce_fb = self._btc_df_ttl_cache.get(_tf)
                        return (_tf, _ce_fb[1] if _ce_fb is not None else None)
                if _needed_tfs and _btc_bot_avail is None:
                    _now_pm = time.monotonic()
                    for _tf_k, _tf_df in _shared_ex.map(_prefetch_btc, sorted(_needed_tfs)):
                        if _tf_df is not None and not getattr(_tf_df, "empty", False):
                            self._btc_df_ttl_cache[_tf_k] = (_now_pm, _tf_df)
                _allow_syn_pf = os.getenv("CRYPTO_ALLOW_SYNTHETIC_IN_BOT", "false").strip().lower() == "true"
                _now_1h_m = time.monotonic()
                def _prefetch_bot_ohlcv(_item: tuple[str, Any]) -> tuple[Any, dict[tuple[str, int], Any] | None]:
                    _sk, _bt = _item
                    _ldr = getattr(_bt, "loader", None)
                    if _ldr is None:
                        return (_bt, None)
                    _tf_e = str(getattr(_bt, "exec_timeframe", "4h") or "4h")
                    _req_l = max(1000, int(getattr(getattr(_bt, "strategy", None), "min_history_bars", 1000) or 1000))
                    _cached_e = getattr(_bt, "_cached_exec_df", None)
                    _full_ts_e = float(getattr(_bt, "_cached_exec_full_ts", 0.0) or 0.0)
                    _full_ref_age = _now_1h_m - _full_ts_e
                    _full_ref_due = _full_ref_age >= (14400.0 if _tf_e in ("4h", "1d") else 3600.0)
                    _has_warm_e = _cached_e is not None and (
                        len(_cached_e) >= (_req_l - 50)
                        or (_full_ts_e > 0.0 and len(_cached_e) >= 100)
                    )
                    _use_inc = (
                        (not _full_ref_due)
                        and _has_warm_e
                        and (_req_l > 1000 or _tf_e in ("4h", "1d"))
                    )
                    _f_lim = (5 if _tf_e in ("4h", "1d") else 100) if _use_inc else _req_l
                    _byp = bool(getattr(getattr(_bt, "strategy", None), "bypass_external_regime_filter", False))
                    _cached_1h = getattr(_bt, "_cached_1h_df", None)
                    _cached_1h_ts = float(getattr(_bt, "_cached_1h_ts", 0.0) or 0.0)
                    _need_1h = (not _byp) and (_cached_1h is None or len(_cached_1h) < 95 or (_now_1h_m - _cached_1h_ts) >= 600.0)
                    _h_lim = 5 if (_cached_1h is not None and len(_cached_1h) >= 95) else 100
                    _is_flat_passive = (
                        type(getattr(_bt, "strategy", None)).__name__ == "PassiveNeutralSleeveStrategy"
                        and abs(float(getattr(_bt, "position", 0.0) or 0.0)) == 0.0
                        and abs(float(getattr(_bt, "position_qty", 0.0) or 0.0)) == 0.0
                    )
                    _cached_e_ts = float(getattr(_bt, "_cached_exec_ts", 0.0) or 0.0)
                    _tf_bar_sec = 14400 if _tf_e == "4h" else (86400 if _tf_e == "1d" else 0)
                    _cur_bar_bucket = int(time.time()) // _tf_bar_sec if _tf_bar_sec > 0 else -1
                    _same_bar_bucket = _tf_bar_sec > 0 and getattr(_bt, "_cached_exec_bar_bucket", None) == _cur_bar_bucket
                    _closed_ttl = (900.0 if _same_bar_bucket else 0.0) if _tf_bar_sec > 0 else 30.0
                    if _use_inc and (_now_1h_m - _cached_e_ts) < _closed_ttl and _cached_e is not None:
                        _out_d = {(_tf_e, _f_lim): _cached_e.tail(_f_lim)}
                        if (not _byp) and _cached_1h is not None:
                            _out_d[("1h", 100)] = _cached_1h
                        return (_bt, _out_d)
                    _out_d: dict[tuple[str, int], Any] = {}
                    try:
                        if hasattr(_ldr, "fetch_ohlcv_result"):
                            _re = _ldr.fetch_ohlcv_result(limit=_f_lim, timeframe=_tf_e, allow_synthetic=_allow_syn_pf, allow_cache=_allow_syn_pf)
                            _se = getattr(getattr(_re, "source", None), "value", str(getattr(_re, "source", "")))
                            if _allow_syn_pf or ((not getattr(_re, "is_synthetic", False)) and _se in ("LIVE", "EXCHANGE")):
                                _out_d[(_tf_e, _f_lim)] = _re.df
                                _bt._cached_exec_ts = _now_1h_m
                                if _tf_bar_sec > 0:
                                    _bt._cached_exec_bar_bucket = _cur_bar_bucket
                                if (not _use_inc) and _re.df is not None and not getattr(_re.df, "empty", False):
                                    _bt._cached_exec_df = _re.df.copy()
                                    _bt._cached_exec_full_ts = _now_1h_m
                                    _inc_l = 5 if _tf_e in ("4h", "1d") else 100
                                    _out_d[(_tf_e, _inc_l)] = _re.df.tail(_inc_l)
                            else:
                                return (_bt, None)
                            if _need_1h:
                                _rh = _ldr.fetch_ohlcv_result(limit=_h_lim, timeframe="1h", allow_synthetic=_allow_syn_pf, allow_cache=_allow_syn_pf)
                                _sh = getattr(getattr(_rh, "source", None), "value", str(getattr(_rh, "source", "")))
                                if _allow_syn_pf or ((not getattr(_rh, "is_synthetic", False)) and _sh in ("LIVE", "EXCHANGE")):
                                    _h_df = _rh.df
                                    if _h_lim == 5 and _cached_1h is not None and _h_df is not None and not getattr(_h_df, "empty", False):
                                        _h_df = pd.concat([_cached_1h, _h_df])
                                        _h_df = _h_df[~_h_df.index.duplicated(keep="last")].sort_index().tail(100)
                                    _bt._cached_1h_df = _h_df
                                    _bt._cached_1h_ts = _now_1h_m
                                    _out_d[("1h", 100)] = _h_df
                                else:
                                    return (_bt, None)
                            elif (not _byp) and _cached_1h is not None:
                                _out_d[("1h", 100)] = _cached_1h
                        elif hasattr(_ldr, "fetch_ohlcv"):
                            _pf_raw_df = _ldr.fetch_ohlcv(limit=_f_lim, timeframe=_tf_e, allow_synthetic=_allow_syn_pf)
                            _out_d[(_tf_e, _f_lim)] = _pf_raw_df
                            _bt._cached_exec_ts = _now_1h_m
                            if _tf_bar_sec > 0:
                                _bt._cached_exec_bar_bucket = _cur_bar_bucket
                            if (not _use_inc) and _pf_raw_df is not None and not getattr(_pf_raw_df, "empty", False):
                                _bt._cached_exec_df = _pf_raw_df.copy()
                                _bt._cached_exec_full_ts = _now_1h_m
                                _inc_l2 = 5 if _tf_e in ("4h", "1d") else 100
                                _out_d[(_tf_e, _inc_l2)] = _pf_raw_df.tail(_inc_l2)
                            if _need_1h:
                                _h_df = _ldr.fetch_ohlcv(limit=_h_lim, timeframe="1h", allow_synthetic=_allow_syn_pf)
                                if _h_lim == 5 and _cached_1h is not None and _h_df is not None and not getattr(_h_df, "empty", False):
                                    _h_df = pd.concat([_cached_1h, _h_df])
                                    _h_df = _h_df[~_h_df.index.duplicated(keep="last")].sort_index().tail(100)
                                _bt._cached_1h_df = _h_df
                                _bt._cached_1h_ts = _now_1h_m
                                _out_d[("1h", 100)] = _h_df
                            elif (not _byp) and _cached_1h is not None:
                                _out_d[("1h", 100)] = _cached_1h
                        else:
                            return (_bt, None)
                        return (_bt, _out_d if _out_d else None)
                    except Exception:
                        return (_bt, None)
                _first_adapter = next(
                    (getattr(_b, "exchange_adapter", None) for _b in self.bots.values() if getattr(_b, "exchange_adapter", None) is not None),
                    None,
                )
                _bulk_fn = getattr(getattr(_first_adapter, "exchange", None), "fapiPublicGetTickerBookTicker", None)
                def _pf_book_ticker() -> dict[str, dict[str, float]] | None:
                    if not callable(_bulk_fn):
                        return None
                    try:
                        _bt_rows = _bulk_fn()
                        if not isinstance(_bt_rows, list):
                            return None
                        _bt_ts = time.monotonic()
                        _tkr_map: dict[str, dict[str, float]] = {}
                        for _br in _bt_rows:
                            if isinstance(_br, dict) and _br.get("symbol"):
                                _bp = float(_br.get("bidPrice") or 0.0)
                                _ap = float(_br.get("askPrice") or 0.0)
                                if _bp > 0.0 and _ap > 0.0:
                                    _tkr_map[str(_br["symbol"]).upper()] = {
                                        "bid": _bp,
                                        "ask": _ap,
                                        "last": 0.5 * (_bp + _ap),
                                        "bidVolume": float(_br.get("bidQty") or 0.0),
                                        "askVolume": float(_br.get("askQty") or 0.0),
                                        "_ts_mono": _bt_ts,
                                    }
                        return _tkr_map
                    except Exception as _bt_exc:
                        _logger.debug("bulk bookTicker prefetch skipped: %s", _bt_exc)
                        return None
                _oo_bots = [
                    _bo for _bo in self.bots.values()
                    if getattr(_bo, "pending_limit_order", None) is not None
                    and getattr(_bo, "exchange_adapter", None) is not None
                    and callable(getattr(getattr(_bo, "exchange_adapter", None), "fetch_open_orders", None))
                ]
                _oo_ts = time.monotonic()
                def _pf_oo(_bo: Any) -> tuple[Any, list[Any] | None]:
                    try:
                        return (_bo, list(_bo.exchange_adapter.fetch_open_orders(_bo.symbol) or []))
                    except Exception:
                        return (_bo, None)
                _t_pf_start = time.perf_counter()
                _bt_fut = _shared_ex.submit(_pf_book_ticker) if callable(_bulk_fn) else None
                _oo_futs = [_shared_ex.submit(_pf_oo, _bo) for _bo in _oo_bots]
                _t_oh0 = time.perf_counter()
                for _bt_obj, _pf_map in _shared_ex.map(_prefetch_bot_ohlcv, list(self.bots.items())):
                    if _pf_map is not None:
                        _bt_obj._cycle_prefetched_ohlcv = _pf_map
                _ohlcv_ms = (time.perf_counter() - _t_oh0) * 1000.0
                if _bt_fut is not None:
                    _t_bt0 = time.perf_counter()
                    try:
                        _tkr_map = _bt_fut.result(timeout=10.0)
                    except Exception as _bt_to_exc:
                        _bt_fut.cancel()
                        _logger.debug("bulk bookTicker future timeout/error: %s", _bt_to_exc)
                        _tkr_map = None
                    _book_ticker_ms = (time.perf_counter() - _t_bt0) * 1000.0
                    if _tkr_map:
                        for _bt_o in self.bots.values():
                            _sk_o = str(getattr(_bt_o, "symbol", "") or "").split(":", 1)[0].replace("/", "").upper()
                            _bt_o._cycle_ticker_override = _tkr_map.get(_sk_o)
                    else:
                        for _bt_o in self.bots.values():
                            _bt_o._cycle_ticker_override = None
                _t_oo0 = time.perf_counter()
                for _oof in _oo_futs:
                    try:
                        _bo_o, _oo_list = _oof.result(timeout=8.0)
                        if _oo_list is not None:
                            _bo_o._cycle_open_orders_override = (_oo_ts, _oo_list)
                    except Exception as _oo_exc:
                        _logger.debug("open orders prefetch skipped: %s", _oo_exc)
                _open_orders_ms = (time.perf_counter() - _t_oo0) * 1000.0
                _ = _t_pf_start
            except Exception as _pf_exc:
                _logger.debug("step_all parallel btc prefetch skipped: %s", _pf_exc)
        _fetch_ms += (time.perf_counter() - _t_f0) * 1000.0
        _t_c0 = time.perf_counter()
        results: dict[str, dict[str, Any]] = {}
        btc_df_cache: dict[str, Any] = {}
        _tf_ann_bars = {
            "1m": 525600.0, "3m": 175200.0, "5m": 105120.0, "15m": 35040.0, "30m": 17520.0,
            "1h": 8760.0, "2h": 4380.0, "4h": 2190.0, "6h": 1460.0, "12h": 730.0, "1d": 365.0,
        }
        _ret_series_map: dict[str, pd.Series] = {}
        for _cs, _cb in self.bots.items():
            _cdf = getattr(_cb, "_last_exec_df", None)
            _close_col = "Close" if (_cdf is not None and "Close" in _cdf.columns) else ("close" if (_cdf is not None and "close" in _cdf.columns) else None)
            if _cdf is not None and len(_cdf) >= 12 and _close_col is not None:
                try:
                    _cr = pd.to_numeric(_cdf[_close_col], errors="coerce").pct_change().replace([float("inf"), float("-inf")], float("nan")).dropna().tail(42)
                    if len(_cr) >= 10:
                        _real_cs = str(getattr(_cb, "symbol", _cs))
                        _ret_series_map[_real_cs] = _cr.reset_index(drop=True)
                except Exception as _rv_exc:
                    _logger.debug("step_all return series skipped for %s: %s", _cs, _rv_exc)
        _avg_pw_corr: float | None = None
        _signed_corr_matrix: dict[str, dict[str, float]] = {}
        if len(_ret_series_map) >= 2:
            try:
                _cdf_all = pd.concat(_ret_series_map, axis=1, join="inner").dropna()
                if len(_cdf_all) >= 15:
                    _cm_signed = _cdf_all.corr()
                    _cols_cm = list(_cm_signed.columns)
                    for _ci in _cols_cm:
                        _row_m: dict[str, float] = {}
                        for _cj in _cols_cm:
                            _cv = _cm_signed.loc[_ci, _cj]
                            if pd.notna(_cv):
                                _row_m[str(_cj)] = max(-1.0, min(1.0, float(_cv)))
                        _signed_corr_matrix[str(_ci)] = _row_m
                    _cm = _cm_signed.abs()
                    _vals = [float(_cm.iat[i, j]) for i in range(len(_cm)) for j in range(i + 1, len(_cm)) if pd.notna(_cm.iat[i, j])]
                    if _vals:
                        _avg_pw_corr = sum(_vals) / len(_vals)
                elif len(_cdf_all) >= 10:
                    _cm = _cdf_all.corr().abs()
                    _vals = [float(_cm.iat[i, j]) for i in range(len(_cm)) for j in range(i + 1, len(_cm)) if pd.notna(_cm.iat[i, j])]
                    if _vals:
                        _avg_pw_corr = sum(_vals) / len(_vals)
            except Exception as _pc_exc:
                _logger.debug("step_all pairwise corr skipped: %s", _pc_exc)
        self._last_corr_matrix = _signed_corr_matrix
        _daily_dd_pct: float | None = None
        try:
            _bots_all = list(self.bots.values())
            if _bots_all:
                _now_day = datetime.now(timezone.utc).strftime("%Y-%m-%d") if "datetime" in globals() else time.strftime("%Y-%m-%d", time.gmtime())
                _cur_eq = self._compute_portfolio_equity(mark_prices)
                _bal_seed = max((float(getattr(b, "balance_usdt", 0.0) or 0.0) for b in _bots_all), default=0.0)
                _persisted = _load_daily_risk_state()
                _p_day = str(_persisted.get("daily_eq_day") or "")
                _p_peak = float(_persisted.get("daily_eq_peak") or 0.0) if _p_day == _now_day else 0.0
                _p_cd_until = float(_persisted.get("dd_breaker_until_ts") or 0.0)
                _mem_cd_until = float(getattr(self, "_dd_breaker_until_ts", 0.0) or 0.0)
                self._dd_breaker_until_ts = max(_mem_cd_until, _p_cd_until)
                if getattr(self, "_daily_eq_day", None) != _now_day or float(getattr(self, "_daily_eq_peak", 0.0) or 0.0) <= 0.0:
                    self._daily_eq_day = _now_day
                    self._daily_eq_peak = max(_cur_eq, _p_peak)
                else:
                    self._daily_eq_peak = max(float(self._daily_eq_peak), _cur_eq, _p_peak)
                _pk = float(getattr(self, "_daily_eq_peak", 0.0) or 0.0)
                if _pk > 0.0 and _cur_eq >= 0.0:
                    _daily_dd_pct = max(0.0, (_pk - _cur_eq) / _pk)
                _max_dd_cfg = float(os.getenv("CRYPTO_MAX_DAILY_DD_PCT", "0.03") or 0.03)
                _cd_hrs = max(0.0, float(os.getenv("CRYPTO_DAILY_DD_COOLDOWN_HOURS", "6.0") or 6.0))
                _now_ts = time.time()
                if _daily_dd_pct is not None and _daily_dd_pct >= _max_dd_cfg:
                    self._dd_breaker_until_ts = max(float(getattr(self, "_dd_breaker_until_ts", 0.0) or 0.0), _now_ts + _cd_hrs * 3600.0)
                elif float(getattr(self, "_dd_breaker_until_ts", 0.0) or 0.0) > _now_ts:
                    _daily_dd_pct = max(float(_daily_dd_pct or 0.0), _max_dd_cfg + 0.001)
                _save_daily_risk_state({
                    "daily_eq_day": self._daily_eq_day,
                    "daily_eq_peak": round(float(self._daily_eq_peak or 0.0), 4),
                    "dd_breaker_until_ts": round(float(getattr(self, "_dd_breaker_until_ts", 0.0) or 0.0), 3),
                    "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                })
        except Exception as _dd_exc:
            _logger.debug("step_all daily_drawdown_pct skipped: %s", _dd_exc)
        _netted_weights_map: dict[str, float] = {}
        _netting_on = (
            os.getenv("CRYPTO_MULTI_SLEEVE_NETTING_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")
            and os.getenv("CRYPTO_VENUE", "BINANCE_TESTNET").strip().upper() != "BITUNIX_LIVE"
        )
        _active_signal_bots_warmed = True
        if _netting_on:
            _sc_syms_chk = getattr(self, "sleeve_c_symbols", None) or set()
            _cycle_n = int(getattr(self, "_step_cycle_count", 1) or 1)
            for s_k, b in self.bots.items():
                if isinstance(getattr(b, "strategy", None), PassiveNeutralSleeveStrategy):
                    continue
                if _normalize_usdt_symbol(str(getattr(b, "symbol", s_k))) in _sc_syms_chk:
                    continue
                _b_exec_m = str(getattr(b, "strategy_execution_mode", "") or "").upper()
                _b_warmed = bool(getattr(b, "_signal_warmed", False)) or (getattr(b, "_last_raw_strategy_weight", None) is not None)
                if not _b_warmed:
                    if _cycle_n >= 3 or (_cycle_n >= 2 and _b_exec_m != "CONTINUOUS_REBALANCE_MAKER"):
                        _bq = float(getattr(b, "position", 0.0) or 0.0)
                        _bps = str(getattr(b, "position_side", "FLAT") or "FLAT").upper()
                        _bs = _bq if _bps == "LONG" else (-_bq if _bps == "SHORT" else 0.0)
                        _bpx = float(getattr(b, "last_price", 0.0) or (mark_prices or {}).get(str(getattr(b, "symbol", s_k)), 0.0) or 0.0)
                        _beq = self._bot_mark_equity(b, mark_prices)
                        b._last_raw_strategy_weight = ((_bs * _bpx) / _beq) if (_beq > 1e-9 and _bpx > 0.0) else 0.0
                        b._signal_warmed = True
                    else:
                        _active_signal_bots_warmed = False
                        break
        if _netting_on and _active_signal_bots_warmed:
            try:
                _panel_df = self._load_cached_daily_close_panel()
                _net_res = self.compute_multi_sleeve_netted_targets(close_panel_df=_panel_df)
                if _net_res.get("sleeve_c_enabled") or _net_res.get("chop_dampening_applied"):
                    _cooled_syms = {
                        _normalize_usdt_symbol(str(getattr(b, "symbol", sk)))
                        for sk, b in self.bots.items()
                        if int(getattr(b, "_post_exit_cooldown", 0) or 0) > 0
                    }
                    _netted_weights_map = {
                        _normalize_usdt_symbol(k): (0.0 if _normalize_usdt_symbol(k) in _cooled_syms else float(v))
                        for k, v in (_net_res.get("net_weights") or {}).items()
                        if v is not None
                    }
                _reg_db = _net_res.get("rebalance_deadband")
                if _reg_db is not None:
                    for _db_bot in self.bots.values():
                        if str(getattr(_db_bot, "strategy_execution_mode", "") or "").upper() == "CONTINUOUS_REBALANCE_MAKER":
                            _db_bot.continuous_rebalance_deadband = float(_reg_db)
                            _eng = getattr(_db_bot, "continuous_rebalance_engine", None)
                            if _eng is not None and hasattr(_eng, "deadband"):
                                _eng.deadband = float(_reg_db)
            except Exception as _net_exc:
                _logger.debug("step_all multi-sleeve netting skipped: %s", _net_exc)
        _compute_ms = (time.perf_counter() - _t_c0) * 1000.0
        for sym, bot in self.bots.items():
            try:
                real_sym = str(getattr(bot, "symbol", sym))
                _norm_real = _normalize_usdt_symbol(real_sym)
                _is_passive_sc = isinstance(getattr(bot, "strategy", None), PassiveNeutralSleeveStrategy) or (_norm_real in (getattr(self, "sleeve_c_symbols", None) or set()))
                if _netting_on and (not _active_signal_bots_warmed) and _is_passive_sc:
                    bot._netted_target_weight_override = None
                    results[sym] = {
                        "ok": True,
                        "skipped_by_cold_start_warmup": True,
                        "symbol": sym,
                        "position": float(bot.position),
                        "position_side": bot.position_side,
                        "balance_usdt": float(bot.balance_usdt),
                    }
                    continue
                elif _netting_on and _netted_weights_map:
                    if _norm_real in _netted_weights_map:
                        bot._netted_target_weight_override = float(_netted_weights_map[_norm_real])
                    elif _is_passive_sc:
                        bot._netted_target_weight_override = 0.0
                    else:
                        bot._netted_target_weight_override = None
                elif _is_passive_sc:
                    bot._netted_target_weight_override = 0.0
                else:
                    bot._netted_target_weight_override = None
                bot._skip_orders_for_warmup = bool(_netting_on and (not _active_signal_bots_warmed) and (not _is_passive_sc))
                approved_notional: float | None = None
                pos_side = str(getattr(bot, "position_side", "FLAT") or "FLAT").upper()
                is_flat = pos_side == "FLAT"
                is_pyr = bool(getattr(getattr(bot, "strategy", None), "enable_pyramiding", False))
                _pyr_lvl = int(getattr(bot, "pyramid_level", 0) or 0)
                _addon_qty = float(getattr(getattr(bot, "_pyramid_state", None), "addon_qty", 0.0) or 0.0)
                _is_pyr_active = bool(is_pyr and not is_flat and (_pyr_lvl > 0 or _addon_qty > 0.0))
                _is_cont_rebal = str(getattr(bot, "strategy_execution_mode", "") or "").upper() == "CONTINUOUS_REBALANCE_MAKER"
                if is_flat or _is_pyr_active or _is_cont_rebal:
                    _bot_bal = self._bot_mark_equity(bot, mark_prices)
                    _rm = getattr(bot, "risk_manager", None)
                    _init_cap = float(getattr(_rm, "initial_capital", 0.0) or 0.0) if _rm is not None else 0.0
                    _above_prin = bool(_init_cap > 0.0 and _bot_bal >= _init_cap)
                    _last_sig_dir = getattr(bot, "_last_signal_dir", 0)
                    _prop_side = "LONG" if _last_sig_dir > 0 else ("SHORT" if _last_sig_dir < 0 else "NEUTRAL")
                    _cur_sym_notional = abs(float(self.active_positions_notional(mark_prices).get(real_sym) or 0.0)) if _is_cont_rebal else 0.0
                    est_notional = (
                        max(10.0, _bot_bal * 3.5)
                        if _is_pyr_active
                        else (max(10.0, _bot_bal * 1.0) if _is_cont_rebal else max(10.0, _bot_bal * 0.45))
                    )
                    _realized_ann_vol: float | None = None
                    _rs_sym = _ret_series_map.get(real_sym) if real_sym in _ret_series_map else _ret_series_map.get(sym)
                    if _rs_sym is not None and len(_rs_sym) >= 10:
                        _tf_key = str(getattr(bot, "exec_timeframe", "4h") or "4h").strip().lower()
                        _ann_n = _tf_ann_bars.get(_tf_key, 2190.0)
                        _std_r = float(_rs_sym.std(ddof=1) or 0.0)
                        if _std_r > 0.0 and _std_r == _std_r:
                            _realized_ann_vol = _std_r * (_ann_n ** 0.5)
                    gate = self.evaluate_portfolio_gate(
                        real_sym,
                        requested_notional_usdt=est_notional,
                        is_reduce_only=False,
                        mark_prices=mark_prices,
                        realized_ann_vol=_realized_ann_vol,
                        proposed_side=_prop_side,
                        above_principal=_above_prin,
                        allow_pyramid_leverage=_is_pyr_active,
                        slot_key=sym,
                        daily_drawdown_pct=_daily_dd_pct,
                        avg_pairwise_corr=_avg_pw_corr,
                        corr_matrix=_signed_corr_matrix or None,
                    )
                    if not gate.allowed:
                        if _is_cont_rebal and not is_flat:
                            _gate_cap_total = _cur_sym_notional
                            _g_reason = str(gate.reason or "")
                            if _g_reason.startswith("DAILY_DD_BREAKER"):
                                approved_notional = 0.0
                            elif _g_reason.startswith("TREND_SLEEVE_BUCKET_CAP"):
                                _sl_syms = _resolve_trend_sleeve_symbols()
                                _act_m = self.active_positions_notional(mark_prices)
                                _sl_net = sum(float(v or 0.0) for k, v in _act_m.items() if _normalize_usdt_symbol(k) in _sl_syms)
                                _ss_cap_pct = min(1.0, max(0.10, float(os.getenv("CRYPTO_TREND_SLEEVE_SAME_SIDE_NET_CAP_PCT", "0.60") or 0.60)))
                                _ss_cap_usdt = self._compute_portfolio_equity(mark_prices) * _ss_cap_pct
                                _pos_sgn = 1.0 if pos_side == "LONG" else (-1.0 if pos_side == "SHORT" else 0.0)
                                if _pos_sgn != 0.0 and (_pos_sgn * _sl_net) > _ss_cap_usdt > 0.0:
                                    _trim_ratio = _ss_cap_usdt / abs(_sl_net)
                                    approved_notional = max(0.0, float(_cur_sym_notional) * _trim_ratio)
                                else:
                                    approved_notional = float(_gate_cap_total)
                            else:
                                approved_notional = float(_gate_cap_total)
                        elif is_flat:
                            results[sym] = {
                                "ok": True,
                                "skipped_by_portfolio_gate": True,
                                "reason": gate.reason,
                                "symbol": sym,
                                "position": float(bot.position),
                                "position_side": bot.position_side,
                                "balance_usdt": float(bot.balance_usdt),
                            }
                            continue
                        else:
                            approved_notional = 0.0
                    else:
                        approved_notional = float(_cur_sym_notional + gate.approved_notional_usdt) if (_is_cont_rebal and not is_flat) else float(gate.approved_notional_usdt)

                btc_df = None
                if str(getattr(bot, "symbol", sym)).upper() != "BTC/USDT":
                    bot_tf = str(getattr(bot, "exec_timeframe", "3m") or "3m")
                    if bot_tf in btc_df_cache:
                        btc_df = btc_df_cache[bot_tf]
                    else:
                        btc_bot = next(
                            (
                                b for b in self.bots.values()
                                if str(getattr(b, "symbol", "")).upper() == "BTC/USDT"
                                and str(getattr(b, "exec_timeframe", "")) == bot_tf
                                and getattr(b, "_last_exec_df", None) is not None
                            ),
                            None,
                        )
                        if btc_bot is not None:
                            btc_df = btc_bot._last_exec_df
                        else:
                            ttl_sec = _btc_benchmark_ttl_sec(bot_tf)
                            now_mono = time.monotonic()
                            cached_entry = self._btc_df_ttl_cache.get(bot_tf)
                            if cached_entry is not None and (now_mono - cached_entry[0]) < ttl_sec:
                                btc_df = cached_entry[1]
                            else:
                                try:
                                    from crypto_trading.data_loader import CryptoDataLoader
                                    _btc_limit = max(1000, int(getattr(bot.strategy, "min_history_bars", 1000) or 1000))
                                    if cached_entry is not None and len(cached_entry[1]) >= (_btc_limit - 50) and bot_tf in ("4h", "1d"):
                                        _btc_inc = CryptoDataLoader("BTC/USDT").fetch_ohlcv(
                                            limit=5, timeframe=bot_tf, allow_synthetic=False, allow_cache=True
                                        )
                                        if _btc_inc is not None and not getattr(_btc_inc, "empty", False):
                                            btc_df = pd.concat([cached_entry[1], _btc_inc])
                                            btc_df = btc_df[~btc_df.index.duplicated(keep="last")].sort_index().tail(_btc_limit)
                                        else:
                                            btc_df = cached_entry[1]
                                    else:
                                        btc_df = CryptoDataLoader("BTC/USDT").fetch_ohlcv(
                                            limit=_btc_limit, timeframe=bot_tf, allow_synthetic=False, allow_cache=True
                                        )
                                    if btc_df is not None and not getattr(btc_df, "empty", False):
                                        self._btc_df_ttl_cache[bot_tf] = (now_mono, btc_df)
                                except Exception:
                                    btc_df = cached_entry[1] if cached_entry is not None else None
                        btc_df_cache[bot_tf] = btc_df.copy(deep=False) if btc_df is not None else None

                try:
                    _sa_exempt_set = getattr(self, "statarb_symbols", None) or set()
                    _ext_non_sa_cnt = sum(
                        1
                        for _esym, _ev in (getattr(self, "external_positions_notional", None) or {}).items()
                        if abs(float(_ev or 0.0)) > 1e-8 and _normalize_usdt_symbol(str(_esym).split(":")[0]) not in _sa_exempt_set
                    )
                    _open_cnt = sum(
                        1
                        for _ob in self.bots.values()
                        if float(getattr(_ob, "position", 0.0) or 0.0) > 0.0
                        and str(getattr(_ob, "position_side", "FLAT") or "FLAT").upper() != "FLAT"
                    ) + _ext_non_sa_cnt
                    bot._manager_open_positions_count = int(_open_cnt)
                    _alloc_mp = int(getattr(self.portfolio_allocator, "max_open_positions", 0) or 0)
                    _bot_rm = getattr(bot, "risk_manager", None)
                    if _alloc_mp > 0 and _bot_rm is not None and hasattr(_bot_rm, "max_open_positions"):
                        if int(getattr(_bot_rm, "max_open_positions", 0) or 0) < _alloc_mp:
                            _bot_rm.max_open_positions = _alloc_mp
                    _active_map = self.active_positions_notional(mark_prices)
                    _other_notional = sum(
                        abs(float(_nv or 0.0))
                        for _ns, _nv in _active_map.items()
                        if str(_ns).upper() != real_sym.upper()
                    )
                    _other_net_notional = sum(
                        float(_nv or 0.0)
                        for _ns, _nv in _active_map.items()
                        if str(_ns).upper() != real_sym.upper()
                    )
                    _ext_margin_lev = max(1.0, float(os.getenv("CRYPTO_EXTERNAL_MARGIN_LEVERAGE", "5.0") or "5.0"))
                    bot._portfolio_other_gross_notional_usdt = float(_other_notional)
                    bot._portfolio_other_net_notional_usdt = float(_other_net_notional)
                    bot._external_committed_margin_usdt = float(_other_notional) / _ext_margin_lev
                    _fb_usdt = self._bot_mark_equity(bot, mark_prices) if float(getattr(bot, "position", 0.0) or 0.0) > 0.0 else float(getattr(bot, "balance_usdt", 0.0) or 0.0)
                    bot.step(max_notional_usdt=approved_notional, btc_df=btc_df, free_balance_usdt=_fb_usdt)
                except TypeError:
                    try:
                        bot.step(max_notional_usdt=approved_notional, btc_df=btc_df)
                    except TypeError:
                        bot.step(max_notional_usdt=approved_notional)
                results[sym] = {
                    "ok": True,
                    "symbol": sym,
                    "position": float(bot.position),
                    "position_side": bot.position_side,
                    "balance_usdt": float(bot.balance_usdt),
                }
            except Exception as exc:
                import logging as _lg
                import traceback as _tb
                _lg.getLogger(__name__).error(
                    "[CRYPTO_STEP_TRACE] symbol=%s %s",
                    sym,
                    " | ".join(_tb.format_exc().strip().splitlines()[-6:]),
                )
                results[sym] = {
                    "ok": False,
                    "symbol": sym,
                    "error": f"{type(exc).__name__}: {exc}",
                }
        _total_ms = (time.perf_counter() - _t_cycle_start) * 1000.0
        from crypto_trading.execution_core import build_cycle_latency_report as _ec_lat_rep
        _lat_rep = _ec_lat_rep(
            total_ms=_total_ms,
            sync_pos_ms=_sync_pos_ms,
            ohlcv_ms=_ohlcv_ms,
            book_ticker_ms=_book_ticker_ms,
            open_orders_ms=_open_orders_ms,
            compute_ms=_compute_ms,
            budget_ms=15000.0,
        )
        self._last_cycle_latency_ms = _lat_rep["cycle_latency_ms"]
        self._last_latency_breakdown_ms = _lat_rep["breakdown"]
        if _lat_rep["breakdown"].get("budget_exceeded"):
            _logger.warning("[CRYPTO_CYCLE_BUDGET_WARN] total_ms=%.2f breakdown=%s", _total_ms, _lat_rep["breakdown"])
        if not os.getenv("PYTEST_CURRENT_TEST"):
            try:
                _sdir_bs = Path(os.getenv("QUANT_LOCAL_STATE_DIR", "").strip() or r"C:\quant_envs\state")
                _db_bs = _sdir_bs / "system_state.db"
                if _db_bs.is_file():
                    _eq_bs = sum(float(getattr(b, "balance_usdt", 0.0) or 0.0) for b in self.bots.values()) / max(1, len(self.bots))
                    _ra = self._last_regime_allocation if isinstance(getattr(self, "_last_regime_allocation", None), dict) else {}
                    _open_cnt = sum(1 for b in self.bots.values() if str(getattr(b, "position_side", "FLAT")).upper() != "FLAT")
                    _ec_sync_sqlite_bot_state(
                        str(_db_bs),
                        strategy_name="CORE5_BLEND_CHOP05_DB_04_06_08",
                        execution_mode=str(getattr(next(iter(self.bots.values()), None), "trading_mode", "BINANCE_TESTNET") or "BINANCE_TESTNET"),
                        equity_usdt=_eq_bs,
                        net_exposure=float(_ra.get("net_exposure") or 0.0),
                        open_positions_count=_open_cnt,
                    )
            except Exception as _bs_exc:
                _logger.debug("bot_state sync skipped: %s", _bs_exc)
        return results

    def status_summary(self) -> list[dict[str, Any]]:
        summary: list[dict[str, Any]] = []
        for sym, bot in self.bots.items():
            real_sym = str(getattr(bot, "symbol", sym))
            spec = get_instrument_spec(real_sym)
            mark_px = float(getattr(bot, "last_price", 0.0) or getattr(bot, "entry_price", 0.0) or 0.0)
            eq_val = float(bot.get_equity(mark_px)) if mark_px > 0 and hasattr(bot, "get_equity") else float(bot.balance_usdt)
            summary.append({
                "symbol": sym,
                "venue_symbol": spec.venue_symbol,
                "quantity_step": str(spec.quantity_step),
                "price_tick": str(spec.price_tick),
                "position": float(bot.position),
                "position_side": bot.position_side,
                "entry_price": float(getattr(bot, "entry_price", 0.0) or 0.0),
                "balance_usdt": float(bot.balance_usdt),
                "equity_usdt": round(eq_val, 4),
                "strategy": type(bot.strategy).__name__,
            })
        return summary

    def _load_cached_daily_close_panel(self, ttl_sec: float = 900.0) -> pd.DataFrame:
        now_m = time.monotonic()
        cached = getattr(self, "_daily_panel_cache", None)
        if isinstance(cached, tuple) and len(cached) == 2 and (now_m - float(cached[0])) < float(ttl_sec):
            return cached[1]
        try:
            from crypto_trading.leg3_shadow_observer import _load_daily_close_panel
            repo_cache_dir = Path(__file__).resolve().parents[1] / "data_persistence" / "market_cache"
            local_base = Path(os.getenv("QUANT_LOCAL_STATE_DIR", "").strip() or r"C:\quant_envs\state")
            local_cache_dir = local_base / "market_cache"
            cache_dir = repo_cache_dir
            if local_cache_dir.is_dir():
                loc_n = len(list(local_cache_dir.glob("*1d*.csv")))
                repo_n = len(list(repo_cache_dir.glob("*1d*.csv"))) if repo_cache_dir.is_dir() else 0
                if loc_n > 0 and loc_n >= repo_n:
                    cache_dir = local_cache_dir
            df = _load_daily_close_panel(cache_dir)
            if df is not None and not df.empty:
                df = df.copy()
                df.columns = [_normalize_usdt_symbol(str(c)) for c in df.columns]
            else:
                df = pd.DataFrame()
            self._daily_panel_cache = (now_m, df)
            return df
        except Exception as _dp_exc:
            _logger.debug("cached daily close panel load skipped: %s", _dp_exc)
            return pd.DataFrame()

    def compute_multi_sleeve_netted_targets(
        self,
        *,
        close_panel_df: pd.DataFrame | None = None,
        sleeve_a_weights: dict[str, float] | None = None,
        sleeve_b_weights: dict[str, float] | None = None,
        sleeve_c_weights: dict[str, float] | None = None,
        target_portfolio_vol: float = 0.32,
        max_gross_leverage: float = 1.50,
        min_sleeve_c_coverage: float = 0.95,
        max_sleeve_c_net_ratio: float = 0.10,
    ) -> dict[str, Any]:
        from portfolio.regime_risk_allocator import (
            allocate_regime_sleeve_budgets,
            compute_market_regime_metrics,
            net_cross_sleeve_target_weights,
        )

        root_dir = Path(__file__).resolve().parents[1]
        leg3_approved = False
        l3_stale = False
        l3_weights: dict[str, float] = {}
        l3_path = root_dir / "data_persistence" / "crypto_leg3_shadow_log.json"
        l3_block_hint = ""
        if sleeve_c_weights is not None:
            l3_weights = {
                _normalize_usdt_symbol(k): float(v)
                for k, v in sleeve_c_weights.items()
                if v is not None
            }
            leg3_approved = bool(l3_weights)
        elif l3_path.is_file():
            try:
                _now_l3 = time.monotonic()
                _l3_c = getattr(self, "_leg3_shadow_cache", None)
                if isinstance(_l3_c, tuple) and len(_l3_c) == 2 and (_now_l3 - float(_l3_c[0])) < 60.0:
                    l3_raw = _l3_c[1]
                else:
                    l3_raw = json.loads(l3_path.read_text(encoding="utf-8"))
                    self._leg3_shadow_cache = (_now_l3, l3_raw)
                l3_stale = bool(isinstance(l3_raw, dict) and l3_raw.get("stale_warning") is True)
                pg = l3_raw.get("promotion_gate") if isinstance(l3_raw, dict) else {}
                if isinstance(pg, dict) and pg.get("passed") is True:
                    leg3_approved = True
                    sb = (l3_raw.get("strategies") or {}).get("BLEND_BC_market_neutral_1d") or {}
                    raw_lw = sb.get("latest_target_weights") or {}
                    l3_weights = {
                        _normalize_usdt_symbol(k): float(v)
                        for k, v in raw_lw.items()
                    }
                elif isinstance(pg, dict):
                    l3_block_hint = str(pg.get("block_reason") or "").strip()
            except Exception as _l3_exc:
                _logger.debug("leg3 shadow load skipped in netted targets: %s", _l3_exc)

        sa_w = dict(sleeve_a_weights or {})
        sb_w = dict(sleeve_b_weights or {})
        if not sa_w and not sb_w:
            _sc_set = getattr(self, "sleeve_c_symbols", None) or set()
            for sym, bot in self.bots.items():
                real_sym = _normalize_usdt_symbol(str(getattr(bot, "symbol", sym)))
                if isinstance(getattr(bot, "strategy", None), PassiveNeutralSleeveStrategy) or real_sym in _sc_set:
                    continue
                reb = getattr(bot, "_last_rebalance_state", None) or {}
                raw_saved = getattr(bot, "_last_raw_strategy_weight", None)
                tw = float(raw_saved if raw_saved is not None else (reb.get("target_weight", 0.0) or 0.0))
                if "Squeeze" in type(getattr(bot, "strategy", None)).__name__:
                    sb_w[real_sym] = tw
                else:
                    sa_w[real_sym] = tw

        returns_df = None
        sleeve_ret_df = None
        if close_panel_df is not None and not close_panel_df.empty:
            import hashlib as _hl_pm
            _arr_bytes = np.ascontiguousarray(close_panel_df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)).tobytes()
            _panel_sig = (
                len(close_panel_df),
                tuple(close_panel_df.columns),
                str(close_panel_df.index[-1]),
                _hl_pm.blake2b(_arr_bytes, digest_size=8).digest(),
            )
            _pm_hit = getattr(self, "_panel_metrics_memo", None)
            if isinstance(_pm_hit, tuple) and len(_pm_hit) == 4 and _pm_hit[0] == _panel_sig:
                regime_metrics, returns_df, sleeve_ret_df = _pm_hit[1], _pm_hit[2], _pm_hit[3]
            else:
                regime_metrics = compute_market_regime_metrics(close_panel_df)
                returns_df = close_panel_df.apply(pd.to_numeric, errors="coerce").pct_change().dropna(how="all")
                if len(close_panel_df) >= 40:
                    try:
                        from crypto_trading.leg3_shadow_observer import compute_blend_bc_weights
                        _c_norm = close_panel_df.apply(pd.to_numeric, errors="coerce").copy()
                        _c_norm.columns = [_normalize_usdt_symbol(str(c)) for c in _c_norm.columns]
                        _r1 = _c_norm.pct_change().fillna(0.0)
                        _sa_cols = [c for c in ("ETH/USDT", "BNB/USDT", "LINK/USDT", "SUI/USDT", "BTC/USDT") if c in _c_norm.columns]
                        if _sa_cols:
                            _sa_d = (_c_norm[_sa_cols].pct_change(20).shift(1).apply(np.sign).fillna(0.0) * _r1[_sa_cols]).mean(axis=1)
                        else:
                            _sa_d = _r1.mean(axis=1)
                        if "XRP/USDT" in _c_norm.columns:
                            _sb_d = np.sign(_c_norm["XRP/USDT"].pct_change(10).shift(1)).fillna(0.0) * _r1["XRP/USDT"]
                        else:
                            _sb_d = _r1.mean(axis=1)
                        _c_raw = _c_norm.copy()
                        _c_raw.columns = [str(c).replace("/", "") for c in _c_norm.columns]
                        _w_bc = compute_blend_bc_weights(_c_raw)
                        _r1_raw = _r1.copy()
                        _r1_raw.columns = [str(c).replace("/", "") for c in _r1.columns]
                        _bc_cols = [c for c in _w_bc.columns if c in _r1_raw.columns]
                        if _bc_cols:
                            _sc_d = (_w_bc[_bc_cols].shift(1).fillna(0.0) * _r1_raw[_bc_cols]).sum(axis=1)
                        else:
                            _sc_d = pd.Series(0.0, index=_r1.index)
                        _sr_cand = pd.DataFrame(
                            {
                                "sleeve_a_trend": _sa_d,
                                "sleeve_b_squeeze": _sb_d,
                                "sleeve_c_neutral": _sc_d,
                            }
                        ).replace([np.inf, -np.inf], np.nan).dropna().tail(120)
                        if len(_sr_cand) >= 30:
                            sleeve_ret_df = _sr_cand
                    except Exception as _srd_exc:
                        _logger.debug("causal sleeve_returns_df build skipped: %s", _srd_exc)
                self._panel_metrics_memo = (_panel_sig, regime_metrics, returns_df, sleeve_ret_df)
        else:
            regime_metrics = compute_market_regime_metrics(pd.DataFrame())

        managed_syms = {_normalize_usdt_symbol(str(getattr(b, "symbol", s))) for s, b in self.bots.items()}
        sleeve_c_block_reason = ""
        sleeve_c_coverage = 0.0
        sleeve_c_dropped_symbols: list[str] = []
        sc_w: dict[str, float] = {}
        if leg3_approved and l3_weights:
            total_l3_gross = sum(abs(float(v)) for v in l3_weights.values())
            sc_cand = {k: v for k, v in l3_weights.items() if k in managed_syms} if managed_syms else dict(l3_weights)
            kept_gross = sum(abs(float(v)) for v in sc_cand.values())
            sleeve_c_coverage = (kept_gross / total_l3_gross) if total_l3_gross > 1e-12 else 0.0
            sleeve_c_dropped_symbols = sorted(k for k in l3_weights if k not in sc_cand)
            kept_net_ratio = (abs(sum(float(v) for v in sc_cand.values())) / kept_gross) if kept_gross > 1e-12 else 1.0
            if l3_stale:
                sleeve_c_block_reason = "STALE_LEG3_CACHE"
                leg3_approved = False
            elif sleeve_c_coverage < float(min_sleeve_c_coverage):
                sleeve_c_block_reason = f"INSUFFICIENT_COVERAGE({sleeve_c_coverage:.3f}<{float(min_sleeve_c_coverage):.2f})"
                leg3_approved = False
            elif kept_net_ratio > float(max_sleeve_c_net_ratio):
                sleeve_c_block_reason = f"NET_EXPOSURE_DRIFT({kept_net_ratio:.3f}>{float(max_sleeve_c_net_ratio):.2f})"
                leg3_approved = False
            else:
                sc_w = sc_cand
        elif l3_stale:
            sleeve_c_block_reason = "STALE_LEG3_CACHE"
            leg3_approved = False
        elif l3_block_hint:
            sleeve_c_block_reason = l3_block_hint
            leg3_approved = False

        budget_info = allocate_regime_sleeve_budgets(
            regime_metrics,
            sleeve_returns_df=sleeve_ret_df,
            enable_sleeve_b=bool(sb_w),
            enable_sleeve_c=leg3_approved,
        )
        eff_target_vol = float(target_portfolio_vol) * float(budget_info.get("vol_target_scalar", 1.0))
        netted = net_cross_sleeve_target_weights(
            {
                "sleeve_a_trend": sa_w,
                "sleeve_b_squeeze": sb_w,
                "sleeve_c_neutral": sc_w,
            },
            budget_info["budgets"],
            target_portfolio_vol=eff_target_vol,
            returns_df=returns_df,
            max_gross_leverage=max_gross_leverage,
        )
        _dampened_w, _chop_meta = _ec_apply_chop_dampening(
            netted.get("net_weights") or {},
            str(regime_metrics.get("regime") or "TRANSITION"),
            chop_scale=0.50,
            max_same_side_gross_in_chop=0.50,
        )
        netted["net_weights"] = _dampened_w
        if _chop_meta.get("chop_dampening_applied"):
            netted["gross_after_netting"] = round(sum(abs(v) for v in _dampened_w.values()), 6)
            netted["net_exposure"] = round(sum(_dampened_w.values()), 6)
        out = {
            "regime": regime_metrics,
            "budget_allocation": budget_info,
            "sleeve_c_enabled": leg3_approved,
            "sleeve_c_block_reason": sleeve_c_block_reason,
            "sleeve_c_coverage": round(float(sleeve_c_coverage), 4),
            "sleeve_c_dropped_symbols": sleeve_c_dropped_symbols,
            "chop_dampening_applied": bool(_chop_meta.get("chop_dampening_applied")),
            "chop_dampening_meta": _chop_meta,
            "rebalance_deadband": float(_chop_meta.get("rebalance_deadband", 0.06)),
            "live_order_entry_approved": False,
            **netted,
        }
        self._last_regime_allocation = out
        return out


def resolve_approved_multi_family_profiles(
    approved_profiles: list[dict[str, Any]],
    *,
    include_paper_only: bool = True,
) -> list[dict[str, Any]]:
    """P98: Allow concurrent multi-family execution (e.g. cta_trend_4h @ ETH/BTC + condprob @ SOL/ETH)."""
    allowed_verdicts = {"PROMOTE", "PAPER_ONLY"} if include_paper_only else {"PROMOTE"}
    seen: set[tuple[str, str, str]] = set()
    out: list[dict[str, Any]] = []
    for row in approved_profiles or []:
        if not isinstance(row, dict):
            continue
        verdict = str(row.get("verdict") or row.get("status") or "").strip().upper()
        if verdict and verdict not in allowed_verdicts:
            continue
        strat = str(row.get("strategy_name") or row.get("strategy") or row.get("profile") or "").strip()
        sym = str(row.get("symbol") or "").strip().upper()
        tf = str(row.get("timeframe") or row.get("tf") or "").strip().lower()
        if not (strat and sym and tf):
            continue
        key = (strat, sym, tf)
        if key not in seen:
            seen.add(key)
            out.append({"strategy": strat, "symbol": sym, "timeframe": tf, "verdict": verdict or "PROMOTE"})
    return out


def parse_secondary_family_profiles_from_env() -> list[dict[str, str]]:
    """P99: Read CRYPTO_MULTI_FAMILY_ENABLED & CRYPTO_SECONDARY_PROFILES set by watchdog_check.ps1."""
    import os
    enabled = str(os.getenv("CRYPTO_MULTI_FAMILY_ENABLED", "false")).strip().lower() in ("1", "true", "yes", "on")
    if not enabled:
        return []
    raw = str(os.getenv("CRYPTO_SECONDARY_PROFILES", "")).strip()
    if not raw:
        return []
    out: list[dict[str, str]] = []
    for item in raw.split(","):
        s = item.strip()
        if not s:
            continue
        first_sep = s.find(":")
        last_sep = s.rfind(":")
        if first_sep > 0 and last_sep > first_sep:
            strat = s[:first_sep].strip()
            sym = _normalize_usdt_symbol(s[first_sep + 1 : last_sep].strip().split(":")[0])
            tf = s[last_sep + 1 :].strip().lower()
            if strat and sym and tf:
                out.append({"strategy": strat, "symbol": sym, "timeframe": tf})
    return out
