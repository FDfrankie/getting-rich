import logging
import math
import os
import time
from datetime import datetime, timezone
from typing import Any

from crypto_trading.config import DEFAULT_SYMBOL, INITIAL_BALANCE_USDT
from crypto_trading.settings import RISK_PARAMS, USDT_M_MAKER_FEE_PCT, USDT_M_TAKER_FEE_PCT
from crypto_trading.settings import TradingMode, get_settings
from crypto_trading.data_loader import CryptoDataLoader
from crypto_trading.execution_core import (
    build_core_order_intent as _ec_build_order_intent,
    evaluate_rebalance_decision as _ec_eval_rebalance_decision,
    finite_positive as _ec_finite_positive,
)
from crypto_trading.paper_broker import PaperBrokerMixin
from crypto_trading.position_lifecycle import PositionLifecycleMixin
from crypto_trading.strategies.momentum_breakout import BaseStrategy
from crypto_trading.manual_controller import ManualPositionController
from crypto_trading.order_manager import OrderManager
from crypto_trading.regime_filter import HierarchicalRegimeFilter
from crypto_trading.risk_manager import RiskManager
from data_persistence.gdrive_sync import LocalPersistenceService

_logger = logging.getLogger(__name__)

def _resolve_default_timeframe() -> str:
    import json
    from pathlib import Path
    rep = Path(__file__).resolve().parent.parent / "reports" / "mtf_conditional_prob_benchmark.json"
    if rep.exists():
        try:
            data = json.loads(rep.read_text(encoding="utf-8"))
            tf = str(data.get("recommended_timeframe", "")).strip()
            if tf in {"1m", "3m", "5m", "15m", "1h", "4h", "1d"}:
                return tf
        except Exception as exc:
            _logger.warning("Failed reading mtf_conditional_prob_benchmark.json: %s", exc)
    return "1h"

def should_skip_rebalance_no_trade_band(
    current_qty: float,
    target_qty: float,
    *,
    band_pct: float = 0.20,
    is_reduce_only: bool = False,
    is_exit: bool = False,
) -> bool:
    """Whalley-Wilmott No-Trade Band: skip minor (<20%) same-side rebalance churn without blocking exits/SL or reversals."""
    if is_reduce_only or is_exit:
        return False
    try:
        raw_cur = float(current_qty)
        raw_tgt = float(target_qty)
        band = float(band_pct)
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(raw_cur) and math.isfinite(raw_tgt) and math.isfinite(band)):
        return False
    if (raw_cur * raw_tgt) <= 0.0:
        return False
    cur = abs(raw_cur)
    tgt = abs(raw_tgt)
    if cur <= 1e-12 or tgt <= 1e-12:
        return False
    rel_delta = abs(tgt - cur) / max(cur, 1e-9)
    return rel_delta < max(0.0, band)

def _resolve_profile_for_symbol(symbol: str, default_profile: str = "cta_trend_4h") -> tuple[str, str | None]:
    """Resolve per-symbol (strategy_profile, timeframe_override) from CRYPTO_SYMBOL_PROFILES or fallback."""
    import os as _os
    from crypto_trading.multi_symbol_runner import _normalize_usdt_symbol, parse_symbol_profiles_from_env

    sym_norm = _normalize_usdt_symbol(symbol)
    per_sym = parse_symbol_profiles_from_env()
    if sym_norm in per_sym:
        p_name, p_tf = per_sym[sym_norm]
        return p_name, (p_tf or None)
    return (_os.getenv("CRYPTO_STRATEGY_PROFILE", "cta_trend_4h") or default_profile).strip().lower(), None


def _resolve_profile_execution_mode(symbol: str, strategy: Any | None = None) -> tuple[str, dict[str, Any]]:
    try:
        from pathlib import Path as _P
        import json as _j
        from crypto_trading.multi_symbol_runner import _normalize_usdt_symbol

        _ap = _P(__file__).resolve().parents[1] / "data_persistence" / "approved_crypto_profiles.json"
        if not _ap.exists():
            return "", {}
        _raw = _j.loads(_ap.read_text(encoding="utf-8"))
        _profs = _raw.get("profiles") if isinstance(_raw, dict) else []
        _sym_key = _normalize_usdt_symbol(symbol).replace("/", "").replace(":USDT", "").upper()
        _strat_name = str(getattr(strategy, "name", "") or "").strip().lower()
        _strat_cls = type(strategy).__name__.lower() if strategy is not None else ""
        for _p in (_profs if isinstance(_profs, list) else []):
            if not isinstance(_p, dict):
                continue
            _psym = str(_p.get("symbol") or "").replace("/", "").replace(":USDT", "").upper()
            if _psym != _sym_key:
                continue
            _pstrat = str(_p.get("strategy_name") or "").strip().lower()
            if _strat_name and _pstrat and (_pstrat == _strat_name or (_pstrat.startswith("vol_target_tsmom") and "voltargettsmom" in _strat_cls)):
                return str(_p.get("execution_mode") or "").strip().upper(), dict(_p)
        for _p in (_profs if isinstance(_profs, list) else []):
            if isinstance(_p, dict) and str(_p.get("symbol") or "").replace("/", "").replace(":USDT", "").upper() == _sym_key:
                return str(_p.get("execution_mode") or "").strip().upper(), dict(_p)
    except Exception as _pem_exc:
        _logger.debug("profile execution_mode lookup skipped: %s", _pem_exc)
    return "", {}


def _load_mtf_structure_defaults() -> dict[str, bool]:
    try:
        from pathlib import Path as _P
        import json as _j
        _ap = _P(__file__).resolve().parents[1] / "data_persistence" / "approved_crypto_profiles.json"
        if _ap.exists():
            _d = _j.loads(_ap.read_text(encoding="utf-8")).get("mtf_structure_defaults")
            if isinstance(_d, dict):
                return {str(k): bool(v) for k, v in _d.items()}
    except Exception as _mtf_exc:
        _logger.debug("mtf_structure_defaults load skipped: %s", _mtf_exc)
    return {}


def _build_strategy_for_profile_name(prof: str, exec_timeframe: str | None = None, *, strict: bool = False, symbol: str | None = None) -> BaseStrategy:
    """Instantiate concrete strategy for a named profile + timeframe uniformly."""
    _prof = str(prof or "cta_trend_4h").strip().lower()
    _mtf_defs = _load_mtf_structure_defaults()
    _resolved_strat = None
    if _prof in ("cta_trend_4h", "donchian_4h", "donchian_trend_4h", "cta_4h"):
        try:
            from crypto_trading.strategies.donchian_trend_4h_strategy import DonchianTrend4hStrategy
            _cta_tf = (str(exec_timeframe).strip().lower() if exec_timeframe else "") or "4h"
            _mtf_flag = _mtf_defs.get("DonchianTrend4hStrategy", True)
            _resolved_strat = DonchianTrend4hStrategy(timeframe=_cta_tf, enable_mtf_structure=_mtf_flag)
        except Exception:
            _resolved_strat = None
    elif _prof in ("regime_adaptive", "regime_adaptive_router", "regime_adaptive_4h"):
        try:
            from crypto_trading.strategies.regime_adaptive_router import RegimeAdaptiveRouter
            if getattr(RegimeAdaptiveRouter, "DO_NOT_DEPLOY", False) and not os.getenv("PYTEST_CURRENT_TEST") and os.getenv("ALLOW_QUARANTINED_ROUTER", "false").lower() != "true":
                from crypto_trading.strategies.donchian_trend_4h_strategy import DonchianTrend4hStrategy
                _cta_tf = (str(exec_timeframe).strip().lower() if exec_timeframe else "") or "4h"
                _resolved_strat = DonchianTrend4hStrategy(timeframe=_cta_tf, enable_mtf_structure=_mtf_defs.get("DonchianTrend4hStrategy", True))
            else:
                _ra_tf = (str(exec_timeframe).strip().lower() if exec_timeframe else "") or "4h"
                _resolved_strat = RegimeAdaptiveRouter(timeframe=_ra_tf)
        except Exception:
            _resolved_strat = None
    elif _prof in ("fib_condprob", "fib_condprob_3m", "fib_condprob_5m", "fib_condprob_15m", "fib_3m", "elite_fib_3m"):
        try:
            from crypto_trading.strategies.fib_condprob_kline_strategy import FibCondProbKLineStrategy
            _tf_map = {
                "fib_condprob": "3m", "fib_condprob_3m": "3m", "fib_3m": "3m", "elite_fib_3m": "3m",
                "fib_condprob_5m": "5m", "fib_condprob_15m": "15m",
            }
            _fib_tf = (str(exec_timeframe).strip().lower() if exec_timeframe else "") or _tf_map.get(_prof, "3m")
            _fib_mtf_flag = _mtf_defs.get("FibCondProbKLineStrategy", False)
            _resolved_strat = FibCondProbKLineStrategy(timeframe=_fib_tf, maker_mode=True, enable_mtf_structure=_fib_mtf_flag)
        except Exception:
            _resolved_strat = None
    elif _prof in ("vol_squeeze_funding", "vol_squeeze") or _prof.startswith("vol_squeeze_funding_"):
        try:
            from crypto_trading.strategies.vol_squeeze_funding_strategy import VolSqueezeFundingStrategy
            _vs_tf_map = {
                "vol_squeeze_funding_15m": "15m",
                "vol_squeeze_funding_1h": "1h",
                "vol_squeeze_funding_4h": "4h",
                "vol_squeeze_funding": "1h",
                "vol_squeeze": "1h",
            }
            _vs_tf = (str(exec_timeframe).strip().lower() if exec_timeframe else "") or _vs_tf_map.get(_prof, "1h")
            _resolved_strat = VolSqueezeFundingStrategy(timeframe=_vs_tf)
        except Exception as _vs_exc:
            _logger.debug("VolSqueezeFundingStrategy load warning: %s", _vs_exc)
            _resolved_strat = None
    elif _prof in ("vol_target_tsmom", "vt_tsmom") or _prof.startswith("vol_target_tsmom_") or _prof.startswith("vt_tsmom_"):
        try:
            from crypto_trading.strategies.vol_target_tsmom_strategy import VolTargetTSMOMStrategy
            _vt_tf_map = {
                "vol_target_tsmom_15m": "15m",
                "vol_target_tsmom_1h": "1h",
                "vol_target_tsmom_4h": "4h",
                "vol_target_tsmom_1d": "1d",
                "vt_tsmom_4h": "4h",
                "vt_tsmom_1d": "1d",
            }
            _vt_tf = (str(exec_timeframe).strip().lower() if exec_timeframe else "") or _vt_tf_map.get(_prof, "4h")
            _vt_lb = 240 if _vt_tf == "4h" else (60 if _vt_tf == "1d" else 120)
            _vt_vw = 90 if _vt_tf == "4h" else (20 if _vt_tf == "1d" else 60)
            _vt_tv = 0.25
            _vt_mlev = 1.0
            try:
                _vt_mode, _vt_prof_row = _resolve_profile_execution_mode(symbol or "")
                if isinstance(_vt_prof_row, dict):
                    if _vt_prof_row.get("target_ann_vol") is not None:
                        _vt_tv = float(_vt_prof_row["target_ann_vol"])
                    if _vt_prof_row.get("max_leverage_scale") is not None:
                        _vt_mlev = float(_vt_prof_row["max_leverage_scale"])
                    if _vt_prof_row.get("lookback_bars") is not None:
                        _vt_lb = int(_vt_prof_row["lookback_bars"])
                    if _vt_prof_row.get("vol_window_bars") is not None:
                        _vt_vw = int(_vt_prof_row["vol_window_bars"])
            except Exception as _vt_p_exc:
                _logger.debug("VolTargetTSMOM profile param lookup skipped: %s", _vt_p_exc)
            _resolved_strat = VolTargetTSMOMStrategy(
                timeframe=_vt_tf,
                lookback_bars=_vt_lb,
                vol_window_bars=_vt_vw,
                target_ann_vol=_vt_tv,
                max_leverage_scale=_vt_mlev,
            )
        except Exception as _vt_exc:
            _logger.warning("VolTargetTSMOMStrategy load warning: %s", _vt_exc)
            _resolved_strat = None
    elif _prof in ("institutional_3m", "router_3m"):
        try:
            from crypto_trading.strategies.institutional_alpha_router import InstitutionalAlphaRouter
            if getattr(InstitutionalAlphaRouter, "DO_NOT_DEPLOY", False) and not os.getenv("PYTEST_CURRENT_TEST") and os.getenv("ALLOW_QUARANTINED_ROUTER", "false").lower() != "true":
                from crypto_trading.strategies.fib_condprob_kline_strategy import FibCondProbKLineStrategy
                _resolved_strat = FibCondProbKLineStrategy(timeframe="5m", maker_mode=True, enable_mtf_structure=_mtf_defs.get("FibCondProbKLineStrategy", False))
            else:
                _resolved_strat = InstitutionalAlphaRouter(timeframe="3m", maker_mode=True)
        except Exception:
            _resolved_strat = None
    elif _prof in ("condprob_1m", "condprob_3m", "condprob_5m", "condprob_15m", "condprob", "default", ""):
        try:
            from crypto_trading.strategies.conditional_prob_rl_strategy import ConditionalProbRLStrategy
            _c_tf_map = {"condprob_1m": "1m", "condprob_3m": "3m", "condprob_5m": "5m", "condprob_15m": "15m"}
            _c_tf = (str(exec_timeframe).strip().lower() if exec_timeframe else "") or _c_tf_map.get(_prof, "3m")
            _resolved_strat = ConditionalProbRLStrategy(timeframe=_c_tf, maker_mode=True, fee_roundtrip=0.0004)
        except Exception:
            _resolved_strat = None
    if _resolved_strat is None:
        if strict:
            raise ValueError(f"UNMAPPED_STRATEGY_PROFILE:{prof}")
        try:
            from crypto_trading.strategies.native_ensemble_strategy import NativeCryptoEnsembleStrategy
            _resolved_strat = NativeCryptoEnsembleStrategy()
        except Exception:
            from crypto_trading.strategies.conditional_prob_strategy import ConditionalProbTechStrategy
            _resolved_strat = ConditionalProbTechStrategy()
    return _resolved_strat


class CryptoTradingBot(PaperBrokerMixin, PositionLifecycleMixin):
    """
    虛擬貨幣自動操盤機器人核心
    支援：
    1. Paper Trading (高擬真模擬搓合帳戶)
    2. 即時價格監聽與技術/ML/RL 指標計算
    3. 自動風險管控與動態停損停利更新
    4. 支援經典動量、LightGBM/XGBoost ML Alpha、以及 PyTorch PPO RL 策略無縫切換
    5. 真實對接 Binance Demo Testnet API 與 Bitunix Adapter，自動獲取遠端真實 Order ID
    """

    _maker_fills_count: int = 0
    _taker_fills_count: int = 0
    _filled_notional_usdt: float = 0.0
    _filled_fee_usdt: float = 0.0

    def __init__(
        self,
        symbol: str = DEFAULT_SYMBOL,
        strategy: BaseStrategy | None = None,
        exchange_adapter: Any | None = None,
        exec_timeframe: str | None = None,
        execution_mode: str | None = None,
    ):
        self.symbol = symbol
        self.execution_mode = execution_mode
        self.is_paper = get_settings().trading_mode == TradingMode.LOCAL_PAPER
        self.loader = CryptoDataLoader(symbol=symbol)
        if strategy is not None:
            self.strategy = strategy
        else:
            _sym_prof, _sym_tf = _resolve_profile_for_symbol(symbol)
            _is_named_prof = bool(str(_sym_prof or "").strip()) and str(_sym_prof or "").strip().lower() not in ("default", "")
            self.strategy = _build_strategy_for_profile_name(
                _sym_prof,
                exec_timeframe=exec_timeframe or _sym_tf,
                strict=_is_named_prof,
                symbol=symbol,
            )
        self.exec_timeframe = exec_timeframe or getattr(self.strategy, "preferred_timeframe", None) or _resolve_default_timeframe()
        _prof_exec_mode, _prof_meta = _resolve_profile_execution_mode(symbol, self.strategy)
        self.strategy_execution_mode = _prof_exec_mode
        self._continuous_rebalance_meta = _prof_meta
        self.risk_manager = RiskManager(initial_capital=INITIAL_BALANCE_USDT)
        self.order_manager = OrderManager()
        self.manual_controller = ManualPositionController()
        self.regime_filter = HierarchicalRegimeFilter(high_tf="1h", low_tf="1m")
        self.sync = LocalPersistenceService()
        self.exchange_adapter = exchange_adapter
        _adp_name = type(exchange_adapter).__name__.lower() if exchange_adapter is not None else ""
        _adp_ex = str(getattr(exchange_adapter, "exchange", "") or "").strip().lower() if exchange_adapter is not None else ""
        if "bitunix" in _adp_name or _adp_ex == "bitunix" or get_settings().trading_mode == TradingMode.BITUNIX_LIVE:
            self.exchange_name = "bitunix"
        else:
            self.exchange_name = "binance"

        self.balance_usdt = INITIAL_BALANCE_USDT
        self.position = 0.0
        self.position_side = "FLAT"
        self.entry_price = 0.0
        self.entry_fee_usdt = 0.0
        self.active_stop_loss = 0.0
        self.active_take_profit = 0.0
        self.partial_tp_taken = False
        self.pyramided = False
        self.max_stop_loss_pct = float(RISK_PARAMS.get("max_stop_loss_pct", 0.035))
        if getattr(self, "exchange_name", "") == "bitunix":
            self.maker_fee_pct = float(os.getenv("BITUNIX_MAKER_FEE_PCT", "0.0002") or 0.0002)
            self.taker_fee_pct = float(os.getenv("BITUNIX_TAKER_FEE_PCT", "0.0006") or 0.0006)
        else:
            self.maker_fee_pct = float(RISK_PARAMS.get("maker_fee_pct", USDT_M_MAKER_FEE_PCT))
            self.taker_fee_pct = float(RISK_PARAMS.get("taker_fee_pct", USDT_M_TAKER_FEE_PCT))
        self.trade_logs = []
        self.last_order_info = {}
        self._last_bar_ts: Any = None
        self._entry_bar_ts: Any = None
        self._last_entry_bar_ts: Any = None
        self._bars_held: int = 0
        self._post_exit_cooldown: int = 0
        self._locked_dir_until_reset: int = 0
        self._peak_favorable_px: float = 0.0
        self._cached_exec_df: Any = None
        self._cached_1h_df: Any = None
        self._cached_1h_ts: float = 0.0
        self._cycle_ticker_override: dict[str, Any] | None = None
        self._cycle_open_orders_override: tuple[float, list[Any]] | None = None
        self._cached_deriv_ts: float = 0.0
        self._cached_ls_df: Any = None
        self._jump_guard_last_px: float = 0.0
        self._jump_guard_streak: int = 0
        self._last_funding_slot: int | None = None
        self.total_funding_usdt: float = 0.0
        self.pending_limit_order: dict[str, Any] | None = None
        self._pyramid_state: Any = None
        self.pyramid_level: int = 0
        self.pyramid_last_trigger_px: float = 0.0
        self.pyramid_initial_equity: float = 0.0
        self.pyramid_managed_stop: bool = False
        self._cached_oi_df: Any = None
        self._cached_oi_ts: float = 0.0
        from quant_core.bcave_detector import BCaveChangePointDetector
        self.bcave_detector = BCaveChangePointDetector()
        self._bcave_last_bar_ts: Any = None
        self._bcave_prev_close: float = 0.0
        self.last_bcave_status: dict[str, Any] = {"alarm": False, "z": 0.0, "direction": 0, "consecutive_alarms": 0}
        self.last_kelly_fraction: float = 0.0
        self._closed_trade_outcomes: list[bool] = []
        self._maker_fills_count: int = 0
        self._taker_fills_count: int = 0
        self._filled_notional_usdt: float = 0.0
        self._filled_fee_usdt: float = 0.0
        self._exec_quality_stats: dict[str, Any] = {
            "maker_fills": 0,
            "taker_fills": 0,
            "ioc_fills": 0,
            "ioc_escalations": 0,
            "cancels": 0,
            "replaces": 0,
            "adverse_pauses": 0,
            "is_bps_sum": 0.0,
            "is_bps_count": 0,
            "maker_is_bps_sum": 0.0,
            "maker_is_bps_count": 0,
            "ioc_is_bps_sum": 0.0,
            "ioc_is_bps_count": 0,
        }

    def _record_exec_quality_fill(
        self,
        *,
        is_maker: bool,
        side: str,
        fill_price: float,
        arrival_mid: float,
        is_ioc: bool = False,
    ) -> None:
        if not isinstance(getattr(self, "_exec_quality_stats", None), dict):
            self._exec_quality_stats = {
                "maker_fills": 0,
                "taker_fills": 0,
                "ioc_fills": 0,
                "ioc_escalations": 0,
                "cancels": 0,
                "replaces": 0,
                "adverse_pauses": 0,
                "is_bps_sum": 0.0,
                "is_bps_count": 0,
                "maker_is_bps_sum": 0.0,
                "maker_is_bps_count": 0,
                "ioc_is_bps_sum": 0.0,
                "ioc_is_bps_count": 0,
                "last_urgency_bps": 0.0,
                "max_urgency_bps": 0.0,
            }
        key = "maker_fills" if is_maker else "taker_fills"
        self._exec_quality_stats[key] = int(self._exec_quality_stats.get(key, 0)) + 1
        if (not is_maker) and is_ioc:
            self._exec_quality_stats["ioc_fills"] = int(self._exec_quality_stats.get("ioc_fills", 0)) + 1
        if math.isfinite(arrival_mid) and math.isfinite(fill_price) and arrival_mid > 0.0 and fill_price > 0.0:
            sign = 1.0 if str(side or "").upper() == "BUY" else -1.0
            is_bps = sign * (fill_price - arrival_mid) / arrival_mid * 10000.0
            if math.isfinite(is_bps):
                self._exec_quality_stats["is_bps_sum"] = float(self._exec_quality_stats.get("is_bps_sum", 0.0)) + is_bps
                self._exec_quality_stats["is_bps_count"] = int(self._exec_quality_stats.get("is_bps_count", 0)) + 1
                if is_maker:
                    self._exec_quality_stats["maker_is_bps_sum"] = float(self._exec_quality_stats.get("maker_is_bps_sum", 0.0)) + is_bps
                    self._exec_quality_stats["maker_is_bps_count"] = int(self._exec_quality_stats.get("maker_is_bps_count", 0)) + 1
                elif is_ioc:
                    self._exec_quality_stats["ioc_is_bps_sum"] = float(self._exec_quality_stats.get("ioc_is_bps_sum", 0.0)) + is_bps
                    self._exec_quality_stats["ioc_is_bps_count"] = int(self._exec_quality_stats.get("ioc_is_bps_count", 0)) + 1

    def get_fee_execution_stats(self) -> dict[str, Any]:
        tot_fills = self._maker_fills_count + self._taker_fills_count
        avg_fee_bps = (
            (self._filled_fee_usdt / self._filled_notional_usdt) * 10000.0
            if self._filled_notional_usdt > 0.0
            else 0.0
        )
        return {
            "maker_fills": int(self._maker_fills_count),
            "taker_fills": int(self._taker_fills_count),
            "maker_fill_ratio": round(self._maker_fills_count / tot_fills, 4) if tot_fills > 0 else 0.0,
            "avg_fee_bps": round(float(avg_fee_bps), 4),
            "total_filled_notional_usdt": round(float(self._filled_notional_usdt), 2),
            "total_filled_fee_usdt": round(float(self._filled_fee_usdt), 4),
        }

    @staticmethod
    def _parse_optional_bool(val: Any) -> bool | None:
        if val is None or val == "":
            return None
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return bool(val)
        tok = str(val).strip().lower()
        if tok in ("true", "1", "yes", "maker"):
            return True
        if tok in ("false", "0", "no", "taker"):
            return False
        return None

    @staticmethod
    def _extract_fee_from_mapping(d: dict[str, Any]) -> float | None:
        fee_obj = d.get("fee")
        if isinstance(fee_obj, dict):
            for fk in ("cost", "value", "amount"):
                fv = fee_obj.get(fk)
                if fv is not None and fv != "":
                    try:
                        parsed = float(fv)
                        if math.isfinite(parsed):
                            return abs(parsed)
                    except (TypeError, ValueError):
                        continue
        elif fee_obj is not None and not isinstance(fee_obj, bool) and fee_obj != "":
            try:
                parsed = float(fee_obj)
                if math.isfinite(parsed):
                    return abs(parsed)
            except (TypeError, ValueError) as _exc_l391:
                _logger.debug("Suppressed %s at bot_runner.py:391: %s", type(_exc_l391).__name__, _exc_l391)
        fees_list = d.get("fees")
        if isinstance(fees_list, list) and fees_list:
            total = 0.0
            found_any = False
            for f_item in fees_list:
                if not isinstance(f_item, dict):
                    continue
                fv = f_item.get("cost")
                if fv is None:
                    fv = f_item.get("amount")
                if fv is not None and fv != "":
                    try:
                        parsed = float(fv)
                        if math.isfinite(parsed):
                            total += abs(parsed)
                            found_any = True
                    except (TypeError, ValueError):
                        continue
            if found_any:
                return total
        for fk in ("commission", "realizedFee", "filled_fee", "tradingFee"):
            fv = d.get(fk)
            if fv is not None and not isinstance(fv, bool) and fv != "":
                try:
                    parsed = float(fv)
                    if math.isfinite(parsed):
                        return abs(parsed)
                except (TypeError, ValueError):
                    continue
        return None

    @classmethod
    def _extract_maker_from_mapping(cls, d: dict[str, Any]) -> bool | None:
        for mk in ("maker", "isMaker", "is_maker"):
            if mk in d:
                parsed = cls._parse_optional_bool(d.get(mk))
                if parsed is not None:
                    return parsed
        return None

    @classmethod
    def _collect_order_candidate_dicts(cls, payload: dict[str, Any] | None) -> list[dict[str, Any]]:
        if not isinstance(payload, dict):
            return []
        candidates: list[dict[str, Any]] = []
        seen: set[int] = set()
        queue: list[dict[str, Any]] = [payload]
        while queue:
            cur = queue.pop(0)
            cid = id(cur)
            if cid in seen:
                continue
            seen.add(cid)
            candidates.append(cur)
            for key in ("order", "raw", "info"):
                sub = cur.get(key)
                if isinstance(sub, dict):
                    queue.append(sub)
        return candidates

    @classmethod
    def _extract_trades_fee_and_maker(cls, trades: Any) -> tuple[bool | None, float | None]:
        if not isinstance(trades, list) or not trades:
            return None, None
        maker_flags: list[bool] = []
        fee_total = 0.0
        found_fee = False
        for tr in trades:
            if not isinstance(tr, dict):
                continue
            tr_cands = cls._collect_order_candidate_dicts(tr)
            for td in tr_cands:
                mk = cls._extract_maker_from_mapping(td)
                if mk is not None:
                    maker_flags.append(mk)
                    break
            for td in tr_cands:
                fv = cls._extract_fee_from_mapping(td)
                if fv is not None:
                    fee_total += fv
                    found_fee = True
                    break
        agg_maker = all(maker_flags) if maker_flags else None
        agg_fee = fee_total if found_fee else None
        return agg_maker, agg_fee

    def _resolve_real_fill_fee_and_maker(
        self,
        *,
        order_payload: dict[str, Any] | None,
        notional: float,
        order_type: str,
        post_only: bool,
        time_in_force: str | None = None,
        symbol: str | None = None,
        order_id: Any = None,
    ) -> tuple[bool, float, str]:
        candidates = self._collect_order_candidate_dicts(order_payload)
        explicit_maker: bool | None = None
        explicit_fee: float | None = None
        inferred_tif: str = str(time_in_force or "").strip().upper()
        inferred_post_only: bool | None = None
        sources: list[str] = []

        for d in candidates:
            if explicit_maker is None:
                mk = self._extract_maker_from_mapping(d)
                if mk is not None:
                    explicit_maker = mk
                    sources.append("order_maker")
            if explicit_fee is None:
                fv = self._extract_fee_from_mapping(d)
                if fv is not None:
                    explicit_fee = fv
                    sources.append("order_fee")
            if not inferred_tif:
                raw_tif = d.get("timeInForce") or d.get("time_in_force")
                if raw_tif:
                    inferred_tif = str(raw_tif).strip().upper()
            if inferred_post_only is None:
                for pk in ("postOnly", "post_only"):
                    if pk in d:
                        parsed_po = self._parse_optional_bool(d.get(pk))
                        if parsed_po is not None:
                            inferred_post_only = parsed_po
                            break

        if explicit_maker is None or explicit_fee is None:
            for d in candidates:
                tr_list = d.get("trades")
                if isinstance(tr_list, list) and tr_list:
                    tr_mk, tr_fee = self._extract_trades_fee_and_maker(tr_list)
                    if explicit_maker is None and tr_mk is not None:
                        explicit_maker = tr_mk
                        sources.append("order_trades_maker")
                    if explicit_fee is None and tr_fee is not None:
                        explicit_fee = tr_fee
                        sources.append("order_trades_fee")
                    if explicit_maker is not None and explicit_fee is not None:
                        break

        if (explicit_maker is None or explicit_fee is None) and order_id:
            adapter = getattr(self, "exchange_adapter", None)
            if adapter is not None and callable(getattr(adapter, "fetch_my_trades", None)):
                target_sym = symbol or self.symbol
                oid_s = str(order_id).strip()
                try:
                    fetched_trades = adapter.fetch_my_trades(target_sym, limit=20) or []
                    matched = []
                    for tr in fetched_trades:
                        if not isinstance(tr, dict):
                            continue
                        tr_info = tr.get("info") if isinstance(tr.get("info"), dict) else {}
                        tr_oid = str(
                            tr.get("order")
                            or tr.get("orderId")
                            or tr_info.get("orderId")
                            or tr_info.get("order_id")
                            or ""
                        ).strip()
                        if tr_oid and tr_oid == oid_s:
                            matched.append(tr)
                    if matched:
                        tr_mk, tr_fee = self._extract_trades_fee_and_maker(matched)
                        if explicit_maker is None and tr_mk is not None:
                            explicit_maker = tr_mk
                            sources.append("fetch_my_trades_maker")
                        if explicit_fee is None and tr_fee is not None:
                            explicit_fee = tr_fee
                            sources.append("fetch_my_trades_fee")
                except Exception as _fmt_exc:
                    _logger.debug("fetch_my_trades fill fee lookup skipped for %s/%s: %s", target_sym, oid_s, _fmt_exc)

        ord_type_u = str(order_type or "").strip().upper()
        if explicit_maker is not None:
            is_maker = bool(explicit_maker)
        elif ord_type_u != "LIMIT" or inferred_tif in ("IOC", "FOK"):
            is_maker = False
            sources.append("fallback_order_type")
        elif inferred_post_only is not None:
            is_maker = bool(inferred_post_only)
            sources.append("fallback_post_only_field")
        elif inferred_tif == "GTX":
            is_maker = True
            sources.append("fallback_tif_gtx")
        else:
            is_maker = bool(post_only)
            sources.append("fallback_post_only_arg")

        if explicit_fee is not None:
            fee_usdt = float(explicit_fee)
        else:
            fee_usdt = self._compute_order_fee(
                float(notional),
                order_type="LIMIT" if is_maker else "MARKET",
                post_only=is_maker,
            )
            sources.append("fallback_fee_rate")

        return is_maker, float(fee_usdt), "+".join(sources) if sources else "fallback"

    @staticmethod
    def _is_urgent_exit_reason(reason: str) -> bool:
        import re as _re

        r_lo = str(reason or "").lower().strip()
        if not r_lo:
            return False
        hard_safety_hits = any(
            k in r_lo
            for k in (
                "hard_sl",
                "hard sl",
                "stop_loss",
                "stop-loss",
                "stop loss",
                "sl_hit",
                "sl_exit",
                "sl_trigger",
                "sl_breach",
                "emergency",
                "dd_halt",
                "risk_breaker",
                "circuit_breaker",
                "liquidation",
                "liq_protect",
                "liq_guard",
                "liq_exit",
                "force_close",
                "force_liq",
                "forced_exit",
                "crash_protect",
                "crash_exit",
                "停損",
                "止損",
                "緊急",
                "強平",
                "熔斷",
                "急殺保護",
            )
        )
        if hard_safety_hits:
            return True
        if any(
            k in r_lo
            for k in (
                "rebalance",
                "deadband",
                "signal_flip",
                "signal flip",
                "max_hold",
                "max hold",
                "timeout",
                "超時",
                "止盈",
                "停利",
                "take_profit",
                "take profit",
                "partial_tp",
                "tp_hit",
                "tp_exit",
                "donchian exit",
                "反手",
                "離場信號",
            )
        ):
            return False
        return bool(
            _re.search(
                r"(?:^|[\s_\-/(\[])(?:base_?sl|trailing_?stop|time_?stop|hard_?stop|stop|sl)(?:$|[\s_\-/:\)\]])",
                r_lo,
            )
        )

    @staticmethod
    def _is_symbol_whitelisted_for_entry(symbol: str) -> bool:
        try:
            import json as _wl_j
            from pathlib import Path as _wl_P
            _wl_p = _wl_P(__file__).resolve().parents[1] / "data_persistence" / "approved_crypto_profiles.json"
            if not _wl_p.is_file():
                return False
            _wl_cfg = _wl_j.loads(_wl_p.read_text(encoding="utf-8"))
            _wl_rows = _wl_cfg.get("profiles") if isinstance(_wl_cfg, dict) else []
            _sym_k = str(symbol or "").upper().replace("/", "").replace(":USDT", "").strip()
            _mode_is_live = get_settings().trading_mode == TradingMode.BITUNIX_LIVE
            _allowed_verdicts = ("PROMOTE",) if _mode_is_live else ("PROMOTE", "PAPER_ONLY")
            for _row in (_wl_rows if isinstance(_wl_rows, list) else []):
                if not isinstance(_row, dict):
                    continue
                _v = str(_row.get("verdict") or "").upper().strip()
                if _v not in _allowed_verdicts:
                    continue
                _rk = str(_row.get("symbol") or "").upper().replace("/", "").replace(":USDT", "").strip()
                if _rk == _sym_k:
                    return True
            if (
                (not _mode_is_live)
                and os.getenv("CRYPTO_VENUE", "BINANCE_TESTNET").strip().upper() != "BITUNIX_LIVE"
                and os.getenv("CRYPTO_MULTI_SLEEVE_NETTING_ENABLED", "").strip().lower() in ("1", "true", "yes", "on")
                and os.getenv("CRYPTO_SLEEVE_C_FULL_UNIVERSE", "").strip().lower() in ("1", "true", "yes", "on")
            ):
                from crypto_trading.leg3_shadow_observer import SYMBOLS_12
                if _sym_k in {str(_s).upper().replace("/", "") for _s in SYMBOLS_12}:
                    return True
            return False
        except Exception as _wl_exc:
            _logger.warning("approved_crypto_profiles whitelist check fail-closed for %s: %s", symbol, _wl_exc)
            return False

    def log(self, msg: str):
        line = f"[{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        self.trade_logs.append(line)
        if len(self.trade_logs) > 1000:
            self.trade_logs = self.trade_logs[-500:]
        print(line)

    def _is_close_trade_logged(self, order_id: str) -> bool:
        oid = str(order_id or "").strip()
        if not oid or not hasattr(self, "sync"):
            return False
        if hasattr(self.sync, "has_trade_log"):
            try:
                _res_tl = self.sync.has_trade_log(oid, action="CLOSE")
                if isinstance(_res_tl, bool):
                    return _res_tl
            except Exception as _tl_exc:
                _logger.debug("has_trade_log check skipped for %s: %s", oid, _tl_exc)
        if hasattr(self.sync, "has_order"):
            try:
                return self.sync.has_order(oid) is True
            except Exception as _ho_exc:
                _logger.debug("has_order check skipped for %s: %s", oid, _ho_exc)
        return False

    def _resolve_close_gross_pnl(
        self,
        *,
        side: str,
        entry_price: float,
        fill_price: float,
        qty: float,
        order_payload: Any = None,
        order_id: str = "",
    ) -> tuple[float, float]:
        side_u = str(side or "").upper()
        q = max(0.0, float(qty or 0.0))
        fpx = float(fill_price or 0.0)
        eff_entry = float(entry_price or 0.0)
        if eff_entry <= 0.0:
            eff_entry = float(getattr(self, "_last_known_entry_price", 0.0) or 0.0)
        if q <= 0.0 or fpx <= 0.0 or side_u not in ("LONG", "SHORT"):
            return 0.0, eff_entry
        raw_rpnl = None
        if isinstance(order_payload, dict):
            raw_rpnl = order_payload.get("realizedPnl")
            if raw_rpnl is None and isinstance(order_payload.get("info"), dict):
                raw_rpnl = order_payload["info"].get("realizedPnl")
        if raw_rpnl is not None:
            try:
                rp_val = float(raw_rpnl)
                if math.isfinite(rp_val) and (eff_entry <= 0.0 or abs(rp_val) > 1e-12):
                    return rp_val, eff_entry
            except (TypeError, ValueError) as _rp_parse_exc:
                _logger.debug("_resolve_close_gross_pnl realizedPnl parse skipped: %s", _rp_parse_exc)
        if eff_entry > 0.0:
            gross = ((fpx - eff_entry) * q) if side_u == "LONG" else ((eff_entry - fpx) * q)
            return float(gross), eff_entry
        oid_use = str(order_id or "").strip()
        adapter = getattr(self, "exchange_adapter", None)
        if adapter is not None and oid_use and hasattr(adapter, "fetch_my_trades"):
            try:
                _trades = list(adapter.fetch_my_trades(self.symbol, limit=10) or [])
                _rp_sum = 0.0
                _rp_found = False
                for _tr in reversed(_trades):
                    if not isinstance(_tr, dict):
                        continue
                    _t_oid = str(_tr.get("order") or (_tr.get("info") or {}).get("orderId") or "").strip()
                    if _t_oid != oid_use:
                        continue
                    _tr_rp = (_tr.get("info") or {}).get("realizedPnl")
                    if _tr_rp is not None:
                        _rp_sum += float(_tr_rp)
                        _rp_found = True
                if _rp_found:
                    return float(_rp_sum), 0.0
            except Exception as _rp_exc:
                _logger.debug("_resolve_close_gross_pnl trade lookup skipped for %s: %s", self.symbol, _rp_exc)
        return 0.0, 0.0

    def _reconcile_missing_close_from_exchange(
        self,
        *,
        closed_qty: float,
        prev_side: str,
        prev_entry: float,
        fallback_px: float,
        reason: str,
        order_id: str = "",
    ) -> bool:
        qty = max(0.0, float(closed_qty or 0.0))
        side_u = str(prev_side or "").upper()
        if qty <= 1e-12 or side_u not in ("LONG", "SHORT"):
            return False
        close_side = "SELL" if side_u == "LONG" else "BUY"
        fill_px = float(fallback_px or 0.0)
        real_fee = 0.0
        real_rpnl: float | None = None
        oid_use = str(order_id or "").strip()
        adapter = getattr(self, "exchange_adapter", None)
        if adapter is not None:
            try:
                _trades: list[Any] = []
                if hasattr(adapter, "fetch_my_trades"):
                    _trades = list(adapter.fetch_my_trades(self.symbol, limit=10) or [])
                if _trades:
                    _matched_qty = 0.0
                    _matched_val = 0.0
                    _matched_fee = 0.0
                    _matched_rpnl = 0.0
                    _has_rpnl = False
                    for _tr in reversed(_trades):
                        if not isinstance(_tr, dict):
                            continue
                        _t_side = str(_tr.get("side") or "").upper()
                        _t_oid = str(_tr.get("order") or (_tr.get("info") or {}).get("orderId") or "").strip()
                        if oid_use and _t_oid and _t_oid != oid_use:
                            continue
                        if _t_side and _t_side != close_side:
                            continue
                        _tq = float(_tr.get("amount") or (_tr.get("info") or {}).get("qty") or 0.0)
                        _tp = float(_tr.get("price") or (_tr.get("info") or {}).get("price") or 0.0)
                        if _tq <= 0.0 or _tp <= 0.0:
                            continue
                        _fee_blk = _tr.get("fee")
                        _tf = float(_fee_blk.get("cost") or 0.0) if isinstance(_fee_blk, dict) else float((_tr.get("info") or {}).get("commission") or 0.0)
                        _raw_rp = (_tr.get("info") or {}).get("realizedPnl")
                        if _raw_rp is not None:
                            _matched_rpnl += float(_raw_rp)
                            _has_rpnl = True
                        _matched_qty += _tq
                        _matched_val += _tq * _tp
                        _matched_fee += abs(_tf)
                        if not oid_use and _t_oid:
                            oid_use = _t_oid
                        if _matched_qty >= qty * 0.99:
                            break
                    if _matched_qty > 0.0:
                        fill_px = _matched_val / _matched_qty
                        real_fee = _matched_fee
                        if _has_rpnl:
                            real_rpnl = _matched_rpnl
            except Exception as _rec_exc:
                _logger.debug("_reconcile_missing_close_from_exchange trade fetch skipped for %s: %s", self.symbol, _rec_exc)
        if fill_px <= 0.0:
            fill_px = float(prev_entry or 0.0)
        if fill_px <= 0.0:
            return False
        if oid_use and self._is_close_trade_logged(oid_use):
            return False
        if real_rpnl is not None:
            gross_pnl = float(real_rpnl)
        elif prev_entry > 0.0:
            gross_pnl = ((fill_px - prev_entry) * qty) if side_u == "LONG" else ((prev_entry - fill_px) * qty)
        else:
            gross_pnl = 0.0
        if real_fee <= 0.0:
            real_fee = fill_px * qty * 0.0004
        net_pnl = gross_pnl - real_fee
        pnl_pct = (
            ((fill_px - prev_entry) / prev_entry * 100.0)
            if (prev_entry > 0.0 and side_u == "LONG")
            else (((prev_entry - fill_px) / prev_entry * 100.0) if prev_entry > 0.0 else 0.0)
        )
        self.balance_usdt = float(getattr(self, "balance_usdt", 0.0) or 0.0) + gross_pnl - real_fee
        if hasattr(self, "risk_manager") and hasattr(self.risk_manager, "record_realized_pnl"):
            self.risk_manager.record_realized_pnl(net_pnl)
        if hasattr(self, "sync") and hasattr(self.sync, "record_trade_log"):
            self.sync.record_trade_log(
                symbol=self.symbol,
                action="CLOSE",
                side=close_side,
                price=fill_px,
                amount=qty,
                pnl=net_pnl,
                pnl_pct=pnl_pct,
                reason=reason,
                exchange_order_id=oid_use or None,
            )
        return True

    def execute_order(
        self,
        side: str,
        amount: float,
        current_price: float,
        reason: str,
        reduce_only: bool = False,
        prefer_maker: bool = True,
        skip_no_trade_band: bool = False,
        urgent_exit: bool | None = None,
        delta_weight: float | None = None,
        urgency_bps: float | None = None,
    ) -> bool:
        """下單撮合：先經 manual_override 防護，再走 RiskManager 閘道與 OrderManager 冪等下單"""
        if self.manual_controller.is_symbol_locked(self.symbol):
            self.log(f"🛡️ [手動接管防護] {self.symbol} 處於 manual_override 鎖定狀態，Bot 策略下單被抑制！")
            return False

        order_side = side.upper()
        import math
        try:
            from crypto_trading.instruments import get_instrument_spec
            _spec = getattr(self, "instrument_spec", None) or get_instrument_spec(self.symbol)
        except ImportError:
            from crypto_trading.instruments import BTC_USDT_BINANCE_TESTNET
            _spec = getattr(self, "instrument_spec", None) or BTC_USDT_BINANCE_TESTNET

        min_qty = float(_spec.min_quantity)
        if not math.isfinite(float(amount)) or float(amount) <= 0.0:
            if reduce_only and abs(float(self.position)) < min_qty:
                self._reset_flat_state()
            self.log(f"⛔ [數量防護] 攔截無效下單數量 {amount} {self.symbol} (防 -4003)")
            return False
        try:
            amount = float(_spec.normalize_quantity(amount))
            current_price = float(_spec.normalize_price(current_price))
        except ValueError as exc:
            if reduce_only and abs(float(self.position)) < min_qty:
                self._reset_flat_state()
            self.log(f"⛔ [精度防護] {self.symbol} 數量/價格正規化失敗: {exc}")
            return False
        if amount <= 0.0 or amount < min_qty:
            if reduce_only and abs(float(self.position)) < min_qty:
                self._reset_flat_state()
            self.log(f"⛔ [最小數量防護] {amount} < min_quantity {min_qty} ({self.symbol})，拒絕送單")
            return False
        same_side_rebalance = (
            not reduce_only
            and self.position > 0.0
            and (
                (self.position_side == "LONG" and order_side == "BUY")
                or (self.position_side == "SHORT" and order_side == "SELL")
            )
        )
        if (
            not skip_no_trade_band
            and same_side_rebalance
            and should_skip_rebalance_no_trade_band(
                self.position,
                self.position + amount,
                band_pct=0.20,
                is_reduce_only=reduce_only,
            )
        ):
            self.log(
                f"⏸️ [No-Trade Band] {self.symbol} 同向加碼幅度 < 20% ({self.position:.6f} -> {self.position + amount:.6f})，略過換手"
            )
            return False
        if not reduce_only and current_price > 0.0:
            _enforce_wl = (not os.getenv("PYTEST_CURRENT_TEST")) or (
                os.getenv("CRYPTO_ENFORCE_APPROVED_WHITELIST", "").strip().lower() in ("1", "true", "yes")
            )
            if _enforce_wl:
                if not self._is_symbol_whitelisted_for_entry(self.symbol):
                    self.log(f"⛔ [P557 白名單防護] {self.symbol} 不在 approved_crypto_profiles.json (PROMOTE/PAPER_ONLY)，攔截開倉")
                    return False
            from decimal import Decimal as _P290Dec, ROUND_DOWN as _P290RD
            _p290_max_net_pct = max(0.25, float(os.getenv("CRYPTO_MAX_PORTFOLIO_NET_EXPOSURE_PCT", "1.00") or "1.00"))
            _p290_eq = float(
                self.get_equity(current_price)
                if (hasattr(self, "get_equity") and hasattr(self, "balance_usdt"))
                else getattr(self, "balance_usdt", 0.0)
            )
            if _p290_eq > 0.0:
                _p290_self_signed = float(self.position) * current_price * (
                    1.0 if self.position_side == "LONG" else (-1.0 if self.position_side == "SHORT" else 0.0)
                )
                _p290_other_net = float(getattr(self, "_portfolio_other_net_notional_usdt", 0.0) or 0.0)
                _p290_cur_net = _p290_other_net + _p290_self_signed
                _p290_order_sign = 1.0 if order_side == "BUY" else -1.0
                _p290_proj_net = _p290_cur_net + (_p290_order_sign * float(amount) * current_price)
                _p290_net_cap = _p290_eq * _p290_max_net_pct
                if abs(_p290_proj_net) > _p290_net_cap and abs(_p290_proj_net) > abs(_p290_cur_net):
                    _p290_headroom = max(0.0, _p290_net_cap - (_p290_order_sign * _p290_cur_net))
                    _p290_capped_amt = _p290_headroom / current_price
                    _p290_min_notional = float(getattr(_spec, "min_notional", 5.0) or 5.0)
                    _p290_practical_floor = max(_p290_min_notional * 2.0, 15.0)
                    try:
                        _p290_capped_amt = float(_spec.normalize_quantity(_p290_capped_amt)) if _p290_capped_amt > 0.0 else 0.0
                    except Exception:
                        _p290_step_dec = getattr(_spec, "quantity_step", None)
                        if _p290_step_dec is not None and float(_p290_step_dec) > 0.0:
                            _d_step = _p290_step_dec if isinstance(_p290_step_dec, _P290Dec) else _P290Dec(str(_p290_step_dec))
                            _p290_capped_amt = float((_P290Dec(str(max(0.0, _p290_capped_amt))) / _d_step).to_integral_value(rounding=_P290RD) * _d_step)
                    if _p290_capped_amt < min_qty or (_p290_capped_amt * current_price) < _p290_practical_floor:
                        self.log(
                            f"⛔ [P290 組合淨敞口攔截] {order_side} {amount:.4f} {self.symbol}: "
                            f"cur_net={_p290_cur_net:.2f}, proj_net={_p290_proj_net:.2f}, cap=±{_p290_net_cap:.2f}"
                        )
                        return False
                    self.log(
                        f"⚖️ [P290 組合淨敞口縮倉] {order_side} {self.symbol} {amount:.4f} -> {_p290_capped_amt:.4f} "
                        f"(cur_net={_p290_cur_net:.2f}, cap=±{_p290_net_cap:.2f})"
                    )
                    amount = _p290_capped_amt
        _ex_connected = True if (self.exchange_adapter is None or getattr(self.exchange_adapter, "mock_mode", False)) else bool(getattr(self.exchange_adapter, "is_connected", True))
        risk_decision = self.risk_manager.evaluate_order(
            symbol=self.symbol,
            side=order_side,
            order_type="LIMIT" if prefer_maker else "MARKET",
            amount=amount,
            price=current_price,
            is_reduce_only=reduce_only,
            context={
                "data_source": "crypto_trading_bot",
                "data_timestamp": datetime.now(timezone.utc).isoformat(),
                "data_quality_passed": True,
                "reconciliation_fresh": (getattr(self, "reconciliation_service", None).is_ready_for_trading() if getattr(self, "reconciliation_service", None) else not bool(self.exchange_adapter)),
                "has_unknown_orders": (bool(self.order_manager.has_unknown_orders(self.symbol)) if self.exchange_adapter else False),
                "exchange_connected": _ex_connected,
                "step_size": float(_spec.quantity_step),
                "min_quantity": min_qty,
                "tick_size": float(_spec.price_tick),
                "min_notional": float(_spec.min_notional),
                "auto_quantize_step": True,
                "open_positions_count": max(
                    int(getattr(self, "_manager_open_positions_count", 0) or 0),
                    1 if (float(self.position) > 0 and self.position_side != "FLAT") else 0,
                ),
                "is_existing_position": bool(float(self.position or 0.0) > 0.0 and self.position_side in ("LONG", "SHORT")),
                "allow_pyramid_leverage": bool(
                    getattr(self.strategy, "enable_crash_short_pyramider", False)
                    or getattr(self.strategy, "enable_pyramiding", False)
                ),
                "effective_equity_usdt": float(
                    self.get_equity(current_price)
                    if (hasattr(self, "get_equity") and hasattr(self, "balance_usdt"))
                    else getattr(self, "balance_usdt", 0.0)
                ),
                "total_exposure_notional": (
                    (
                        (float(self.position) * current_price if float(self.position) > 0 else 0.0)
                        + max(0.0, float(getattr(self, "_portfolio_other_gross_notional_usdt", 0.0) or 0.0))
                    )
                    if not reduce_only
                    else 0.0
                ),
            },
        )
        if not risk_decision.allowed:
            self.log(
                f"⛔ [風控閘道攔截] {order_side} {amount:.4f} {self.symbol} 被拒絕: {', '.join(risk_decision.reasons)}"
            )
            return False

        if self.exchange_adapter:
            try:
                _tick_sz = max(float(getattr(_spec, "price_tick", 0.0) or 0.0), 0.0)
                _exec_price = float(current_price)
                _arrival_mid = float(current_price)
                _exec_sm = getattr(self, "_maker_exec_sm", None)
                if _exec_sm is None:
                    from crypto_trading.maker_execution_engine import MakerExecutionConfig, MakerFirstExecutionStateMachine
                    _exec_sm = MakerFirstExecutionStateMachine(MakerExecutionConfig(enable_urgency_ioc=True))
                    self._maker_exec_sm = _exec_sm
                if not isinstance(getattr(self, "_exec_quality_stats", None), dict):
                    self._exec_quality_stats = {
                        "maker_fills": 0,
                        "taker_fills": 0,
                        "cancels": 0,
                        "replaces": 0,
                        "adverse_pauses": 0,
                        "is_bps_sum": 0.0,
                        "is_bps_count": 0,
                    }
                _arr_sp_bps = 0.5
                _arr_imb = 0.0
                _arr_tkr = self._get_cycle_or_remote_ticker()
                if _arr_tkr:
                    try:
                        _ab = float(_arr_tkr.get("bid") or 0.0)
                        _aa = float(_arr_tkr.get("ask") or 0.0)
                        if _ab > 0.0 and _aa > 0.0:
                            _arrival_mid = 0.5 * (_ab + _aa)
                            _arr_sp_bps = max(0.0, (_aa - _ab) / _arrival_mid * 10000.0)
                            _absz = float(_arr_tkr.get("bidVolume") or _arr_tkr.get("bidSize") or 0.0)
                            _aasz = float(_arr_tkr.get("askVolume") or _arr_tkr.get("askSize") or 0.0)
                            if (_absz + _aasz) > 0.0:
                                _arr_imb = (_absz - _aasz) / (_absz + _aasz)
                    except Exception as _arr_exc:
                        _logger.debug("arrival_mid fetch skipped for %s: %s", self.symbol, _arr_exc)
                if prefer_maker:
                    _exec_price = self._compute_passive_bbo_price(
                        order_side=order_side,
                        fallback_price=_exec_price,
                        tick_size=_tick_sz,
                    )
                _exec_order_type = "limit" if prefer_maker else "market"
                _tif = "GTX" if prefer_maker else "IOC"
                _reason_tag = "".join(ch if ch.isalnum() else "_" for ch in str(reason or ""))[:24].strip("_")
                res = self.order_manager.execute_with_idempotency(
                    client=self.exchange_adapter,
                    symbol=self.symbol,
                    side=order_side,
                    order_type=_exec_order_type,
                    amount=amount,
                    price=_exec_price,
                    reduce_only=reduce_only,
                    post_only=bool(prefer_maker),
                    time_in_force=_tif,
                    client_tag=_reason_tag or None,
                    arrival_mid=_arrival_mid,
                )
                if (not res.get("success", False)) and prefer_maker:
                    _err_lo = str(res.get("error") or res.get("message") or "").lower()
                    if "-5022" in _err_lo or "post only" in _err_lo:
                        _is_urgent = bool(urgent_exit) if urgent_exit is not None else self._is_urgent_exit_reason(reason)
                        if reduce_only and _is_urgent:
                            _r_tag = f"p150_{int(time.time() * 1000)}_{hash(self.symbol) & 0xFFFF}"
                            _exec_order_type = "market"
                            _tif = "IOC"
                            res = self.order_manager.execute_with_idempotency(
                                client=self.exchange_adapter,
                                symbol=self.symbol,
                                side=order_side,
                                order_type="market",
                                amount=amount,
                                price=float(current_price),
                                reduce_only=True,
                                post_only=False,
                                time_in_force="IOC",
                                client_tag=_r_tag,
                            )
                        else:
                            _gtx_attempts = 0
                            _adv_paused = False
                            _adv_bps_cap = float(getattr(getattr(_exec_sm, "cfg", None), "adverse_selection_bps", 15.0) or 15.0)
                            for _bps_step in (0.0001, 0.0002, 0.0005):
                                _rtkr = self._get_cycle_or_remote_ticker()
                                if _rtkr:
                                    try:
                                        _rb = float(_rtkr.get("bid") or 0.0)
                                        _ra = float(_rtkr.get("ask") or 0.0)
                                        if _rb > 0.0 and _ra > 0.0 and _arrival_mid > 0.0:
                                            _rmid = 0.5 * (_rb + _ra)
                                            _rsign = 1.0 if order_side.upper() == "BUY" else -1.0
                                            _radv_bps = _rsign * (_rmid - _arrival_mid) / _arrival_mid * 10000.0
                                            if _radv_bps >= _adv_bps_cap:
                                                self._exec_quality_stats["adverse_pauses"] = int(self._exec_quality_stats.get("adverse_pauses", 0)) + 1
                                                _adv_paused = True
                                                self.log(f"⏸️ [ADVERSE_SELECTION_PAUSE] {self.symbol} move={_radv_bps:.2f}bps >= {_adv_bps_cap:.2f}bps -> pause GTX retry")
                                                break
                                    except Exception as _adv_exc:
                                        _logger.debug("adverse selection check skipped for %s: %s", self.symbol, _adv_exc)
                                _gtx_attempts += 1
                                self._exec_quality_stats["replaces"] = int(self._exec_quality_stats.get("replaces", 0)) + 1
                                self._exec_quality_stats["cancels"] = int(self._exec_quality_stats.get("cancels", 0)) + 1
                                _r_tag = f"p555_{int(time.time() * 1000)}_{int(_bps_step * 10000)}_{hash(self.symbol) & 0xFFFF}"
                                _bbo_px = self._compute_passive_bbo_price(
                                    order_side=order_side,
                                    fallback_price=_exec_price,
                                    tick_size=_tick_sz,
                                )
                                _step = max(_tick_sz * 1.0, float(_bbo_px) * _bps_step)
                                _retry_px = (_bbo_px - _step) if order_side.upper() == "BUY" else (_bbo_px + _step)
                                if _tick_sz > 0.0:
                                    _retry_px = round(round(_retry_px / _tick_sz) * _tick_sz, 8)
                                _exec_price = float(max(_retry_px, _tick_sz or 1e-8))
                                res = self.order_manager.execute_with_idempotency(
                                    client=self.exchange_adapter,
                                    symbol=self.symbol,
                                    side=order_side,
                                    order_type="limit",
                                    amount=amount,
                                    price=_exec_price,
                                    reduce_only=bool(reduce_only),
                                    post_only=True,
                                    time_in_force="GTX",
                                    client_tag=_r_tag,
                                )
                                if res.get("success", False):
                                    break
                                _err_retry = str(res.get("error") or res.get("message") or "").lower()
                                if "-5022" not in _err_retry and "post only" not in _err_retry:
                                    break
                            if not res.get("success", False) and not _adv_paused:
                                self._gtx_retry_exhausted_count = int(getattr(self, "_gtx_retry_exhausted_count", 0) or 0) + 1
                                self.log(
                                    f"⚠️ [GTX_RETRY_EXHAUSTED] {self.symbol} attempts={_gtx_attempts} total_exhausted={self._gtx_retry_exhausted_count} err={str(res.get('error') or res.get('message') or '')[:120]}"
                                )
                if res.get("success", False):
                    _raw = res.get("raw") if isinstance(res.get("raw"), dict) else {}
                    _nested_order = (
                        res.get("order")
                        if isinstance(res.get("order"), dict)
                        else (_raw.get("order") if isinstance(_raw.get("order"), dict) else {})
                    )
                    order_id = (
                        res.get("exchange_order_id")
                        or res.get("order_id")
                        or res.get("orderId")
                        or res.get("id")
                        or _nested_order.get("orderId")
                        or _nested_order.get("id")
                        or f"MOCK_{int(time.time() * 1000)}"
                    )
                    _ord_state = str(res.get("state") or "").upper()
                    _filled_qty = res.get("filled_qty")
                    _dw_ord = float(delta_weight) if delta_weight is not None else 0.0
                    if abs(_dw_ord) <= 1e-8 and amount > 0.0 and _exec_price > 0.0:
                        try:
                            _eq_fb = max(float(self.get_equity(_exec_price) or self.balance_usdt or 1.0), 1.0)
                            _dw_ord = round(abs(float(amount) * float(_exec_price)) / _eq_fb, 6)
                        except Exception as _dw_fb_exc:
                            _logger.debug("delta_weight notional fallback skipped: %s", _dw_fb_exc)
                            _dw_ord = 0.0
                    _urg_ord = float(urgency_bps) if (urgency_bps is not None and float(urgency_bps) > 0.0) else 0.0
                    if _urg_ord <= 0.0 and prefer_maker and abs(_dw_ord) > 0.0:
                        try:
                            from crypto_trading.maker_execution_engine import compute_ex_ante_urgency_bps as _calc_urg_ord
                            _sig_ord = max(
                                abs(float(getattr(self, "_last_raw_strategy_weight", 0.0) or 0.0)),
                                abs(float(getattr(self, "_netted_target_weight_override", 0.0) or 0.0)),
                                abs(_dw_ord) * 0.5,
                            )
                            _signed_imb_ord = _arr_imb if str(order_side).upper() == "BUY" else -_arr_imb
                            _urg_ord = _calc_urg_ord(abs(_dw_ord), _sig_ord, _arr_sp_bps, _signed_imb_ord)
                        except Exception as _urg_exc:
                            _logger.debug("ex-ante urgency_bps computation skipped for %s: %s", self.symbol, _urg_exc)
                            _urg_ord = 0.0
                    if prefer_maker and _urg_ord > 0.0 and isinstance(getattr(self, "_exec_quality_stats", None), dict):
                        self._exec_quality_stats["last_urgency_bps"] = round(float(_urg_ord), 4)
                        self._exec_quality_stats["max_urgency_bps"] = round(max(float(self._exec_quality_stats.get("max_urgency_bps", 0.0) or 0.0), float(_urg_ord)), 4)
                    if _ord_state == "ACKNOWLEDGED" or (_filled_qty is not None and float(_filled_qty) <= 0.0):
                        self.last_order_info = res
                        _now_iso_ord = datetime.now(timezone.utc).isoformat()
                        self.pending_limit_order = {
                            "symbol": self.symbol,
                            "side": order_side,
                            "amount": amount,
                            "limit_price": _exec_price,
                            "arrival_mid": _arrival_mid,
                            "delta_weight": _dw_ord,
                            "urgency_bps": _urg_ord,
                            "replaces_count": 0,
                            "cancels_count": 0,
                            "reduce_only": bool(reduce_only),
                            "reason": str(reason or ""),
                            "client_order_id": res.get("client_order_id"),
                            "exchange_order_id": order_id,
                            "state": _ord_state or "ACKNOWLEDGED",
                            "pre_order_pos": float(self.position or 0.0),
                            "pre_order_side": str(self.position_side or "FLAT"),
                            "pre_order_entry": float(self.entry_price or getattr(self, "_last_known_entry_price", 0.0) or 0.0),
                            "original_created_at": _now_iso_ord,
                            "created_at": _now_iso_ord,
                        }
                        self.log(
                            f"⏳ [委託掛單待成交] {order_side} {amount:.4f} {self.symbol} @ {_exec_price:.4f} | state={_ord_state} | order_id={order_id} (嚴禁預先入帳)"
                        )
                        return False
                    _raw_px = (
                        _nested_order.get("avgPrice")
                        or _nested_order.get("price")
                        or res.get("price")
                        or 0.0
                    )
                    try:
                        _parsed_px = float(_raw_px)
                    except (TypeError, ValueError):
                        _parsed_px = 0.0
                    fill_price = _parsed_px if _parsed_px > 0.0 else float(current_price)
                    actual_fill_qty = float(amount)
                    if _filled_qty is not None:
                        try:
                            _fq_val = float(_filled_qty)
                            if math.isfinite(_fq_val) and _fq_val > 0.0:
                                actual_fill_qty = min(float(amount), _fq_val) if float(amount) > 0.0 else _fq_val
                        except (TypeError, ValueError):
                            actual_fill_qty = float(amount)
                    is_partial_fill = actual_fill_qty + 1e-12 < float(amount)
                    self.last_order_info = res
                    _fill_tag = "部分成交" if is_partial_fill else "成交"
                    self.log(
                        f"⚡ [交易所委託{_fill_tag}] {order_side} {actual_fill_qty:.4f}/{amount:.4f} {self.symbol} @ {fill_price:.2f} | 遠端 OrderID: {order_id} | 原因: {reason}"
                    )

                    _is_maker_fill, _order_fee, _ = self._resolve_real_fill_fee_and_maker(
                        order_payload=res,
                        notional=fill_price * actual_fill_qty,
                        order_type=_exec_order_type,
                        post_only=(_exec_order_type == "limit") and bool(prefer_maker),
                        time_in_force=_tif,
                        symbol=self.symbol,
                        order_id=order_id,
                    )
                    if _is_maker_fill:
                        self._maker_fills_count += 1
                        self._exec_quality_stats["maker_fills"] = int(self._exec_quality_stats.get("maker_fills", 0)) + 1
                    else:
                        self._taker_fills_count += 1
                        self._exec_quality_stats["taker_fills"] = int(self._exec_quality_stats.get("taker_fills", 0)) + 1
                        if str(_tif or "").upper() == "IOC":
                            self._exec_quality_stats["ioc_fills"] = int(self._exec_quality_stats.get("ioc_fills", 0)) + 1
                    if _arrival_mid > 0.0 and fill_price > 0.0:
                        _is_sign = 1.0 if order_side.upper() == "BUY" else -1.0
                        _is_bps = _is_sign * (fill_price - _arrival_mid) / _arrival_mid * 10000.0
                        if math.isfinite(_is_bps):
                            self._exec_quality_stats["is_bps_sum"] = float(self._exec_quality_stats.get("is_bps_sum", 0.0)) + _is_bps
                            self._exec_quality_stats["is_bps_count"] = int(self._exec_quality_stats.get("is_bps_count", 0)) + 1
                            if _is_maker_fill:
                                self._exec_quality_stats["maker_is_bps_sum"] = float(self._exec_quality_stats.get("maker_is_bps_sum", 0.0)) + _is_bps
                                self._exec_quality_stats["maker_is_bps_count"] = int(self._exec_quality_stats.get("maker_is_bps_count", 0)) + 1
                            elif str(_tif or "").upper() == "IOC":
                                self._exec_quality_stats["ioc_is_bps_sum"] = float(self._exec_quality_stats.get("ioc_is_bps_sum", 0.0)) + _is_bps
                                self._exec_quality_stats["ioc_is_bps_count"] = int(self._exec_quality_stats.get("ioc_is_bps_count", 0)) + 1
                    self._filled_notional_usdt += float(fill_price * actual_fill_qty)
                    self._filled_fee_usdt += float(_order_fee)
                    self.sync.record_order(
                        symbol=self.symbol,
                        side=order_side,
                        order_type=_exec_order_type.upper(),
                        price=fill_price,
                        amount=actual_fill_qty,
                        status="PARTIALLY_FILLED" if is_partial_fill else "FILLED",
                        exchange_order_id=order_id,
                        cost=fill_price * actual_fill_qty,
                        fee=_order_fee,
                        reason=reason,
                    )

                    if (
                        reduce_only
                        or (self.position_side == "LONG" and order_side == "SELL")
                        or (self.position_side == "SHORT" and order_side == "BUY")
                    ):
                        if float(self.position or 0.0) <= 0.0 or self.position_side not in ("LONG", "SHORT"):
                            _fb_side = str(getattr(self, "_last_known_position_side", "") or ("SHORT" if order_side == "BUY" else "LONG")).upper()
                            _fb_entry = float(getattr(self, "_last_known_entry_price", 0.0) or 0.0)
                            if actual_fill_qty > 0.0 and fill_price > 0.0 and _fb_side in ("LONG", "SHORT") and not self._is_close_trade_logged(str(order_id or "")):
                                _fb_rpnl_raw = res.get("realizedPnl") if isinstance(res, dict) else None
                                if _fb_rpnl_raw is not None:
                                    _fb_gross = float(_fb_rpnl_raw)
                                elif _fb_entry > 0.0:
                                    _fb_gross = ((fill_price - _fb_entry) * actual_fill_qty) if _fb_side == "LONG" else ((_fb_entry - fill_price) * actual_fill_qty)
                                else:
                                    _fb_gross = 0.0
                                _fb_net = _fb_gross - _order_fee
                                _fb_pct = (
                                    ((fill_price - _fb_entry) / _fb_entry * 100.0)
                                    if (_fb_entry > 0.0 and _fb_side == "LONG")
                                    else (((_fb_entry - fill_price) / _fb_entry * 100.0) if _fb_entry > 0.0 else 0.0)
                                )
                                self.balance_usdt += _fb_gross - _order_fee
                                if hasattr(self, "risk_manager") and hasattr(self.risk_manager, "record_realized_pnl"):
                                    self.risk_manager.record_realized_pnl(_fb_net)
                                if hasattr(self, "sync") and hasattr(self.sync, "record_trade_log"):
                                    self.sync.record_trade_log(
                                        symbol=self.symbol,
                                        action="CLOSE",
                                        side=order_side,
                                        price=fill_price,
                                        amount=actual_fill_qty,
                                        pnl=_fb_net,
                                        pnl_pct=_fb_pct,
                                        reason=f"{reason} [RECON_FLAT_CLOSE]",
                                        exchange_order_id=str(order_id or ""),
                                    )
                                return True
                            return False
                        close_amount = min(self.position, actual_fill_qty)
                        close_ratio = min(1.0, float(close_amount) / max(float(self.position), float(close_amount), 1e-12))
                        closed_entry_fee = float(getattr(self, "entry_fee_usdt", 0.0)) * close_ratio
                        gross_pnl, _eff_e_imm = self._resolve_close_gross_pnl(
                            side=self.position_side,
                            entry_price=float(self.entry_price or 0.0),
                            fill_price=fill_price,
                            qty=close_amount,
                            order_payload=res,
                            order_id=str(order_id or ""),
                        )
                        if _eff_e_imm > 0.0 and float(self.entry_price or 0.0) <= 0.0:
                            self.entry_price = _eff_e_imm
                        pnl = gross_pnl - _order_fee - closed_entry_fee
                        self.balance_usdt += gross_pnl - _order_fee
                        self._closed_trade_outcomes.append(pnl > 0.0)
                        if len(self._closed_trade_outcomes) > 100:
                            self._closed_trade_outcomes = self._closed_trade_outcomes[-100:]
                        if hasattr(self, "risk_manager") and hasattr(self.risk_manager, "record_realized_pnl"):
                            self.risk_manager.record_realized_pnl(pnl)
                        pnl_pct = (
                            ((fill_price - self.entry_price) / self.entry_price * 100.0)
                            if (self.entry_price > 0 and self.position_side == "LONG")
                            else (
                                ((self.entry_price - fill_price) / self.entry_price * 100.0)
                                if self.entry_price > 0
                                else 0.0
                            )
                        )
                        self.log(
                            f"🔴 [交易所部位平倉] {close_amount:.4f} {self.symbol} @ {fill_price:.2f} | 損益: {pnl:+.2f} USDT | 原因: {reason}"
                        )
                        self.sync.record_trade_log(
                            symbol=self.symbol,
                            action="CLOSE",
                            side=order_side,
                            price=fill_price,
                            amount=close_amount,
                            pnl=pnl,
                            pnl_pct=pnl_pct,
                            reason=reason,
                            exchange_order_id=str(order_id or ""),
                        )
                        if pnl < 0:
                            self.sync.record_post_mortem(
                                symbol=self.symbol,
                                entry_price=self.entry_price,
                                exit_price=fill_price,
                                loss_amount=pnl,
                                loss_pct=pnl_pct,
                                cause_analysis=f"真實交易所平倉: {reason}",
                            )
                        self.position = max(0.0, self.position - close_amount)
                        self.entry_fee_usdt = max(0.0, float(getattr(self, "entry_fee_usdt", 0.0)) - closed_entry_fee)
                        if self.position <= 1e-12 or self.position < min_qty:
                            self._reset_flat_state()
                        self.sync.update_position(
                            symbol=self.symbol,
                            side=self.position_side,
                            contracts=self.position,
                            entry_price=self.entry_price,
                        )
                    else:
                        self.balance_usdt -= _order_fee
                        new_side = "LONG" if order_side == "BUY" else "SHORT"
                        if self.position > 0 and self.position_side == new_side and self.entry_price > 0:
                            new_total = self.position + actual_fill_qty
                            self.entry_price = (self.position * self.entry_price + actual_fill_qty * fill_price) / new_total
                            self.entry_fee_usdt = float(getattr(self, "entry_fee_usdt", 0.0)) + _order_fee
                            self.position = new_total
                        else:
                            self.position += actual_fill_qty
                            self.position_side = new_side
                            self.entry_price = fill_price
                            self.entry_fee_usdt = _order_fee
                            self.partial_tp_taken = False
                            self.pyramided = False
                            if getattr(self, "_entry_bar_ts", None) is None:
                                self._entry_bar_ts = getattr(self, "_last_bar_ts", None) or datetime.now(timezone.utc).isoformat()
                        self.sync.update_position(
                            symbol=self.symbol,
                            side=self.position_side,
                            contracts=self.position,
                            entry_price=self.entry_price,
                        )
                        self.sync.record_trade_log(
                            symbol=self.symbol,
                            action="OPEN",
                            side=order_side,
                            price=fill_price,
                            amount=actual_fill_qty,
                            reason=reason,
                            exchange_order_id=str(order_id or ""),
                        )
                    _rem_partial_qty = max(0.0, float(amount) - float(actual_fill_qty))
                    _tif_u = str(_tif or "").strip().upper()
                    if (
                        is_partial_fill
                        and _rem_partial_qty > 1e-9
                        and _ord_state not in ("FILLED", "CLOSED", "CANCELED", "CANCELLED", "EXPIRED", "REJECTED")
                        and _tif_u not in ("IOC", "FOK")
                    ):
                        _now_iso_pf = datetime.now(timezone.utc).isoformat()
                        self.pending_limit_order = {
                            "symbol": self.symbol,
                            "side": order_side,
                            "amount": _rem_partial_qty,
                            "limit_price": _exec_price,
                            "arrival_mid": _arrival_mid,
                            "delta_weight": float(delta_weight) if delta_weight is not None else 0.0,
                            "urgency_bps": float(urgency_bps) if urgency_bps is not None else 0.0,
                            "replaces_count": 0,
                            "cancels_count": 0,
                            "reduce_only": bool(reduce_only),
                            "reason": str(reason or ""),
                            "client_order_id": res.get("client_order_id"),
                            "exchange_order_id": order_id,
                            "state": _ord_state or "PARTIALLY_FILLED",
                            "pre_order_pos": float(self.position or 0.0),
                            "pre_order_side": str(self.position_side or "FLAT"),
                            "pre_order_entry": float(self.entry_price or getattr(self, "_last_known_entry_price", 0.0) or 0.0),
                            "original_created_at": _now_iso_pf,
                            "created_at": _now_iso_pf,
                        }
                    return True
                else:
                    err_reason = res.get("error") or res.get("message") or "未知錯誤"
                    err_low = str(err_reason).lower()
                    if reduce_only and ("-2022" in err_low or "reduceonly order is rejected" in err_low):
                        self.log(
                            f"⚠️ [交易所平倉同步] {self.symbol} 收到 -2022 ReduceOnly 拒絕 ({err_reason})，核對交易所實際持倉..."
                        )
                        try:
                            def _norm_pos_sym(s_val: Any) -> str:
                                s_up = str(s_val or "").strip().upper().split(":")[0]
                                return s_up.replace("/", "").replace("_", "")

                            _self_key = _norm_pos_sym(self.symbol)
                            rem_signed = 0.0
                            _found_pos = False
                            if hasattr(self.exchange_adapter, "get_position"):
                                pos_info = self.exchange_adapter.get_position(self.symbol)
                                if isinstance(pos_info, dict) and pos_info:
                                    _raw_q = float(pos_info.get("contracts") or pos_info.get("amount") or pos_info.get("positionAmt") or 0.0)
                                    _p_side = str(pos_info.get("side") or "").strip().lower()
                                    if _p_side == "short" and _raw_q > 0:
                                        _raw_q = -_raw_q
                                    rem_signed = _raw_q
                                    _found_pos = True
                            if not _found_pos and hasattr(self.exchange_adapter, "fetch_positions"):
                                for _p in (self.exchange_adapter.fetch_positions() or []):
                                    if not isinstance(_p, dict):
                                        continue
                                    if _norm_pos_sym(_p.get("symbol")) == _self_key:
                                        _raw_q = float(_p.get("contracts") or _p.get("amount") or _p.get("positionAmt") or 0.0)
                                        _p_side = str(_p.get("side") or "").strip().lower()
                                        if _p_side == "short" and _raw_q > 0:
                                            _raw_q = -_raw_q
                                        rem_signed += _raw_q
                                        _found_pos = True
                            if not _found_pos and hasattr(self.exchange_adapter, "get_positions"):
                                for _p in (self.exchange_adapter.get_positions() or []):
                                    if not isinstance(_p, dict):
                                        continue
                                    if _norm_pos_sym(_p.get("symbol")) == _self_key:
                                        _raw_q = float(_p.get("contracts") or _p.get("amount") or _p.get("positionAmt") or 0.0)
                                        _p_side = str(_p.get("side") or "").strip().lower()
                                        if _p_side == "short" and _raw_q > 0:
                                            _raw_q = -_raw_q
                                        rem_signed += _raw_q
                                        _found_pos = True
                            rem_qty = abs(rem_signed)
                            _remote_side = "LONG" if rem_signed > 1e-8 else ("SHORT" if rem_signed < -1e-8 else "FLAT")
                            _wrong_direction = (order_side == "BUY" and _remote_side == "LONG") or (order_side == "SELL" and _remote_side == "SHORT")
                            if rem_qty <= 1e-8 or _wrong_direction:
                                _prev_orphan_qty = float(self.position or 0.0)
                                _prev_orphan_side = str(self.position_side or getattr(self, "_last_known_position_side", "FLAT") or "FLAT").upper()
                                _prev_orphan_entry = float(self.entry_price or getattr(self, "_last_known_entry_price", 0.0) or 0.0)
                                if _prev_orphan_qty > 1e-8 and _prev_orphan_side in ("LONG", "SHORT"):
                                    self._reconcile_missing_close_from_exchange(
                                        closed_qty=_prev_orphan_qty,
                                        prev_side=_prev_orphan_side,
                                        prev_entry=_prev_orphan_entry,
                                        fallback_px=float(getattr(self, "last_price", 0.0) or current_price or _prev_orphan_entry),
                                        reason=f"{reason} [ORPHAN_EXCHANGE_FLAT]",
                                    )
                                self._reset_flat_state()
                                self.sync.update_position(symbol=self.symbol, side="FLAT", contracts=0.0, entry_price=0.0)
                                if hasattr(self.sync, "_connect"):
                                    try:
                                        with self.sync._connect() as _sc_ord:
                                            _sc_ord.execute(
                                                "UPDATE idempotent_orders SET state = 'CANCELLED_STALE_FLAT' WHERE symbol = ? AND UPPER(state) = 'ACKNOWLEDGED'",
                                                (self.symbol,),
                                            )
                                    except Exception as _st_ord_exc:
                                        _logger.debug("stale ACKNOWLEDGED order cleanup skipped for %s: %s", self.symbol, _st_ord_exc)
                                self.log(f"✅ [持倉已對齊歸零] {self.symbol} 交易所無可平對向倉位 (remote={_remote_side}:{rem_qty:.4f})，解除 ReduceOnly 重試。")
                                return False
                            if hasattr(self.exchange_adapter, "fetch_open_orders") and hasattr(self.exchange_adapter, "cancel_order"):
                                try:
                                    for _oo in (self.exchange_adapter.fetch_open_orders(self.symbol) or []):
                                        if isinstance(_oo, dict) and (_oo.get("reduceOnly") or (_oo.get("info") or {}).get("reduceOnly")):
                                            _ooid = _oo.get("id") or _oo.get("orderId")
                                            if _ooid:
                                                self.exchange_adapter.cancel_order(_ooid, self.symbol)
                                except Exception as _oo_exc:
                                    _logger.debug("Cancel blocking reduceOnly orders failed: %s", _oo_exc)
                            if rem_qty < float(self.position or 0.0):
                                _shrunk_qty = float(self.position or 0.0) - rem_qty
                                self._reconcile_missing_close_from_exchange(
                                    closed_qty=_shrunk_qty,
                                    prev_side=_remote_side,
                                    prev_entry=float(self.entry_price or getattr(self, "_last_known_entry_price", 0.0) or 0.0),
                                    fallback_px=float(getattr(self, "last_price", 0.0) or current_price or self.entry_price),
                                    reason=f"{reason} [EXCHANGE_QTY_SHRUNK]",
                                )
                                self.position = rem_qty
                                self.position_side = _remote_side
                                self.sync.update_position(symbol=self.symbol, side=self.position_side, contracts=self.position, entry_price=self.entry_price)
                                self.log(f"🔄 [持倉數量對齊] {self.symbol} 縮減待平倉量為交易所實際持倉 {rem_qty:.4f}")
                        except Exception as _reconcile_exc:
                            self.log(f"⚠️ [持倉核對失敗] {_reconcile_exc}")
                    self.log(
                        f"⚠️ [交易所下單未成交或被拒] 原因: {err_reason}。保持原狀，嚴禁污染本地沙盒！"
                    )
                    self.sync.record_order(
                        symbol=self.symbol,
                        side=order_side,
                        order_type=_exec_order_type.upper(),
                        price=_exec_price,
                        amount=amount,
                        status="ORDER_REJECTED",
                        exchange_order_id="NONE",
                        cost=0.0,
                        fee=0.0,
                        reason=f"REJECTED: {err_reason}",
                    )
                    return False
            except Exception as e:
                self.log(f"⚠️ [交易所下單異常] {e}。保持原狀，嚴禁污染本地沙盒！")
                return False

        paper_res = self.execute_paper_order(side, amount, current_price, reason, reduce_only=reduce_only, prefer_maker=prefer_maker)
        return True if paper_res is None else bool(paper_res)

    def _compute_passive_bbo_price(
        self,
        *,
        order_side: str,
        fallback_price: float,
        tick_size: float = 0.0,
    ) -> float:
        """Compute a passive Post-Only (GTX) limit price anchored safely inside BBO so it does not cross the spread."""
        from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR

        px = float(fallback_price)
        tick = float(tick_size or 0.0)
        adapter = getattr(self, "exchange_adapter", None)
        bid = 0.0
        ask = 0.0
        bid_sz = 0.0
        ask_sz = 0.0
        _tkr_bbo = self._get_cycle_or_remote_ticker()
        if _tkr_bbo:
            try:
                bid = float(_tkr_bbo.get("bid") or 0.0)
                ask = float(_tkr_bbo.get("ask") or 0.0)
                bid_sz = float(_tkr_bbo.get("bidVolume") or _tkr_bbo.get("bidSize") or 0.0)
                ask_sz = float(_tkr_bbo.get("askVolume") or _tkr_bbo.get("askSize") or 0.0)
            except Exception:
                bid = 0.0
                ask = 0.0
                bid_sz = 0.0
                ask_sz = 0.0
        dpeg_enabled = os.getenv("CRYPTO_DPEG_PASSIVE_REPRICE_ENABLED", "false").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        step = tick if tick > 0.0 else max(px * 0.0001, 1e-8)
        if bid > 0.0 and ask > 0.0:
            side_u = order_side.upper()
            try:
                from crypto_trading.maker_execution_engine import compute_microprice_passive_price
                _mp_info = compute_microprice_passive_price(
                    side_u,
                    bid,
                    ask,
                    bid_sz if dpeg_enabled else 0.0,
                    ask_sz if dpeg_enabled else 0.0,
                    tick_size=tick,
                )
                px = float(_mp_info.get("price") or px)
            except Exception:
                if side_u == "BUY":
                    max_passive = (ask - step) if (ask - bid) <= (step * 1.5) else min(bid, ask - step)
                    px = max_passive if max_passive > 0.0 else px
                else:
                    min_passive = (bid + step) if (ask - bid) <= (step * 1.5) else max(ask, bid + step)
                    px = min_passive
            if dpeg_enabled:
                if (bid_sz <= 0.0 or ask_sz <= 0.0) and adapter is not None and callable(getattr(adapter, "fetch_order_book", None)):
                    try:
                        ob = adapter.fetch_order_book(self.symbol, limit=5) or {}
                        bids = ob.get("bids") or []
                        asks = ob.get("asks") or []
                        if bids and asks:
                            bid_sz = sum(float(lvl[1]) for lvl in bids[:5] if len(lvl) >= 2 and float(lvl[1]) > 0.0)
                            ask_sz = sum(float(lvl[1]) for lvl in asks[:5] if len(lvl) >= 2 and float(lvl[1]) > 0.0)
                    except Exception as _ob_exc:
                        _logger.debug("D-Peg orderbook depth fetch skipped for %s: %s", self.symbol, _ob_exc)
                try:
                    imb_thr = float(os.getenv("CRYPTO_DPEG_IMBALANCE_THRESHOLD", "0.25") or "0.25")
                except (TypeError, ValueError):
                    imb_thr = 0.25
                imb_thr = max(0.0, min(1.0, imb_thr))
                tot_depth = bid_sz + ask_sz
                has_depth = bid_sz > 0.0 and ask_sz > 0.0 and tot_depth > 0.0
                imbalance = ((bid_sz - ask_sz) / tot_depth) if has_depth else 0.0
                spread_ticks = (ask - bid) / step if step > 0.0 else 0.0
                if side_u == "BUY":
                    adverse_risk = (has_depth and imbalance <= -imb_thr) or (
                        spread_ticks <= 1.5 and ((not has_depth) or imbalance < 0.0)
                    )
                    if adverse_risk:
                        dpeg_px = min(bid, ask - step) - step
                        px = dpeg_px if dpeg_px > 0.0 else px
                    if px >= ask:
                        px = ask - step
                else:
                    adverse_risk = (has_depth and imbalance >= imb_thr) or (
                        spread_ticks <= 1.5 and ((not has_depth) or imbalance > 0.0)
                    )
                    if adverse_risk:
                        dpeg_px = max(ask, bid + step) + step
                        px = dpeg_px
                    if px <= bid:
                        px = bid + step
        if tick > 0.0 and px > 0.0:
            d_px = Decimal(f"{px:.12f}")
            d_tick = Decimal(str(tick))
            rounding = ROUND_FLOOR if order_side.upper() == "BUY" else ROUND_CEILING
            px = float((d_px / d_tick).to_integral_value(rounding=rounding) * d_tick)
        if dpeg_enabled and bid > 0.0 and ask > 0.0 and tick > 0.0:
            d_tick = Decimal(str(tick))
            if order_side.upper() == "BUY" and px >= ask:
                d_cap = Decimal(str(ask)) - d_tick
                px = float((d_cap / d_tick).to_integral_value(rounding=ROUND_FLOOR) * d_tick)
            elif order_side.upper() != "BUY" and px <= bid:
                d_flr = Decimal(str(bid)) + d_tick
                px = float((d_flr / d_tick).to_integral_value(rounding=ROUND_CEILING) * d_tick)
        return float(max(px, tick or 1e-8))

    def _fetch_live_mark_price(self, fallback_price: float) -> float:
        fb = float(fallback_price)
        if getattr(self, "trading_mode", TradingMode.LOCAL_PAPER) == TradingMode.LOCAL_PAPER:
            return fb
        _ov_tkr = getattr(self, "_cycle_ticker_override", None)
        if isinstance(_ov_tkr, dict):
            _ov_ts = float(_ov_tkr.get("_ts_mono") or 0.0)
            _ov_fresh = (_ov_ts <= 0.0) or ((time.monotonic() - _ov_ts) <= 15.0)
            if _ov_fresh:
                _ov_px = _ov_tkr.get("last") or _ov_tkr.get("markPrice") or _ov_tkr.get("close")
                if _ov_px is None:
                    _ob = float(_ov_tkr.get("bid") or 0.0)
                    _oa = float(_ov_tkr.get("ask") or 0.0)
                    if _ob > 0.0 and _oa > 0.0:
                        _ov_px = 0.5 * (_ob + _oa)
                _ov_f = float(_ov_px or 0.0)
                if math.isfinite(_ov_f) and _ov_f > 0.0 and (fb <= 0.0 or (0.5 * fb <= _ov_f <= 2.0 * fb)):
                    return _ov_f
        adapter = getattr(self, "exchange_adapter", None)
        if adapter is None or not callable(getattr(adapter, "fetch_ticker", None)):
            return fb
        try:
            tkr = adapter.fetch_ticker(self.symbol) or {}
            if not isinstance(tkr, dict):
                return fb
            raw_px = tkr.get("last") or tkr.get("markPrice") or tkr.get("close")
            if raw_px is None:
                _b = float(tkr.get("bid") or 0.0)
                _a = float(tkr.get("ask") or 0.0)
                if _b > 0.0 and _a > 0.0:
                    raw_px = 0.5 * (_b + _a)
            live_px = float(raw_px or 0.0)
            if math.isfinite(live_px) and live_px > 0.0:
                if fb <= 0.0 or (0.5 * fb <= live_px <= 2.0 * fb):
                    return live_px
        except Exception as _lmp_exc:
            _logger.debug("Live mark price fetch skipped for %s: %s", self.symbol, _lmp_exc)
        return fb

    def _get_cycle_or_remote_ticker(self, *, max_age_sec: float = 15.0) -> dict[str, Any]:
        _ov_t = getattr(self, "_cycle_ticker_override", None)
        if isinstance(_ov_t, dict) and _ov_t:
            _ts_m = _ov_t.get("_ts_mono")
            if _ts_m is None or (time.monotonic() - float(_ts_m)) <= float(max_age_sec):
                return _ov_t
        _ad = getattr(self, "exchange_adapter", None)
        if _ad is not None and callable(getattr(_ad, "fetch_ticker", None)):
            try:
                _res = _ad.fetch_ticker(self.symbol)
                return dict(_res) if isinstance(_res, dict) else {}
            except Exception as _tk_exc:
                _logger.debug("ticker fetch skipped for %s: %s", self.symbol, _tk_exc)
        return {}

    def _apply_protected_stop_loss(
        self,
        ep: float,
        emg_stop_pct: float,
        px: float,
        atr_pct: float,
    ) -> float:
        if ep <= 0.0 or self.position_side not in ("LONG", "SHORT"):
            return float(getattr(self, "active_stop_loss", 0.0) or 0.0)
        _base_sl = (ep * (1.0 - emg_stop_pct)) if self.position_side == "LONG" else (ep * (1.0 + emg_stop_pct))
        _fav_pct = ((px - ep) / ep) if self.position_side == "LONG" else ((ep - px) / ep)
        _peak_k = (self.symbol, self.position_side)
        _same_pos = getattr(self, "_be_lock_key", None) == _peak_k
        if not _same_pos:
            self._be_lock_key = _peak_k
            self._be_peak_fav = 0.0
            self._be_floor_locked = 0.0
        self._be_peak_fav = max(float(getattr(self, "_be_peak_fav", 0.0) or 0.0), float(_fav_pct))
        _eff_sl = _base_sl
        if self._be_peak_fav >= (3.0 * atr_pct):
            _be_floor = (ep * (1.0 + 0.3 * atr_pct)) if self.position_side == "LONG" else (ep * (1.0 - 0.3 * atr_pct))
            _eff_sl = max(_base_sl, _be_floor) if self.position_side == "LONG" else min(_base_sl, _be_floor)
            _prev_locked = float(getattr(self, "_be_floor_locked", 0.0) or 0.0)
            if _prev_locked > 0.0:
                _eff_sl = max(_eff_sl, _prev_locked) if self.position_side == "LONG" else min(_eff_sl, _prev_locked)
            _prot_ok = (_eff_sl < px) if self.position_side == "LONG" else (_eff_sl > px)
            if _prot_ok:
                self._be_floor_locked = _eff_sl
            elif _prev_locked > 0.0 and ((_prev_locked < px) if self.position_side == "LONG" else (_prev_locked > px)):
                _eff_sl = _prev_locked
            else:
                _eff_sl = _base_sl
        elif _same_pos:
            _prev_locked = float(getattr(self, "_be_floor_locked", 0.0) or 0.0)
            if _prev_locked > 0.0:
                _cand_sl = max(_eff_sl, _prev_locked) if self.position_side == "LONG" else min(_eff_sl, _prev_locked)
                if (_cand_sl < px) if self.position_side == "LONG" else (_cand_sl > px):
                    _eff_sl = _cand_sl
        self.active_stop_loss = _eff_sl
        return _eff_sl

    def _apply_remote_pending_order_status(
        self,
        pend: dict[str, Any],
        remote: dict[str, Any] | None,
        *,
        cid: Any,
        ex_oid: Any,
    ) -> tuple[bool, bool]:
        """Apply terminal remote status (filled/canceled/expired/rejected) to pending_limit_order.

        Returns (handled_terminal, should_skip_bar).
        """
        from crypto_trading.order_manager import OrderState

        status_tok = str((remote or {}).get("status") or "").strip().lower()
        if status_tok in ("closed", "filled"):
            if cid:
                self.order_manager.update_order_state(str(cid), OrderState.FILLED, exchange_order_id=ex_oid)
            fill_px = float(
                (remote or {}).get("average")
                or (remote or {}).get("avgPrice")
                or (remote or {}).get("price")
                or pend.get("limit_price")
                or pend.get("price")
                or 0.0
            )
            fill_qty = float((remote or {}).get("filled") or (remote or {}).get("amount") or pend.get("amount") or 0.0)
            fill_side = str(pend.get("side") or (remote or {}).get("side") or "").upper()
            _is_red = bool(pend.get("reduce_only")) or (
                (self.position_side == "LONG" and fill_side == "SELL")
                or (self.position_side == "SHORT" and fill_side == "BUY")
            )
            _resolved_oid = str(ex_oid or (remote or {}).get("id") or (remote or {}).get("orderId") or cid or "")
            if _is_red and (self.position_side in ("LONG", "SHORT") or float(pend.get("pre_order_pos") or 0.0) > 0.0) and fill_qty > 0.0 and fill_px > 0.0:
                _close_already_booked = self._is_close_trade_logged(_resolved_oid)
                if _close_already_booked:
                    self.pending_limit_order = None
                    return True, False
                _prev_pos = float(self.position)
                _prev_entry = (
                    float(self.entry_price)
                    if float(self.entry_price or 0.0) > 0.0
                    else (
                        float(pend.get("pre_order_entry") or 0.0)
                        if float(pend.get("pre_order_entry") or 0.0) > 0.0
                        else float(getattr(self, "_last_known_entry_price", 0.0) or 0.0)
                    )
                )
                _prev_side = str(self.position_side) if self.position_side in ("LONG", "SHORT") else str(pend.get("pre_order_side") or getattr(self, "_last_known_position_side", "FLAT") or "FLAT").upper()
                _has_pre_pos = "pre_order_pos" in pend and str(pend.get("pre_order_side") or "") == _prev_side
                if _has_pre_pos:
                    _pre_pos_val = max(0.0, float(pend.get("pre_order_pos") or 0.0))
                    close_amt = min(_pre_pos_val, fill_qty) if _pre_pos_val > 0.0 else fill_qty
                    _target_rem = max(0.0, _pre_pos_val - close_amt)
                    _next_pos = min(_prev_pos, _target_rem) if _prev_pos < _pre_pos_val else _target_rem
                    _fee_denom = max(_pre_pos_val, float(close_amt), 1e-12)
                else:
                    close_amt = min(_prev_pos, fill_qty) if _prev_pos > 0.0 else fill_qty
                    _next_pos = max(0.0, _prev_pos - close_amt)
                    _fee_denom = max(_prev_pos, float(close_amt), 1e-12)
                _close_ratio = min(1.0, float(close_amt) / _fee_denom)
                _closed_entry_fee = float(getattr(self, "entry_fee_usdt", 0.0)) * _close_ratio
                _is_mk_r, _fee_r, _ = self._resolve_real_fill_fee_and_maker(
                    order_payload=remote,
                    notional=fill_px * close_amt,
                    order_type="limit",
                    post_only=True,
                    symbol=self.symbol,
                    order_id=_resolved_oid,
                )
                if _is_mk_r:
                    self._maker_fills_count += 1
                else:
                    self._taker_fills_count += 1
                self._record_exec_quality_fill(
                    is_maker=bool(_is_mk_r),
                    side=fill_side,
                    fill_price=fill_px,
                    arrival_mid=float(pend.get("arrival_mid") or 0.0),
                )
                self._filled_notional_usdt += float(fill_px * close_amt)
                self._filled_fee_usdt += float(_fee_r)
                _gross, _prev_entry = self._resolve_close_gross_pnl(
                    side=_prev_side,
                    entry_price=_prev_entry,
                    fill_price=fill_px,
                    qty=close_amt,
                    order_payload=remote,
                    order_id=_resolved_oid,
                )
                _net_pnl = _gross - _fee_r - _closed_entry_fee
                _pnl_pct = (
                    ((fill_px - _prev_entry) / _prev_entry * 100.0)
                    if (_prev_entry > 0.0 and _prev_side == "LONG")
                    else (((_prev_entry - fill_px) / _prev_entry * 100.0) if _prev_entry > 0.0 else 0.0)
                )
                self.balance_usdt += _gross - _fee_r
                self.position = _next_pos
                self.entry_fee_usdt = max(0.0, float(getattr(self, "entry_fee_usdt", 0.0)) - _closed_entry_fee)
                if hasattr(self, "risk_manager") and hasattr(self.risk_manager, "record_realized_pnl"):
                    self.risk_manager.record_realized_pnl(_net_pnl)
                _rsn = str(pend.get("reason") or "Resting Maker Limit Exit")
                if "分批止盈" in _rsn:
                    self.partial_tp_taken = True
                    self.active_take_profit = 0.0
                    if _prev_entry > 0.0:
                        _p425_br_tag = "P425_BOT_RUNNER_NONE_SL_GUARD"
                        _ = _p425_br_tag
                        _cur_sl_val = float(getattr(self, "active_stop_loss", 0.0) or 0.0)
                        self.active_stop_loss = (
                            max(_cur_sl_val, _prev_entry * 1.0016)
                            if _prev_side == "LONG"
                            else (min(_cur_sl_val, _prev_entry * 0.9984) if _cur_sl_val > 0 else _prev_entry * 0.9984)
                        )
                if self.position <= 1e-12:
                    _closed_s = _prev_side
                    self._reset_flat_state()
                    self._record_close_state(_closed_s)
                if hasattr(self, "sync"):
                    if hasattr(self.sync, "record_order"):
                        self.sync.record_order(
                            symbol=self.symbol,
                            side=fill_side,
                            order_type="LIMIT",
                            price=fill_px,
                            amount=close_amt,
                            status="FILLED",
                            exchange_order_id=_resolved_oid or None,
                            cost=fill_px * close_amt,
                            fee=_fee_r,
                            reason=_rsn,
                        )
                    if hasattr(self.sync, "record_trade_log"):
                        self.sync.record_trade_log(
                            symbol=self.symbol,
                            action="CLOSE",
                            side=fill_side,
                            price=fill_px,
                            amount=close_amt,
                            pnl=_net_pnl,
                            pnl_pct=_pnl_pct,
                            reason=_rsn,
                            exchange_order_id=_resolved_oid or None,
                        )
                    self.sync.update_position(symbol=self.symbol, side=self.position_side, contracts=self.position, entry_price=self.entry_price)
            elif not pend.get("reduce_only") and fill_qty > 0.0 and fill_px > 0.0 and fill_side in ("BUY", "SELL"):
                _already_booked = False
                if _resolved_oid and hasattr(self, "sync") and hasattr(self.sync, "has_order"):
                    try:
                        _already_booked = self.sync.has_order(_resolved_oid) is True
                    except Exception as _hb_exc:
                        _logger.debug("has_order check skipped for %s: %s", _resolved_oid, _hb_exc)
                _is_mk_o, _fee_o, _ = self._resolve_real_fill_fee_and_maker(
                    order_payload=remote,
                    notional=fill_px * fill_qty,
                    order_type="limit",
                    post_only=True,
                    symbol=self.symbol,
                    order_id=_resolved_oid,
                )
                _expected_side = "LONG" if fill_side == "BUY" else "SHORT"
                _was_flat = self.position_side == "FLAT"
                if _was_flat:
                    if not _already_booked:
                        self.balance_usdt -= _fee_o
                        self.position = fill_qty
                        self.entry_price = fill_px
                        self.entry_fee_usdt = _fee_o
                        self.position_side = _expected_side
                        self._bars_held = 0
                        if getattr(self, "_entry_bar_ts", None) is None:
                            self._entry_bar_ts = getattr(self, "_last_bar_ts", None) or pend.get("created_at") or datetime.now(timezone.utc).isoformat()
                        self._peak_favorable_px = fill_px
                        _exec_mode_u = str(getattr(self, "strategy_execution_mode", "") or "").upper()
                        if _exec_mode_u != "CONTINUOUS_REBALANCE_MAKER":
                            _raw_sl_pct = float(getattr(getattr(self, "strategy", None), "max_stop_loss_pct", 0.015) or getattr(self, "max_stop_loss_pct", 0.015) or 0.015)
                            _eff_sl_pct = min(_raw_sl_pct, 0.015) if _raw_sl_pct > 0.0 else 0.015
                            _cur_entry_sl = float(getattr(self, "active_stop_loss", 0.0) or 0.0)
                            if self.position_side == "LONG":
                                _floor_sl = fill_px * (1.0 - _eff_sl_pct)
                                self.active_stop_loss = max(_cur_entry_sl, _floor_sl) if _cur_entry_sl > 0.0 else _floor_sl
                            else:
                                _floor_sl = fill_px * (1.0 + _eff_sl_pct)
                                self.active_stop_loss = min(_cur_entry_sl, _floor_sl) if _cur_entry_sl > 0.0 else _floor_sl
                elif self.position_side == _expected_side:
                    _prev_q = max(0.0, float(self.position or 0.0))
                    _prev_e = max(0.0, float(self.entry_price or 0.0))
                    if "pre_order_pos" in pend:
                        _base_q = max(0.0, float(pend.get("pre_order_pos") or 0.0)) if str(pend.get("pre_order_side") or "") == _expected_side else 0.0
                    else:
                        _base_q = _prev_q
                    _new_q = _base_q + fill_qty
                    if _new_q > 0.0 and (not _already_booked):
                        self.entry_price = ((_base_q * _prev_e) + (fill_qty * fill_px)) / _new_q if (_base_q > 0.0 and _prev_e > 0.0) else fill_px
                        self.position = _new_q
                        self.balance_usdt -= _fee_o
                        self.entry_fee_usdt = float(getattr(self, "entry_fee_usdt", 0.0) or 0.0) + _fee_o
                    elif float(getattr(self, "entry_fee_usdt", 0.0) or 0.0) <= 0.0:
                        self.entry_fee_usdt = _fee_o
                _rsn_o = str(pend.get("reason") or "Resting Maker Limit Entry")
                if (not _already_booked) and hasattr(self, "sync") and (_was_flat or self.position_side == _expected_side):
                    if _is_mk_o:
                        self._maker_fills_count += 1
                    else:
                        self._taker_fills_count += 1
                    self._record_exec_quality_fill(
                        is_maker=bool(_is_mk_o),
                        side=fill_side,
                        fill_price=fill_px,
                        arrival_mid=float(pend.get("arrival_mid") or 0.0),
                    )
                    self._filled_notional_usdt += float(fill_px * fill_qty)
                    self._filled_fee_usdt += float(_fee_o)
                    if hasattr(self.sync, "record_order"):
                        self.sync.record_order(
                            symbol=self.symbol,
                            side=fill_side,
                            order_type="LIMIT",
                            price=fill_px,
                            amount=fill_qty,
                            status="FILLED",
                            exchange_order_id=_resolved_oid or None,
                            cost=fill_px * fill_qty,
                            fee=_fee_o,
                            reason=_rsn_o,
                        )
                    if hasattr(self.sync, "record_trade_log"):
                        self.sync.record_trade_log(
                            symbol=self.symbol,
                            action="OPEN",
                            side=fill_side,
                            price=fill_px,
                            amount=fill_qty,
                            reason=_rsn_o,
                            exchange_order_id=_resolved_oid or None,
                        )
                    self.sync.update_position(symbol=self.symbol, side=self.position_side, contracts=self.position, entry_price=self.entry_price)
            self.pending_limit_order = None
            return True, False
        if status_tok in ("canceled", "cancelled", "expired", "rejected", "failed"):
            new_st = OrderState.REJECTED if status_tok in ("rejected", "failed") else OrderState.CANCELLED
            _pf_qty = float((remote or {}).get("filled") or 0.0)
            _pf_px = float(
                (remote or {}).get("average")
                or (remote or {}).get("avgPrice")
                or (remote or {}).get("price")
                or pend.get("limit_price")
                or pend.get("price")
                or 0.0
            )
            _pf_side = str(pend.get("side") or (remote or {}).get("side") or "").upper()
            _pf_oid = str(ex_oid or (remote or {}).get("id") or (remote or {}).get("orderId") or cid or "")
            _pf_booked = False
            if _pf_qty > 0.0 and _pf_px > 0.0 and _pf_side in ("BUY", "SELL"):
                _pf_is_red = bool(pend.get("reduce_only")) or (
                    (self.position_side == "LONG" and _pf_side == "SELL")
                    or (self.position_side == "SHORT" and _pf_side == "BUY")
                )
                _pf_already = self._is_close_trade_logged(_pf_oid) if _pf_is_red else (
                    bool(_pf_oid and hasattr(self, "sync") and hasattr(self.sync, "has_order") and self.sync.has_order(_pf_oid) is True)
                )
                _pf_rsn = str(pend.get("reason") or f"Partial Maker Fill ({status_tok})")
                if not _pf_already:
                    if _pf_is_red and (self.position_side in ("LONG", "SHORT") or float(pend.get("pre_order_pos") or 0.0) > 0.0):
                        _prev_pos = float(self.position)
                        _pre_ord_p = pend.get("pre_order_pos")
                        _already_reconciled_red = (
                            _pre_ord_p is not None
                            and _prev_pos <= max(0.0, float(_pre_ord_p) - float(_pf_qty)) + 1e-9
                        )
                        _prev_entry = (
                            float(self.entry_price)
                            if float(self.entry_price or 0.0) > 0.0
                            else (
                                float(pend.get("pre_order_entry") or 0.0)
                                if float(pend.get("pre_order_entry") or 0.0) > 0.0
                                else float(getattr(self, "_last_known_entry_price", 0.0) or 0.0)
                            )
                        )
                        _prev_side = str(self.position_side) if self.position_side in ("LONG", "SHORT") else str(pend.get("pre_order_side") or getattr(self, "_last_known_position_side", "FLAT") or "FLAT").upper()
                        _close_amt = _pf_qty if _already_reconciled_red else (min(_prev_pos, _pf_qty) if _prev_pos > 0.0 else _pf_qty)
                        if _close_amt > 0.0:
                            _close_ratio = min(1.0, float(_close_amt) / max(_prev_pos, float(_close_amt), 1e-12))
                            _closed_entry_fee = float(getattr(self, "entry_fee_usdt", 0.0)) * _close_ratio
                            _is_mk_pfr, _fee_r, _ = self._resolve_real_fill_fee_and_maker(
                                order_payload=remote,
                                notional=_pf_px * _close_amt,
                                order_type="limit",
                                post_only=True,
                                symbol=self.symbol,
                                order_id=_pf_oid,
                            )
                            if _is_mk_pfr:
                                self._maker_fills_count += 1
                            else:
                                self._taker_fills_count += 1
                            self._record_exec_quality_fill(
                                is_maker=bool(_is_mk_pfr),
                                side=_pf_side,
                                fill_price=_pf_px,
                                arrival_mid=float(pend.get("arrival_mid") or 0.0),
                            )
                            self._filled_notional_usdt += float(_pf_px * _close_amt)
                            self._filled_fee_usdt += float(_fee_r)
                            _gross, _prev_entry = self._resolve_close_gross_pnl(
                                side=_prev_side,
                                entry_price=_prev_entry,
                                fill_price=_pf_px,
                                qty=_close_amt,
                                order_payload=remote,
                                order_id=_pf_oid,
                            )
                            _net_pnl = _gross - _fee_r - _closed_entry_fee
                            _pnl_pct = (
                                ((_pf_px - _prev_entry) / _prev_entry * 100.0)
                                if (_prev_entry > 0.0 and _prev_side == "LONG")
                                else (((_prev_entry - _pf_px) / _prev_entry * 100.0) if _prev_entry > 0.0 else 0.0)
                            )
                            self.balance_usdt += _gross - _fee_r
                            if not _already_reconciled_red:
                                self.position = max(0.0, _prev_pos - _close_amt)
                            self.entry_fee_usdt = max(0.0, float(getattr(self, "entry_fee_usdt", 0.0)) - _closed_entry_fee)
                            if hasattr(self, "risk_manager") and hasattr(self.risk_manager, "record_realized_pnl"):
                                self.risk_manager.record_realized_pnl(_net_pnl)
                            if "分批止盈" in _pf_rsn:
                                self.partial_tp_taken = True
                                self.active_take_profit = 0.0
                            if self.position <= 1e-12:
                                _closed_s = _prev_side
                                self._reset_flat_state()
                                self._record_close_state(_closed_s)
                            if hasattr(self, "sync"):
                                if hasattr(self.sync, "record_order"):
                                    self.sync.record_order(
                                        symbol=self.symbol,
                                        side=_pf_side,
                                        order_type="LIMIT",
                                        price=_pf_px,
                                        amount=_close_amt,
                                        status="PARTIALLY_FILLED",
                                        exchange_order_id=_pf_oid or None,
                                        cost=_pf_px * _close_amt,
                                        fee=_fee_r,
                                        reason=_pf_rsn,
                                    )
                                if hasattr(self.sync, "record_trade_log"):
                                    self.sync.record_trade_log(
                                        symbol=self.symbol,
                                        action="CLOSE",
                                        side=_pf_side,
                                        price=_pf_px,
                                        amount=_close_amt,
                                        pnl=_net_pnl,
                                        pnl_pct=_pnl_pct,
                                        reason=_pf_rsn,
                                        exchange_order_id=_pf_oid or None,
                                    )
                                self.sync.update_position(symbol=self.symbol, side=self.position_side, contracts=self.position, entry_price=self.entry_price)
                            _pf_booked = True
                    elif not pend.get("reduce_only"):
                        _is_mk_pfo, _fee_o, _ = self._resolve_real_fill_fee_and_maker(
                            order_payload=remote,
                            notional=_pf_px * _pf_qty,
                            order_type="limit",
                            post_only=True,
                            symbol=self.symbol,
                            order_id=_pf_oid,
                        )
                        _expected_side = "LONG" if _pf_side == "BUY" else "SHORT"
                        _was_flat = self.position_side == "FLAT"
                        if _was_flat:
                            self.balance_usdt -= _fee_o
                            self.position = _pf_qty
                            self.entry_price = _pf_px
                            self.entry_fee_usdt = _fee_o
                            self.position_side = _expected_side
                            self._bars_held = 0
                            if getattr(self, "_entry_bar_ts", None) is None:
                                self._entry_bar_ts = getattr(self, "_last_bar_ts", None) or pend.get("created_at") or datetime.now(timezone.utc).isoformat()
                            self._peak_favorable_px = _pf_px
                            _exec_mode_u = str(getattr(self, "strategy_execution_mode", "") or "").upper()
                            if _exec_mode_u != "CONTINUOUS_REBALANCE_MAKER":
                                _raw_sl_pct = float(getattr(getattr(self, "strategy", None), "max_stop_loss_pct", 0.015) or getattr(self, "max_stop_loss_pct", 0.015) or 0.015)
                                _eff_sl_pct = min(_raw_sl_pct, 0.015) if _raw_sl_pct > 0.0 else 0.015
                                _cur_entry_sl = float(getattr(self, "active_stop_loss", 0.0) or 0.0)
                                if self.position_side == "LONG":
                                    _floor_sl = _pf_px * (1.0 - _eff_sl_pct)
                                    self.active_stop_loss = max(_cur_entry_sl, _floor_sl) if _cur_entry_sl > 0.0 else _floor_sl
                                else:
                                    _floor_sl = _pf_px * (1.0 + _eff_sl_pct)
                                    self.active_stop_loss = min(_cur_entry_sl, _floor_sl) if _cur_entry_sl > 0.0 else _floor_sl
                        elif self.position_side == _expected_side:
                            _prev_q = max(0.0, float(self.position or 0.0))
                            _pre_ord_q = pend.get("pre_order_pos")
                            _pre_ord_s = str(pend.get("pre_order_side") or "")
                            _already_reconciled_add = (
                                _pre_ord_q is not None
                                and _pre_ord_s == _expected_side
                                and _prev_q >= float(_pre_ord_q) + float(_pf_qty) - 1e-9
                            )
                            if not _already_reconciled_add:
                                _prev_e = max(0.0, float(self.entry_price or 0.0))
                                _new_q = _prev_q + _pf_qty
                                if _new_q > 0.0:
                                    self.entry_price = ((_prev_q * _prev_e) + (_pf_qty * _pf_px)) / _new_q if _prev_e > 0.0 else _pf_px
                                    self.position = _new_q
                                    self.balance_usdt -= _fee_o
                                    self.entry_fee_usdt = float(getattr(self, "entry_fee_usdt", 0.0) or 0.0) + _fee_o
                        if hasattr(self, "sync") and (_was_flat or self.position_side == _expected_side):
                            if _is_mk_pfo:
                                self._maker_fills_count += 1
                            else:
                                self._taker_fills_count += 1
                            self._record_exec_quality_fill(
                                is_maker=bool(_is_mk_pfo),
                                side=_pf_side,
                                fill_price=_pf_px,
                                arrival_mid=float(pend.get("arrival_mid") or 0.0),
                            )
                            self._filled_notional_usdt += float(_pf_px * _pf_qty)
                            self._filled_fee_usdt += float(_fee_o)
                            if hasattr(self.sync, "record_order"):
                                self.sync.record_order(
                                    symbol=self.symbol,
                                    side=_pf_side,
                                    order_type="LIMIT",
                                    price=_pf_px,
                                    amount=_pf_qty,
                                    status="PARTIALLY_FILLED",
                                    exchange_order_id=_pf_oid or None,
                                    cost=_pf_px * _pf_qty,
                                    fee=_fee_o,
                                    reason=_pf_rsn,
                                )
                            if hasattr(self.sync, "record_trade_log"):
                                self.sync.record_trade_log(
                                    symbol=self.symbol,
                                    action="OPEN",
                                    side=_pf_side,
                                    price=_pf_px,
                                    amount=_pf_qty,
                                    reason=_pf_rsn,
                                    exchange_order_id=_pf_oid or None,
                                )
                            self.sync.update_position(symbol=self.symbol, side=self.position_side, contracts=self.position, entry_price=self.entry_price)
                            _pf_booked = True
            if cid:
                self.order_manager.update_order_state(str(cid), new_st, exchange_order_id=ex_oid)
            if (not _pf_booked) and _pf_qty <= 0.0 and "分批止盈" in str(pend.get("reason") or ""):
                self.partial_tp_taken = False
            self.pending_limit_order = None
            if abs(float(getattr(self, "position", 0.0) or 0.0)) < 1e-8 and isinstance(getattr(self, "_last_rebalance_state", None), dict):
                self._last_rebalance_state["pending_limit_order_id"] = ""
            self.log(f"🔄 [限價單已結束] {self.symbol} status={status_tok} filled={_pf_qty:.6f} booked={_pf_booked} order_id={ex_oid or cid}")
            return True, False
        return False, True

    def _reconcile_pending_limit_order(self) -> bool:
        """Reconcile or cancel any pending ACKNOWLEDGED limit order before placing new orders."""
        pend = getattr(self, "pending_limit_order", None)
        if not isinstance(pend, dict) or not pend:
            return False
        cid = pend.get("client_order_id")
        ex_oid = pend.get("exchange_order_id")
        adapter = getattr(self, "exchange_adapter", None)
        from crypto_trading.order_manager import OrderState
        if adapter is not None:
            if hasattr(adapter, "fetch_order") and (ex_oid or cid):
                try:
                    remote = adapter.fetch_order(ex_oid or cid, self.symbol)
                    handled, skip_bar = self._apply_remote_pending_order_status(pend, remote, cid=cid, ex_oid=ex_oid)
                    if handled:
                        return skip_bar
                except Exception as exc:
                    self.log(f"⚠️ [待成交委託查詢異常] {self.symbol}: {exc}")
            _created_raw = str(pend.get("original_created_at") or pend.get("created_at") or "").strip()
            _ttl_min = float(pend.get("limit_timeout_minutes") or getattr(self.strategy, "limit_timeout_minutes", 15.0) or 15.0)
            if _created_raw and _ttl_min > 0.0:
                try:
                    _cts_norm = _created_raw[:-1] + "+00:00" if _created_raw.endswith("Z") else _created_raw
                    _c_dt = datetime.fromisoformat(_cts_norm)
                    if _c_dt.tzinfo is None:
                        _c_dt = _c_dt.replace(tzinfo=timezone.utc)
                    _elapsed_s = (datetime.now(timezone.utc) - _c_dt.astimezone(timezone.utc)).total_seconds()
                    if _elapsed_s < (_ttl_min * 60.0):
                        _sl_preempt = False
                        _sl_px = float(getattr(self, "active_stop_loss", 0.0) or 0.0)
                        _pos_sz = float(getattr(self, "position", 0.0) or 0.0)
                        _pos_sd = str(getattr(self, "position_side", "FLAT") or "FLAT").upper()
                        if _pos_sz > 0.0 and _pos_sd in ("LONG", "SHORT") and _sl_px > 0.0:
                            try:
                                _tk = self._get_cycle_or_remote_ticker()
                                _live_px = 0.0
                                if isinstance(_tk, dict):
                                    for _k in ("last", "markPrice", "close", "price"):
                                        _v = _tk.get(_k)
                                        if _v is not None and float(_v) > 0.0:
                                            _live_px = float(_v)
                                            break
                                elif isinstance(_tk, (int, float)) and float(_tk) > 0.0:
                                    _live_px = float(_tk)
                                if _live_px > 0.0 and (
                                    (_pos_sd == "LONG" and _live_px <= _sl_px)
                                    or (_pos_sd == "SHORT" and _live_px >= _sl_px)
                                ):
                                    _sl_preempt = True
                                    self.log(
                                        f"🚨 [停損優先撤單] {self.symbol} 現價 {_live_px:.6g} 已觸及停損 {_sl_px:.6g}，提前撤銷待成交掛單以執行硬停損"
                                    )
                            except Exception as _tk_exc:
                                _logger.debug("pending order SL preempt ticker check skipped: %s", _tk_exc)
                        if not _sl_preempt:
                            _rep_cnt = int(pend.get("replaces_count") or 0)
                            if _elapsed_s >= 30.0 and hasattr(adapter, "cancel_order"):
                                try:
                                    from crypto_trading.maker_execution_engine import (
                                        MakerExecutionConfig,
                                        MakerFirstExecutionStateMachine,
                                        MakerOrderState,
                                        compute_ex_ante_urgency_bps,
                                        is_urgency_ioc_enabled,
                                    )
                                    _tkr_r = self._get_cycle_or_remote_ticker()
                                    _rb = float(_tkr_r.get("bid") or 0.0)
                                    _ra = float(_tkr_r.get("ask") or 0.0)
                                    if _rb > 0.0 and _ra > 0.0:
                                        _ioc_on = is_urgency_ioc_enabled(live_order_entry_approved=False)
                                        _sm_r = getattr(self, "_maker_exec_sm", None) or MakerFirstExecutionStateMachine(MakerExecutionConfig(enable_urgency_ioc=_ioc_on))
                                        self._maker_exec_sm = _sm_r
                                        _mos = MakerOrderState.from_dict(pend)
                                        _dw_est = abs(float(pend.get("delta_weight") or 0.0))
                                        if _dw_est <= 1e-8:
                                            _pend_qty = abs(float(pend.get("amount") or _mos.remaining_qty or 0.0))
                                            _pend_px = max(float(pend.get("limit_price") or pend.get("price") or 0.0), 0.5 * (_rb + _ra))
                                            _eq_est = max(float(self.get_equity(_pend_px) or self.balance_usdt or 1.0), 1.0)
                                            if _pend_qty > 0.0 and _pend_px > 0.0:
                                                _dw_est = (_pend_qty * _pend_px) / _eq_est
                                        _sig_est = max(
                                            abs(float(getattr(self, "_last_raw_strategy_weight", 0.0) or 0.0)),
                                            abs(float(getattr(self, "_netted_target_weight_override", 0.0) or 0.0)),
                                            _dw_est * 0.5,
                                        )
                                        _sp_bps_r = ((_ra - _rb) / (0.5 * (_ra + _rb)) * 10000.0) if (_ra + _rb) > 0.0 else 0.0
                                        _bsz_r = float(_tkr_r.get("bidVolume") or _tkr_r.get("bidSize") or 0.0)
                                        _asz_r = float(_tkr_r.get("askVolume") or _tkr_r.get("askSize") or 0.0)
                                        _imb_r = ((_bsz_r - _asz_r) / (_bsz_r + _asz_r)) if (_bsz_r + _asz_r) > 0.0 else 0.0
                                        _eff_urg = abs(float(pend.get("urgency_bps") or 0.0))
                                        if _eff_urg <= 0.0 and _ioc_on and (_dw_est > 0.0 or _sig_est > 0.0):
                                            _eff_urg = compute_ex_ante_urgency_bps(
                                                _dw_est,
                                                _sig_est,
                                                _sp_bps_r,
                                                _imb_r if str(pend.get("side") or "").upper() == "BUY" else -_imb_r,
                                            )
                                        if isinstance(getattr(self, "_exec_quality_stats", None), dict):
                                            self._exec_quality_stats["last_urgency_bps"] = round(float(_eff_urg), 4)
                                            self._exec_quality_stats["max_urgency_bps"] = round(max(float(self._exec_quality_stats.get("max_urgency_bps", 0.0) or 0.0), float(_eff_urg)), 4)
                                        _rep_dec = _sm_r.evaluate_reprice(
                                            _mos,
                                            _rb,
                                            _ra,
                                            _bsz_r,
                                            _asz_r,
                                            tick_size=float(getattr(getattr(self, "instrument_spec", None), "price_tick", 0.0) or 0.0),
                                            elapsed_sec=_elapsed_s,
                                            urgency_bps=_eff_urg if _ioc_on else 0.0,
                                        )
                                        _mrp_msg = (
                                            f"[MAKER_REPRICE] sym={self.symbol} action={str(_rep_dec.get('action') or 'HOLD')} "
                                            f"urgency_bps={float(_eff_urg):.4f} adv_bps={float(_rep_dec.get('adverse_move_bps') or 0.0):.4f} "
                                            f"sp_bps={float(_sp_bps_r):.4f} replaces={_rep_cnt} elapsed={float(_elapsed_s):.1f}"
                                        )
                                        _logger.info("%s", _mrp_msg)
                                        logging.getLogger("HeadlessCryptoBot").info("%s", _mrp_msg)
                                        if _rep_dec.get("action") == "EXPIRE_CANCEL":
                                            try:
                                                adapter.cancel_order(ex_oid or cid, self.symbol)
                                            except Exception as _exp_c_exc:
                                                _logger.debug("EXPIRE_CANCEL cancel failed for %s: %s", self.symbol, _exp_c_exc)
                                            if isinstance(getattr(self, "_exec_quality_stats", None), dict):
                                                self._exec_quality_stats["cancels"] = int(self._exec_quality_stats.get("cancels", 0)) + 1
                                            self.pending_limit_order = None
                                            return False
                                        if _rep_dec.get("action") == "CROSS_IOC":
                                            _orig_amt = float(pend.get("amount") or _mos.remaining_qty or 0.0)
                                            _filled_pre = 0.0
                                            _fo_obj: dict[str, Any] = {}
                                            if callable(getattr(adapter, "fetch_order", None)):
                                                try:
                                                    _fo = adapter.fetch_order(ex_oid or cid, self.symbol) or {}
                                                    if isinstance(_fo, dict):
                                                        _fo_obj = _fo
                                                        _filled_pre = max(0.0, float(_fo.get("filled") or 0.0))
                                                except Exception as _fo_exc:
                                                    _logger.debug("CROSS_IOC pre-cancel fetch_order skipped for %s: %s", self.symbol, _fo_exc)
                                            _ioc_qty = max(0.0, _orig_amt - _filled_pre)
                                            _spec_obj = getattr(self, "instrument_spec", None)
                                            _spec_min_q = getattr(_spec_obj, "min_quantity", None)
                                            if _spec_min_q is None:
                                                _spec_min_q = getattr(_spec_obj, "min_qty", 0.0)
                                            _min_ioc_q = float(_spec_min_q or 0.0)
                                            _ioc_side = str(pend.get("side") or "").upper()
                                            _ioc_px = float(_rep_dec.get("ioc_price") or (_ra if _ioc_side == "BUY" else _rb))
                                            if _filled_pre > 0.0 and _ioc_qty <= max(1e-12, _min_ioc_q):
                                                if _fo_obj and hasattr(self, "_apply_remote_pending_order_status"):
                                                    try:
                                                        self._apply_remote_pending_order_status(pend, _fo_obj, cid=cid, ex_oid=ex_oid)
                                                    except Exception as _ap_exc:
                                                        _logger.debug("CROSS_IOC pre-cancel apply status skipped for %s: %s", self.symbol, _ap_exc)
                                                self.log(f"✅ [CROSS_IOC 已成交免補單] {self.symbol} filled={_filled_pre:.6g}/{_orig_amt:.6g}")
                                                self.pending_limit_order = None
                                                return False
                                            if _ioc_qty > 0.0 and _ioc_side in ("BUY", "SELL") and _ioc_px > 0.0:
                                                _cancel_ok = False
                                                try:
                                                    _c_res = adapter.cancel_order(ex_oid or cid, self.symbol)
                                                    _cancel_ok = bool(_c_res.get("success", True)) if isinstance(_c_res, dict) else (_c_res is not False)
                                                except Exception as _ioc_c_exc:
                                                    _logger.debug("CROSS_IOC cancel failed for %s: %s", self.symbol, _ioc_c_exc)
                                                _fo2_obj: dict[str, Any] = {}
                                                if callable(getattr(adapter, "fetch_order", None)):
                                                    try:
                                                        _fo2 = adapter.fetch_order(ex_oid or cid, self.symbol) or {}
                                                        if isinstance(_fo2, dict):
                                                            _fo2_obj = _fo2
                                                            _filled_post = max(_filled_pre, float(_fo2.get("filled") or 0.0))
                                                            _ioc_qty = max(0.0, _orig_amt - _filled_post)
                                                    except Exception as _fo2_exc:
                                                        _logger.debug("CROSS_IOC post-cancel fetch_order skipped for %s: %s", self.symbol, _fo2_exc)
                                                _fo2_st = str(_fo2_obj.get("status") or "").strip().lower()
                                                _post_terminal = _fo2_st in ("closed", "canceled", "cancelled", "expired", "rejected", "filled")
                                                if _ioc_qty <= max(1e-12, _min_ioc_q):
                                                    if _fo2_obj and hasattr(self, "_apply_remote_pending_order_status"):
                                                        try:
                                                            self._apply_remote_pending_order_status(pend, _fo2_obj, cid=cid, ex_oid=ex_oid)
                                                        except Exception as _ap2_exc:
                                                            _logger.debug("CROSS_IOC post-cancel apply status skipped for %s: %s", self.symbol, _ap2_exc)
                                                    self.pending_limit_order = None
                                                    return False
                                                if (not _cancel_ok) and (not _post_terminal):
                                                    _logger.warning("CROSS_IOC aborted for %s: cancel failed and remote order not terminal (status=%s)", self.symbol, _fo2_st or "unknown")
                                                    pend["status"] = "PAUSED_ADVERSE_SELECTION"
                                                    return True
                                                _ioc_tag = f"p590_ioc_{int(time.time() * 1000)}_{hash(self.symbol) & 0xFFFF}"
                                                _ioc_res = self.order_manager.execute_with_idempotency(
                                                    client=adapter,
                                                    symbol=self.symbol,
                                                    side=_ioc_side,
                                                    order_type="limit",
                                                    amount=_ioc_qty,
                                                    price=_ioc_px,
                                                    reduce_only=bool(pend.get("reduce_only")),
                                                    post_only=False,
                                                    time_in_force="IOC",
                                                    client_tag=_ioc_tag,
                                                    arrival_mid=float(_mos.arrival_mid or 0.0),
                                                )
                                                if isinstance(getattr(self, "_exec_quality_stats", None), dict):
                                                    self._exec_quality_stats["ioc_escalations"] = int(self._exec_quality_stats.get("ioc_escalations", 0)) + 1
                                                if isinstance(_ioc_res, dict) and _ioc_res.get("success"):
                                                    pend["status"] = "ESCALATED_IOC"
                                                    pend["amount"] = _ioc_qty
                                                    pend["exchange_order_id"] = _ioc_res.get("exchange_order_id") or _ioc_res.get("order_id") or pend.get("exchange_order_id")
                                                    pend["client_order_id"] = _ioc_res.get("client_order_id") or pend.get("client_order_id")
                                                    pend["limit_price"] = _ioc_px
                                                    pend["time_in_force"] = "IOC"
                                                    return True
                                            pend["status"] = "PAUSED_ADVERSE_SELECTION"
                                            return True
                                        if _rep_dec.get("action") == "PAUSE_ADVERSE_SELECTION":
                                            _was_paused = str(pend.get("status") or "").upper() == "PAUSED_ADVERSE_SELECTION"
                                            pend["status"] = "PAUSED_ADVERSE_SELECTION"
                                            if (not _was_paused) and isinstance(getattr(self, "_exec_quality_stats", None), dict):
                                                self._exec_quality_stats["adverse_pauses"] = int(self._exec_quality_stats.get("adverse_pauses", 0)) + 1
                                            return True
                                        if _rep_dec.get("action") == "CANCEL_REPLACE":
                                            _new_px = float(_rep_dec.get("new_price") or _rep_dec.get("new_limit_price") or _mos.limit_price)
                                            _cr_res: Any = None
                                            try:
                                                import inspect as _insp
                                                _cfn = adapter.cancel_order
                                                _cp = _insp.signature(_cfn).parameters
                                                if "order_id" in _cp or "client_order_id" in _cp:
                                                    _ckw: dict[str, Any] = {}
                                                    if "symbol" in _cp:
                                                        _ckw["symbol"] = self.symbol
                                                    if "order_id" in _cp:
                                                        _ckw["order_id"] = ex_oid or cid
                                                    if "client_order_id" in _cp and cid:
                                                        _ckw["client_order_id"] = cid
                                                    _cr_res = _cfn(**_ckw)
                                                else:
                                                    _cr_res = _cfn(ex_oid or cid, self.symbol)
                                            except Exception as _cr_exc:
                                                _logger.debug("cancel_replace cancel failed for %s: %s", self.symbol, _cr_exc)
                                                _cr_res = {"success": False, "error": str(_cr_exc)}
                                            if isinstance(_cr_res, dict) and _cr_res.get("success") is False:
                                                if hasattr(adapter, "fetch_order") and (ex_oid or cid):
                                                    _r_chk = adapter.fetch_order(ex_oid or cid, self.symbol)
                                                    _h_cr, _s_cr = self._apply_remote_pending_order_status(pend, _r_chk, cid=cid, ex_oid=ex_oid)
                                                    if _h_cr:
                                                        return _s_cr
                                            else:
                                                _rep_qty = float(pend.get("amount") or 0.0)
                                                _rep_side = str(pend.get("side") or "").upper()
                                                if isinstance(getattr(self, "_exec_quality_stats", None), dict):
                                                    self._exec_quality_stats["cancels"] = int(self._exec_quality_stats.get("cancels", 0)) + 1
                                                if _rep_qty > 0.0 and _rep_side in ("BUY", "SELL") and _new_px > 0.0:
                                                    _cr_tag = f"p580_rp_{int(time.time() * 1000)}_{hash(self.symbol) & 0xFFFF}"
                                                    _rep_res = self.order_manager.execute_with_idempotency(
                                                        client=adapter,
                                                        symbol=self.symbol,
                                                        side=_rep_side,
                                                        order_type="limit",
                                                        amount=_rep_qty,
                                                        price=_new_px,
                                                        reduce_only=bool(pend.get("reduce_only")),
                                                        post_only=True,
                                                        time_in_force="GTX",
                                                        client_tag=_cr_tag,
                                                        arrival_mid=float(_mos.arrival_mid or 0.0),
                                                    )
                                                    if isinstance(_rep_res, dict) and _rep_res.get("success"):
                                                        _new_oid = _rep_res.get("exchange_order_id") or _rep_res.get("order_id") or _rep_res.get("orderId") or _rep_res.get("id")
                                                        pend["exchange_order_id"] = _new_oid or pend.get("exchange_order_id")
                                                        pend["client_order_id"] = _rep_res.get("client_order_id") or pend.get("client_order_id")
                                                        pend["limit_price"] = _new_px
                                                        pend["replaces_count"] = int(_mos.replaces_count)
                                                        pend["cancels_count"] = int(_mos.cancels_count)
                                                        pend.setdefault("original_created_at", str(pend.get("created_at") or datetime.now(timezone.utc).isoformat()))
                                                        pend["created_at"] = datetime.now(timezone.utc).isoformat()
                                                        if isinstance(getattr(self, "_exec_quality_stats", None), dict):
                                                            self._exec_quality_stats["replaces"] = int(self._exec_quality_stats.get("replaces", 0)) + 1
                                                    else:
                                                        self.pending_limit_order = None
                                                        return False
                                except Exception as _mrp_exc:
                                    _logger.debug("maker reprice eval skipped for %s: %s", self.symbol, _mrp_exc)
                            return True
                except Exception as _ttl_exc:
                    _logger.debug("pending order ttl parse skipped: %s", _ttl_exc)
            if hasattr(adapter, "cancel_order") and (ex_oid or cid):
                cancel_exc_msg = ""
                cancel_res: Any = None
                try:
                    import inspect
                    fn = adapter.cancel_order
                    params = inspect.signature(fn).parameters
                    if "order_id" in params or "client_order_id" in params:
                        kw: dict[str, Any] = {}
                        if "symbol" in params:
                            kw["symbol"] = self.symbol
                        if "order_id" in params:
                            kw["order_id"] = ex_oid or cid
                        if "client_order_id" in params and cid:
                            kw["client_order_id"] = cid
                        cancel_res = fn(**kw)
                    else:
                        cancel_res = fn(ex_oid or cid, self.symbol)
                except Exception as exc:
                    cancel_exc_msg = str(exc)
                    cancel_res = {"success": False, "error": cancel_exc_msg}

                if isinstance(cancel_res, dict) and cancel_res.get("success") is False:
                    err_s = str(cancel_res.get("error") or cancel_res.get("message") or cancel_exc_msg or "").lower()
                    if hasattr(adapter, "fetch_order") and (ex_oid or cid):
                        try:
                            remote2 = adapter.fetch_order(ex_oid or cid, self.symbol)
                            handled2, skip_bar2 = self._apply_remote_pending_order_status(pend, remote2, cid=cid, ex_oid=ex_oid)
                            if handled2:
                                return skip_bar2
                        except Exception as f2_exc:
                            err_s = f"{err_s} {str(f2_exc).lower()}"
                    if any(tok in err_s for tok in ("-2011", "-2013", "unknown order", "order does not exist")):
                        if bool(pend.get("reduce_only")) and float(pend.get("pre_order_pos") or self.position or 0.0) > 0.0:
                            _race_qty = float(pend.get("amount") or pend.get("pre_order_pos") or self.position or 0.0)
                            _race_side = str(pend.get("pre_order_side") or self.position_side or getattr(self, "_last_known_position_side", "FLAT") or "FLAT").upper()
                            _race_entry = float(self.entry_price or getattr(self, "_last_known_entry_price", 0.0) or 0.0)
                            _race_px = float(pend.get("limit_price") or getattr(self, "last_price", 0.0) or _race_entry)
                            if _race_side in ("LONG", "SHORT"):
                                _oid_race = str(ex_oid or cid or "")
                                if hasattr(adapter, "fetch_my_trades"):
                                    self._reconcile_missing_close_from_exchange(
                                        closed_qty=_race_qty,
                                        prev_side=_race_side,
                                        prev_entry=_race_entry,
                                        fallback_px=_race_px,
                                        reason=f"{pend.get('reason') or 'CANCEL_RACE'} [CANCEL_RACE_CLOSE]",
                                        order_id=_oid_race,
                                    )
                        if cid:
                            self.order_manager.update_order_state(
                                str(cid),
                                OrderState.CANCELLED,
                                exchange_order_id=ex_oid,
                                error_message=f"CANCEL_RACE_RESOLVED:{err_s[:120]}",
                            )
                        self.pending_limit_order = None
                        self.log(f"🔄 [撤單競態解除] {self.symbol} order_id={ex_oid or cid} 已不在交易所掛單簿")
                        return False
                    self.log(f"⚠️ [撤單失敗，保留防重鎖] {self.symbol}: {cancel_res}")
                    return True
                _cancel_final: dict[str, Any] | None = cancel_res if isinstance(cancel_res, dict) else None
                _cancel_has_filled_key = isinstance(_cancel_final, dict) and ("filled" in _cancel_final)
                if (not _cancel_has_filled_key) and hasattr(adapter, "fetch_order") and (ex_oid or cid):
                    try:
                        _fetched_after_cancel = adapter.fetch_order(ex_oid or cid, self.symbol)
                        if isinstance(_fetched_after_cancel, dict) and _fetched_after_cancel:
                            _cancel_final = _fetched_after_cancel
                    except Exception as _fac_exc:
                        _logger.debug("Post-cancel fetch_order skipped for %s: %s", self.symbol, _fac_exc)
                if isinstance(_cancel_final, dict) and float(_cancel_final.get("filled") or 0.0) > 0.0:
                    _term_payload = dict(_cancel_final)
                    if str(_term_payload.get("status") or "").strip().lower() not in ("canceled", "cancelled", "expired", "rejected", "failed", "closed", "filled"):
                        _term_payload["status"] = "canceled"
                    handled_c, skip_bar_c = self._apply_remote_pending_order_status(pend, _term_payload, cid=cid, ex_oid=ex_oid)
                    if handled_c:
                        return skip_bar_c
                if cid:
                    self.order_manager.update_order_state(str(cid), OrderState.CANCELLED, exchange_order_id=ex_oid)
                if isinstance(getattr(self, "_exec_quality_stats", None), dict):
                    self._exec_quality_stats["cancels"] = int(self._exec_quality_stats.get("cancels", 0)) + 1
                if "分批止盈" in str(pend.get("reason") or ""):
                    self.partial_tp_taken = False
                self.pending_limit_order = None
                self.log(f"🔄 [已撤銷未成交限價單] {self.symbol} order_id={ex_oid or cid}")
                return self.position_side == "FLAT"
        self.log(f"⏳ [尚有未結限價單] {self.symbol} order_id={ex_oid or cid}，跳過本輪防重複下單")
        return True

    def _step_continuous_rebalance(
        self,
        *,
        raw_target_weight: float,
        current_price: float,
        atr: float,
        total_equity: float,
        min_qty: float,
        max_notional_usdt: float | None = None,
        free_balance_usdt: float | None = None,
    ) -> dict[str, Any]:
        from crypto_trading.continuous_rebalance_engine import (
            ContinuousRebalanceConfig,
            compute_rebalance_order,
        )

        meta = getattr(self, "_continuous_rebalance_meta", None) or {}
        cfg = ContinuousRebalanceConfig(
            deadband=float(meta.get("deadband", 0.05) or 0.05),
            emergency_atr_mult=float(meta.get("emergency_atr_mult", 4.5) or 4.5),
            max_portfolio_daily_dd=float(meta.get("max_portfolio_daily_dd", 0.03) or 0.03),
            max_weight=float(meta.get("max_weight", 1.0) or 1.0),
            emergency_exit_cooldown_bars=max(0, int(meta.get("emergency_exit_cooldown_bars", 2) if meta.get("emergency_exit_cooldown_bars") is not None else 2)),
        )
        eq = max(0.0, float(total_equity or self.balance_usdt or 0.0))
        px = max(0.0, float(current_price or 0.0))
        if eq <= 1e-9 or px <= 1e-9:
            return {"action": "HOLD", "reason": "ZERO_EQUITY_OR_PRICE"}

        cur_qty = float(self.position or 0.0)
        cur_signed = cur_qty if self.position_side == "LONG" else (-cur_qty if self.position_side == "SHORT" else 0.0)
        cur_w = (cur_signed * px) / eq
        _raw_strat_w = float(raw_target_weight or 0.0)
        self._last_raw_strategy_weight = _raw_strat_w
        self._signal_warmed = True
        _netted_ovr = getattr(self, "_netted_target_weight_override", None)
        _netted_applied = False
        if _netted_ovr is not None:
            try:
                _ovr_f = float(_netted_ovr)
                if math.isfinite(_ovr_f):
                    _raw_strat_w = _ovr_f
                    _netted_applied = True
            except (TypeError, ValueError):
                _netted_applied = False
        tgt_w = max(-cfg.max_weight, min(cfg.max_weight, _raw_strat_w))
        if max_notional_usdt is not None and eq > 0.0:
            cap_w = max(0.0, float(max_notional_usdt) / eq)
            tgt_w = max(-cap_w, min(cap_w, tgt_w))

        unrl_loss_pct = 0.0
        if abs(cur_qty) >= min_qty and float(self.entry_price or 0.0) > 0.0:
            ep = float(self.entry_price)
            unrl_loss_pct = max(0.0, ((ep - px) / ep) if self.position_side == "LONG" else ((px - ep) / ep))

        daily_dd_pct = 0.0
        if hasattr(self.risk_manager, "get_daily_drawdown_pct"):
            try:
                try:
                    daily_dd_pct = max(0.0, float(self.risk_manager.get_daily_drawdown_pct(current_equity=eq) or 0.0))
                except TypeError:
                    daily_dd_pct = max(0.0, float(self.risk_manager.get_daily_drawdown_pct() or 0.0))
            except Exception as _dd_exc:
                _logger.debug("daily_dd_pct lookup skipped: %s", _dd_exc)

        atr_pct = max(0.002, float(atr) / px) if px > 0.0 else 0.02
        _su_emg_cap = min(0.20, cfg.emergency_atr_mult * atr_pct)
        _su_soft_stop = min(_su_emg_cap * 0.85, max(0.004, float(cfg.soft_unwind_atr_mult) * atr_pct))
        _su_pos_key = (self.symbol, str(self.position_side or "FLAT"), round(float(self.entry_price or 0.0), 8))
        if abs(cur_qty) < min_qty or _su_pos_key != getattr(self, "_soft_unwind_latch_key", None):
            self._soft_unwind_latch_key = _su_pos_key
            self._soft_unwind_latched = False
        elif bool(getattr(self, "_soft_unwind_latched", False)) and unrl_loss_pct < (_su_soft_stop * 0.50):
            self._soft_unwind_latched = False
        dec = compute_rebalance_order(
            current_weight=cur_w,
            target_weight=tgt_w,
            equity_usdt=eq,
            mark_price=px,
            atr_pct=atr_pct,
            unrealized_loss_pct=unrl_loss_pct,
            daily_dd_pct=daily_dd_pct,
            soft_unwind_latched=bool(getattr(self, "_soft_unwind_latched", False)),
            config=cfg,
        )
        act = str(dec.get("action") or "HOLD")
        emg_stop_pct = float(dec.get("emergency_stop_pct") or min(0.20, cfg.emergency_atr_mult * atr_pct))
        _plo = getattr(self, "pending_limit_order", None)
        self._last_rebalance_state = {
            "current_weight": round(cur_w, 4),
            "target_weight": round(tgt_w, 4),
            "delta_weight": round(tgt_w - cur_w, 4),
            "deadband": round(cfg.deadband, 4),
            "emergency_atr_mult": round(cfg.emergency_atr_mult, 3),
            "emergency_stop_pct": round(emg_stop_pct, 4),
            "last_rebalance_action": act,
            "last_rebalance_reason": str(dec.get("reason") or ""),
            "netted_override_applied": _netted_applied,
            "pending_limit_order_id": str((_plo or {}).get("exchange_order_id") or (_plo or {}).get("client_order_id") or "") if isinstance(_plo, dict) else "",
        }
        if bool(getattr(self, "_skip_orders_for_warmup", False)):
            return dec
        _cd_rem = int(getattr(self, "_post_exit_cooldown", 0) or 0)
        if abs(cur_qty) < min_qty and _cd_rem > 0:
            _cd_reason = f"EMERGENCY_EXIT_COOLDOWN(rem={_cd_rem})"
            self._last_rebalance_state = {
                "current_weight": round(cur_w, 4),
                "target_weight": round(tgt_w, 4),
                "delta_weight": 0.0,
                "deadband": round(cfg.deadband, 4),
                "emergency_atr_mult": round(cfg.emergency_atr_mult, 3),
                "emergency_stop_pct": round(emg_stop_pct, 4),
                "last_rebalance_action": "HOLD",
                "last_rebalance_reason": _cd_reason,
                "pending_limit_order_id": str((_plo or {}).get("exchange_order_id") or (_plo or {}).get("client_order_id") or "") if isinstance(_plo, dict) else "",
            }
            return {
                "action": "HOLD",
                "order_type": "NONE",
                "current_weight": round(cur_w, 6),
                "target_weight": round(tgt_w, 6),
                "delta_weight": 0.0,
                "notional_usdt": 0.0,
                "qty": 0.0,
                "emergency_stop_pct": round(emg_stop_pct, 4),
                "reason": _cd_reason,
            }
        if act == "EMERGENCY_EXIT":
            _emg_closed = False
            if abs(cur_qty) >= min_qty:
                close_side = "SELL" if self.position_side == "LONG" else "BUY"
                _emg_res = self.execute_order(
                    close_side,
                    abs(cur_qty),
                    px,
                    reason=f"CONTINUOUS_{dec.get('reason', 'EMERGENCY_EXIT')}",
                    reduce_only=True,
                    prefer_maker=False,
                    skip_no_trade_band=True,
                )
                _emg_closed = bool(_emg_res) or abs(float(self.position or 0.0)) < min_qty or str(self.position_side or "").upper() == "FLAT"
            if _emg_closed:
                self._post_exit_cooldown = max(0, int(cfg.emergency_exit_cooldown_bars))
            return dec
        if act == "SOFT_UNWIND":
            _su_tf = str(getattr(self, "exec_timeframe", None) or getattr(self, "timeframe", "4h") or "4h").lower()
            _su_bar_sec = 14400.0 if _su_tf == "4h" else (86400.0 if _su_tf == "1d" else 3600.0)
            _su_now_t = time.time()
            _su_last_t = float(getattr(self, "_last_soft_unwind_ts", 0.0) or 0.0)
            _su_cd_ok = (_su_last_t <= 0.0) or ((_su_now_t - _su_last_t) >= _su_bar_sec)
            _su_latched = bool(getattr(self, "_soft_unwind_latched", False))
            if (not _su_latched) and _su_cd_ok and abs(cur_qty) >= min_qty:
                _unwind_qty = min(abs(cur_qty), float(dec.get("qty") or (abs(tgt_w - cur_w) * eq / px)))
                if _unwind_qty >= min_qty:
                    close_side = "SELL" if self.position_side == "LONG" else "BUY"
                    _prev_plo = getattr(self, "pending_limit_order", None)
                    _su_ok = self.execute_order(
                        close_side,
                        _unwind_qty,
                        px,
                        reason=f"CONTINUOUS_{dec.get('reason', 'SOFT_MAKER_UNWIND')}",
                        reduce_only=True,
                        prefer_maker=True,
                        skip_no_trade_band=True,
                        urgent_exit=False,
                        delta_weight=float(dec.get("delta_weight") or 0.0),
                    )
                    _cur_plo = getattr(self, "pending_limit_order", None)
                    _new_plo_created = (_cur_plo is not None) and (_cur_plo is not _prev_plo)
                    if _su_ok or _new_plo_created:
                        self._last_soft_unwind_ts = _su_now_t
                        self._soft_unwind_latched = True
                        self._soft_unwind_latch_key = _su_pos_key
            elif _su_latched:
                self._last_rebalance_state["last_rebalance_reason"] = "SOFT_UNWIND_WAVE_LATCHED"
            elif not _su_cd_ok:
                self._last_rebalance_state["last_rebalance_reason"] = "SOFT_UNWIND_1BAR_COOLDOWN"
            if self.position_side in ("LONG", "SHORT") and float(self.entry_price or 0.0) > 0.0:
                self._apply_protected_stop_loss(float(self.entry_price), emg_stop_pct, px, atr_pct)
            _plo_su = getattr(self, "pending_limit_order", None)
            if isinstance(_plo_su, dict):
                self._last_rebalance_state["pending_limit_order_id"] = str(_plo_su.get("exchange_order_id") or _plo_su.get("client_order_id") or "")
            return dec
        if act in ("HOLD", "DD_HALT"):
            if abs(cur_qty) >= min_qty and float(self.entry_price or 0.0) > 0.0:
                self._apply_protected_stop_loss(float(self.entry_price), emg_stop_pct, px, atr_pct)
            return dec

        cross_zero = (cur_w * tgt_w) < 0.0
        to_flat = abs(tgt_w) < 1e-6 and abs(cur_w) >= 1e-6
        _cur_sig_bar_ts = getattr(self, "_last_bar_ts", None)
        _same_bar_rebal = (_cur_sig_bar_ts is not None) and (_cur_sig_bar_ts == getattr(self, "_last_rebalance_bar_ts", None))
        _rebal_elapsed = time.time() - float(getattr(self, "_last_rebalance_wall_ts", 0.0) or 0.0)
        if _same_bar_rebal and (abs(tgt_w - cur_w) < max(cfg.deadband * 2.5, 0.15) or _rebal_elapsed < 900.0):
            self._last_rebalance_state["last_rebalance_action"] = "HOLD"
            self._last_rebalance_state["last_rebalance_reason"] = "SAME_BAR_REBALANCE_GUARD"
            return dec
        if (cross_zero or to_flat) and abs(cur_qty) >= min_qty:
            close_side = "SELL" if self.position_side == "LONG" else "BUY"
            self.execute_order(
                close_side,
                abs(cur_qty),
                px,
                reason="CONTINUOUS_REBALANCE_CLOSE",
                reduce_only=True,
                prefer_maker=True,
                skip_no_trade_band=True,
                delta_weight=float(-cur_w),
            )
            self._last_rebalance_bar_ts = _cur_sig_bar_ts
            self._last_rebalance_wall_ts = time.time()
            if to_flat or getattr(self, "pending_limit_order", None) is not None or self.position_side != "FLAT":
                _plo2 = getattr(self, "pending_limit_order", None)
                if isinstance(_plo2, dict):
                    self._last_rebalance_state["pending_limit_order_id"] = str(_plo2.get("exchange_order_id") or _plo2.get("client_order_id") or "")
                return dec
            cur_w = 0.0

        dw = tgt_w - cur_w
        order_notional = abs(dw) * eq
        if free_balance_usdt is not None and float(free_balance_usdt) >= 0.0 and abs(tgt_w) > abs(cur_w):
            order_notional = min(order_notional, float(free_balance_usdt) * 2.5 * 0.90)
        qty = order_notional / px if _ec_finite_positive(px) > 0.0 else 0.0
        if qty >= min_qty:
            side = "BUY" if dw > 0.0 else "SELL"
            is_reduce = (abs(tgt_w) < abs(cur_w)) and (not cross_zero)
            _ec_dec = _ec_eval_rebalance_decision(
                action="REBALANCE",
                current_weight=cur_w,
                target_weight=tgt_w,
                equity_usdt=eq,
                mark_price=px,
                reason=f"CONTINUOUS_MAKER_REBALANCE(cur={cur_w:.3f}->tgt={tgt_w:.3f})",
            )
            _ec_intent = _ec_build_order_intent(
                symbol=str(getattr(self, "symbol", "") or ""),
                side=side,
                qty=qty,
                price=px,
                reduce_only=is_reduce,
                post_only=True,
                tag="CONTINUOUS_MAKER_REBALANCE",
            )
            _rebal_ok = self.execute_order(
                _ec_intent.side,
                _ec_intent.qty,
                float(_ec_intent.price or px),
                reason=_ec_dec.reason,
                reduce_only=_ec_intent.reduce_only,
                prefer_maker=_ec_intent.post_only,
                skip_no_trade_band=True,
                delta_weight=float(dw),
            )
            self._last_rebalance_bar_ts = _cur_sig_bar_ts
            self._last_rebalance_wall_ts = time.time()
            if not _rebal_ok:
                self._last_rebalance_state["last_rebalance_reason"] = "MAKER_REBALANCE_BLOCKED"
            if self.position_side in ("LONG", "SHORT") and float(self.entry_price or 0.0) > 0.0:
                self._apply_protected_stop_loss(float(self.entry_price), emg_stop_pct, px, atr_pct)
                self.active_take_profit = 0.0
            _plo3 = getattr(self, "pending_limit_order", None)
            if isinstance(_plo3, dict):
                self._last_rebalance_state["pending_limit_order_id"] = str(_plo3.get("exchange_order_id") or _plo3.get("client_order_id") or "")
        return dec

    def step(
        self,
        *,
        max_notional_usdt: float | None = None,
        free_balance_usdt: float | None = None,
        btc_df: Any | None = None,
    ):
        """單次決策迴圈步進 (整合高階趨勢濾網 Hierarchical Regime Filter 與成本門檻)"""
        if self._reconcile_pending_limit_order():
            return
        import os as _os
        import pandas as _pd
        _allow_syn = _os.getenv("CRYPTO_ALLOW_SYNTHETIC_IN_BOT", "false").strip().lower() == "true"
        _tf_exec = getattr(self, "exec_timeframe", "5m")
        _req_limit = max(1000, int(getattr(self.strategy, "min_history_bars", 1000) or 1000))
        _bypass_regime = bool(getattr(self.strategy, "bypass_external_regime_filter", False))
        _full_ts_self = float(getattr(self, "_cached_exec_full_ts", 0.0) or 0.0)
        _full_ref_age = time.monotonic() - _full_ts_self
        _full_ref_due = _full_ref_age >= (14400.0 if _tf_exec in ("4h", "1d") else 3600.0)
        _cached_exec_ref = getattr(self, "_cached_exec_df", None)
        _has_warm_exec = _cached_exec_ref is not None and (
            len(_cached_exec_ref) >= (_req_limit - 50)
            or (_full_ts_self > 0.0 and len(_cached_exec_ref) >= 100)
        )
        _use_inc_cache = (
            (not _full_ref_due)
            and _has_warm_exec
            and (_req_limit > 1000 or _tf_exec in ("4h", "1d"))
        )
        _fetch_limit = (5 if _tf_exec in ("4h", "1d") else 100) if _use_inc_cache else _req_limit
        df_high = None
        _pf_bucket = getattr(self, "_cycle_prefetched_ohlcv", None)
        self._cycle_prefetched_ohlcv = None
        try:
            if isinstance(_pf_bucket, dict) and (_tf_exec, _fetch_limit) in _pf_bucket:
                _pf_exec = _pf_bucket.get((_tf_exec, _fetch_limit))
                df_exec = _pf_exec
                if not _bypass_regime:
                    df_high = _pf_bucket.get(("1h", 100))
                if df_exec is None:
                    raise RuntimeError("prefetched_exec_none")
            elif hasattr(self.loader, "fetch_ohlcv_result"):
                res_exec = self.loader.fetch_ohlcv_result(
                    limit=_fetch_limit, timeframe=_tf_exec, allow_synthetic=_allow_syn, allow_cache=_allow_syn
                )
                _src_exec = getattr(getattr(res_exec, "source", None), "value", str(getattr(res_exec, "source", "")))
                if not _allow_syn and (
                    getattr(res_exec, "is_synthetic", False)
                    or _src_exec not in ("LIVE", "EXCHANGE")
                ):
                    self.log(f"⚠️ [拒絕非即時行情，跳過本輪] {self.symbol}: exec={_src_exec}")
                    return
                df_exec = res_exec.df
                if not _bypass_regime:
                    res_high = self.loader.fetch_ohlcv_result(
                        limit=100, timeframe="1h", allow_synthetic=_allow_syn, allow_cache=_allow_syn
                    )
                    _src_high = getattr(getattr(res_high, "source", None), "value", str(getattr(res_high, "source", "")))
                    if not _allow_syn and (
                        getattr(res_high, "is_synthetic", False)
                        or _src_high not in ("LIVE", "EXCHANGE")
                    ):
                        self.log(f"⚠️ [拒絕非即時行情，跳過本輪] {self.symbol}: exec={_src_exec}, high={_src_high}")
                        return
                    df_high = res_high.df
            else:
                df_exec = self.loader.fetch_ohlcv(limit=_fetch_limit, timeframe=_tf_exec, allow_synthetic=_allow_syn)
                if not _bypass_regime:
                    df_high = self.loader.fetch_ohlcv(limit=100, timeframe="1h", allow_synthetic=_allow_syn)
        except Exception as _feed_exc:
            self.log(f"⚠️ [行情暫時不可用，跳過本輪] {self.symbol}: {_feed_exc}")
            return

        if (_req_limit > 1000 or _tf_exec in ("4h", "1d")) and df_exec is not None and not df_exec.empty:
            if _use_inc_cache and self._cached_exec_df is not None:
                _gap_broken = False
                try:
                    _bar_sec = {"1m": 60, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400, "1d": 86400}.get(str(_tf_exec).lower(), 14400)
                    _prev_end = self._cached_exec_df.index[-1]
                    _new_start = df_exec.index[0]
                    if hasattr(_prev_end, "timestamp") and hasattr(_new_start, "timestamp"):
                        if (_new_start.timestamp() - _prev_end.timestamp()) > (2.0 * float(_bar_sec)):
                            _gap_broken = True
                except Exception as _gap_exc:
                    _logger.debug("ohlcv gap check skipped for %s: %s", self.symbol, _gap_exc)
                if _gap_broken:
                    self._cached_exec_df = None
                    self._cached_exec_full_ts = 0.0
                    _logger.warning("OHLCV cache gap detected for %s (%s); invalidated cache for full refresh", self.symbol, _tf_exec)
                    return
                df_exec = _pd.concat([self._cached_exec_df, df_exec])
                df_exec = df_exec[~df_exec.index.duplicated(keep="last")].sort_index().tail(_req_limit)
            else:
                self._cached_exec_full_ts = time.monotonic()
            self._cached_exec_df = df_exec.copy()

        if (
            getattr(self.strategy, "requires_derivatives", False)
            and df_exec is not None
            and len(df_exec) >= 30
            and "TOP_LS_ZSCORE" not in df_exec.columns
            and isinstance(df_exec.index, _pd.DatetimeIndex)
            and not os.getenv("PYTEST_CURRENT_TEST")
        ):
            try:
                _now_m = time.monotonic()
                if self._cached_ls_df is None or (_now_m - float(getattr(self, "_cached_deriv_ts", 0.0) or 0.0)) >= 900.0:
                    from crypto_trading.derivatives_data_loader import fetch_top_trader_ls_ratio
                    _fapi_sym = self.symbol.replace("/", "").replace(":USDT", "").upper()
                    self._cached_ls_df = fetch_top_trader_ls_ratio(_fapi_sym, period="15m", limit=500)
                    self._cached_deriv_ts = _now_m
                _ls_df = self._cached_ls_df
                if _ls_df is not None and not _ls_df.empty and "TOP_LS_RATIO" in _ls_df.columns:
                    _orig_idx = df_exec.index
                    _tmp = df_exec.copy()
                    _tmp["_open_ms"] = (_pd.to_datetime(_orig_idx, utc=True).astype("int64") // 1_000_000)
                    _l_sorted = _ls_df[["OpenTime", "TOP_LS_RATIO"]].copy()
                    _l_sorted["OpenTime"] = _pd.to_numeric(_l_sorted["OpenTime"], errors="coerce").astype("int64")
                    _l_sorted = _l_sorted.sort_values("OpenTime")
                    _merged = _pd.merge_asof(_tmp.sort_values("_open_ms"), _l_sorted, left_on="_open_ms", right_on="OpenTime", direction="backward")
                    _ls_s = _pd.to_numeric(_merged["TOP_LS_RATIO"], errors="coerce").ffill().fillna(1.0)
                    _mu = _ls_s.rolling(60, min_periods=10).mean()
                    _sd = _ls_s.rolling(60, min_periods=10).std().replace(0, float("nan"))
                    _z = ((_ls_s - _mu) / _sd).fillna(0.0).clip(-4.0, 4.0)
                    df_exec = df_exec.copy()
                    df_exec["TOP_LS_ZSCORE"] = _z.to_numpy()
            except Exception as _exc:
                _logger.debug('Suppressed non-fatal exception: %s', _exc)
        if df_exec is not None and not df_exec.empty and "oi_flush_pct" not in df_exec.columns:
            try:
                from crypto_trading.derivatives_data_loader import compute_recent_oi_flush_pct, fetch_open_interest_history
                _oi_val = 0.0
                if "OPEN_INTEREST" in df_exec.columns or "open_interest" in df_exec.columns:
                    _oi_col = df_exec["OPEN_INTEREST"] if "OPEN_INTEREST" in df_exec.columns else df_exec["open_interest"]
                    _oi_val = compute_recent_oi_flush_pct(_oi_col)
                elif (getattr(self.strategy, "requires_derivatives", False) or getattr(self.strategy, "enable_pyramiding", False)) and not os.getenv("PYTEST_CURRENT_TEST"):
                    _now_oi = time.monotonic()
                    if getattr(self, "_cached_oi_df", None) is None or (_now_oi - float(getattr(self, "_cached_oi_ts", 0.0) or 0.0)) >= 900.0:
                        _fapi_sym = self.symbol.replace("/", "").replace(":USDT", "").upper()
                        self._cached_oi_df = fetch_open_interest_history(_fapi_sym, period="15m", limit=100)
                        self._cached_oi_ts = _now_oi
                    if self._cached_oi_df is not None and not self._cached_oi_df.empty and "OPEN_INTEREST" in self._cached_oi_df.columns:
                        _oi_val = compute_recent_oi_flush_pct(self._cached_oi_df["OPEN_INTEREST"])
                df_exec = df_exec.copy()
                df_exec["oi_flush_pct"] = float(_oi_val)
            except Exception as _exc:
                _logger.debug("Suppressed non-fatal OI flush compute: %s", _exc)
        self._last_exec_df = df_exec
        if (
            btc_df is None
            and str(getattr(self, "symbol", "")).upper() != "BTC/USDT"
            and (
                str(getattr(self.strategy, "name", "")).startswith("cta_donchian_trend")
                or str(getattr(self.strategy, "preferred_timeframe", "")).lower() == "4h"
            )
        ):
            try:
                _now_btc = time.monotonic()
                _cached_btc = getattr(self, "_cached_btc_4h_df", None)
                _cached_btc_ts = float(getattr(self, "_cached_btc_4h_ts", 0.0) or 0.0)
                if _cached_btc is None or (_now_btc - _cached_btc_ts) > 300.0:
                    _btc_loader = getattr(self, "_btc_loader", None)
                    if _btc_loader is None:
                        _btc_loader = CryptoDataLoader(symbol="BTC/USDT")
                        self._btc_loader = _btc_loader
                    _lim_btc = max(250, len(df_exec))
                    _fetched = None
                    if hasattr(_btc_loader, "fetch_ohlcv_result"):
                        _res_b = _btc_loader.fetch_ohlcv_result(
                            limit=_lim_btc, timeframe="4h", allow_synthetic=_allow_syn, allow_cache=_allow_syn
                        )
                        _src_b = getattr(getattr(_res_b, "source", None), "value", str(getattr(_res_b, "source", "")))
                        if _allow_syn or (not getattr(_res_b, "is_synthetic", False) and _src_b in ("LIVE", "EXCHANGE")):
                            _fetched = _res_b.df
                    elif hasattr(_btc_loader, "fetch_ohlcv"):
                        _fetched = _btc_loader.fetch_ohlcv(limit=_lim_btc, timeframe="4h")
                    if _fetched is not None and not _fetched.empty:
                        self._cached_btc_4h_df = _fetched
                        self._cached_btc_4h_ts = _now_btc
                        _cached_btc = _fetched
                if _cached_btc is not None and not _cached_btc.empty and (_now_btc - float(getattr(self, "_cached_btc_4h_ts", 0.0) or 0.0)) <= 1800.0:
                    btc_df = _cached_btc
            except Exception as _exc:
                _logger.debug('Suppressed non-fatal exception: %s', _exc)
        dvol_z: float | None = None
        if str(getattr(self.strategy, "preferred_timeframe", "") or "") == "4h" or "cta_donchian_trend" in str(getattr(self.strategy, "name", "") or ""):
            try:
                from crypto_trading.deribit_vol_loader import fetch_deribit_25d_skew_snapshot, fetch_deribit_dvol_snapshot
                _allow_net = not bool(os.getenv("PYTEST_CURRENT_TEST"))
                _dvol_snap = fetch_deribit_dvol_snapshot("BTC", allow_network=_allow_net)
                dvol_z = float(_dvol_snap.get("dvol_zscore", 0.0))
                if df_exec is not None and not df_exec.empty and "skew_25d_zscore" not in df_exec.columns:
                    _ccy = "ETH" if str(self.symbol).upper().startswith("ETH") else "BTC"
                    _skew_snap = fetch_deribit_25d_skew_snapshot(_ccy, allow_network=_allow_net)
                    df_exec = df_exec.copy()
                    df_exec["skew_25d_zscore"] = float(_skew_snap.get("skew_25d_zscore", 0.0))
            except Exception:
                dvol_z = None

        _tf_sec_sig_map = {"1m": 60, "3m": 180, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "2h": 7200, "4h": 14400, "6h": 21600, "12h": 43200, "1d": 86400}
        _tf_sec_sig = int(_tf_sec_sig_map.get(str(_tf_exec).strip().lower(), 0))
        _sig_idx_pos = -1
        if _tf_sec_sig >= 3600 and df_exec is not None and len(df_exec) >= 2:
            try:
                _lb_ts_raw = df_exec.index[-1]
                _lb_dt = _lb_ts_raw.to_pydatetime() if hasattr(_lb_ts_raw, "to_pydatetime") else (
                    _lb_ts_raw if isinstance(_lb_ts_raw, datetime) else datetime.fromisoformat(str(_lb_ts_raw).replace("Z", "+00:00"))
                )
                if _lb_dt.tzinfo is None:
                    _lb_dt = _lb_dt.replace(tzinfo=timezone.utc)
                else:
                    _lb_dt = _lb_dt.astimezone(timezone.utc)
                _bar_age_sec = (datetime.now(timezone.utc) - _lb_dt).total_seconds()
                if 0.0 <= _bar_age_sec < float(_tf_sec_sig):
                    _sig_idx_pos = -2
            except Exception as _cb_exc:
                _logger.debug("closed-bar detection skipped for %s: %s", self.symbol, _cb_exc)
        _strat_cache_key: tuple[Any, ...] | None = None
        if _tf_sec_sig >= 3600 and df_exec is not None and len(df_exec) >= 3 and "Close" in df_exec.columns:
            try:
                _btc_k = str(btc_df.index[_sig_idx_pos]) if (btc_df is not None and len(btc_df) >= 2) else ""
                _dvol_k = round(float(dvol_z), 3) if dvol_z is not None else None
                _strat_cache_key = (
                    str(_tf_exec),
                    id(self.strategy),
                    int(_sig_idx_pos),
                    int(len(df_exec)),
                    str(df_exec.index[_sig_idx_pos]),
                    round(float(df_exec["Close"].iloc[_sig_idx_pos]), 6),
                    _btc_k,
                    _dvol_k,
                )
            except Exception:
                _strat_cache_key = None
        _cached_strat_df = getattr(self, "_cached_strat_df", None)
        if (
            _strat_cache_key is not None
            and getattr(self, "_cached_strat_key", None) == _strat_cache_key
            and _cached_strat_df is not None
            and len(_cached_strat_df) == len(df_exec)
        ):
            df_strat = _cached_strat_df
        else:
            import inspect
            _gen_params = inspect.signature(self.strategy.generate_signals).parameters
            _gen_kwargs: dict[str, Any] = {}
            if btc_df is not None and "btc_df" in _gen_params:
                _gen_kwargs["btc_df"] = btc_df
            if dvol_z is not None and "dvol_zscore" in _gen_params:
                _gen_kwargs["dvol_zscore"] = dvol_z
            if _gen_kwargs:
                try:
                    df_strat = self.strategy.generate_signals(df_exec, **_gen_kwargs)
                except TypeError:
                    df_strat = self.strategy.generate_signals(df_exec)
            else:
                df_strat = self.strategy.generate_signals(df_exec)
            if _strat_cache_key is not None and df_strat is not None and len(df_strat) == len(df_exec):
                self._cached_strat_key = _strat_cache_key
                self._cached_strat_df = df_strat
        _live_bar_raw = df_exec.iloc[-1] if (df_exec is not None and len(df_exec) > 0) else df_strat.iloc[-1]
        if len(df_strat) < 2:
            _sig_idx_pos = -1
        curr = df_strat.iloc[_sig_idx_pos]
        _closed_bar_px = float(_live_bar_raw["Close"])
        current_price = self._fetch_live_mark_price(_closed_bar_px)
        bar_open = float(_live_bar_raw.get("Open", _closed_bar_px))
        bar_high = max(float(_live_bar_raw.get("High", _closed_bar_px)), current_price)
        bar_low = min(float(_live_bar_raw.get("Low", _closed_bar_px)), current_price)
        _prev_px = float(getattr(self, "last_price", 0.0) or 0.0)
        _tf_jump_caps = {"1m": 0.08, "3m": 0.08, "5m": 0.10, "15m": 0.12, "1h": 0.15, "4h": 0.25, "1d": 0.35}
        _jump_cap = float(getattr(self.strategy, "max_bar_jump_pct", 0.0) or _tf_jump_caps.get(str(_tf_exec).lower(), 0.08))
        _in_pos_sl_breached = (
            self.position_side in ("LONG", "SHORT")
            and abs(float(self.position)) > 0.0
            and float(getattr(self, "active_stop_loss", 0.0) or 0.0) > 0.0
            and (
                (current_price <= self.active_stop_loss)
                if self.position_side == "LONG"
                else (current_price >= self.active_stop_loss)
            )
        )
        if _prev_px > 0 and abs(current_price - _prev_px) / _prev_px > _jump_cap:
            if _in_pos_sl_breached:
                self._jump_guard_streak = 2
            else:
                _last_jg_px = float(getattr(self, "_jump_guard_last_px", 0.0) or 0.0)
                _same_dir_cascade = _last_jg_px > 0 and ((current_price - _prev_px) * (_last_jg_px - _prev_px) > 0)
                if (_last_jg_px > 0 and abs(current_price - _last_jg_px) / _last_jg_px <= 0.01) or _same_dir_cascade:
                    self._jump_guard_streak = int(getattr(self, "_jump_guard_streak", 0) or 0) + 1
                    self._jump_guard_last_px = current_price
                else:
                    self._jump_guard_last_px = current_price
                    self._jump_guard_streak = 1
            if self._jump_guard_streak < 2:
                self.log(
                    f"⚠️ [PRICE_JUMP_GUARD] {self.symbol} 單輪跳價過大 ({_prev_px:.2f} -> {current_price:.2f}, cap={_jump_cap*100:.0f}%)，暫跳過一次待確認"
                )
                return
            self._jump_guard_streak = 0
            self._jump_guard_last_px = 0.0
        else:
            self._jump_guard_streak = 0
            self._jump_guard_last_px = 0.0
        curr_bar_ts = df_strat.index[_sig_idx_pos]
        is_new_bar = (self._last_bar_ts is None) or (curr_bar_ts != self._last_bar_ts)
        if is_new_bar:
            if self._last_bar_ts is not None:
                if self._post_exit_cooldown > 0:
                    self._post_exit_cooldown -= 1
                if self.position_side != "FLAT":
                    self._bars_held += 1
            self._last_bar_ts = curr_bar_ts
        if self.position_side != "FLAT" and getattr(self, "_entry_bar_ts", None):
            try:
                _tf_map = {
                    "1m": 60, "3m": 180, "5m": 300, "15m": 900, "30m": 1800,
                    "1h": 3600, "2h": 7200, "4h": 14400, "6h": 21600, "12h": 43200, "1d": 86400,
                }
                _tf_sec = _tf_map.get(str(getattr(self, "exec_timeframe", "") or "").strip().lower(), 0)
                if _tf_sec > 0:
                    _c_dt = curr_bar_ts.to_pydatetime() if hasattr(curr_bar_ts, "to_pydatetime") else (
                        curr_bar_ts if isinstance(curr_bar_ts, datetime) else datetime.fromisoformat(str(curr_bar_ts).replace("Z", "+00:00"))
                    )
                    _e_raw = self._entry_bar_ts
                    _e_dt = _e_raw.to_pydatetime() if hasattr(_e_raw, "to_pydatetime") else (
                        _e_raw if isinstance(_e_raw, datetime) else datetime.fromisoformat(str(_e_raw).replace("Z", "+00:00"))
                    )
                    if _c_dt.tzinfo is None:
                        _c_dt = _c_dt.replace(tzinfo=timezone.utc)
                    if _e_dt.tzinfo is None:
                        _e_dt = _e_dt.replace(tzinfo=timezone.utc)
                    _elapsed_bars = int(max(0.0, (_c_dt - _e_dt).total_seconds()) // _tf_sec)
                    if _elapsed_bars > int(self._bars_held or 0):
                        self._bars_held = _elapsed_bars
            except Exception as _bh_exc:
                _logger.debug("bars_held timestamp reconciliation skipped: %s", _bh_exc)
        if self._bcave_last_bar_ts != curr_bar_ts:
            _prev_bc = float(getattr(self, "_bcave_prev_close", 0.0) or 0.0)
            if _prev_bc <= 0.0 and len(df_strat) >= 2:
                _prev_bc = float(df_strat["Close"].iloc[-2] or 0.0)
            _bar_ret = ((current_price - _prev_bc) / _prev_bc) if _prev_bc > 0.0 else 0.0
            self.last_bcave_status = self.bcave_detector.update(_bar_ret)
            self._bcave_last_bar_ts = curr_bar_ts
            self._bcave_prev_close = current_price
        self.last_price = current_price
        self._accrue_paper_funding_if_due(curr_bar_ts, current_price, curr)
        try:
            _fdt = None
            if hasattr(curr_bar_ts, "to_pydatetime"):
                _fdt = curr_bar_ts.to_pydatetime()
            elif isinstance(curr_bar_ts, datetime):
                _fdt = curr_bar_ts
            elif isinstance(curr_bar_ts, (int, float)) and not isinstance(curr_bar_ts, bool):
                _ts_num = float(curr_bar_ts)
                if _ts_num > 1e12:
                    _ts_num /= 1000.0
                _fdt = datetime.fromtimestamp(_ts_num, tz=timezone.utc)
            elif isinstance(curr_bar_ts, str) and curr_bar_ts.strip():
                _fts = curr_bar_ts.strip()
                if _fts.endswith("Z"):
                    _fts = _fts[:-1] + "+00:00"
                _fdt = datetime.fromisoformat(_fts)
            if _fdt is not None:
                if _fdt.tzinfo is None:
                    _fdt = _fdt.replace(tzinfo=timezone.utc)
                else:
                    _fdt = _fdt.astimezone(timezone.utc)
                self._last_funding_slot = int(_fdt.timestamp() // (8 * 3600))
        except Exception as _fdt_exc:
            _logger.debug("Funding slot update skipped (%r): %s", curr_bar_ts, _fdt_exc)
        _raw_sig_f = float(curr["signal"])
        if self._locked_dir_until_reset != 0:
            if abs(_raw_sig_f) < 0.15 or (_raw_sig_f * self._locked_dir_until_reset < 0):
                self._locked_dir_until_reset = 0
        _sig_thr = float(getattr(self.strategy, "min_signal_threshold", 0.15) or 0.15)
        raw_signal = 1 if _raw_sig_f >= _sig_thr else (-1 if _raw_sig_f <= -_sig_thr else 0)
        _atr_raw = curr.get("ATR", 0.0) if "ATR" in curr.index else 0.0
        _atr_pct_raw = curr.get("ATR_PCT", 0.0) if "ATR_PCT" in curr.index else 0.0
        if _atr_raw and float(_atr_raw) > 0:
            atr = float(_atr_raw)
        elif _atr_pct_raw and float(_atr_pct_raw) > 0:
            atr = float(_atr_pct_raw) * current_price
        else:
            _fb_atr = 0.0
            try:
                _hc = "High" if "High" in df_strat.columns else ("high" if "high" in df_strat.columns else "")
                _lc = "Low" if "Low" in df_strat.columns else ("low" if "low" in df_strat.columns else "")
                _cc = "Close" if "Close" in df_strat.columns else ("close" if "close" in df_strat.columns else "")
                if _hc and _lc and _cc and len(df_strat) >= 2:
                    _hs = _pd.to_numeric(df_strat[_hc], errors="coerce")
                    _ls = _pd.to_numeric(df_strat[_lc], errors="coerce")
                    _cs = _pd.to_numeric(df_strat[_cc], errors="coerce")
                    _pc = _cs.shift(1)
                    _tr = _pd.concat([(_hs - _ls).abs(), (_hs - _pc).abs(), (_ls - _pc).abs()], axis=1).max(axis=1)
                    _fb_val = float(_tr.ewm(alpha=1.0 / 14.0, min_periods=1, adjust=False).mean().iloc[-1])
                    if math.isfinite(_fb_val) and _fb_val > 0.0:
                        _fb_atr = _fb_val
            except Exception as _atr_fb_exc:
                _logger.debug("Fallback Wilder ATR calculation failed: %s", _atr_fb_exc)
            atr = _fb_atr if _fb_atr > 0.0 else (current_price * 0.004)

        if _bypass_regime or df_high is None:
            regime_info = {"regime": "STRATEGY_MANAGED", "sizing_multiplier": 1.0, "allow_long": True, "allow_short": True}
            signal = raw_signal
        else:
            regime_info = self.regime_filter.detect_regime(df_high)
            signal = self.regime_filter.filter_micro_signal(raw_signal, regime_info)

        try:
            from crypto_trading.instruments import get_instrument_spec
            _spec = getattr(self, "instrument_spec", None) or get_instrument_spec(self.symbol)
            _min_qty = float(_spec.min_quantity)
        except Exception:
            _min_qty = 1e-6
        if self.position_side != "FLAT" and abs(float(self.position)) < _min_qty:
            self._reset_flat_state()

        total_equity = self.get_equity(current_price)
        self.risk_manager.update_capital(total_equity)
        _now_eq_ts = time.monotonic()
        _last_eq_rec = float(getattr(self, "_last_equity_record_mono", 0.0) or 0.0)
        if _last_eq_rec <= 0.0 or (_now_eq_ts - _last_eq_rec) >= 300.0 or os.getenv("PYTEST_CURRENT_TEST"):
            try:
                self.sync.record_equity(total_equity, self.balance_usdt, total_equity - self.balance_usdt)
                self._last_equity_record_mono = _now_eq_ts
            except Exception as _exc:
                _logger.debug('Suppressed non-fatal exception: %s', _exc)

        if str(getattr(self, "strategy_execution_mode", "") or "").upper() == "CONTINUOUS_REBALANCE_MAKER":
            self._step_continuous_rebalance(
                raw_target_weight=_raw_sig_f,
                current_price=current_price,
                atr=atr,
                total_equity=total_equity,
                min_qty=_min_qty,
                max_notional_usdt=max_notional_usdt,
                free_balance_usdt=free_balance_usdt,
            )
            return
        _disc_qty = float(self.position or 0.0)
        _disc_signed = _disc_qty if self.position_side == "LONG" else (-_disc_qty if self.position_side == "SHORT" else 0.0)
        self._last_raw_strategy_weight = ((_disc_signed * current_price) / total_equity) if total_equity > 1e-9 else 0.0
        self._signal_warmed = True
        _pstate = None
        _pyramider = None
        if (
            self.position_side == "SHORT"
            and self.position >= _min_qty
            and self.entry_price > 0
            and getattr(self.strategy, "enable_crash_short_pyramider", False)
        ):
            try:
                from crypto_trading.floating_profit_pyramider import (
                    FloatingProfitPyramider,
                    PyramidState,
                    commit_tiered_stop_fill,
                    evaluate_tiered_stops,
                )
                _pstate = getattr(self, "_pyramid_state", None)
                if _pstate is None or _pstate.initial_equity <= 0.0:
                    _pstate = PyramidState(
                        level=int(getattr(self, "pyramid_level", 0) or 0),
                        initial_equity=float(getattr(self, "pyramid_initial_equity", 0.0) or self.balance_usdt or 10000.0),
                        last_trigger_px=float(getattr(self, "pyramid_last_trigger_px", 0.0) or self.entry_price),
                        peak_favorable_px=float(getattr(self, "_peak_favorable_px", 0.0) or current_price),
                        base_qty=float(self.position),
                    )
                    self._pyramid_state = _pstate
                elif _pstate.base_qty <= 0.0:
                    _pstate.base_qty = max(0.0, float(self.position) - float(_pstate.addon_qty or 0.0))
                _pyr_is_active = int(getattr(_pstate, "level", 0) or 0) > 0 or float(getattr(_pstate, "addon_qty", 0.0) or 0.0) > 0.0
                self.pyramid_managed_stop = bool(_pyr_is_active)
                _pyramider = FloatingProfitPyramider()
                _st_dec = evaluate_tiered_stops(
                    mark_px=current_price,
                    avg_entry_px=self.entry_price,
                    total_qty=self.position,
                    realized_balance=float(self.balance_usdt),
                    atr=atr,
                    state=_pstate,
                    cfg=_pyramider.cfg,
                    committed_margin_usdt=max(0.0, float(getattr(self, "_external_committed_margin_usdt", 0.0) or 0.0)),
                )
                self._peak_favorable_px = _pstate.peak_favorable_px
                if _pstate.latched_base_sl > 0.0:
                    _raw_max_sl_pct = float(getattr(self.strategy, "max_stop_loss_pct", 0.015) or 0.015)
                    if _pstate.level == 0 and _pstate.addon_qty <= 0.0:
                        _eff_initial_sl_pct = min(_raw_max_sl_pct, 0.015) if _raw_max_sl_pct > 0.0 else 0.015
                        _base_cap_sl = min(float(_pstate.latched_base_sl), float(self.entry_price) * (1.0 + _eff_initial_sl_pct))
                        if self.active_stop_loss <= 0.0 or _base_cap_sl < self.active_stop_loss:
                            self.active_stop_loss = _base_cap_sl
                    else:
                        self.active_stop_loss = float(_pstate.latched_base_sl)
                _initial_sl_hit = (
                    _pstate.level == 0
                    and _pstate.addon_qty <= 0.0
                    and self.active_stop_loss > 0.0
                    and current_price >= self.active_stop_loss
                )
                if (_st_dec["action"] == "STOP_ALL" or _initial_sl_hit) and self.position >= _min_qty:
                    _sl_reason_px = self.active_stop_loss if _initial_sl_hit else _st_dec["base_sl"]
                    if self.execute_order(
                        "BUY",
                        self.position,
                        current_price,
                        reason=f"P107 分層全平止損 (base_sl={_sl_reason_px:.2f})",
                        reduce_only=True,
                        prefer_maker=False,
                    ) is not False:
                        self._record_close_state("SHORT")
                        if getattr(self.strategy, "enable_crash_short_pyramider", False):
                            self._post_exit_cooldown = 0
                            self._locked_dir_until_reset = 0
                        return
                elif _st_dec["action"] == "STOP_ADDON_ONLY" and float(_st_dec["delta_qty"]) >= _min_qty:
                    if self.execute_order(
                        "BUY",
                        float(_st_dec["delta_qty"]),
                        current_price,
                        reason=f"P107 分層減倉止盈加碼部位 (base_sl={_st_dec['base_sl']:.2f})",
                        reduce_only=True,
                        prefer_maker=False,
                    ) is not False:
                        commit_tiered_stop_fill(_pstate, action="STOP_ADDON_ONLY", filled_qty=float(_st_dec["delta_qty"]), mark_px=current_price)
                        self.pyramid_level = _pstate.level
                        self.pyramid_last_trigger_px = _pstate.last_trigger_px
                        if _pstate.latched_base_sl > 0.0:
                            self.active_stop_loss = float(_pstate.latched_base_sl)
                        return
            except Exception as _tier_exc:
                self.log(f"[P107_TIERED_STOP_WARN] {_tier_exc}")

        _partial_tp_mult = float(getattr(self.strategy, "partial_tp_atr_mult", 0.0) or 0.0)
        _use_intrabar = (self._entry_bar_ts is None) or (curr_bar_ts != self._entry_bar_ts)
        if self.position_side in ("LONG", "SHORT") and self.position >= _min_qty and self.entry_price > 0 and not (self.position_side == "SHORT" and getattr(self, "pyramid_managed_stop", False)):
            if self._manage_open_position(
                side=self.position_side,
                current_price=current_price,
                bar_high=bar_high,
                bar_low=bar_low,
                atr=atr,
                min_qty=_min_qty,
                partial_tp_mult=_partial_tp_mult,
                use_intrabar=_use_intrabar,
                bar_open=bar_open,
            ):
                return
            if hasattr(self, "ratchet_trendline_stop"):
                self.ratchet_trendline_stop(self.position_side, current_price, atr, curr)

        if (
            self.position_side == "SHORT"
            and self.position >= _min_qty
            and self.entry_price > 0
            and getattr(self.strategy, "enable_crash_short_pyramider", False)
        ):
            try:
                from crypto_trading.floating_profit_pyramider import (
                    FloatingProfitPyramider,
                    PyramidState,
                    commit_tiered_stop_fill,
                    evaluate_tiered_stops,
                )
                if _pstate is None:
                    _pstate = getattr(self, "_pyramid_state", None)
                if _pstate is None or _pstate.initial_equity <= 0.0:
                    _pstate = PyramidState(
                        level=int(getattr(self, "pyramid_level", 0) or 0),
                        initial_equity=float(getattr(self, "pyramid_initial_equity", 0.0) or self.balance_usdt or 10000.0),
                        last_trigger_px=float(getattr(self, "pyramid_last_trigger_px", 0.0) or self.entry_price),
                        peak_favorable_px=float(getattr(self, "_peak_favorable_px", 0.0) or current_price),
                        base_qty=float(self.position),
                    )
                    self._pyramid_state = _pstate
                if _pyramider is None:
                    _pyramider = FloatingProfitPyramider()
                _oi_flush = float(curr.get("oi_flush_pct", 0.0) or 0.0) if hasattr(curr, "get") else 0.0
                _skew_z = float(curr.get("skew_25d_zscore", 0.0) or 0.0) if hasattr(curr, "get") else 0.0
                _fr_8h = float((curr.get("funding_rate_8h") if curr.get("funding_rate_8h") is not None else curr.get("funding_rate", 0.0)) or 0.0) if hasattr(curr, "get") else 0.0
                if not math.isfinite(_fr_8h):
                    _fr_8h = 0.0
                _ext_comm = max(0.0, float(getattr(self, "_external_committed_margin_usdt", 0.0) or 0.0))
                _pdec = _pyramider.evaluate(
                    mark_px=current_price,
                    avg_entry_px=self.entry_price,
                    qty=self.position,
                    realized_balance=float(self.balance_usdt),
                    state=_pstate,
                    oi_flush_pct=_oi_flush,
                    skew_25d_zscore=_skew_z,
                    committed_margin_usdt=_ext_comm,
                    funding_rate_8h=_fr_8h,
                )
                self._peak_favorable_px = _pstate.peak_favorable_px
                if _pdec["action"] == "DELEVERAGE" and float(_pdec["delta_qty"]) >= _min_qty:
                    _dq = float(_pdec["delta_qty"])
                    if self.execute_order(
                        "BUY",
                        _dq,
                        current_price,
                        reason=f"P104 緊急強平保護減倉 ({_pdec['reason']})",
                        reduce_only=True,
                        prefer_maker=False,
                    ) is not False:
                        _pstate.addon_qty = max(0.0, float(_pstate.addon_qty or 0.0) - _dq)
                        return
                elif _pdec["action"] == "ADD_SHORT" and self._entry_bar_ts != curr_bar_ts:
                    _add_qty = float(_pdec["delta_qty"])
                    _pyr_max_lev = float(getattr(_pyramider.cfg, "max_leverage", 6.2) or 6.2)
                    if current_price > 0:
                        _p444_pyr_tot_lev = max(0.5, float(os.getenv("CRYPTO_PYRAMID_MAX_TOTAL_LEVERAGE", "2.5") or "2.5"))
                        _p444_eq = max(0.0, float(self.balance_usdt or 0.0))
                        _p444_cur_notional = float(self.position) * float(current_price)
                        _p444_rem_notional = max(0.0, (_p444_eq * _p444_pyr_tot_lev) - _p444_cur_notional)
                        _add_qty = min(_add_qty, _p444_rem_notional / current_price)
                        if max_notional_usdt is not None:
                            _add_qty = min(_add_qty, max(0.0, float(max_notional_usdt) / current_price))
                        if free_balance_usdt is not None and float(free_balance_usdt) >= 0:
                            _add_qty = min(_add_qty, max(0.0, (float(free_balance_usdt) * _pyr_max_lev * 0.90) / current_price))
                        if self.execution_mode in ("BITUNIX_LIVE", "BINANCE_TESTNET") and hasattr(self.risk_manager, "verify_exchange_liquidation_price"):
                            _ex_liq = getattr(self, "exchange_liq_price", None)
                            _live_cli = getattr(self, "bitunix_client", None) or getattr(self, "exchange_adapter", None)
                            if _ex_liq is None and _live_cli is not None and hasattr(_live_cli, "fetch_positions"):
                                try:
                                    _live_pos = _live_cli.fetch_positions() or []
                                    _norm_self = str(self.symbol or "").replace("/", "").upper()
                                    for _lp in _live_pos:
                                        if str(_lp.get("symbol") or "").replace("/", "").upper() == _norm_self:
                                            _lp_liq = float(_lp.get("liquidation_price") or 0.0)
                                            if _lp_liq > 0.0:
                                                self.exchange_liq_price = _lp_liq
                                                _ex_liq = _lp_liq
                                                break
                                except Exception as _liq_exc:
                                    _logger.debug("exchange liquidation price fetch skipped: %s", _liq_exc)
                            _liq_chk = self.risk_manager.verify_exchange_liquidation_price(
                                entry_price=float(getattr(self, "entry_price", current_price) or current_price),
                                stop_loss_price=float(getattr(self, "active_stop_loss", current_price * 1.08) or (current_price * 1.08)),
                                side="SHORT",
                                exchange_liq_price=_ex_liq,
                            )
                            _liq_ok = bool(_liq_chk.get("allowed", False)) if isinstance(_liq_chk, dict) else bool(getattr(_liq_chk, "allowed", False))
                            if not _liq_ok:
                                _add_qty = 0.0
                    if _add_qty >= _min_qty:
                        _prev_pos = float(self.position)
                        if self.execute_order(
                            "SELL",
                            _add_qty,
                            current_price,
                            reason=f"P104 浮盈滾倉加空 ({_pdec['reason']})",
                            reduce_only=False,
                            prefer_maker=False,
                            skip_no_trade_band=True,
                        ) is not False:
                            _actual_added = max(0.0, float(self.position) - _prev_pos) or _add_qty
                            _pstate.level += 1
                            _pstate.addon_qty = float(_pstate.addon_qty or 0.0) + _actual_added
                            _pstate.last_trigger_px = current_price
                            self.pyramid_level = _pstate.level
                            self.pyramid_last_trigger_px = current_price
                            self.pyramid_initial_equity = _pstate.initial_equity
                            self.pyramided = True
                            self.pyramid_managed_stop = True
                            self.active_take_profit = 0.0
                            evaluate_tiered_stops(
                                mark_px=current_price,
                                avg_entry_px=self.entry_price,
                                total_qty=self.position,
                                realized_balance=float(self.balance_usdt),
                                atr=atr,
                                state=_pstate,
                                cfg=_pyramider.cfg,
                                committed_margin_usdt=_ext_comm,
                            )
                            if _pstate.latched_base_sl > 0.0:
                                self.active_stop_loss = float(_pstate.latched_base_sl)
                            return
            except Exception as _pyr_exc:
                self.log(f"[P104_PYRAMIDER_WARN] {_pyr_exc}")
        elif (
            self.position_side == "LONG"
            and self.position >= _min_qty
            and self.entry_price > 0
            and getattr(self.strategy, "enable_pyramiding", False)
            and not getattr(self, "pyramided", False)
            and self._entry_bar_ts != curr_bar_ts
            and signal == 1
        ):
            _pyr_sl_val = float(getattr(self, "active_stop_loss", 0.0) or 0.0)
            if _pyr_sl_val >= self.entry_price * 1.0005:
                add_frac = float(getattr(self.strategy, "pyramid_add_fraction", 0.50) or 0.50)
                add_qty = self.position * add_frac
                pyr_caps = []
                if max_notional_usdt is not None and float(max_notional_usdt) > 0:
                    pyr_caps.append(float(max_notional_usdt))
                if free_balance_usdt is not None and float(free_balance_usdt) >= 0:
                    pyr_caps.append(float(free_balance_usdt) * 0.90)
                if pyr_caps and current_price > 0:
                    max_add_qty = max(0.0, min(pyr_caps) / current_price)
                    add_qty = min(add_qty, max_add_qty)
                if add_qty >= _min_qty:
                    if self.execute_order(
                        "BUY",
                        add_qty,
                        current_price,
                        reason="保本鎖後浮盈加碼 (Profit-Locked Pyramid)",
                        reduce_only=False,
                        prefer_maker=True,
                    ) is not False:
                        self.pyramided = True
                        if self.entry_price > 0:
                            self.active_stop_loss = max(float(getattr(self, "active_stop_loss", 0.0) or 0.0), self.entry_price * 1.0012)
                        return

        if (
            self.position_side in ("LONG", "SHORT")
            and self.position >= _min_qty
            and getattr(self.strategy, "hold_until_sl_tp", False)
        ):
            _max_hold = int(getattr(self.strategy, "max_hold_bars", 0) or 0)
            if _max_hold > 0 and self._bars_held >= _max_hold and not getattr(self, "pyramid_managed_stop", False):
                _closed_side = self.position_side
                _close_side = "SELL" if _closed_side == "LONG" else "BUY"
                if self.execute_order(
                    _close_side,
                    self.position,
                    current_price,
                    reason=f"持倉超時平倉 ({self._bars_held}/{_max_hold} bars)",
                    reduce_only=True,
                    prefer_maker=True,
                ) is not False:
                    if self.position_side == "FLAT":
                        self._record_close_state(_closed_side)
                    return

        _exit_sig = int(curr.get("exit_signal", 0) or 0) if "exit_signal" in curr.index else 0
        _allow_donchian_exit = int(getattr(self, "_bars_held", 0) or 0) >= 1
        if self.position_side == "LONG" and self.position >= _min_qty and _exit_sig == 1 and _allow_donchian_exit:
            if self.execute_order(
                "SELL",
                self.position,
                current_price,
                reason="策略通道離場信號 (Donchian Exit)",
                reduce_only=True,
                prefer_maker=True,
                urgent_exit=False,
            ) is not False:
                self._record_close_state("LONG")
                return
        if self.position_side == "SHORT" and self.position >= _min_qty and _exit_sig == -1 and _allow_donchian_exit and not getattr(self, "pyramid_managed_stop", False):
            if self.execute_order(
                "BUY",
                self.position,
                current_price,
                reason="策略通道離場信號 (Donchian Exit)",
                reduce_only=True,
                prefer_maker=True,
                urgent_exit=False,
            ) is not False:
                self._record_close_state("SHORT")
                return
        if self.position_side == "LONG" and self.position >= _min_qty and signal == -1:
            if self.execute_order(
                "SELL",
                self.position,
                current_price,
                reason="策略反向空頭信號確認平多 (Maker-First 反手)",
                reduce_only=True,
                prefer_maker=True,
                urgent_exit=False,
            ) is not False:
                self._record_close_state("LONG")
                self._post_exit_cooldown = 0
                self._locked_dir_until_reset = 0
                self._last_entry_bar_ts = None
        if self.position_side == "SHORT" and self.position >= _min_qty and signal == 1 and not getattr(self, "pyramid_managed_stop", False):
            if self.execute_order(
                "BUY",
                self.position,
                current_price,
                reason="策略反向多頭信號確認平空 (Maker-First 反手)",
                reduce_only=True,
                prefer_maker=True,
                urgent_exit=False,
            ) is not False:
                self._record_close_state("SHORT")
                self._post_exit_cooldown = 0
                self._locked_dir_until_reset = 0
                self._last_entry_bar_ts = None

        _ambush_triggered = False
        _ambush_px = 0.0
        _ambush_scale = 1.0
        if (
            signal == 0
            and self.position_side == "FLAT"
            and self._post_exit_cooldown == 0
            and self._last_entry_bar_ts != curr_bar_ts
            and len(df_strat) >= 2
            and "ambush_dir" in df_strat.columns
        ):
            _prev_bar = df_strat.iloc[-2]
            _a_dir = int(_prev_bar.get("ambush_dir", 0) or 0)
            _a_px = float(_prev_bar.get("ambush_limit_price", 0.0) or 0.0)
            _a_sz = float(_prev_bar.get("ambush_size", 1.0) or 1.0)
            _pen = 0.0002
            if _a_dir == 1 and _a_px > 0 and bar_low <= _a_px * (1.0 - _pen) and self._locked_dir_until_reset != 1:
                signal = 1
                _ambush_triggered = True
                _ambush_px = _a_px
                _ambush_scale = max(0.5, min(2.0, _a_sz))
            elif _a_dir == -1 and _a_px > 0 and bar_high >= _a_px * (1.0 + _pen) and self._locked_dir_until_reset != -1:
                signal = -1
                _ambush_triggered = True
                _ambush_px = _a_px
                _ambush_scale = max(0.5, min(2.0, _a_sz))
        if (
            signal == 0
            and self.exchange_adapter is not None
            and self.position_side == "FLAT"
            and self._post_exit_cooldown == 0
            and self._last_entry_bar_ts != curr_bar_ts
            and "ambush_dir" in curr.index
        ):
            _cur_a_dir = int(curr.get("ambush_dir", 0) or 0)
            _cur_a_px = float(curr.get("ambush_limit_price", 0.0) or 0.0)
            _cur_a_sz = float(curr.get("ambush_size", 1.0) or 1.0)
            if _cur_a_dir == 1 and 0 < _cur_a_px <= current_price * 0.9995 and self._locked_dir_until_reset != 1:
                signal = 1
                _ambush_triggered = True
                _ambush_px = _cur_a_px
                _ambush_scale = max(0.5, min(2.0, _cur_a_sz))
            elif _cur_a_dir == -1 and _cur_a_px >= current_price * 1.0005 and self._locked_dir_until_reset != -1:
                signal = -1
                _ambush_triggered = True
                _ambush_px = _cur_a_px
                _ambush_scale = max(0.5, min(2.0, _cur_a_sz))

        _can_open_fresh = (
            self._post_exit_cooldown == 0
            and self._last_entry_bar_ts != curr_bar_ts
            and (self._locked_dir_until_reset == 0 or signal != self._locked_dir_until_reset)
        )
        if signal in (1, -1) and self.position_side == "FLAT" and _can_open_fresh:
            _row_style = str(curr.get("entry_style", "") or "").strip().lower() if hasattr(curr, "get") else ""
            _entry_style = _row_style or str(getattr(self.strategy, "entry_style", "") or "").strip().lower()
            _allow_taker_always = os.getenv("CRYPTO_ALLOW_CRASH_TAKER_ALWAYS", "false").strip().lower() in ("1", "true", "yes", "on")
            _has_extreme_crash_bar = (signal == -1 and atr > 0 and (bar_open - current_price) >= 1.5 * atr)
            _is_crash_taker = (
                not (_ambush_triggered and _ambush_px > 0)
                and (
                    _has_extreme_crash_bar
                    or (_allow_taker_always and _entry_style == "taker_ioc_crash")
                )
            )
            _prefer_maker = not _is_crash_taker

            import math as _cost_math
            _has_edge = ("expected_edge" in curr.index) and _pd.notna(curr["expected_edge"])
            _edge_val = float("nan")
            if _has_edge:
                try:
                    _edge_val = float(curr["expected_edge"])
                except (TypeError, ValueError):
                    _edge_val = float("nan")
            if not _cost_math.isfinite(_edge_val):
                _edge_mult = float(
                    getattr(self.strategy, "tp_atr_mult", 0.0)
                    or getattr(self.strategy, "expected_edge_atr_mult", 2.0)
                    or 2.0
                )
                if _edge_mult <= 0.0:
                    _edge_mult = 2.0
                _edge_val = (atr / max(current_price, 1e-9)) * _edge_mult
            from crypto_trading.execution_cost_filter import evaluate_usdt_cost_barrier
            _raw_fr8 = 0.0001
            if hasattr(curr, "get"):
                for _fr_k in ("FUNDING_RATE_8H", "funding_rate"):
                    try:
                        _cand_fr = float(curr.get(_fr_k))
                        if _cost_math.isfinite(_cand_fr):
                            _raw_fr8 = _cand_fr
                            break
                    except (TypeError, ValueError):
                        continue
            _dir_funding = max(0.0, _raw_fr8 if signal > 0 else -_raw_fr8)
            if (not _prefer_maker) and (not _is_crash_taker):
                _prefer_maker = True
            _cost_dec = evaluate_usdt_cost_barrier(
                expected_return=_edge_val,
                entry_mode="maker" if _prefer_maker else "taker",
                exit_mode="maker" if _prefer_maker else "taker",
                funding=_dir_funding,
                exchange=getattr(self, "exchange_name", "binance"),
                max_fee_to_gross_ratio=(None if _is_crash_taker else 0.35),
            )
            if (not _cost_dec.trade_allowed) and (not _prefer_maker) and (not _is_crash_taker):
                _maker_try = evaluate_usdt_cost_barrier(
                    expected_return=_edge_val,
                    entry_mode="maker",
                    exit_mode="maker",
                    funding=_dir_funding,
                    exchange=getattr(self, "exchange_name", "binance"),
                    max_fee_to_gross_ratio=0.35,
                )
                if _maker_try.trade_allowed:
                    _prefer_maker = True
                    _cost_dec = _maker_try
            if not _cost_dec.trade_allowed:
                self.log(f"⛔ [成本門檻攔截] {self.symbol}: {_cost_dec.reason}")
                return
            from crypto_trading.risk_manager import (
                RiskManager as _KBRiskManager,
                compute_ewma_garch_vol_scale as _kb_ewma_garch_scale,
                compute_funding_oi_crowding_scale as _kb_funding_oi_scale,
                compute_hmm_posterior_throttle as _kb_hmm_throttle,
                load_crypto_kb_runtime_rules as _load_ckb_rules,
            )
            _oi_chg_raw = 0.0
            if hasattr(curr, "get"):
                try:
                    _oi_v = float(curr.get("oi_flush_pct", 0.0) or 0.0)
                    if _cost_math.isfinite(_oi_v):
                        _oi_chg_raw = _oi_v
                except (TypeError, ValueError):
                    _oi_chg_raw = 0.0
            _kb_crowd_ok, _kb_crowd_scale, _kb_crowd_reason = _kb_funding_oi_scale(
                signal, _raw_fr8, oi_change_pct=_oi_chg_raw
            )
            if not _kb_crowd_ok:
                self.log(f"⛔ [KB 資金費率/OI擁擠攔截] {self.symbol}: {_kb_crowd_reason}")
                return
            _kb_slip_bps = 1.5 if _prefer_maker else 5.0
            _cost_fn = getattr(self.risk_manager, "evaluate_kb_execution_cost", _KBRiskManager.evaluate_kb_execution_cost)
            _kb_cost = _cost_fn(
                _edge_val,
                entry_mode="maker" if _prefer_maker else "taker",
                exit_mode="maker" if _prefer_maker else "taker",
                funding_rate_8h=_dir_funding,
                slippage_bps=_kb_slip_bps,
            )
            if not _kb_cost["allowed"]:
                self.log(f"⛔ [KB 滑點成本攔截] {self.symbol}: {_kb_cost['reason']}")
                return
            _hmm_p_raw = 0.0
            if hasattr(curr, "get"):
                for _hk in ("hmm_p_high_vol", "HMM_P_HIGH_VOL", "p_high_vol"):
                    try:
                        _hv = float(curr.get(_hk))
                        if _cost_math.isfinite(_hv):
                            _hmm_p_raw = max(0.0, min(1.0, _hv))
                            break
                    except (TypeError, ValueError):
                        continue
            _ckb_cfg = _load_ckb_rules()
            _hmm_scale = _kb_hmm_throttle(_hmm_p_raw, min_scale=float(_ckb_cfg.get("hmm_high_vol_min_scale", 0.25) or 0.25)) if _hmm_p_raw > 0.0 else 1.0
            _vol_scale = 1.0
            if df_exec is not None and "Close" in df_exec.columns and len(df_exec) >= 15:
                try:
                    _ret_win = df_exec["Close"].astype(float).pct_change().dropna().tail(90).tolist()
                    _vol_scale = float(_kb_ewma_garch_scale(_ret_win, max_scale=1.0).get("vol_scale", 1.0) or 1.0)
                except Exception:
                    _vol_scale = 1.0

            _meta_p = float(curr.get("meta_prob", 0.58) or 0.58) if hasattr(curr, "get") else 0.58
            if not _cost_math.isfinite(_meta_p):
                _meta_p = 0.58
            _payoff_r = float(getattr(self.strategy, "tp_atr_mult", 0.0) or 0.0) / max(0.5, float(getattr(self.strategy, "sl_atr_mult", 2.0) or 2.0))
            if _payoff_r <= 0.0:
                _payoff_r = 2.5
            _kelly_n = max(15, len(getattr(self, "_closed_trade_outcomes", ())))
            _kelly_f = self.risk_manager.compute_kl_shrunk_kelly_fraction(
                win_prob=max(0.05, min(0.95, _meta_p)),
                payoff_ratio=max(1.2, _payoff_r),
                n_samples=_kelly_n,
            )
            self.last_kelly_fraction = float(_kelly_f)
            _bcave = getattr(self, "last_bcave_status", {}) or {}
            _bcave_counter_alarm = bool(_bcave.get("alarm")) and (
                (_bcave.get("direction", 0) == -1 and signal == 1)
                or (_bcave.get("direction", 0) == 1 and signal == -1)
            )
            _bcave_mult = (0.5 if _bcave_counter_alarm else 1.0) * float(_hmm_scale) * float(_kb_crowd_scale) * float(_vol_scale)

            _lev_cap = float(getattr(self.strategy, "max_leverage_scale", 1.0) or 1.0)
            _eff_lev = float(abs(_raw_sig_f)) if getattr(self.strategy, "direct_vol_sizing", False) else 1.0
            notional_caps = []
            if max_notional_usdt is not None and float(max_notional_usdt) > 0:
                notional_caps.append(float(max_notional_usdt))
            if free_balance_usdt is not None and float(free_balance_usdt) >= 0:
                _margin_lev = max(1.0, _eff_lev, _lev_cap)
                notional_caps.append(float(free_balance_usdt) * _margin_lev * 0.90)

            if getattr(self.strategy, "direct_vol_sizing", False) and (not _ambush_triggered) and current_price > 0:
                if self.risk_manager.is_halted:
                    size = 0.0
                else:
                    _def_mult = 0.5 if getattr(self.risk_manager, "defensive_mode", False) else 1.0
                    _kelly_mult = 1.0 if _kelly_f > 0 else 0.75
                    _eff_cap = max(_lev_cap, float(getattr(self.strategy, "fast_crash_base_leverage", _lev_cap) or _lev_cap)) if (getattr(self.strategy, "enable_pyramiding", False) and signal == -1 and _is_crash_taker) else _lev_cap
                    _target_lev = min(abs(_raw_sig_f), _eff_cap) * _def_mult * _kelly_mult * _bcave_mult
                    size = (total_equity * _target_lev) / current_price
                if notional_caps and current_price > 0:
                    size = min(size, min(notional_caps) / current_price)
            else:
                pos_plan = self.risk_manager.calculate_position_size(current_price, atr)
                _regime_mult = max(0.35, min(1.25, float((regime_info or {}).get("sizing_multiplier", 1.0) or 1.0)))
                _kelly_scale = max(0.80, min(1.20, _kelly_f / 0.04)) if _kelly_f > 0 else 0.75
                size = float(pos_plan["size"]) * _regime_mult * _kelly_scale * _bcave_mult
                if notional_caps and current_price > 0:
                    cap_qty = min(notional_caps) / current_price
                    size = min(size, cap_qty)
                if _ambush_triggered:
                    size = size * _ambush_scale
                    if notional_caps and current_price > 0:
                        size = min(size, min(notional_caps) / current_price)
                elif abs(_raw_sig_f) > 0.0 and abs(_raw_sig_f) != 1.0:
                    size = size * max(0.35, min(2.0, abs(_raw_sig_f)))
                    if notional_caps and current_price > 0:
                        size = min(size, min(notional_caps) / current_price)
            if size > 0.0 and current_price > 0.0 and total_equity > 0.0:
                _p290_single_notional_pct = max(0.10, float(os.getenv("CRYPTO_MAX_SINGLE_SYMBOL_NOTIONAL_PCT", "0.45") or "0.45"))
                size = min(size, (total_equity * _p290_single_notional_pct) / current_price)
                _p290_max_trade_risk_pct = max(0.005, float(os.getenv("CRYPTO_MAX_SINGLE_TRADE_RISK_PCT", "0.012") or "0.012"))
                _p290_sl_mult = max(1.0, float(getattr(self.strategy, "sl_atr_mult", 3.0) or 3.0))
                _p290_max_sl_pct = max(0.01, float(getattr(self.strategy, "max_stop_loss_pct", 0.045) or 0.045))
                _p290_stop_dist = min(
                    (atr * _p290_sl_mult) if atr > 0.0 else (current_price * _p290_max_sl_pct),
                    current_price * _p290_max_sl_pct,
                )
                if _p290_stop_dist > 1e-9:
                    size = min(size, (total_equity * _p290_max_trade_risk_pct) / _p290_stop_dist)
            if size >= _min_qty:
                side = "BUY" if signal == 1 else "SELL"
                if _ambush_triggered and _ambush_px > 0:
                    _exec_px = _ambush_px
                    reason = f"Fib 0.618 限價埋伏做多 ({_exec_px:.2f})" if signal == 1 else f"Fib 0.382 限價埋伏做空 ({_exec_px:.2f})"
                elif _is_crash_taker:
                    _exec_px = current_price * (0.9975 if signal == -1 else 1.0025)
                    self.pending_limit_order = None
                    reason = f"P102 急殺突破保護價 IOC 追擊 ({_exec_px:.2f})"
                elif _entry_style == "post_only_maker_pullback" and atr > 0:
                    _pb_raw = curr.get("pullback_limit_price", current_price) if hasattr(curr, "get") else current_price
                    try:
                        _pb_cand = float(_pb_raw)
                    except (TypeError, ValueError):
                        _pb_cand = float(current_price)
                    if (
                        self.exchange_adapter is not None
                        and _pb_cand > 0.0
                        and math.isfinite(_pb_cand)
                    ):
                        _exec_px = min(float(current_price), _pb_cand) if signal == 1 else max(float(current_price), _pb_cand)
                    else:
                        _exec_px = current_price
                    reason = f"4h CTA Post-Only Maker 突破回踩 ({_exec_px:.2f})"
                else:
                    _exec_px = current_price
                    reason = "條件機率+技術指標達標做多" if signal == 1 else "條件機率+技術指標達標做空"
                if self.execute_order(side, size, _exec_px, reason=reason, prefer_maker=_prefer_maker) is not False:
                    if self.position_side in ("LONG", "SHORT") and self.entry_price > 0:
                        self.pending_limit_order = None
                        self._entry_bar_ts = curr_bar_ts
                        self._last_entry_bar_ts = curr_bar_ts
                        self._bars_held = 0
                        self._locked_dir_until_reset = 0
                        if self.position_side == "SHORT" and getattr(self.strategy, "enable_crash_short_pyramider", False):
                            from crypto_trading.floating_profit_pyramider import (
                                FloatingProfitPyramider,
                                PyramidState,
                                evaluate_tiered_stops,
                            )
                            _init_ps = PyramidState(
                                level=0,
                                initial_equity=float(total_equity or self.balance_usdt or 10000.0),
                                last_trigger_px=float(self.entry_price),
                                peak_favorable_px=float(self.entry_price),
                                base_qty=float(self.position),
                                addon_qty=0.0,
                            )
                            self._pyramid_state = _init_ps
                            self.pyramid_level = 0
                            self.pyramid_last_trigger_px = float(self.entry_price)
                            self.pyramid_initial_equity = float(_init_ps.initial_equity)
                            self.pyramid_managed_stop = False
                            self.active_take_profit = 0.0
                            evaluate_tiered_stops(
                                mark_px=current_price,
                                avg_entry_px=self.entry_price,
                                total_qty=self.position,
                                realized_balance=float(self.balance_usdt),
                                atr=atr,
                                state=_init_ps,
                                cfg=FloatingProfitPyramider().cfg,
                            )
                            self._peak_favorable_px = _init_ps.peak_favorable_px
                            if _init_ps.latched_base_sl > 0.0:
                                _raw_max_sl_pct = float(getattr(self.strategy, "max_stop_loss_pct", 0.015) or 0.015)
                                _eff_initial_sl_pct = min(_raw_max_sl_pct, 0.015) if _raw_max_sl_pct > 0.0 else 0.015
                                self.active_stop_loss = min(float(_init_ps.latched_base_sl), float(self.entry_price) * (1.0 + _eff_initial_sl_pct))
                        else:
                            self._init_or_ratchet_stops(self.position_side, self.entry_price, atr)
                            if hasattr(self, "apply_structural_chart_brackets"):
                                self.apply_structural_chart_brackets(self.position_side, self.entry_price, atr, curr)
                else:
                    if not (isinstance(self.pending_limit_order, dict) and self.pending_limit_order.get("state") == "ACKNOWLEDGED"):
                        self.pending_limit_order = None
        elif (
            signal == 0
            and raw_signal == 0
            and self.position_side != "FLAT"
            and self.position >= _min_qty
            and not getattr(self.strategy, "hold_until_sl_tp", False)
            and int(getattr(self, "_bars_held", 0) or 0) >= int(getattr(self.strategy, "min_holding_bars", 0) or 0)
        ):
            _closed_side = self.position_side
            close_side = "SELL" if _closed_side == "LONG" else "BUY"
            if self.execute_order(
                close_side,
                self.position,
                current_price,
                reason="策略離場信號",
                reduce_only=True,
                prefer_maker=True,
            ) is not False:
                self._record_close_state(_closed_side)

    def run_loop(self, iterations: int | None = None, sleep_sec: int = 2):
        """啟動監聽迴圈 (支援 iterations=None 無限常駐背景操盤)"""
        self.log("🤖 虛擬貨幣量化操盤機器人已啟動！")
        self.log(f"⚙️ 模式: {'【模擬沙盒交易 Paper Trading】' if self.is_paper else '【真實實盤交易 Live Trading】'}")
        self.log(f"💰 當前初始資金: {self.balance_usdt:.2f} USDT | 監控交易對: {self.symbol}")
        self.log("=" * 60)

        step_i = 0
        while True:
            step_i += 1
            if iterations is not None and step_i > iterations:
                break
            cycle_desc = f"Cycle {step_i}" + (f"/{iterations}" if iterations else "")
            self.log(f"--- 執行心跳檢測 {cycle_desc} ---")
            self.step()
            mark_p = float(getattr(self, "last_price", 0.0) or self.entry_price or 0.0)
            total_equity = self.get_equity(mark_p) if mark_p > 0 else self.balance_usdt
            self.log(
                f"📊 當前帳戶淨值: {total_equity:.2f} USDT | 倉位狀態: {self.position_side} ({self.position:.4f} {self.symbol})"
            )
            time.sleep(sleep_sec)

        self.log("✅ 機器人週期自檢完畢，處於隨時可常駐監聽狀態。")

if __name__ == "__main__":
    bot = CryptoTradingBot()
    bot.run_loop(iterations=None, sleep_sec=5)
