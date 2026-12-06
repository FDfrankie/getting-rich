import logging
import os
import time
from datetime import datetime, timezone
from typing import Any

from crypto_trading.config import DEFAULT_SYMBOL, INITIAL_BALANCE_USDT
from crypto_trading.settings import RISK_PARAMS, USDT_M_MAKER_FEE_PCT, USDT_M_TAKER_FEE_PCT
from crypto_trading.settings import TradingMode, get_settings
from crypto_trading.data_loader import CryptoDataLoader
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
            if tf in {"1m", "3m", "5m", "15m", "1h", "1d"}:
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
    """Whalley-Wilmott No-Trade Band: skip minor (<20%) same-side rebalance churn without blocking exits/SL."""
    if is_reduce_only or is_exit:
        return False
    cur = abs(float(current_qty))
    tgt = abs(float(target_qty))
    if cur <= 1e-12 or tgt <= 1e-12:
        return False
    rel_delta = abs(tgt - cur) / max(cur, 1e-9)
    return rel_delta < max(0.0, float(band_pct))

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
            import os as _os
            _prof = _os.getenv("CRYPTO_STRATEGY_PROFILE", "fib_condprob_3m").strip().lower()
            _resolved_strat = None
            if _prof in ("cta_trend_4h", "donchian_4h", "donchian_trend_4h", "cta_4h"):
                try:
                    from crypto_trading.strategies.donchian_trend_4h_strategy import DonchianTrend4hStrategy
                    _cta_tf = (str(exec_timeframe).strip().lower() if exec_timeframe else "") or "4h"
                    _resolved_strat = DonchianTrend4hStrategy(timeframe=_cta_tf)
                except Exception:
                    _resolved_strat = None
            elif _prof in ("regime_adaptive", "regime_adaptive_router", "regime_adaptive_4h"):
                try:
                    from crypto_trading.strategies.regime_adaptive_router import RegimeAdaptiveRouter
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
                    _resolved_strat = FibCondProbKLineStrategy(timeframe=_fib_tf, maker_mode=True)
                except Exception:
                    _resolved_strat = None
            elif _prof in ("institutional_3m", "router_3m"):
                try:
                    from crypto_trading.strategies.institutional_alpha_router import InstitutionalAlphaRouter
                    _resolved_strat = InstitutionalAlphaRouter(timeframe="3m", maker_mode=True)
                except Exception:
                    _resolved_strat = None
            elif _prof in ("condprob_3m", "condprob_5m", "condprob_15m", "condprob", "default", ""):
                try:
                    from crypto_trading.strategies.conditional_prob_rl_strategy import ConditionalProbRLStrategy
                    _c_tf_map = {"condprob_5m": "5m", "condprob_15m": "15m", "condprob_3m": "3m"}
                    _c_tf = (str(exec_timeframe).strip().lower() if exec_timeframe else "") or _c_tf_map.get(_prof, "3m")
                    _resolved_strat = ConditionalProbRLStrategy(timeframe=_c_tf, maker_mode=True)
                except Exception:
                    _resolved_strat = None
            if _resolved_strat is None:
                try:
                    from crypto_trading.strategies.native_ensemble_strategy import NativeCryptoEnsembleStrategy
                    _resolved_strat = NativeCryptoEnsembleStrategy()
                except Exception:
                    from crypto_trading.strategies.conditional_prob_strategy import ConditionalProbTechStrategy
                    _resolved_strat = ConditionalProbTechStrategy()
            self.strategy = _resolved_strat
        self.exec_timeframe = exec_timeframe or getattr(self.strategy, "preferred_timeframe", None) or _resolve_default_timeframe()
        self.risk_manager = RiskManager(initial_capital=INITIAL_BALANCE_USDT)
        self.order_manager = OrderManager()
        self.manual_controller = ManualPositionController()
        self.regime_filter = HierarchicalRegimeFilter(high_tf="1h", low_tf="1m")
        self.sync = LocalPersistenceService()
        self.exchange_adapter = exchange_adapter  # BinanceTestnetClient or BitunixClient

        # 帳戶狀態
        self.balance_usdt = INITIAL_BALANCE_USDT
        self.position = 0.0  # 持倉標的數量
        self.position_side = "FLAT"  # FLAT, LONG, SHORT
        self.entry_price = 0.0
        self.entry_fee_usdt = 0.0
        self.active_stop_loss = 0.0
        self.active_take_profit = 0.0
        self.partial_tp_taken = False
        self.pyramided = False
        self.max_stop_loss_pct = float(RISK_PARAMS.get("max_stop_loss_pct", 0.035))
        self.maker_fee_pct = float(RISK_PARAMS.get("maker_fee_pct", USDT_M_MAKER_FEE_PCT))
        self.taker_fee_pct = float(RISK_PARAMS.get("taker_fee_pct", USDT_M_TAKER_FEE_PCT))
        self.trade_logs = []
        self.last_order_info = {}
        # P72: Live-vs-Backtest parity state (cooldown, direction-lock, bar deduplication, hold timer)
        self._last_bar_ts: Any = None
        self._entry_bar_ts: Any = None
        self._last_entry_bar_ts: Any = None
        self._bars_held: int = 0
        self._post_exit_cooldown: int = 0
        self._locked_dir_until_reset: int = 0
        self._peak_favorable_px: float = 0.0
        self._cached_exec_df: Any = None
        self._cached_deriv_ts: float = 0.0
        self._cached_ls_df: Any = None
        self._jump_guard_last_px: float = 0.0
        self._jump_guard_streak: int = 0
        self._last_funding_slot: int | None = None
        self.total_funding_usdt: float = 0.0
        self.pending_limit_order: dict[str, Any] | None = None

    def log(self, msg: str):
        line = f"[{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        self.trade_logs.append(line)
        if len(self.trade_logs) > 1000:
            self.trade_logs = self.trade_logs[-500:]
        print(line)

    def execute_order(
        self,
        side: str,
        amount: float,
        current_price: float,
        reason: str,
        reduce_only: bool = False,
        prefer_maker: bool = True,
    ) -> bool:
        """下單撮合：先經 manual_override 防護，再走 RiskManager 閘道與 OrderManager 冪等下單"""
        if self.manual_controller.is_symbol_locked(self.symbol):
            self.log(f"🛡️ [手動接管防護] {self.symbol} 處於 manual_override 鎖定狀態，Bot 策略下單被抑制！")
            return False

        order_side = side.upper()
        # 集中式 RiskManager 檢驗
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
        if same_side_rebalance and should_skip_rebalance_no_trade_band(
            self.position,
            self.position + amount,
            band_pct=0.20,
            is_reduce_only=reduce_only,
        ):
            self.log(
                f"⏸️ [No-Trade Band] {self.symbol} 同向加碼幅度 < 20% ({self.position:.6f} -> {self.position + amount:.6f})，略過換手"
            )
            return False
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
            },
        )
        if not risk_decision.allowed:
            self.log(
                f"⛔ [風控閘道攔截] {order_side} {amount:.4f} {self.symbol} 被拒絕: {', '.join(risk_decision.reasons)}"
            )
            return False

        # 1. 若有對接真實 Testnet 或 Bitunix Adapter，且處於活動狀態
        if self.exchange_adapter:
            try:
                _exec_order_type = "limit" if prefer_maker else "market"
                _tif = "GTX" if prefer_maker else "IOC"
                res = self.order_manager.execute_with_idempotency(
                    client=self.exchange_adapter,
                    symbol=self.symbol,
                    side=order_side,
                    order_type=_exec_order_type,
                    amount=amount,
                    price=current_price,
                    reduce_only=reduce_only,
                    post_only=bool(prefer_maker),
                    time_in_force=_tif,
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
                    if _ord_state == "ACKNOWLEDGED" or (_filled_qty is not None and float(_filled_qty) <= 0.0):
                        self.last_order_info = res
                        self.log(
                            f"⏳ [委託掛單待成交] {order_side} {amount:.4f} {self.symbol} @ {current_price:.2f} | state={_ord_state} | order_id={order_id} (嚴禁預先入帳)"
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
                    self.last_order_info = res
                    self.log(
                        f"⚡ [交易所委託成交] {order_side} {amount:.4f} {self.symbol} @ {fill_price:.2f} | 遠端 OrderID: {order_id} | 原因: {reason}"
                    )

                    _order_fee = self._compute_order_fee(
                        fill_price * amount,
                        order_type=_exec_order_type,
                        post_only=prefer_maker,
                    )
                    self.sync.record_order(
                        symbol=self.symbol,
                        side=order_side,
                        order_type=_exec_order_type.upper(),
                        price=fill_price,
                        amount=amount,
                        status="FILLED",
                        exchange_order_id=order_id,
                        cost=fill_price * amount,
                        fee=_order_fee,
                        reason=reason,
                    )

                    # 雙向持倉會計
                    if (
                        reduce_only
                        or (self.position_side == "LONG" and order_side == "SELL")
                        or (self.position_side == "SHORT" and order_side == "BUY")
                    ):
                        # 平倉
                        close_amount = min(self.position, amount) if self.position > 0 else amount
                        close_ratio = min(1.0, float(close_amount) / max(float(self.position), float(close_amount), 1e-12))
                        closed_entry_fee = float(getattr(self, "entry_fee_usdt", 0.0)) * close_ratio
                        gross_pnl = (
                            (fill_price - self.entry_price) * close_amount
                            if self.position_side == "LONG"
                            else (self.entry_price - fill_price) * close_amount
                        )
                        pnl = gross_pnl - _order_fee - closed_entry_fee
                        self.balance_usdt += gross_pnl - _order_fee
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
                        # 開倉或同向加碼
                        self.balance_usdt -= _order_fee
                        new_side = "LONG" if order_side == "BUY" else "SHORT"
                        if self.position > 0 and self.position_side == new_side and self.entry_price > 0:
                            new_total = self.position + amount
                            self.entry_price = (self.position * self.entry_price + amount * fill_price) / new_total
                            self.entry_fee_usdt = float(getattr(self, "entry_fee_usdt", 0.0)) + _order_fee
                            self.position = new_total
                        else:
                            self.position += amount
                            self.position_side = new_side
                            self.entry_price = fill_price
                            self.entry_fee_usdt = _order_fee
                            self.partial_tp_taken = False
                            self.pyramided = False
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
                            amount=amount,
                            reason=reason,
                        )
                    return True
                else:
                    err_reason = res.get("error") or res.get("message") or "未知錯誤"
                    self.log(
                        f"⚠️ [交易所下單未成交或被拒] 原因: {err_reason}。保持原狀，嚴禁污染本地沙盒！"
                    )
                    self.sync.record_order(
                        symbol=self.symbol,
                        side=order_side,
                        order_type="MARKET",
                        price=current_price,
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

        # 2. 僅在純沙盒模式 (exchange_adapter is None) 呼叫內部沙盒 Paper Order 記帳
        paper_res = self.execute_paper_order(side, amount, current_price, reason, reduce_only=reduce_only, prefer_maker=prefer_maker)
        return True if paper_res is None else bool(paper_res)

    def step(
        self,
        *,
        max_notional_usdt: float | None = None,
        free_balance_usdt: float | None = None,
        btc_df: Any | None = None,
    ):
        """單次決策迴圈步進 (整合高階趨勢濾網 Hierarchical Regime Filter 與成本門檻)"""
        # 1. 分離高低時框資料：實盤與模擬盤皆強制使用即時交易所行情，嚴禁回退至過期 CSV 快取或合成價 (如 67272.3)
        import os as _os
        import pandas as _pd
        _allow_syn = _os.getenv("CRYPTO_ALLOW_SYNTHETIC_IN_BOT", "false").strip().lower() == "true"
        _tf_exec = getattr(self, "exec_timeframe", "5m")
        _req_limit = max(1000, int(getattr(self.strategy, "min_history_bars", 1000) or 1000))
        _bypass_regime = bool(getattr(self.strategy, "bypass_external_regime_filter", False))
        _use_inc_cache = (
            _req_limit > 1000
            and getattr(self, "_cached_exec_df", None) is not None
            and len(self._cached_exec_df) >= (_req_limit - 50)
        )
        _fetch_limit = 100 if _use_inc_cache else _req_limit
        df_high = None
        try:
            if hasattr(self.loader, "fetch_ohlcv_result"):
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

        if _req_limit > 1000 and df_exec is not None and not df_exec.empty:
            if _use_inc_cache and self._cached_exec_df is not None:
                df_exec = _pd.concat([self._cached_exec_df, df_exec])
                df_exec = df_exec[~df_exec.index.duplicated(keep="last")].sort_index().tail(_req_limit)
            self._cached_exec_df = df_exec.copy()

        if (
            getattr(self.strategy, "requires_derivatives", False)
            and df_exec is not None
            and len(df_exec) >= 30
            and "TOP_LS_ZSCORE" not in df_exec.columns
            and isinstance(df_exec.index, _pd.DatetimeIndex)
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
                if _cached_btc is not None and not _cached_btc.empty:
                    btc_df = _cached_btc
            except Exception as _exc:
                _logger.debug('Suppressed non-fatal exception: %s', _exc)
        dvol_z: float | None = None
        if str(getattr(self.strategy, "preferred_timeframe", "") or "") == "4h" or "cta_donchian_trend" in str(getattr(self.strategy, "name", "") or ""):
            try:
                from crypto_trading.deribit_vol_loader import fetch_deribit_dvol_snapshot
                _allow_net = not bool(os.getenv("PYTEST_CURRENT_TEST"))
                _dvol_snap = fetch_deribit_dvol_snapshot("BTC", allow_network=_allow_net)
                dvol_z = float(_dvol_snap.get("dvol_zscore", 0.0))
            except Exception:
                dvol_z = None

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
        curr = df_strat.iloc[-1]
        current_price = float(curr["Close"])
        bar_open = float(curr.get("Open", current_price))
        bar_high = float(curr.get("High", current_price))
        bar_low = float(curr.get("Low", current_price))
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
                self._jump_guard_streak = 2  # P102: 持倉觸損 0 輪延遲立即放行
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
        curr_bar_ts = df_strat.index[-1]
        is_new_bar = (self._last_bar_ts is None) or (curr_bar_ts != self._last_bar_ts)
        if is_new_bar:
            if self._last_bar_ts is not None:
                if self._post_exit_cooldown > 0:
                    self._post_exit_cooldown -= 1
                if self.position_side != "FLAT":
                    self._bars_held += 1
            self._last_bar_ts = curr_bar_ts
        self.last_price = current_price
        self._accrue_paper_funding_if_due(curr_bar_ts, current_price, curr)
        _raw_sig_f = float(curr["signal"])
        if self._locked_dir_until_reset != 0:
            if abs(_raw_sig_f) < 0.15 or (_raw_sig_f * self._locked_dir_until_reset < 0):
                self._locked_dir_until_reset = 0
        _sig_thr = float(getattr(self.strategy, "min_signal_threshold", 0.15) or 0.15)
        raw_signal = 1 if _raw_sig_f >= _sig_thr else (-1 if _raw_sig_f <= -_sig_thr else 0)
        # P65: Read ATR_PCT * Close when strategy emits ATR_PCT (fixes 10x fake 2% ATR fallback on 3m bars)
        _atr_raw = curr.get("ATR", 0.0) if "ATR" in curr.index else 0.0
        _atr_pct_raw = curr.get("ATR_PCT", 0.0) if "ATR_PCT" in curr.index else 0.0
        if _atr_raw and float(_atr_raw) > 0:
            atr = float(_atr_raw)
        elif _atr_pct_raw and float(_atr_pct_raw) > 0:
            atr = float(_atr_pct_raw) * current_price
        else:
            atr = current_price * 0.004

        # 1.1 高階時框 (1h) 市場狀態檢驗與信號濾波 (若策略自帶高時框濾網則略過外部濾網)
        if _bypass_regime or df_high is None:
            regime_info = {"regime": "STRATEGY_MANAGED", "sizing_multiplier": 1.0, "allow_long": True, "allow_short": True}
            signal = raw_signal
        else:
            regime_info = self.regime_filter.detect_regime(df_high)
            signal = self.regime_filter.filter_micro_signal(raw_signal, regime_info)

        # 1.2 自癒空倉狀態：若 position 歸零或低於最小下單量，立即重置為 FLAT（防 -4003 迴圈）
        try:
            from crypto_trading.instruments import get_instrument_spec
            _spec = getattr(self, "instrument_spec", None) or get_instrument_spec(self.symbol)
            _min_qty = float(_spec.min_quantity)
        except Exception:
            _min_qty = 1e-6
        if self.position_side != "FLAT" and abs(float(self.position)) < _min_qty:
            self._reset_flat_state()

        # 計算當前總資產淨值 (合約保證金會計)
        total_equity = self.get_equity(current_price)
        self.risk_manager.update_capital(total_equity)
        try:
            self.sync.record_equity(total_equity, self.balance_usdt, total_equity - self.balance_usdt)
        except Exception as _exc:
            _logger.debug('Suppressed non-fatal exception: %s', _exc)
        # 2. 判斷是否有停損或平倉信號 (棘輪式移動停損：先檢查硬停損再檢查掛單 Maker 分批/全額停利；同根進場 K 棒不觸發盤中高低點掃損)
        _partial_tp_mult = float(getattr(self.strategy, "partial_tp_atr_mult", 0.0) or 0.0)
        _use_intrabar = (self._entry_bar_ts is None) or (curr_bar_ts != self._entry_bar_ts)
        if self.position_side in ("LONG", "SHORT") and self.position >= _min_qty and self.entry_price > 0:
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

        # 2.05 P104: Multi-Layer FloatingProfitPyramider (60k->40k >= +400% crash engine + emergency deleveraging)
        if (
            self.position_side == "SHORT"
            and self.position >= _min_qty
            and self.entry_price > 0
            and getattr(self.strategy, "enable_pyramiding", False)
        ):
            try:
                from crypto_trading.floating_profit_pyramider import (
                    FloatingProfitPyramider,
                    PyramidState,
                    compute_crash_short_trailing_stop,
                )
                _pstate = getattr(self, "_pyramid_state", None)
                if _pstate is None or _pstate.initial_equity <= 0.0:
                    _pstate = PyramidState(
                        level=int(getattr(self, "pyramid_level", 0) or 0),
                        initial_equity=float(getattr(self, "pyramid_initial_equity", 0.0) or self.balance or 10000.0),
                        last_trigger_px=float(getattr(self, "pyramid_last_trigger_px", 0.0) or self.entry_price),
                        peak_favorable_px=float(getattr(self, "_peak_favorable_px", 0.0) or current_price),
                    )
                    self._pyramid_state = _pstate
                _pyramider = FloatingProfitPyramider()
                _pdec = _pyramider.evaluate(
                    mark_px=current_price,
                    avg_entry_px=self.entry_price,
                    qty=self.position,
                    realized_balance=float(self.balance),
                    state=_pstate,
                )
                self._peak_favorable_px = _pstate.peak_favorable_px
                if _pdec["action"] == "DELEVERAGE" and float(_pdec["delta_qty"]) >= _min_qty:
                    if self.execute_order(
                        "BUY",
                        float(_pdec["delta_qty"]),
                        current_price,
                        reason=f"P104 緊急強平保護減倉 ({_pdec['reason']})",
                        reduce_only=True,
                        prefer_maker=False,
                    ) is not False:
                        return
                elif _pdec["action"] == "ADD_SHORT" and float(_pdec["delta_qty"]) >= _min_qty and self._entry_bar_ts != curr_bar_ts:
                    if self.execute_order(
                        "SELL",
                        float(_pdec["delta_qty"]),
                        current_price * 0.9975,
                        reason=f"P104 浮盈滾倉加空 ({_pdec['reason']})",
                        reduce_only=False,
                        prefer_maker=False,
                    ) is not False:
                        _pstate.level += 1
                        _pstate.last_trigger_px = current_price
                        self.pyramid_level = _pstate.level
                        self.pyramid_last_trigger_px = current_price
                        self.pyramid_initial_equity = _pstate.initial_equity
                        self.pyramided = True
                        self.active_take_profit = 0.0
                        _cur_eq = float(self.balance) + self.position * (self.entry_price - current_price)
                        _new_sl = compute_crash_short_trailing_stop(
                            mark_px=current_price,
                            peak_low_px=_pstate.peak_favorable_px,
                            atr=atr,
                            current_equity=_cur_eq,
                            initial_equity=_pstate.initial_equity,
                            qty=self.position,
                        )
                        if self.active_stop_loss <= 0.0 or _new_sl < self.active_stop_loss:
                            self.active_stop_loss = _new_sl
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
            # Break-Even Lock: +50% Maker add-on only after Break-Even Lock is active
            if self.active_stop_loss >= self.entry_price * 1.0005:
                add_frac = float(getattr(self.strategy, "pyramid_add_fraction", 0.50) or 0.50)
                add_qty = self.position * add_frac
                pyr_caps = []
                if max_notional_usdt is not None and float(max_notional_usdt) > 0:
                    pyr_caps.append(float(max_notional_usdt))
                if free_balance_usdt is not None and float(free_balance_usdt) >= 0:
                    pyr_caps.append(float(free_balance_usdt) * 0.90)
                if pyr_caps and current_price > 0:
                    max_add_qty = max(0.0, min(pyr_caps) / current_price - self.position)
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
                            self.active_stop_loss = max(self.active_stop_loss, self.entry_price * 1.0012)
                        return

        # 2.1 持倉超時平倉 (max_hold_bars parity with Walk-Forward simulator)
        if (
            self.position_side in ("LONG", "SHORT")
            and self.position >= _min_qty
            and getattr(self.strategy, "hold_until_sl_tp", False)
        ):
            _max_hold = int(getattr(self.strategy, "max_hold_bars", 0) or 0)
            if _max_hold > 0 and self._bars_held >= _max_hold:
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
                    self._record_close_state(_closed_side)
                    return

        # 3. 處理策略開平倉信號 (支援 Donchian 通道離場、signal == 1 多, signal == -1 空, 反向確認平倉)
        _exit_sig = int(curr.get("exit_signal", 0) or 0) if "exit_signal" in curr.index else 0
        if self.position_side == "LONG" and self.position >= _min_qty and _exit_sig == 1:
            if self.execute_order(
                "SELL",
                self.position,
                current_price,
                reason="策略通道離場信號 (Donchian Exit)",
                reduce_only=True,
                prefer_maker=False,
            ) is not False:
                self._record_close_state("LONG")
                return
        if self.position_side == "SHORT" and self.position >= _min_qty and _exit_sig == -1:
            if self.execute_order(
                "BUY",
                self.position,
                current_price,
                reason="策略通道離場信號 (Donchian Exit)",
                reduce_only=True,
                prefer_maker=False,
            ) is not False:
                self._record_close_state("SHORT")
                return
        if self.position_side == "LONG" and self.position >= _min_qty and signal == -1:
            if self.execute_order(
                "SELL",
                self.position,
                current_price,
                reason="策略反向空頭信號確認平多 (P102 零冷卻反手)",
                reduce_only=True,
                prefer_maker=False,
            ) is not False:
                self._record_close_state("LONG")
                self._post_exit_cooldown = 0
                self._locked_dir_until_reset = 0
                self._last_entry_bar_ts = None
        if self.position_side == "SHORT" and self.position >= _min_qty and signal == 1:
            if self.execute_order(
                "BUY",
                self.position,
                current_price,
                reason="策略反向多頭信號確認平空 (P102 零冷卻反手)",
                reduce_only=True,
                prefer_maker=False,
            ) is not False:
                self._record_close_state("SHORT")
                self._post_exit_cooldown = 0
                self._locked_dir_until_reset = 0
                self._last_entry_bar_ts = None

        # P65/P72: Check causal resting Fibonacci limit ambush armed on previous closed bar (require 2bps penetration + cooldown/bar dedup)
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

        _can_open_fresh = (
            self._post_exit_cooldown == 0
            and self._last_entry_bar_ts != curr_bar_ts
            and (self._locked_dir_until_reset == 0 or signal != self._locked_dir_until_reset)
        )
        if signal in (1, -1) and self.position_side == "FLAT" and _can_open_fresh:
            _row_style = str(curr.get("entry_style", "") or "").strip().lower() if hasattr(curr, "get") else ""
            _entry_style = _row_style or str(getattr(self.strategy, "entry_style", "") or "").strip().lower()
            _prefer_maker = not (_entry_style == "taker_ioc_crash" and not (_ambush_triggered and _ambush_px > 0))

            # 3.1 進場成本門檻檢驗 (當策略提供 expected_edge 且未自帶 cost_gated 時)
            if not getattr(self.strategy, "cost_gated", False) and "expected_edge" in curr.index:
                try:
                    _edge_val = float(curr["expected_edge"])
                    from crypto_trading.execution_cost_filter import evaluate_usdt_cost_barrier
                    if not evaluate_usdt_cost_barrier(
                        expected_return=_edge_val,
                        entry_mode="maker" if _prefer_maker else "taker",
                        exit_mode="maker",
                    ).trade_allowed:
                        return
                except Exception as _cost_exc:
                    self.log(f"[COST_BARRIER_WARN] expected_edge check skipped: {_cost_exc}")

            notional_caps = []
            if max_notional_usdt is not None and float(max_notional_usdt) > 0:
                notional_caps.append(float(max_notional_usdt))
            if free_balance_usdt is not None and float(free_balance_usdt) >= 0:
                notional_caps.append(float(free_balance_usdt) * 0.90)

            if getattr(self.strategy, "direct_vol_sizing", False) and (not _ambush_triggered) and current_price > 0:
                if self.risk_manager.is_halted:
                    size = 0.0
                else:
                    _def_mult = 0.5 if getattr(self.risk_manager, "defensive_mode", False) else 1.0
                    _lev_cap = float(getattr(self.strategy, "max_leverage_scale", 1.0) or 1.0)
                    _target_lev = min(abs(_raw_sig_f), _lev_cap) * _def_mult
                    size = (total_equity * _target_lev) / current_price
                if notional_caps and current_price > 0:
                    size = min(size, min(notional_caps) / current_price)
            else:
                pos_plan = self.risk_manager.calculate_position_size(current_price, atr)
                _regime_mult = max(0.35, min(1.25, float((regime_info or {}).get("sizing_multiplier", 1.0) or 1.0)))
                size = float(pos_plan["size"]) * _regime_mult
                # 3.2 強制套用 PortfolioRiskAllocator 上限與可用保證金上限 (防 -2019 Margin insufficient)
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
            if size >= _min_qty:
                side = "BUY" if signal == 1 else "SELL"
                # P88/P92: Per-bar entry_style (immediate taker_ioc_crash vs Post-Only Maker pullback)
                _prefer_maker = True
                if _ambush_triggered and _ambush_px > 0:
                    _exec_px = _ambush_px
                    reason = f"Fib 0.618 限價埋伏做多 ({_exec_px:.2f})" if signal == 1 else f"Fib 0.382 限價埋伏做空 ({_exec_px:.2f})"
                elif _entry_style == "taker_ioc_crash" or (signal == -1 and atr > 0 and (bar_open - current_price) >= 1.5 * atr):
                    _exec_px = current_price * (0.9975 if signal == -1 else 1.0025)
                    _prefer_maker = False
                    self.pending_limit_order = None
                    reason = f"P102 急殺突破保護價 IOC 追擊 ({_exec_px:.2f})"
                elif _entry_style == "post_only_maker_pullback" and atr > 0:
                    # P88: No phantom paper price-improvement; execute at realistic current_price
                    _exec_px = current_price
                    _lim_timeout = int(getattr(self.strategy, "limit_timeout_minutes", 45) or 45)
                    self.pending_limit_order = {
                        "symbol": self.symbol,
                        "side": side,
                        "limit_price": _exec_px,
                        "timeout_minutes": _lim_timeout,
                        "entry_style": _entry_style,
                    }
                    reason = f"4h CTA Post-Only Maker 突破進場 ({_exec_px:.2f})"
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
                        self._init_or_ratchet_stops(self.position_side, self.entry_price, atr)
                else:
                    self.pending_limit_order = None
        elif (
            signal == 0
            and self.position_side != "FLAT"
            and self.position >= _min_qty
            and not getattr(self.strategy, "hold_until_sl_tp", False)
        ):
            _closed_side = self.position_side
            close_side = "SELL" if _closed_side == "LONG" else "BUY"
            if self.execute_order(
                close_side,
                self.position,
                current_price,
                reason="策略離場信號",
                reduce_only=True,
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
