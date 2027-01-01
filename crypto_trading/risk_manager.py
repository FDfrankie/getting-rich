import logging
_logger = logging.getLogger(__name__)
import json
import os
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any


_CRYPTO_KB_CACHE: dict[str, Any] = {"ts": 0.0, "mtime": -1.0, "rules": {}}


def load_crypto_kb_runtime_rules(root: Path | None = None) -> dict[str, Any]:
    now = time.monotonic()
    if now - float(_CRYPTO_KB_CACHE.get("ts") or 0.0) < 300.0 and _CRYPTO_KB_CACHE.get("rules"):
        return dict(_CRYPTO_KB_CACHE["rules"])
    base = Path(root) if root else Path(__file__).resolve().parents[1]
    rules_path = base / "data_persistence" / "crypto_kb_runtime_rules.json"
    default_cfg: dict[str, Any] = {
        "max_crowding_funding_rate": 0.0005,
        "soft_crowding_funding_rate": 0.00025,
        "hmm_high_vol_min_scale": 0.25,
        "maker_fee_bps": 2.0,
        "taker_fee_bps": 5.0,
        "default_slippage_bps": 1.5,
        "taker_slippage_bps": 5.0,
        "min_edge_cost_mult": 1.5,
        "maker_first_default": True,
        "actionable_rules_count": 0,
        "pillars": {},
    }
    if not rules_path.exists():
        return default_cfg
    try:
        mt = rules_path.stat().st_mtime
        if mt == _CRYPTO_KB_CACHE.get("mtime") and _CRYPTO_KB_CACHE.get("rules"):
            _CRYPTO_KB_CACHE["ts"] = now
            return dict(_CRYPTO_KB_CACHE["rules"])
        raw = json.loads(rules_path.read_text(encoding="utf-8-sig", errors="ignore"))
        pillars = raw.get("pillar_counts") or (raw.get("audit") or {}).get("pillars") or {}
        actionable = raw.get("actionable_rules") or []
        cfg = dict(default_cfg)
        cfg["actionable_rules_count"] = len(actionable)
        cfg["survey_crypto_rules_count"] = int(raw.get("survey_crypto_rules_count") or 0)
        cfg["pillars"] = dict(pillars) if isinstance(pillars, dict) else {}
        thresholds = raw.get("execution_thresholds")
        if isinstance(thresholds, dict):
            for tk, tv in thresholds.items():
                if tv is not None:
                    cfg[tk] = tv
        if any("2 bps vs 5 bps" in str((r or {}).get("implementation_rule") or "") for r in actionable[:60] if isinstance(r, dict)):
            cfg["maker_fee_bps"] = 2.0
            cfg["taker_fee_bps"] = 5.0
        _CRYPTO_KB_CACHE.update({"ts": now, "mtime": mt, "rules": cfg})
        return dict(cfg)
    except Exception:
        return default_cfg

try:
    from crypto_trading.config import RISK_PARAMS
except ImportError:
    RISK_PARAMS = {
        "max_position_pct": 0.20,
        "stop_loss_pct": 0.02,
        "take_profit_pct": 0.04,
        "max_drawdown_pct": 0.08,
        "leverage": 1,
        "risk_per_trade_pct": 0.01,
    }
try:
    from crypto_trading.settings import TradingMode, get_settings
except ImportError:
    class TradingMode:
        LIVE = "LIVE"
        PAPER = "PAPER"
        BITUNIX_LIVE = "BITUNIX_LIVE"
        BINANCE_TESTNET = "BINANCE_TESTNET"
        LOCAL_PAPER = "LOCAL_PAPER"
    class _FallbackSettings:
        trading_mode = "PAPER"
    def get_settings():
        return _FallbackSettings()


class DecisionAction(str, Enum):
    APPROVE = "APPROVE"
    REDUCE_ONLY = "REDUCE_ONLY"
    REJECT = "REJECT"


@dataclass
class RiskDecision:
    action: DecisionAction
    allowed: bool
    reasons: list[str]
    max_allowed_amount: float
    details: dict[str, Any]


class RiskManager:
    """
    集中式風控核心閘道 (Centralized Risk Gate)
    所有下單入口 (Bot / Manual / Reconcile) 共用單一 Gate。
    嚴格檢查：
    1. TradingMode 與 unlock 權限
    2. DataSource 標記與品質 (DataQuality, stale data 檢查)
    3. 對帳新鮮度 (reconciliation freshness)
    4. 未確認訂單 (unknown / in-flight orders)
    5. DB 是否可寫 (DB writable)
    6. 交易所連通性 (exchange connectivity)
    7. Notional, exposure, leverage, positions 數量
    8. Daily loss, drawdown 熔斷 (max_drawdown_stop_pct)
    9. 最小名義金額 (min_notional), step, tick 限制
    Fail-closed 原則：任何不確定或異常時，一律只允許 reduce-only 或直接拒絕！
    """

    def __init__(self, initial_capital: float = 10000.0, db_path: str | None = None):
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        self.peak_capital = initial_capital
        self.max_drawdown_limit = RISK_PARAMS.get("max_drawdown_stop_pct", 0.08)
        self.risk_per_trade = min(float(RISK_PARAMS.get("max_risk_per_trade_pct", 0.0125)), 0.0125)
        self.daily_loss_limit = min(float(RISK_PARAMS.get("max_daily_loss_pct", 0.03)), 0.03)
        self.max_open_positions = RISK_PARAMS.get("max_open_positions", 3)
        self.max_leverage = RISK_PARAMS.get("max_leverage", 5)
        self.max_exposure_pct = RISK_PARAMS.get("max_exposure_pct", 1.5)
        self.min_notional = 5.0
        self.drawdown_reduce_limit = float(RISK_PARAMS.get("drawdown_reduce_pct", 0.05))
        self.cooldown_hours = float(RISK_PARAMS.get("circuit_breaker_cooldown_hours", 24.0))
        self.is_halted = False
        self.halted_at: datetime | None = None
        self.defensive_mode = False
        self._halt_logged = False
        self._capital_anchored = False
        self.daily_pnl = 0.0
        self.daily_pnl_utc_date: str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        self.db_path = db_path

    _P333_RISK_REGIME_FAIL_CLOSED = True

    @staticmethod
    def _safe_finite(val: Any) -> float | None:
        import math
        if val is None or isinstance(val, bool):
            return None
        try:
            f = float(val)
        except (TypeError, ValueError):
            return None
        return f if math.isfinite(f) else None

    def _maybe_reset_daily_pnl(self, *, now: datetime | None = None) -> None:
        curr_dt = now or datetime.now(timezone.utc)
        if curr_dt.tzinfo is None:
            curr_dt = curr_dt.replace(tzinfo=timezone.utc)
        else:
            curr_dt = curr_dt.astimezone(timezone.utc)
        utc_date = curr_dt.strftime("%Y-%m-%d")
        if utc_date != self.daily_pnl_utc_date:
            self.daily_pnl = 0.0
            self.daily_pnl_utc_date = utc_date

    def record_realized_pnl(self, pnl_usdt: float, *, now: datetime | None = None) -> float:
        """Accumulate realized PnL and reset automatically across UTC midnight rollover."""
        import math
        self._maybe_reset_daily_pnl(now=now)
        if not isinstance(pnl_usdt, bool):
            try:
                val = float(pnl_usdt)
                if math.isfinite(val):
                    self.daily_pnl += val
            except (TypeError, ValueError) as _exc_l174:
                _logger.debug("Suppressed %s at risk_manager.py:174: %s", type(_exc_l174).__name__, _exc_l174)
        return self.daily_pnl

    def record_daily_pnl(self, pnl_usdt: float, *, now: datetime | None = None) -> float:
        """Alias for record_realized_pnl preserving UTC midnight rollover."""
        return self.record_realized_pnl(pnl_usdt, now=now)

    def get_daily_drawdown_pct(
        self,
        *,
        current_equity: float | None = None,
        now: datetime | None = None,
    ) -> float:
        """Return today's realized daily drawdown fraction (>= 0.0) relative to equity."""
        import math

        self._maybe_reset_daily_pnl(now=now)
        dpnl = float(self.daily_pnl or 0.0)
        if (not math.isfinite(dpnl)) or dpnl >= 0.0:
            return 0.0
        ce_f = self._safe_finite(current_equity)
        cc_f = self._safe_finite(self.current_capital)
        ic_f = self._safe_finite(self.initial_capital)
        base_f = ce_f if (ce_f is not None and ce_f > 0.0) else (
            cc_f if (cc_f is not None and cc_f > 0.0) else (ic_f or 0.0)
        )
        if (not math.isfinite(base_f)) or base_f <= 1e-9:
            return 0.0
        return max(0.0, (-dpnl) / base_f)

    def reanchor_capital(self, capital: float, *, defensive: bool = False) -> None:
        """Re-anchor initial, peak, and current capital when syncing balance or recovering after cooldown."""
        c = self._safe_finite(capital)
        if c is not None and c > 0.0:
            self.initial_capital = c
            self.peak_capital = c
            self.current_capital = c
            self.is_halted = False
            self.halted_at = None
            self.defensive_mode = bool(defensive)
            self._halt_logged = False
            self._capital_anchored = True
            self.daily_pnl = 0.0
            self.daily_pnl_utc_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    @staticmethod
    def _to_utc(dt: datetime | None) -> datetime:
        if dt is None:
            return datetime.now(timezone.utc)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    @staticmethod
    def _price_decimals(price: float) -> int:
        p = abs(float(price))
        if p >= 100.0:
            return 2
        if p >= 1.0:
            return 4
        if p >= 0.01:
            return 6
        return 8

    def update_capital(self, new_capital: float, *, now: datetime | None = None) -> bool:
        """更新資金並檢查分級回撤與自動冷卻復原（避免永久鎖死，分離本金回撤與浮盈回吐）"""
        import math
        curr_time = self._to_utc(now)
        _cap_parsed = self._safe_finite(new_capital)
        cap_val = _cap_parsed if _cap_parsed is not None else float("nan")
        if not math.isfinite(cap_val) or cap_val <= 0.0:
            self.is_halted = True
            if self.halted_at is None:
                self.halted_at = curr_time
            return False

        self._capital_anchored = True

        if self.is_halted and self.halted_at is not None and self.cooldown_hours > 0:
            halted_utc = self._to_utc(self.halted_at)
            elapsed_h = (curr_time - halted_utc).total_seconds() / 3600.0
            if elapsed_h >= self.cooldown_hours and cap_val > 0:
                self.reanchor_capital(cap_val, defensive=True)
                return True

        self.current_capital = cap_val
        try:
            peak_val = float(self.peak_capital)
        except (TypeError, ValueError):
            peak_val = float("nan")
        if not math.isfinite(peak_val) or peak_val <= 0.0 or cap_val > peak_val:
            self.peak_capital = cap_val
            self.defensive_mode = False

        try:
            init_cap = float(self.initial_capital)
        except (TypeError, ValueError):
            init_cap = float("nan")
        if not math.isfinite(init_cap) or init_cap <= 0.0:
            init_cap = cap_val
            self.initial_capital = cap_val

        above_principal = cap_val >= init_cap
        if above_principal:
            self.defensive_mode = False
            self._halt_logged = False
            return not self.is_halted

        drawdown = max(0.0, (init_cap - cap_val) / max(init_cap, 1e-9))
        if not math.isfinite(drawdown):
            self.is_halted = True
            if self.halted_at is None:
                self.halted_at = curr_time
            return False
        if drawdown >= self.max_drawdown_limit:
            self.is_halted = True
            if self.halted_at is None:
                self.halted_at = curr_time
            if not self._halt_logged:
                self._halt_logged = True
                print(
                    f"[🚨 警報] 帳戶本金回撤達到 {drawdown * 100:.2f}%，超過上限 {self.max_drawdown_limit * 100:.1f}%！啟動交易熔斷保護（{self.cooldown_hours:.0f} 小時冷卻後將自動以當前資金重錨並減半倉位復原）。"
                )
            return False

        self.defensive_mode = drawdown >= self.drawdown_reduce_limit
        self._halt_logged = False
        return True

    def calculate_position_size(self, current_price: float, atr: float) -> dict[str, float]:
        import math

        try:
            px_f = float(current_price)
            atr_f = float(atr)
        except (TypeError, ValueError):
            px_f = float("nan")
            atr_f = float("nan")
        if not math.isfinite(px_f) or px_f <= 0.0 or not math.isfinite(atr_f):
            return {
                "size": 0.0,
                "stop_loss": 0.0,
                "take_profit": 0.0,
                "stop_loss_distance": 0.0,
                "stop_loss_long": 0.0,
                "stop_loss_short": 0.0,
                "take_profit_long": 0.0,
                "take_profit_short": 0.0,
            }
        dec = self._price_decimals(px_f)
        stop_distance = max(max(atr_f, 0.0) * RISK_PARAMS.get("atr_stop_multiplier", 2.0), px_f * 0.01)
        levels = {
            "stop_loss_distance": round(stop_distance, dec),
            "stop_loss_long": round(max(0.0, px_f - stop_distance), dec),
            "stop_loss_short": round(px_f + stop_distance, dec),
            "take_profit_long": round(px_f + (stop_distance * 1.5), dec),
            "take_profit_short": round(max(0.0, px_f - (stop_distance * 1.5)), dec),
        }
        if self.is_halted:
            return {"size": 0.0, "stop_loss": 0.0, "take_profit": 0.0, **levels}

        risk_mult = 0.5 if self.defensive_mode else 1.0
        risk_amount = self.current_capital * self.risk_per_trade * risk_mult
        position_size = risk_amount / max(stop_distance, 1e-12)

        max_notional = self.current_capital * (0.25 if self.defensive_mode else 0.35)
        if position_size * px_f > max_notional:
            position_size = max_notional / px_f

        return {"size": round(position_size, 4), **levels}

    def calculate_equity_aware_position_size(
        self,
        current_price: float,
        atr: float,
        *,
        signal_strength: float = 1.0,
        target_leverage: float = 2.0,
        maintenance_margin_rate: float = 0.005,
        liquidation_safety_factor: float = 3.0,
        min_notional: float = 5.0,
        step_size: float = 0.001,
        max_capital_utilization: float = 0.90,
        active_symbols_count: int = 1,
    ) -> dict[str, Any]:
        """Dynamic equity-aware sizer with safe isolated-margin leverage for small ($300) to large accounts.

        Guarantees:
          1. Effective leverage is bounded by `max_leverage` AND `liquidation_safety_factor` so the
             isolated liquidation price is always at least 3x farther than the ATR stop-loss.
          2. Maximizes safe capital utilization on live balance while respecting exchange `step_size`
             and `min_notional` (including Bitunix/Binance Tier-1 isolated margin rules).
        """
        from decimal import Decimal, ROUND_DOWN

        px_val = self._safe_finite(current_price)
        cap_val = self._safe_finite(self.current_capital)
        base = self.calculate_position_size(px_val if px_val is not None else 0.0, atr)
        if self.is_halted or px_val is None or px_val <= 0.0 or cap_val is None or cap_val <= 0.0:
            return {**base, "size": 0.0, "notional": 0.0, "effective_leverage": 0.0, "margin_used": 0.0, "skip_reason": "HALTED_OR_INVALID_EQUITY"}

        sig_val = self._safe_finite(signal_strength)
        if sig_val is None:
            return {**base, "size": 0.0, "notional": 0.0, "effective_leverage": 0.0, "margin_used": 0.0, "skip_reason": "ZERO_SIGNAL"}
        conviction = max(0.0, min(1.0, abs(sig_val)))
        if conviction <= 0.0:
            return {**base, "size": 0.0, "notional": 0.0, "effective_leverage": 0.0, "margin_used": 0.0, "skip_reason": "ZERO_SIGNAL"}

        tgt_lev_val = self._safe_finite(target_leverage)
        mmr_val = self._safe_finite(maintenance_margin_rate)
        liq_sf_val = self._safe_finite(liquidation_safety_factor)
        min_not_val = self._safe_finite(min_notional)
        step_val = self._safe_finite(step_size)
        util_val = self._safe_finite(max_capital_utilization)
        sym_cnt_val = self._safe_finite(active_symbols_count)
        if any(v is None for v in (tgt_lev_val, mmr_val, liq_sf_val, min_not_val, step_val, util_val, sym_cnt_val)):
            return {**base, "size": 0.0, "notional": 0.0, "effective_leverage": 0.0, "margin_used": 0.0, "skip_reason": "INVALID_SIZER_PARAMS"}

        current_price = px_val
        stop_dist = float(base["stop_loss_distance"])
        stop_pct = max(stop_dist / current_price, 0.01)
        mmr = max(0.004, mmr_val)
        max_safe_lev_by_stop = 1.0 / max(stop_pct * max(0.1, liq_sf_val) + mmr, 0.05)
        defensive_lev_cap = 1.5 if self.defensive_mode else float(self.max_leverage)
        eff_leverage = max(1.0, min(max(1.0, tgt_lev_val), defensive_lev_cap, max_safe_lev_by_stop))

        n_syms = max(1, int(sym_cnt_val))
        defensive_scale = 0.5 if self.defensive_mode else 1.0
        margin_budget = (cap_val / n_syms) * max(0.0, min(1.0, util_val)) * conviction * defensive_scale
        target_notional = margin_budget * eff_leverage
        raw_qty = target_notional / current_price

        if step_val > 0.0:
            d_step = Decimal(str(step_val))
            qty = float((Decimal(str(raw_qty)) / d_step).to_integral_value(rounding=ROUND_DOWN) * d_step)
        else:
            qty = round(raw_qty, 6)

        realized_notional = qty * current_price
        if qty <= 0 or realized_notional < max(0.0, min_not_val):
            return {
                **base,
                "size": 0.0,
                "notional": 0.0,
                "precheck_leverage": round(eff_leverage, 2),
            "effective_leverage": round(eff_leverage, 2),
            "liquidation_source": "PRECHECK_APPROXIMATION_ONLY",
                "margin_used": 0.0,
                "skip_reason": f"BELOW_MIN_NOTIONAL_OR_STEP(notional={realized_notional:.2f}<min={min_notional:.2f})",
            }

        dec = self._price_decimals(current_price)
        margin_used = realized_notional / eff_leverage
        liq_dist_pct = max(0.01, (1.0 / eff_leverage) - mmr)
        return {
            **base,
            "size": qty,
            "notional": round(realized_notional, 2),
            "margin_used": round(margin_used, 2),
            "precheck_leverage": round(eff_leverage, 2),
            "effective_leverage": round(eff_leverage, 2),
            "liquidation_source": "PRECHECK_APPROXIMATION_ONLY",
            "est_liquidation_price_long": round(max(0.0, current_price * (1.0 - liq_dist_pct)), dec),
            "est_liquidation_price_short": round(current_price * (1.0 + liq_dist_pct), dec),
            "capital_utilization_pct": round((margin_used / self.current_capital) * 100.0, 2),
            "defensive_mode": self.defensive_mode,
            "skip_reason": None,
        }

    def evaluate_order(
        self,
        symbol: str,
        side: str,
        order_type: str,
        amount: float,
        price: float,
        is_reduce_only: bool = False,
        context: dict[str, Any] | None = None,
        now: datetime | None = None,
    ) -> RiskDecision:
        """
        全域唯一下單風控入口 (Centralized Risk Gate)
        Fail-closed: 遇到任何風險警報，開倉直接拒絕，平倉放行或轉為 REDUCE_ONLY
        """
        reasons = []
        ctx = context or {}

        settings = get_settings()
        mode = ctx.get("trading_mode", settings.trading_mode)
        if mode == TradingMode.BITUNIX_LIVE and not getattr(settings, "live_trading_unlocked", settings.is_live):
            reasons.append("BITUNIX_LIVE is locked without user confirmation token")

        import math as _rm_math
        self._maybe_reset_daily_pnl(now=now)
        _init_c = float(self.initial_capital) if _rm_math.isfinite(float(self.initial_capital)) and float(self.initial_capital) > 0 else float(self.peak_capital)
        _curr_c = float(self.current_capital)
        _above_principal = _rm_math.isfinite(_curr_c) and _rm_math.isfinite(_init_c) and _curr_c >= _init_c
        drawdown = 0.0 if _above_principal else max(0.0, (_init_c - _curr_c) / max(_init_c, 1e-9))
        if not _rm_math.isfinite(drawdown) or self.is_halted or drawdown >= self.max_drawdown_limit:
            reasons.append(
                f"Max drawdown circuit breaker active ({drawdown * 100:.2f}% >= {self.max_drawdown_limit * 100}%)"
            )

        if self.daily_pnl < -self.current_capital * self.daily_loss_limit:
            reasons.append(
                f"Daily loss limit reached ({self.daily_pnl:.2f} < {-self.current_capital * self.daily_loss_limit:.2f})"
            )

        data_source = ctx.get("data_source")
        if not data_source:
            reasons.append("DataSource metadata is missing")

        last_data_time = ctx.get("data_timestamp")
        if last_data_time is not None and last_data_time != "":
            try:
                from datetime import timezone
                if isinstance(last_data_time, (int, float)):
                    dt = datetime.fromtimestamp(float(last_data_time), tz=timezone.utc)
                elif isinstance(last_data_time, datetime):
                    dt = last_data_time if last_data_time.tzinfo is not None else last_data_time.replace(tzinfo=timezone.utc)
                else:
                    s_ts = str(last_data_time).strip()
                    if s_ts.endswith("Z"):
                        s_ts = s_ts[:-1] + "+00:00"
                    dt = datetime.fromisoformat(s_ts)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                ref_now = self._to_utc(now)
                staleness = (ref_now - dt.astimezone(timezone.utc)).total_seconds()
                raw_stale = ctx.get("max_stale_seconds", 300)
                max_stale = self._safe_finite(raw_stale)
                if max_stale is None or max_stale < 0.0:
                    max_stale = 300.0
                if staleness > max_stale:
                    reasons.append(f"Stale market data: age {staleness:.1f}s > {max_stale}s")
            except Exception:
                reasons.append("Invalid data_timestamp format")

        if ctx.get("data_quality_passed") is False:
            reasons.append("DataQuality check failed (missing/inf/nan candles detected)")

        if ctx.get("reconciliation_fresh") is False:
            reasons.append("Reconciliation is not fresh or has pending discrepancies")

        if ctx.get("has_unknown_orders", False):
            reasons.append("There are UNKNOWN / in-flight orders waiting for remote resolution")

        db_path = self.db_path or ctx.get("db_path")
        if db_path and not is_reduce_only:
            try:
                from quant_core.db import managed_connection

                with managed_connection(str(db_path), timeout=1.0, immediate_write=True) as test_conn:
                    test_cur = test_conn.cursor()
                    test_cur.execute("CREATE TABLE IF NOT EXISTS _db_write_probe (id INTEGER PRIMARY KEY, ts TEXT)")
                    test_cur.execute(
                        "INSERT OR REPLACE INTO _db_write_probe (id, ts) VALUES (1, ?)",
                        (datetime.now(timezone.utc).isoformat(),),
                    )
            except Exception as e:
                reasons.append(f"Database write probe failed: {e}")

        if ctx.get("exchange_connected") is False:
            reasons.append("Exchange connectivity is offline")

        import math
        amt_safe = self._safe_finite(amount)
        prc_safe = self._safe_finite(price)
        amt_f = amt_safe if amt_safe is not None else float("nan")
        prc_f = prc_safe if prc_safe is not None else float("nan")

        amt_valid = math.isfinite(amt_f) and amt_f > 0.0
        prc_valid = math.isfinite(prc_f) and prc_f > 0.0
        if not amt_valid:
            reasons.append(f"INVALID_QUANTITY: Amount {amount} must be strictly positive")
        if not prc_valid:
            reasons.append(f"INVALID_PRICE: Price {price} must be strictly positive")

        try:
            min_qty = float(ctx.get("min_quantity", 0.0) or 0.0)
        except (TypeError, ValueError):
            min_qty = 0.0
        try:
            step_size = float(ctx.get("step_size", 0.001) or 0.0)
        except (TypeError, ValueError):
            step_size = 0.0
        if not math.isfinite(step_size) or step_size < 0.0:
            reasons.append(f"INVALID_STEP_SIZE: step_size {ctx.get('step_size')} is invalid")
            step_size = 0.0
        quantized_amt = amt_f if amt_valid else 0.0
        if step_size > 0 and amt_valid:
            from decimal import Decimal, ROUND_DOWN
            d_amt = Decimal(str(amt_f))
            d_step = Decimal(str(step_size))
            if ctx.get("auto_quantize_step", True):
                q_amt = float((d_amt / d_step).to_integral_value(rounding=ROUND_DOWN) * d_step)
                if q_amt <= 0 or (min_qty > 0 and q_amt < min_qty):
                    reasons.append(f"INVALID_QUANTITY: Amount {amount} quantizes to {q_amt} under step_size {step_size}")
                    quantized_amt = 0.0
                else:
                    amount = q_amt
                    quantized_amt = q_amt
            else:
                rem = d_amt % d_step
                if rem != Decimal("0"):
                    reasons.append(f"Amount {amount} violates step_size {step_size}")
                if min_qty > 0 and amt_f < min_qty:
                    reasons.append(f"INVALID_QUANTITY: Amount {amount} < min_quantity {min_qty}")

        notional = (quantized_amt * prc_f) if prc_valid else 0.0
        raw_min_not = ctx.get("min_notional", self.min_notional)
        parsed_min_not = self._safe_finite(self.min_notional if raw_min_not is None else raw_min_not)
        if parsed_min_not is None:
            min_not = float(self.min_notional)
        else:
            min_not = max(0.0, parsed_min_not)
        if notional < min_not:
            reasons.append(f"Notional value {notional:.2f} < minimum required {min_not:.2f}")

        try:
            tick_size = float(ctx.get("tick_size", 0.01) or 0.0)
        except (TypeError, ValueError):
            tick_size = 0.0
        if not math.isfinite(tick_size) or tick_size < 0.0:
            reasons.append(f"INVALID_TICK_SIZE: tick_size {ctx.get('tick_size')} is invalid")
            tick_size = 0.0
        if tick_size > 0 and prc_valid:
            try:
                from decimal import Decimal
                _d_prc = Decimal(str(prc_f))
                _d_tick = Decimal(str(tick_size))
                _rem_p = _d_prc % _d_tick
                if _rem_p != Decimal("0") and abs(_rem_p - _d_tick) > Decimal("1e-9"):
                    reasons.append(f"Price {price} violates tick_size {tick_size}")
            except Exception:
                remainder_p = prc_f % tick_size
                if round(remainder_p, 6) != 0 and round(abs(remainder_p - tick_size), 6) != 0:
                    reasons.append(f"Price {price} violates tick_size {tick_size}")

        raw_open_pos = ctx.get("open_positions_count")
        parsed_open_pos = self._safe_finite(0 if raw_open_pos is None else raw_open_pos)
        if raw_open_pos is not None and (parsed_open_pos is None or parsed_open_pos < 0.0):
            if not is_reduce_only:
                reasons.append("INVALID_OPEN_POSITIONS: open_positions_count must be a finite non-negative integer")
            open_positions = int(self.max_open_positions)
        else:
            open_positions = max(0, int(parsed_open_pos)) if parsed_open_pos is not None else 0
        is_existing_pos = bool(ctx.get("is_existing_position", False))
        if not is_reduce_only and (not is_existing_pos) and open_positions >= self.max_open_positions:
            reasons.append(f"Max open positions count reached ({open_positions} >= {self.max_open_positions})")

        raw_base_exp = ctx.get("total_exposure_notional", 0.0)
        parsed_base_exp = self._safe_finite(0.0 if raw_base_exp is None else raw_base_exp)
        if parsed_base_exp is None or parsed_base_exp < 0.0:
            reasons.append("INVALID_EXPOSURE: total_exposure_notional must be finite")
            base_exposure = 0.0
        else:
            base_exposure = parsed_base_exp
        _pyr_allowed = bool(ctx.get("allow_pyramid_leverage", False))
        _raw_eff_eq = ctx.get("effective_equity_usdt", 0.0)
        _parsed_eff_eq = self._safe_finite(0.0 if _raw_eff_eq is None else _raw_eff_eq)
        _eff_equity = _parsed_eff_eq if _parsed_eff_eq is not None else float("nan")
        if _pyr_allowed and not math.isfinite(_eff_equity):
            reasons.append("INVALID_EQUITY: effective_equity_usdt must be finite")
            _eff_equity = 0.0
        _eff_capital = max(self.current_capital, _eff_equity) if (_pyr_allowed and _eff_equity > 0.0) else self.current_capital
        eff_max_exposure_pct = max(float(self.max_exposure_pct), 6.5) if _pyr_allowed else float(self.max_exposure_pct)
        total_exposure = base_exposure + (0.0 if is_reduce_only else notional)
        max_exposure = _eff_capital * eff_max_exposure_pct
        if not is_reduce_only and total_exposure > max_exposure:
            reasons.append(f"Total exposure {total_exposure:.2f} exceeds cap {max_exposure:.2f}")

        is_live_mode = (
            mode == TradingMode.BITUNIX_LIVE
            or str(mode).upper() == "BITUNIX_LIVE"
            or bool(getattr(settings, "is_live", False))
        )
        eff_max_leverage = max(float(self.max_leverage), 6.5) if _pyr_allowed else float(self.max_leverage)
        settings_max_lev = float(getattr(settings, "max_leverage", 0.0) or 0.0)
        if is_live_mode and settings_max_lev > 0:
            eff_max_leverage = min(eff_max_leverage, settings_max_lev)

        if not is_reduce_only and eff_max_leverage > 0:
            req_lev_raw = ctx.get("leverage")
            if req_lev_raw is not None:
                _parsed_lev = self._safe_finite(req_lev_raw)
                req_lev = _parsed_lev if _parsed_lev is not None else float("inf")
                if not math.isfinite(req_lev) or req_lev <= 0 or req_lev > eff_max_leverage:
                    reasons.append(f"Requested leverage {req_lev_raw}x exceeds max_leverage {eff_max_leverage}x")
            if _eff_capital > 0:
                implied_leverage = total_exposure / _eff_capital
                if implied_leverage > eff_max_leverage + 1e-9:
                    reasons.append(f"Implied leverage {implied_leverage:.2f}x exceeds max_leverage {eff_max_leverage}x")

        if is_live_mode and not is_reduce_only:
            s_max_order = float(getattr(settings, "max_order_notional_usdt", 0.0) or 0.0)
            if s_max_order > 0 and notional > s_max_order:
                reasons.append(f"Order notional {notional:.2f} exceeds live MAX_ORDER_NOTIONAL_USDT ({s_max_order:.2f})")
            s_max_exp = float(getattr(settings, "max_total_exposure_usdt", 0.0) or 0.0)
            if s_max_exp > 0 and total_exposure > s_max_exp:
                reasons.append(f"Total exposure {total_exposure:.2f} exceeds live MAX_TOTAL_EXPOSURE_USDT ({s_max_exp:.2f})")
        if is_live_mode:
            s_max_daily = float(getattr(settings, "max_daily_loss_usdt", 0.0) or 0.0)
            if s_max_daily > 0 and self.daily_pnl < -s_max_daily:
                reasons.append(f"Daily loss {self.daily_pnl:.2f} exceeds live MAX_DAILY_LOSS_USDT (-{s_max_daily:.2f})")

        kb_rules = load_crypto_kb_runtime_rules()
        hmm_scale = 1.0
        crowd_scale = 1.0
        vol_scale = 1.0
        if not is_reduce_only:
            raw_hmm = ctx.get("hmm_p_high_vol")
            if raw_hmm is not None:
                hmm_scale = compute_hmm_posterior_throttle(
                    float(raw_hmm),
                    min_scale=float(kb_rules.get("hmm_high_vol_min_scale", 0.25) or 0.25),
                )
            raw_ret_win = ctx.get("returns_window")
            if raw_ret_win is not None:
                vol_res = compute_ewma_garch_vol_scale(raw_ret_win)
                vol_scale = float(vol_res.get("vol_scale", 1.0) or 1.0)
            raw_fr = ctx.get("funding_rate_8h")
            if raw_fr is not None:
                fr_parsed = self._safe_finite(raw_fr)
                if fr_parsed is not None:
                    s_up = str(side or "").strip().upper()
                    s_dir = 1 if s_up in ("BUY", "LONG") else (-1 if s_up in ("SELL", "SHORT") else 0)
                    raw_oi_chg = self._safe_finite(ctx.get("oi_change_pct")) or 0.0
                    c_ok, crowd_scale, c_reason = compute_funding_oi_crowding_scale(
                        s_dir,
                        fr_parsed,
                        oi_change_pct=float(raw_oi_chg),
                        kb_rules=kb_rules,
                    )
                    if not c_ok:
                        reasons.append(c_reason)
            raw_edge = ctx.get("expected_edge")
            if raw_edge is not None:
                edge_parsed = self._safe_finite(raw_edge)
                if edge_parsed is None:
                    reasons.append("INVALID_EXPECTED_EDGE")
                else:
                    _ot_u = str(order_type or "").strip().upper()
                    _is_maker_ot = _ot_u in ("LIMIT", "LIMIT_MAKER", "POST_ONLY", "GTX")
                    cost_res = self.evaluate_kb_execution_cost(
                        edge_parsed,
                        entry_mode=str(ctx.get("entry_mode") or ("maker" if _is_maker_ot else "taker")),
                        exit_mode=str(ctx.get("exit_mode") or "maker"),
                        funding_rate_8h=float(self._safe_finite(ctx.get("funding_rate_8h")) or 0.0),
                        slippage_bps=ctx.get("slippage_bps"),
                        kb_rules=kb_rules,
                    )
                    if not cost_res["allowed"]:
                        reasons.append(cost_res["reason"])

        if not reasons:
            return RiskDecision(
                action=DecisionAction.APPROVE,
                allowed=True,
                reasons=["All centralized risk checks passed"],
                max_allowed_amount=amount * min(hmm_scale, crowd_scale, vol_scale),
                details={
                    "notional": notional,
                    "drawdown_pct": round(drawdown * 100, 2),
                    "hmm_scale": hmm_scale,
                    "funding_crowd_scale": crowd_scale,
                    "vol_target_scale": vol_scale,
                    "kb_rules_count": int(kb_rules.get("actionable_rules_count", 0) or 0),
                },
            )

        if is_reduce_only:
            critical_blockers = [
                r
                for r in reasons
                if (
                    "Exchange connectivity" in r
                    or "INVALID_QUANTITY" in r
                    or "INVALID_PRICE" in r
                    or "quantizes to 0" in r
                )
            ]
            if critical_blockers:
                return RiskDecision(
                    action=DecisionAction.REJECT,
                    allowed=False,
                    reasons=critical_blockers,
                    max_allowed_amount=0.0,
                    details={"blocked_on_reduce": True},
                )
            return RiskDecision(
                action=DecisionAction.REDUCE_ONLY,
                allowed=True,
                reasons=reasons,
                max_allowed_amount=amount,
                details={"fallback_to_reduce_only": True},
            )

        return RiskDecision(
            action=DecisionAction.REJECT,
            allowed=False,
            reasons=reasons,
            max_allowed_amount=0.0,
            details={"fail_closed": True},
        )

    def check_drawdown(self, current_balance: float) -> bool:
        return self.update_capital(current_balance)

    @property
    def is_trading_halted(self) -> bool:
        return bool(self.is_halted)

    @classmethod
    def evaluate_kb_crowding_filter(
        cls,
        signal_dir: int,
        funding_rate_8h: float,
        *,
        kb_rules: dict[str, Any] | None = None,
    ) -> tuple[bool, float, str]:
        cfg = kb_rules or load_crypto_kb_runtime_rules()
        fr = cls._safe_finite(funding_rate_8h)
        if fr is None or signal_dir == 0:
            return True, 1.0, "OK"
        hard_thr = float(os.getenv("CRYPTO_KB_MAX_CROWD_FUNDING", str(cfg.get("max_crowding_funding_rate", 0.0005))) or 0.0005)
        soft_thr = float(os.getenv("CRYPTO_KB_SOFT_CROWD_FUNDING", str(cfg.get("soft_crowding_funding_rate", 0.00025))) or 0.00025)
        adverse_carry = fr if signal_dir > 0 else -fr
        if adverse_carry >= hard_thr:
            return False, 0.0, f"KB_FUNDING_CROWDING_BLOCK(rate={fr:+.5f},dir={signal_dir},thr={hard_thr:.5f})"
        if adverse_carry >= soft_thr:
            return True, 0.60, f"KB_FUNDING_CROWDING_SCALE(rate={fr:+.5f},scale=0.60)"
        return True, 1.0, "OK"

    @classmethod
    def evaluate_kb_execution_cost(
        cls,
        expected_edge: float,
        *,
        entry_mode: str = "maker",
        exit_mode: str = "maker",
        funding_rate_8h: float = 0.0,
        signal_dir: float = 1.0,
        slippage_bps: float | None = None,
        kb_rules: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        cfg = kb_rules or load_crypto_kb_runtime_rules()
        edge = cls._safe_finite(expected_edge)
        if edge is None or edge < 0.0:
            return {"allowed": False, "reason": f"KB_COST_BARRIER_INVALID_EDGE({expected_edge})"}
        maker_bps = float(cfg.get("maker_fee_bps", 2.0) or 2.0)
        taker_bps = float(cfg.get("taker_fee_bps", 5.0) or 5.0)
        _maker_modes = {"maker", "limit_maker", "post_only", "gtx"}
        _entry_is_maker = str(entry_mode or "").strip().lower() in _maker_modes
        _exit_is_maker = str(exit_mode or "").strip().lower() in _maker_modes
        in_fee = (maker_bps if _entry_is_maker else taker_bps) / 10000.0
        out_fee = (maker_bps if _exit_is_maker else taker_bps) / 10000.0
        if slippage_bps is None:
            slip_raw = float(cfg.get("default_slippage_bps", 1.5) if _entry_is_maker else cfg.get("taker_slippage_bps", 5.0))
        else:
            slip_raw = float(cls._safe_finite(slippage_bps) or 0.0)
        slip_pct = max(0.0, slip_raw) / 10000.0
        fr_val = float(cls._safe_finite(funding_rate_8h) or 0.0)
        dir_val = float(cls._safe_finite(signal_dir) or 1.0)
        adverse_carry = fr_val if dir_val >= 0.0 else -fr_val
        fr_cost = max(0.0, adverse_carry)
        mult = max(1.0, float(cfg.get("min_edge_cost_mult", 1.5) or 1.5))
        total_cost = in_fee + out_fee + slip_pct + fr_cost
        req_edge = total_cost * mult
        if edge < req_edge:
            return {
                "allowed": False,
                "reason": f"KB_COST_BARRIER_REJECT(edge={edge*10000:.1f}bps<req={req_edge*10000:.1f}bps)",
                "total_cost": round(total_cost, 6),
                "required_edge": round(req_edge, 6),
            }
        return {
            "allowed": True,
            "reason": "OK",
            "total_cost": round(total_cost, 6),
            "required_edge": round(req_edge, 6),
        }

    @staticmethod
    def compute_kl_shrunk_kelly_fraction(
        win_prob: float,
        payoff_ratio: float,
        n_samples: int = 30,
        *,
        prior_prob: float = 0.50,
        kl_alpha: float = 15.0,
        kelly_mult: float = 0.25,
        max_fraction: float = 0.25,
    ) -> float:
        """Delegate to module-level Empirical-Bayes KL-shrunk fractional Kelly sizer."""
        return compute_kl_shrunk_kelly_fraction(
            win_prob,
            payoff_ratio,
            n_samples,
            prior_prob=prior_prob,
            kl_alpha=kl_alpha,
            kelly_mult=kelly_mult,
            max_fraction=max_fraction,
        )

    @staticmethod
    def verify_exchange_liquidation_price(
        *,
        entry_price: float,
        stop_loss_price: float,
        side: str,
        exchange_liq_price: float | None,
        local_precheck_liq_price: float | None = None,
        precheck_leverage: float | None = None,
        exchange_confirmed_leverage: float | None = None,
        mmr_tier_known: bool = True,
        max_mismatch_pct: float = 0.05,
        min_liq_to_stop_ratio: float = 2.0,
    ) -> dict[str, Any]:
        """Final fail-closed verification against actual exchange-reported liqPrice (Binance/Bitunix).

        Local `(1/leverage) - MMR` is strictly a PRECHECK; orders are BLOCKED if MMR tier is
        unknown, exchange liqPrice is missing, local vs exchange mismatch exceeds tolerance, or
        liquidation buffer relative to stop-loss is insufficient.
        """
        import math as _liq_math

        try:
            ex_liq_val = float(exchange_liq_price) if exchange_liq_price is not None else None
        except (TypeError, ValueError):
            ex_liq_val = float("nan")
        try:
            local_liq_val = float(local_precheck_liq_price) if local_precheck_liq_price is not None else None
        except (TypeError, ValueError):
            local_liq_val = float("nan")
        try:
            entry = float(entry_price)
            stop = float(stop_loss_price)
        except (TypeError, ValueError):
            entry = float("nan")
            stop = float("nan")
        liq_diff = (
            round(abs(ex_liq_val - local_liq_val), 6)
            if (ex_liq_val is not None and local_liq_val is not None and _liq_math.isfinite(ex_liq_val) and _liq_math.isfinite(local_liq_val))
            else None
        )
        audit_fields = {
            "precheck_leverage": precheck_leverage,
            "exchange_confirmed_leverage": exchange_confirmed_leverage,
            "exchange_liquidation_price": ex_liq_val,
            "local_liquidation_estimate": local_liq_val,
            "liquidation_difference": liq_diff,
        }

        if not mmr_tier_known:
            return {"allowed": False, "action": "BLOCK_ORDER", "reason": "UNKNOWN_MMR_TIER", **audit_fields}
        if ex_liq_val is None or not _liq_math.isfinite(ex_liq_val) or ex_liq_val <= 0:
            return {"allowed": False, "action": "BLOCK_ORDER", "reason": "MISSING_EXCHANGE_LIQUIDATION_PRICE", **audit_fields}
        if not (_liq_math.isfinite(entry) and entry > 0.0 and _liq_math.isfinite(stop) and stop > 0.0):
            return {"allowed": False, "action": "BLOCK_ORDER", "reason": "INVALID_LIQUIDATION_INPUTS", **audit_fields}
        if local_liq_val is not None and not _liq_math.isfinite(local_liq_val):
            return {"allowed": False, "action": "BLOCK_ORDER", "reason": "INVALID_LIQUIDATION_INPUTS", **audit_fields}

        ex_liq = ex_liq_val

        if local_liq_val is not None and local_liq_val > 0:
            mismatch = abs(ex_liq - local_liq_val) / entry
            if mismatch > float(max_mismatch_pct):
                return {
                    "allowed": False,
                    "action": "BLOCK_ORDER",
                    "reason": f"LIQUIDATION_MISMATCH({mismatch*100:.2f}%>{max_mismatch_pct*100:.2f}%)",
                    **audit_fields,
                }

        s_up = side.upper()
        if s_up in ("BUY", "LONG"):
            stop_dist = entry - stop
            liq_dist = entry - ex_liq
            stop_to_liq = stop - ex_liq
        else:
            stop_dist = stop - entry
            liq_dist = ex_liq - entry
            stop_to_liq = ex_liq - stop

        if liq_dist <= 0 or stop_to_liq <= 0:
            return {
                "allowed": False,
                "action": "BLOCK_ORDER",
                "reason": f"INSUFFICIENT_LIQUIDATION_BUFFER(liq_dist={liq_dist:.4f}, stop_dist={stop_dist:.4f})",
                **audit_fields,
            }
        if stop_dist <= 0:
            stop_to_liq_pct = stop_to_liq / max(entry, 1e-9)
            if stop_to_liq_pct < 0.05:
                return {
                    "allowed": False,
                    "action": "BLOCK_ORDER",
                    "reason": f"INSUFFICIENT_PROFIT_LOCK_LIQ_BUFFER(stop_to_liq_pct={stop_to_liq_pct*100:.2f}%<5.00%)",
                    **audit_fields,
                }
            return {
                "allowed": True,
                "action": "APPROVE",
                "reason": "EXCHANGE_LIQUIDATION_CONFIRMED_PROFIT_LOCKED",
                "liq_to_stop_ratio": 999.0,
                "stop_to_liq_pct": round(stop_to_liq_pct, 4),
                **audit_fields,
            }
        if liq_dist < stop_dist * float(min_liq_to_stop_ratio):
            return {
                "allowed": False,
                "action": "BLOCK_ORDER",
                "reason": f"INSUFFICIENT_LIQUIDATION_BUFFER(liq_dist={liq_dist:.4f}, stop_dist={stop_dist:.4f})",
                **audit_fields,
            }

        return {
            "allowed": True,
            "action": "APPROVE",
            "reason": "EXCHANGE_LIQUIDATION_CONFIRMED",
            "liq_to_stop_ratio": round(liq_dist / stop_dist, 2),
            **audit_fields,
        }


def compute_kl_shrunk_kelly_fraction(
    win_prob: float,
    payoff_ratio: float,
    n_samples: int = 30,
    *,
    prior_prob: float = 0.50,
    kl_alpha: float = 15.0,
    kelly_mult: float = 0.25,
    max_fraction: float = 0.25,
) -> float:
    """Empirical-Bayes KL-shrunk fractional Kelly sizing to prevent small-sample over-betting."""
    import math
    for _arg in (win_prob, payoff_ratio, n_samples, prior_prob, kl_alpha, kelly_mult, max_fraction):
        if isinstance(_arg, bool):
            return 0.0
    try:
        wf = float(win_prob)
        pf = float(payoff_ratio)
        nf = float(n_samples)
        prf = float(prior_prob)
        kaf = float(kl_alpha)
        kmf = float(kelly_mult)
        mxf = float(max_fraction)
    except (TypeError, ValueError):
        return 0.0
    if not all(math.isfinite(v) for v in (wf, pf, nf, prf, kaf, kmf, mxf)):
        return 0.0
    n = max(0, int(nf))
    b = max(1e-6, pf)
    p_hat = max(0.01, min(0.99, wf))
    denom = n + max(0.0, kaf)
    if denom <= 0.0:
        return 0.0
    p_shrunk = (n * p_hat + max(0.0, kaf) * max(0.01, min(0.99, prf))) / denom
    q = 1.0 - p_shrunk
    raw_kelly = (p_shrunk * b - q) / b
    if raw_kelly <= 0.0 or kmf <= 0.0 or mxf <= 0.0:
        return 0.0
    return round(min(mxf, raw_kelly * kmf), 6)


def compute_hmm_posterior_throttle(p_high_vol: float, *, min_scale: float = 0.25) -> float:
    """Continuous regime throttle from HMM high-volatility posterior p_high in [0, 1]."""
    import math
    ms_raw = RiskManager._safe_finite(min_scale)
    ms = max(0.0, min(1.0, ms_raw)) if ms_raw is not None else 0.25
    p_raw = RiskManager._safe_finite(p_high_vol)
    if p_raw is None:
        return round(ms, 6)
    p = max(0.0, min(1.0, p_raw))
    return round(max(ms, 1.0 - (1.0 - ms) * p), 6)


def compute_cvar_position_cap(
    returns_window: list[float] | tuple[float, ...] | None,
    *,
    alpha: float = 0.05,
    max_cvar_pct: float = 0.03,
    min_scale: float = 0.20,
    proposed_side: str = "LONG",
) -> float:
    """P103: Direction-aware, NaN-safe CVaR cap (SHORT flips return sign so crashes are profit, not tail loss)."""
    import math
    ms_raw = RiskManager._safe_finite(min_scale)
    ms = max(0.0, min(1.0, ms_raw)) if ms_raw is not None else 0.20
    a_raw = RiskManager._safe_finite(alpha)
    eff_alpha = max(0.001, min(0.5, a_raw)) if a_raw is not None else 0.05
    mc_raw = RiskManager._safe_finite(max_cvar_pct)
    if mc_raw is None or mc_raw <= 0.0:
        return round(ms, 6)
    side_sign = -1.0 if str(proposed_side or "LONG").strip().upper() in ("SHORT", "SELL") else 1.0
    clean_vals: list[float] = []
    if returns_window is not None:
        for r in returns_window:
            if r is None or isinstance(r, bool):
                continue
            try:
                rf = float(r)
            except (TypeError, ValueError):
                continue
            if math.isfinite(rf):
                clean_vals.append(side_sign * rf)
    vals = sorted(clean_vals)
    if len(vals) < 10:
        return 1.0
    k = max(1, int(len(vals) * eff_alpha))
    tail = vals[:k]
    cvar = abs(min(0.0, sum(tail) / len(tail)))
    if cvar <= 1e-9 or cvar <= mc_raw:
        return 1.0
    return round(max(ms, min(1.0, mc_raw / cvar)), 6)


def compute_ewma_garch_vol_scale(
    returns_window: Any,
    *,
    target_vol_annual: float = 0.45,
    ewma_lambda: float = 0.94,
    garch_omega: float = 0.000005,
    garch_alpha: float = 0.10,
    garch_beta: float = 0.85,
    bars_per_year: float = 2190.0,
    min_scale: float = 0.25,
    max_scale: float = 1.0,
) -> dict[str, float]:
    """Dual-engine EWMA + GARCH(1,1) volatility target scaling clamped cleanly."""
    import math
    clean: list[float] = []
    if returns_window is not None:
        for r in returns_window:
            if r is None or isinstance(r, bool):
                continue
            try:
                rf = float(r)
            except (TypeError, ValueError):
                continue
            if math.isfinite(rf):
                clean.append(rf)
    if len(clean) < 10:
        return {"vol_scale": 1.0, "ewma_vol_ann": 0.0, "garch_vol_ann": 0.0, "forecast_vol_ann": 0.0}
    sample_var = max(1e-10, sum(x * x for x in clean) / len(clean))
    ewma_var = sample_var
    garch_var = sample_var
    lam_raw = RiskManager._safe_finite(ewma_lambda)
    lam = max(0.5, min(0.99, lam_raw if lam_raw is not None else 0.94))
    ga_raw = RiskManager._safe_finite(garch_alpha)
    gb_raw = RiskManager._safe_finite(garch_beta)
    go_raw = RiskManager._safe_finite(garch_omega)
    ga = max(0.0, min(0.98, ga_raw if ga_raw is not None else 0.10))
    gb = max(0.0, min(0.98, gb_raw if gb_raw is not None else 0.85))
    go = max(0.0, go_raw if go_raw is not None else 0.000005)
    if ga + gb >= 0.99:
        gb = max(0.0, 0.98 - ga)
    for r in clean:
        r2 = r * r
        ewma_var = lam * ewma_var + (1.0 - lam) * r2
        garch_var = go + ga * r2 + gb * garch_var
    ann_raw = RiskManager._safe_finite(bars_per_year)
    ann = max(1.0, ann_raw if ann_raw is not None else 2190.0)
    ewma_vol_ann = math.sqrt(max(0.0, ewma_var) * ann)
    garch_vol_ann = math.sqrt(max(0.0, garch_var) * ann)
    forecast_vol = max(ewma_vol_ann, garch_vol_ann)
    if not math.isfinite(forecast_vol) or forecast_vol <= 1e-6:
        return {"vol_scale": 1.0, "ewma_vol_ann": 0.0, "garch_vol_ann": 0.0, "forecast_vol_ann": 0.0}
    lo_raw = RiskManager._safe_finite(min_scale)
    hi_raw = RiskManager._safe_finite(max_scale)
    lo = max(0.0, lo_raw if lo_raw is not None else 0.25)
    hi = max(lo, hi_raw if hi_raw is not None else 1.0)
    tv_raw = RiskManager._safe_finite(target_vol_annual)
    tv = max(0.0, tv_raw if tv_raw is not None else 0.45)
    raw_scale = tv / forecast_vol
    clamped = max(lo, min(hi, raw_scale))
    return {
        "vol_scale": round(clamped, 6),
        "ewma_vol_ann": round(ewma_vol_ann, 6),
        "garch_vol_ann": round(garch_vol_ann, 6),
        "forecast_vol_ann": round(forecast_vol, 6),
    }


def compute_funding_oi_crowding_scale(
    signal_dir: int,
    funding_rate_8h: float,
    oi_change_pct: float = 0.0,
    *,
    kb_rules: dict[str, Any] | None = None,
) -> tuple[bool, float, str]:
    """Deleverage/block when funding carry AND open-interest growth indicate leveraged crowding."""
    dir_raw = RiskManager._safe_finite(signal_dir)
    eff_dir = 1 if (dir_raw is not None and dir_raw > 0) else (-1 if (dir_raw is not None and dir_raw < 0) else 0)
    ok_base, scale_base, reason_base = RiskManager.evaluate_kb_crowding_filter(
        eff_dir, funding_rate_8h, kb_rules=kb_rules
    )
    if not ok_base or eff_dir == 0:
        return ok_base, scale_base, reason_base
    fr = RiskManager._safe_finite(funding_rate_8h) or 0.0
    oi_chg = RiskManager._safe_finite(oi_change_pct) or 0.0
    adverse_fr = fr if eff_dir > 0 else -fr
    if adverse_fr > 0.0001 and oi_chg >= 0.12:
        return True, min(scale_base, 0.50), f"KB_FUNDING_OI_CROWDING_DELEVERAGE(fr={fr:+.5f},oi={oi_chg:+.2%},scale=0.50)"
    if adverse_fr > 0.0 and oi_chg >= 0.06:
        return True, min(scale_base, 0.75), f"KB_FUNDING_OI_SOFT_THROTTLE(fr={fr:+.5f},oi={oi_chg:+.2%},scale=0.75)"
    if oi_chg <= -0.10 and abs(adverse_fr) >= 0.00015:
        return True, min(scale_base, 0.65), f"KB_OI_FLUSH_DELEVERAGE(oi={oi_chg:+.2%},scale=0.65)"
    return True, scale_base, reason_base
