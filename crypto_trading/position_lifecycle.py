"""Position lifecycle state-machine mixin for CryptoTradingBot (cooldowns, stops, SL/TP/trailing)."""
from __future__ import annotations
import logging
_logger = logging.getLogger(__name__)

import math
from typing import Any


_P427_PROFIT_LOCK_AND_MAX_HOLD_EXIT = True


def _safe_finite_nonneg(raw_val: Any, default: float = 0.0) -> float:
    if raw_val is None or isinstance(raw_val, bool):
        return float(default)
    try:
        fv = float(raw_val)
    except (TypeError, ValueError):
        return float(default)
    return fv if (math.isfinite(fv) and fv >= 0.0) else float(default)


class PositionLifecycleMixin:
    """Manages position cooldowns, flat resets, stop ratcheting, partial TP, and Chandelier trails."""

    def _cooldown_bars_for_timeframe(self) -> int:
        tf = str(getattr(self, "exec_timeframe", "3m") or "3m").strip().lower()
        return {"1m": 20, "3m": 15, "5m": 10, "15m": 6, "1h": 4, "4h": 2}.get(tf, 10)

    def _reset_flat_state(self) -> None:
        from crypto_trading.execution_core import OrderState as _CoreOrderState
        self._last_flat_order_state = _CoreOrderState(
            order_id="",
            symbol=str(getattr(self, "symbol", "") or ""),
            side="BUY",
            target_qty=0.0,
            filled_qty=0.0,
            remaining_qty=0.0,
            status="CANCELLED",
        )
        _prev_ep = _safe_finite_nonneg(getattr(self, "entry_price", 0.0), 0.0)
        if _prev_ep > 0.0:
            self._last_known_entry_price = _prev_ep
        if str(getattr(self, "position_side", "FLAT") or "FLAT").upper() in ("LONG", "SHORT"):
            self._last_known_position_side = str(self.position_side).upper()
        self.position = 0.0
        self.position_side = "FLAT"
        self.entry_price = 0.0
        self.entry_fee_usdt = 0.0
        self.active_stop_loss = 0.0
        self.active_take_profit = 0.0
        self.partial_tp_taken = False
        self.pyramided = False
        self._bars_held = 0
        self._entry_bar_ts = None
        self._peak_favorable_px = 0.0
        self._last_funding_slot = None
        self.pending_limit_order = None
        self._pyramid_state = None
        self.pyramid_level = 0
        self.pyramid_last_trigger_px = 0.0
        self.pyramid_initial_equity = 0.0
        self.pyramid_managed_stop = False

    def _record_close_state(self, closed_side: str) -> None:
        self._post_exit_cooldown = self._cooldown_bars_for_timeframe()
        self._locked_dir_until_reset = 1 if closed_side == "LONG" else (-1 if closed_side == "SHORT" else 0)
        self._bars_held = 0
        self._entry_bar_ts = None
        self.pyramided = False
        self._peak_favorable_px = 0.0
        self._pyramid_state = None
        self.pyramid_level = 0
        self.pyramid_last_trigger_px = 0.0
        self.pyramid_initial_equity = 0.0
        self.pyramid_managed_stop = False
        self.active_stop_loss = 0.0
        self.active_take_profit = 0.0
        self.partial_tp_taken = False
        self.entry_fee_usdt = 0.0

    def _init_or_ratchet_stops(self, side: str, price: float, atr: float) -> None:
        """Anchor stop-loss at entry (capped at max_stop_loss_pct) and only trail favorably."""
        try:
            price = float(price)
            atr = float(atr)
        except (TypeError, ValueError):
            return
        if not (math.isfinite(price) and price > 0.0):
            return
        if not (math.isfinite(atr) and atr >= 0.0):
            atr = 0.0
        _p418_init_guard = "P418_NONE_SL_TP_COERCE"
        try:
            _sl_val = float(getattr(self, "active_stop_loss", 0.0) or 0.0)
        except (TypeError, ValueError):
            _sl_val = 0.0
        self.active_stop_loss = _sl_val if (math.isfinite(_sl_val) and _sl_val > 0.0) else 0.0
        try:
            _tp_val = float(getattr(self, "active_take_profit", 0.0) or 0.0)
        except (TypeError, ValueError):
            _tp_val = 0.0
        self.active_take_profit = _tp_val if (math.isfinite(_tp_val) and _tp_val > 0.0) else 0.0
        pos_risk = self.risk_manager.calculate_position_size(price, atr)

        def _finite_pos(val: Any, default: float = 0.0) -> float:
            try:
                f = float(val)
                return f if (math.isfinite(f) and f > 0.0) else default
            except (TypeError, ValueError):
                return default

        _raw_sl_pct = (
            _finite_pos(getattr(self.strategy, "max_stop_loss_pct", 0.0))
            or _finite_pos(getattr(self, "max_stop_loss_pct", 0.0))
            or 0.015
        )
        _eff_max_sl_pct = min(_raw_sl_pct, 0.015) if _raw_sl_pct > 0.0 else 0.015
        max_dist = price * _eff_max_sl_pct
        _strat_sl_mult = _finite_pos(getattr(self.strategy, "sl_atr_mult", 0.0))
        _has_explicit_tp_attr = hasattr(self.strategy, "tp_atr_mult")
        _strat_tp_mult = _finite_pos(getattr(self.strategy, "tp_atr_mult", 0.0))
        _strat_trail_mult = _finite_pos(getattr(self.strategy, "trail_atr_mult", 0.0))
        if side == "LONG":
            raw_sl = (price - _strat_sl_mult * atr) if (_strat_sl_mult > 0 and atr > 0) else _safe_finite_nonneg(pos_risk.get("stop_loss_long") if isinstance(pos_risk, dict) else 0.0, 0.0)
            if _has_explicit_tp_attr and _strat_tp_mult <= 0.0:
                target_tp = 0.0
            else:
                target_tp = (price + _strat_tp_mult * atr) if (_strat_tp_mult > 0 and atr > 0) else _safe_finite_nonneg(pos_risk.get("take_profit_long") if isinstance(pos_risk, dict) else 0.0, 0.0)
            if not math.isfinite(raw_sl) or raw_sl <= 0.0 or raw_sl >= price:
                raw_sl = price - max_dist
            capped_sl = max(raw_sl, price - max_dist)
            if (not math.isfinite(target_tp) or target_tp <= price) and not (_has_explicit_tp_attr and _strat_tp_mult <= 0.0):
                target_tp = price + (2.0 * max_dist)
            if self.active_stop_loss <= 0.0:
                self._peak_favorable_px = price
                self.active_stop_loss = capped_sl
                self.active_take_profit = target_tp
            elif _strat_trail_mult > 0.0 and atr > 0:
                self._peak_favorable_px = max(float(getattr(self, "_peak_favorable_px", 0.0) or self.entry_price or price), price)
                self.active_stop_loss = max(self.active_stop_loss, self._peak_favorable_px - _strat_trail_mult * atr)
            else:
                self._peak_favorable_px = max(float(getattr(self, "_peak_favorable_px", 0.0) or self.entry_price or price), price)
                if self.entry_price > 0 and atr > 0:
                    _be_mult = min(2.0, max(0.8, _finite_pos(getattr(self.strategy, "breakeven_trigger_atr", 1.25), 1.25)))
                    gain = self._peak_favorable_px - self.entry_price
                    if gain >= _be_mult * atr:
                        self.active_stop_loss = max(self.active_stop_loss, self.entry_price * 1.0016)
                    if gain >= max(1.8, _be_mult + 0.4) * atr:
                        _ch_mult = 2.5 if gain >= 6.0 * atr else 1.5
                        self.active_stop_loss = max(self.active_stop_loss, self._peak_favorable_px - _ch_mult * atr)
        elif side == "SHORT":
            _pyr_lvl = int(getattr(self, "pyramid_level", 0) or 0)
            _prev_pk_init = float(getattr(self, "_peak_favorable_px", 0.0) or 0.0)
            _short_cap_pk = min(self.entry_price, price) if self.entry_price > 0.0 else price
            if _prev_pk_init <= 0.0 or (self.entry_price > 0.0 and _prev_pk_init > self.entry_price):
                self._peak_favorable_px = _short_cap_pk
            else:
                self._peak_favorable_px = min(_prev_pk_init, price)
            if bool(getattr(self, "pyramid_managed_stop", False)) and _pyr_lvl > 0:
                _cur_sl = float(getattr(self, "active_stop_loss", 0.0) or 0.0)
                if not math.isfinite(_cur_sl) or _cur_sl <= 0.0:
                    raw_sl = (price + _strat_sl_mult * atr) if (_strat_sl_mult > 0 and atr > 0) else _safe_finite_nonneg(pos_risk.get("stop_loss_short") if isinstance(pos_risk, dict) else 0.0, 0.0)
                    if not math.isfinite(raw_sl) or raw_sl <= 0.0 or raw_sl <= price:
                        raw_sl = price + max_dist
                    self.active_stop_loss = min(raw_sl, price + max_dist)
                return
            raw_sl = (price + _strat_sl_mult * atr) if (_strat_sl_mult > 0 and atr > 0) else _safe_finite_nonneg(pos_risk.get("stop_loss_short") if isinstance(pos_risk, dict) else 0.0, 0.0)
            if _has_explicit_tp_attr and _strat_tp_mult <= 0.0:
                target_tp = 0.0
            else:
                target_tp = (price - _strat_tp_mult * atr) if (_strat_tp_mult > 0 and atr > 0) else _safe_finite_nonneg(pos_risk.get("take_profit_short") if isinstance(pos_risk, dict) else 0.0, 0.0)
            if not math.isfinite(raw_sl) or raw_sl <= 0.0 or raw_sl <= price:
                raw_sl = price + max_dist
            capped_sl = min(raw_sl, price + max_dist)
            if (not math.isfinite(target_tp) or target_tp <= 0.0 or target_tp >= price) and not (_has_explicit_tp_attr and _strat_tp_mult <= 0.0):
                target_tp = max(price * 0.01, price - (2.0 * max_dist))
            if self.active_stop_loss <= 0.0:
                self._peak_favorable_px = price
                self.active_stop_loss = capped_sl
                self.active_take_profit = target_tp
            elif _strat_trail_mult > 0.0 and atr > 0:
                _prev_pk = float(getattr(self, "_peak_favorable_px", 0.0) or 0.0)
                self._peak_favorable_px = min(_prev_pk, price) if _prev_pk > 0.0 else min(self.entry_price or price, price)
                self.active_stop_loss = min(self.active_stop_loss, self._peak_favorable_px + _strat_trail_mult * atr)
            else:
                _prev_pk = float(getattr(self, "_peak_favorable_px", 0.0) or 0.0)
                self._peak_favorable_px = min(_prev_pk, price) if _prev_pk > 0.0 else min(self.entry_price or price, price)
                if self.entry_price > 0 and atr > 0:
                    _be_mult = min(2.0, max(0.8, _finite_pos(getattr(self.strategy, "breakeven_trigger_atr", 1.25), 1.25)))
                    gain = self.entry_price - self._peak_favorable_px
                    if gain >= _be_mult * atr:
                        self.active_stop_loss = min(self.active_stop_loss, self.entry_price * 0.9984)
                    if gain >= max(1.8, _be_mult + 0.4) * atr:
                        _ch_mult = 2.5 if gain >= 6.0 * atr else 1.5
                        self.active_stop_loss = min(self.active_stop_loss, self._peak_favorable_px + _ch_mult * atr)

    def _manage_open_position(
        self,
        *,
        side: str,
        current_price: float,
        bar_high: float,
        bar_low: float,
        atr: float,
        min_qty: float,
        partial_tp_mult: float,
        use_intrabar: bool,
        bar_open: float | None = None,
    ) -> bool:
        """Manage hard SL, 50% Maker partial TP, full Maker TP, Break-Even Lock & Chandelier Profit Ratchet."""
        try:
            current_price = float(current_price)
        except (TypeError, ValueError):
            return False
        if not (math.isfinite(current_price) and current_price > 0.0):
            return False
        try:
            _bh = float(bar_high)
            safe_high = _bh if (math.isfinite(_bh) and _bh > 0.0) else current_price
        except (TypeError, ValueError):
            safe_high = current_price
        try:
            _bl = float(bar_low)
            safe_low = _bl if (math.isfinite(_bl) and _bl > 0.0) else current_price
        except (TypeError, ValueError):
            safe_low = current_price
        if safe_high < safe_low:
            safe_high, safe_low = safe_low, safe_high
        safe_open: float | None = None
        if bar_open is not None:
            try:
                _bo = float(bar_open)
                if math.isfinite(_bo) and _bo > 0.0:
                    safe_open = _bo
            except (TypeError, ValueError):
                safe_open = None
        atr = _safe_finite_nonneg(atr, 0.0)
        min_qty = _safe_finite_nonneg(min_qty, 0.0)
        partial_tp_mult = _safe_finite_nonneg(partial_tp_mult, 0.0)
        norm_side = str(side or "").strip().upper()
        if norm_side not in ("LONG", "SHORT"):
            return False
        try:
            _pos_qty = float(getattr(self, "position", 0.0) or 0.0)
        except (TypeError, ValueError):
            return False
        if not (math.isfinite(_pos_qty) and _pos_qty > 0.0):
            return False
        is_long = norm_side == "LONG"
        close_side = "SELL" if is_long else "BUY"
        _p340_marker = "P340_NORM_SIDE_LIFECYCLE"
        _p418_manage_guard = "P418_MANAGE_NONE_SL_TP_COERCE"
        try:
            _sl_mgr = float(getattr(self, "active_stop_loss", 0.0) or 0.0)
        except (TypeError, ValueError):
            _sl_mgr = 0.0
        self.active_stop_loss = _sl_mgr if (math.isfinite(_sl_mgr) and _sl_mgr > 0.0) else 0.0
        try:
            _tp_mgr = float(getattr(self, "active_take_profit", 0.0) or 0.0)
        except (TypeError, ValueError):
            _tp_mgr = 0.0
        self.active_take_profit = _tp_mgr if (math.isfinite(_tp_mgr) and _tp_mgr > 0.0) else 0.0
        if self.active_stop_loss <= 0.0:
            self._init_or_ratchet_stops(norm_side, self.entry_price, atr)
        if self.active_stop_loss <= 0.0 and self.entry_price > 0.0:
            self.active_stop_loss = self.entry_price * (0.985 if is_long else 1.015)
            if self.active_take_profit <= 0.0:
                self.active_take_profit = self.entry_price * (1.030 if is_long else 0.970)

        _sl_is_ratcheted = (
            (is_long and self.entry_price > 0 and self.active_stop_loss >= self.entry_price)
            or ((not is_long) and self.entry_price > 0 and self.active_stop_loss <= self.entry_price)
        )
        _eff_intrabar_sl = use_intrabar and (not _sl_is_ratcheted)
        sl_trigger_px = (min(current_price, safe_low) if is_long else max(current_price, safe_high)) if _eff_intrabar_sl else current_price
        fav_px = (max(current_price, safe_high) if is_long else min(current_price, safe_low)) if use_intrabar else current_price

        sl_hit = (sl_trigger_px <= self.active_stop_loss) if is_long else (sl_trigger_px >= self.active_stop_loss)
        if sl_hit:
            if self.exchange_adapter is None:
                stop_slip = 0.0003
                if is_long:
                    if safe_open is not None and safe_open <= self.active_stop_loss:
                        sl_exec_px = safe_open
                    else:
                        worst_px = min(current_price, safe_low) if use_intrabar else current_price
                        sl_exec_px = min(self.active_stop_loss, max(worst_px, self.active_stop_loss * (1.0 - stop_slip)))
                else:
                    if safe_open is not None and safe_open >= self.active_stop_loss:
                        sl_exec_px = safe_open
                    else:
                        worst_px = max(current_price, safe_high) if use_intrabar else current_price
                        sl_exec_px = max(self.active_stop_loss, min(worst_px, self.active_stop_loss * (1.0 + stop_slip)))
            else:
                sl_exec_px = current_price if ((current_price <= self.active_stop_loss) if is_long else (current_price >= self.active_stop_loss)) else self.active_stop_loss
            side_label = "多頭" if is_long else "空頭"
            executed = self.execute_order(
                close_side,
                self.position,
                sl_exec_px,
                reason=f"觸發{side_label}棘輪停損 ({self.active_stop_loss:.6g})",
                reduce_only=True,
                prefer_maker=False,
            )
            if executed is not False:
                self._record_close_state(norm_side)
                return True
            return False

        if (
            partial_tp_mult > 0
            and float(getattr(self, "entry_price", 0.0) or 0.0) > 0.0
            and not getattr(self, "partial_tp_taken", False)
            and not getattr(self.strategy, "enable_crash_short_pyramider", False)
            and not getattr(self, "pyramid_managed_stop", False)
            and atr > 0
            and self.position >= min_qty * 2
            and (self.position * 0.5 * fav_px) >= 12.0
        ):
            partial_tp_px = (self.entry_price + partial_tp_mult * atr) if is_long else (self.entry_price - partial_tp_mult * atr)
            partial_hit = (fav_px >= partial_tp_px) if is_long else (fav_px <= partial_tp_px)
            if partial_hit:
                self.partial_tp_taken = True
                side_label = "多頭" if is_long else "空頭"
                executed = self.execute_order(
                    close_side,
                    self.position * 0.5,
                    partial_tp_px,
                    reason=f"達到{side_label} {partial_tp_mult:.1f}x ATR 分批止盈 50% (Maker)",
                    reduce_only=True,
                    prefer_maker=True,
                )
                if executed is not False:
                    if hasattr(self, "base_qty"):
                        self.base_qty = min(float(getattr(self, "base_qty", 0.0) or 0.0), max(0.0, float(getattr(self, "position", 0.0) or 0.0)))
                    self.active_take_profit = 0.0
                    self.active_stop_loss = (
                        max(self.active_stop_loss, self.entry_price * 1.0016)
                        if is_long
                        else (min(self.active_stop_loss, self.entry_price * 0.9984) if self.active_stop_loss > 0 else self.entry_price * 0.9984)
                    )
                    return True
                if not isinstance(getattr(self, "pending_limit_order", None), dict) or not self.pending_limit_order:
                    self.partial_tp_taken = False
                return False

        if (
            not getattr(self, "pyramid_managed_stop", False)
            and not getattr(self.strategy, "enable_crash_short_pyramider", False)
            and atr > 0.0
            and self.entry_price > 0.0
        ):
            _occ_max_hold = int(_safe_finite_nonneg(getattr(self.strategy, "max_hold_bars", 0), 0.0))
            _occ_bars = int(_safe_finite_nonneg(getattr(self, "_bars_held", 0), 0.0))
            _occ_cut = max(12, int(_occ_max_hold * 0.55)) if _occ_max_hold > 0 else 24
            _adverse_dist = (self.entry_price - current_price) if is_long else (current_price - self.entry_price)
            _hit_mid_underwater = _occ_bars >= _occ_cut and _adverse_dist >= 1.5 * atr
            _hit_max_hold_underwater = _occ_max_hold > 0 and _occ_bars >= _occ_max_hold and _adverse_dist > 0.0
            if _hit_mid_underwater or _hit_max_hold_underwater:
                side_label = "多頭" if is_long else "空頭"
                _ts_label = "超時水下強制出場" if _hit_max_hold_underwater and not _hit_mid_underwater else "水下滯留時間止損"
                executed = self.execute_order(
                    close_side,
                    self.position,
                    current_price,
                    reason=f"觸發{side_label}{_ts_label} ({_occ_bars} bars, -{_adverse_dist / atr:.2f}x ATR)",
                    reduce_only=True,
                    prefer_maker=False,
                )
                if executed is not False:
                    self._record_close_state(norm_side)
                    return True
                return False

        tp_hit = self.active_take_profit > 0 and ((fav_px >= self.active_take_profit) if is_long else (fav_px <= self.active_take_profit))
        if tp_hit:
            side_label = "多頭" if is_long else "空頭"
            executed = self.execute_order(
                close_side,
                self.position,
                self.active_take_profit,
                reason=f"達到{side_label}策略目標停利 ({self.active_take_profit:.6g})",
                reduce_only=True,
                prefer_maker=True,
            )
            if executed is not False:
                self._record_close_state(norm_side)
                return True
            return False

        self._init_or_ratchet_stops(norm_side, current_price, atr)
        return False

    def apply_structural_chart_brackets(self, side: str, entry_px: float, atr: float, row: Any) -> None:
        """Anchor initial SL behind swing S/R or trendline support & extend TP toward Fib 1.272/1.618 when R:R >= 1.8."""
        try:
            entry_px = float(entry_px)
            atr = float(atr)
        except (TypeError, ValueError):
            return
        if row is None or not (math.isfinite(entry_px) and entry_px > 0.0 and math.isfinite(atr) and atr > 0.0):
            return
        _getter = row.get if hasattr(row, "get") else (lambda k, d=None: getattr(row, k, d))
        def _safe_pos(val: Any, default: float = 0.0) -> float:
            if val is None or isinstance(val, bool):
                return default
            try:
                fv = float(val)
                return fv if (math.isfinite(fv) and fv > 0.0) else default
            except (TypeError, ValueError):
                return default
        _raw_sl_pct = _safe_pos(getattr(self.strategy, "max_stop_loss_pct", 0.0)) or _safe_pos(getattr(self, "max_stop_loss_pct", 0.0)) or 0.015
        _eff_max_sl_pct = min(_raw_sl_pct, 0.015) if _raw_sl_pct > 0.0 else 0.015
        _sl_mult = _safe_pos(getattr(self.strategy, "sl_atr_mult", 0.0), 2.0)

        def _num(key: str) -> float:
            try:
                v = float(_getter(key, float("nan")))
                return v if (math.isfinite(v) and v > 0.0) else float("nan")
            except (TypeError, ValueError):
                return float("nan")

        self.active_stop_loss = _safe_finite_nonneg(getattr(self, "active_stop_loss", 0.0), 0.0)
        self.active_take_profit = _safe_finite_nonneg(getattr(self, "active_take_profit", 0.0), 0.0)
        norm_side = str(side or "").strip().upper()
        if norm_side == "LONG":
            sup_cands = [x for x in (_num("sr_support"), _num("tl_up_support"), _num("psych_round_support")) if math.isfinite(x)]
            valid_sups = [s for s in sup_cands if (entry_px - _sl_mult * atr) <= s <= (entry_px - 0.70 * atr)]
            if valid_sups:
                struct_sl = max(valid_sups) - 0.25 * atr
                floor_sl = entry_px * (1.0 - _eff_max_sl_pct)
                self.active_stop_loss = max(self.active_stop_loss, max(struct_sl, floor_sl))
            if self.active_take_profit > 0.0:
                risk = max(entry_px - self.active_stop_loss, 0.5 * atr)
                tp_cands = [x for x in (_num("fib_ext_1272_long"), _num("fib_ext_1618_long"), _num("sr_resistance")) if math.isfinite(x) and x >= entry_px + 1.8 * risk]
                if tp_cands:
                    best_tp = min(max(self.active_take_profit, min(tp_cands)), entry_px + 7.5 * atr)
                    p_res = _num("psych_round_resist")
                    if math.isfinite(p_res) and abs(best_tp - p_res) <= 0.18 * atr and p_res > entry_px + 1.5 * risk:
                        best_tp = p_res - 0.06 * atr
                    self.active_take_profit = float(best_tp)
        elif norm_side == "SHORT" and not bool(getattr(self, "pyramid_managed_stop", False)):
            res_cands = [x for x in (_num("sr_resistance"), _num("tl_dn_resist"), _num("psych_round_resist")) if math.isfinite(x)]
            valid_res = [r for r in res_cands if (entry_px + 0.70 * atr) <= r <= (entry_px + _sl_mult * atr)]
            if valid_res:
                struct_sl = min(valid_res) + 0.25 * atr
                ceil_sl = entry_px * (1.0 + _eff_max_sl_pct)
                self.active_stop_loss = min(self.active_stop_loss, min(struct_sl, ceil_sl)) if self.active_stop_loss > 0.0 else min(struct_sl, ceil_sl)
            if self.active_take_profit > 0.0:
                risk = max(self.active_stop_loss - entry_px, 0.5 * atr) if self.active_stop_loss > 0.0 else _sl_mult * atr
                tp_cands = [x for x in (_num("fib_ext_1272_short"), _num("fib_ext_1618_short"), _num("sr_support")) if math.isfinite(x) and 0.0 < x <= entry_px - 1.8 * risk]
                if tp_cands:
                    best_tp = max(min(self.active_take_profit, max(tp_cands)), max(1e-8, entry_px - 7.5 * atr))
                    p_sup = _num("psych_round_support")
                    if math.isfinite(p_sup) and abs(best_tp - p_sup) <= 0.18 * atr and 0.0 < p_sup < entry_px - 1.5 * risk:
                        best_tp = p_sup + 0.06 * atr
                    self.active_take_profit = float(best_tp)

    def ratchet_trendline_stop(self, side: str, current_price: float, atr: float, row: Any) -> None:
        """Snap trailing stop along confirmed causal ascending/descending trendline once in >= 1.0*ATR profit."""
        try:
            current_price = float(current_price)
            atr = float(atr)
            _entry_px = float(getattr(self, "entry_price", 0.0) or 0.0)
        except (TypeError, ValueError):
            return
        if row is None or not (
            math.isfinite(current_price)
            and current_price > 0.0
            and math.isfinite(atr)
            and atr > 0.0
            and math.isfinite(_entry_px)
            and _entry_px > 0.0
        ):
            return
        if bool(getattr(self, "pyramid_managed_stop", False)):
            return
        _getter = row.get if hasattr(row, "get") else (lambda k, d=None: getattr(row, k, d))
        norm_side = str(side or "").strip().upper()
        _cur_sl = _safe_finite_nonneg(getattr(self, "active_stop_loss", 0.0), 0.0)
        try:
            if norm_side == "LONG" and (current_price - _entry_px) >= 1.0 * atr:
                tl = float(_getter("tl_up_support", float("nan")))
                if math.isfinite(tl) and _entry_px < tl < current_price - 0.35 * atr:
                    self.active_stop_loss = max(_cur_sl, tl - 0.25 * atr)
            elif norm_side == "SHORT" and (_entry_px - current_price) >= 1.0 * atr:
                tl = float(_getter("tl_dn_resist", float("nan")))
                if math.isfinite(tl) and (current_price + 0.35 * atr) < tl < _entry_px:
                    cand_sl = tl + 0.25 * atr
                    self.active_stop_loss = min(_cur_sl, cand_sl) if _cur_sl > 0.0 else cand_sl
        except (TypeError, ValueError) as _exc_l461:
            _logger.debug("Suppressed %s at position_lifecycle.py:461: %s", type(_exc_l461).__name__, _exc_l461)


__all__ = ["PositionLifecycleMixin"]
