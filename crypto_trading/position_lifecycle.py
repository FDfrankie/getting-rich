"""Position lifecycle state-machine mixin for CryptoTradingBot (cooldowns, stops, SL/TP/trailing)."""
from __future__ import annotations

from typing import Any


class PositionLifecycleMixin:
    """Manages position cooldowns, flat resets, stop ratcheting, partial TP, and Chandelier trails."""

    def _cooldown_bars_for_timeframe(self) -> int:
        tf = str(getattr(self, "exec_timeframe", "3m") or "3m").strip().lower()
        return {"1m": 20, "3m": 15, "5m": 10, "15m": 6, "1h": 4, "4h": 2}.get(tf, 10)

    def _reset_flat_state(self) -> None:
        """Reset all position-scoped fields cleanly when position reaches FLAT."""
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

    def _init_or_ratchet_stops(self, side: str, price: float, atr: float) -> None:
        """Anchor stop-loss at entry (capped at max_stop_loss_pct) and only trail favorably."""
        pos_risk = self.risk_manager.calculate_position_size(price, atr)
        _eff_max_sl_pct = float(getattr(self.strategy, "max_stop_loss_pct", 0.0) or self.max_stop_loss_pct)
        max_dist = price * _eff_max_sl_pct
        _strat_sl_mult = float(getattr(self.strategy, "sl_atr_mult", 0.0) or 0.0)
        _has_explicit_tp_attr = hasattr(self.strategy, "tp_atr_mult")
        _strat_tp_mult = float(getattr(self.strategy, "tp_atr_mult", 0.0) or 0.0)
        _strat_trail_mult = float(getattr(self.strategy, "trail_atr_mult", 0.0) or 0.0)
        if side == "LONG":
            raw_sl = (price - _strat_sl_mult * atr) if (_strat_sl_mult > 0 and atr > 0) else float(pos_risk["stop_loss_long"])
            if _has_explicit_tp_attr and _strat_tp_mult <= 0.0:
                target_tp = 0.0
            else:
                target_tp = (price + _strat_tp_mult * atr) if (_strat_tp_mult > 0 and atr > 0) else float(pos_risk["take_profit_long"])
            capped_sl = max(raw_sl, price - max_dist)
            if self.active_stop_loss <= 0.0:
                self._peak_favorable_px = price
                self.active_stop_loss = capped_sl
                self.active_take_profit = target_tp
            elif _strat_trail_mult > 0.0 and atr > 0:
                self._peak_favorable_px = max(float(getattr(self, "_peak_favorable_px", 0.0) or self.entry_price or price), price)
                self.active_stop_loss = max(self.active_stop_loss, self._peak_favorable_px - _strat_trail_mult * atr)
            else:
                # P103: Always track _peak_favorable_px; Stage 1 BE >=1.6*ATR, Stage 2 Peak Chandelier Profit Ratchet >=2.2*ATR (2.5*ATR on >6*ATR wave)
                self._peak_favorable_px = max(float(getattr(self, "_peak_favorable_px", 0.0) or self.entry_price or price), price)
                if self.entry_price > 0 and atr > 0:
                    gain = self._peak_favorable_px - self.entry_price
                    if gain >= 1.6 * atr:
                        self.active_stop_loss = max(self.active_stop_loss, self.entry_price * 1.0016)
                    if gain >= 2.2 * atr:
                        _ch_mult = 2.5 if gain >= 6.0 * atr else 1.5
                        self.active_stop_loss = max(self.active_stop_loss, self._peak_favorable_px - _ch_mult * atr)
        elif side == "SHORT":
            if bool(getattr(self, "pyramid_managed_stop", False)):
                _prev_pk = float(getattr(self, "_peak_favorable_px", 0.0) or 0.0)
                self._peak_favorable_px = min(_prev_pk, price) if _prev_pk > 0.0 else min(self.entry_price or price, price)
                if self.active_stop_loss <= 0.0:
                    raw_sl = (price + _strat_sl_mult * atr) if (_strat_sl_mult > 0 and atr > 0) else float(pos_risk["stop_loss_short"])
                    self.active_stop_loss = min(raw_sl, price + max_dist)
                return
            raw_sl = (price + _strat_sl_mult * atr) if (_strat_sl_mult > 0 and atr > 0) else float(pos_risk["stop_loss_short"])
            if _has_explicit_tp_attr and _strat_tp_mult <= 0.0:
                target_tp = 0.0
            else:
                target_tp = (price - _strat_tp_mult * atr) if (_strat_tp_mult > 0 and atr > 0) else float(pos_risk["take_profit_short"])
            capped_sl = min(raw_sl, price + max_dist)
            if self.active_stop_loss <= 0.0:
                self._peak_favorable_px = price
                self.active_stop_loss = capped_sl
                self.active_take_profit = target_tp
            elif _strat_trail_mult > 0.0 and atr > 0:
                _prev_pk = float(getattr(self, "_peak_favorable_px", 0.0) or 0.0)
                self._peak_favorable_px = min(_prev_pk, price) if _prev_pk > 0.0 else min(self.entry_price or price, price)
                self.active_stop_loss = min(self.active_stop_loss, self._peak_favorable_px + _strat_trail_mult * atr)
            else:
                # P103: Always track _peak_favorable_px; Stage 1 BE >=1.6*ATR, Stage 2 Peak Chandelier >=2.2*ATR (2.5*ATR on >6*ATR crash wave)
                _prev_pk = float(getattr(self, "_peak_favorable_px", 0.0) or 0.0)
                self._peak_favorable_px = min(_prev_pk, price) if _prev_pk > 0.0 else min(self.entry_price or price, price)
                if self.entry_price > 0 and atr > 0:
                    gain = self.entry_price - self._peak_favorable_px
                    if gain >= 1.6 * atr:
                        self.active_stop_loss = min(self.active_stop_loss, self.entry_price * 0.9984)
                    if gain >= 2.2 * atr:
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
        """Manage hard SL, 50% Maker partial TP, full Maker TP, Break-Even & Chandelier ratchets."""
        is_long = side == "LONG"
        close_side = "SELL" if is_long else "BUY"
        if self.active_stop_loss <= 0.0:
            self._init_or_ratchet_stops(side, self.entry_price, atr)

        # P97 Fix: When stop-loss has already been ratcheted to break-even/profit, NEVER use stale
        # intrabar bar_low/bar_high from earlier in the same bar (prevents false stop-outs on 2s polls).
        _sl_is_ratcheted = (
            (is_long and self.entry_price > 0 and self.active_stop_loss >= self.entry_price)
            or ((not is_long) and self.entry_price > 0 and self.active_stop_loss <= self.entry_price)
        )
        _eff_intrabar_sl = use_intrabar and (not _sl_is_ratcheted)
        sl_trigger_px = (min(current_price, bar_low) if is_long else max(current_price, bar_high)) if _eff_intrabar_sl else current_price
        fav_px = (max(current_price, bar_high) if is_long else min(current_price, bar_low)) if use_intrabar else current_price

        sl_hit = (sl_trigger_px <= self.active_stop_loss) if is_long else (sl_trigger_px >= self.active_stop_loss)
        if sl_hit:
            if self.exchange_adapter is None:
                stop_slip = 0.0003
                if is_long:
                    if bar_open is not None and bar_open <= self.active_stop_loss:
                        sl_exec_px = bar_open
                    else:
                        worst_px = min(current_price, bar_low) if use_intrabar else current_price
                        sl_exec_px = min(self.active_stop_loss, max(worst_px, self.active_stop_loss * (1.0 - stop_slip)))
                else:
                    if bar_open is not None and bar_open >= self.active_stop_loss:
                        sl_exec_px = bar_open
                    else:
                        worst_px = max(current_price, bar_high) if use_intrabar else current_price
                        sl_exec_px = max(self.active_stop_loss, min(worst_px, self.active_stop_loss * (1.0 + stop_slip)))
            else:
                sl_exec_px = current_price if ((current_price <= self.active_stop_loss) if is_long else (current_price >= self.active_stop_loss)) else self.active_stop_loss
            side_label = "多頭" if is_long else "空頭"
            executed = self.execute_order(
                close_side,
                self.position,
                sl_exec_px,
                reason=f"觸發{side_label}棘輪停損 ({self.active_stop_loss:.2f})",
                reduce_only=True,
                prefer_maker=False,
            )
            if executed is not False:
                self._record_close_state(side)
                return True
            return False

        if (
            partial_tp_mult > 0
            and not getattr(self, "partial_tp_taken", False)
            and not getattr(self.strategy, "enable_crash_short_pyramider", False)
            and not getattr(self, "pyramid_managed_stop", False)
            and atr > 0
            and self.position >= min_qty * 2
        ):
            partial_tp_px = (self.entry_price + partial_tp_mult * atr) if is_long else (self.entry_price - partial_tp_mult * atr)
            partial_hit = (fav_px >= partial_tp_px) if is_long else (fav_px <= partial_tp_px)
            if partial_hit:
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
                    self.partial_tp_taken = True
                    # P103: Uncap remaining 50% runner so crash/trend waves ride Chandelier without fixed TP ceiling
                    self.active_take_profit = 0.0
                    self.active_stop_loss = (
                        max(self.active_stop_loss, self.entry_price * 1.0016)
                        if is_long
                        else (min(self.active_stop_loss, self.entry_price * 0.9984) if self.active_stop_loss > 0 else self.entry_price * 0.9984)
                    )
                    return True
                return False

        tp_hit = self.active_take_profit > 0 and ((fav_px >= self.active_take_profit) if is_long else (fav_px <= self.active_take_profit))
        if tp_hit:
            side_label = "多頭" if is_long else "空頭"
            executed = self.execute_order(
                close_side,
                self.position,
                self.active_take_profit,
                reason=f"達到{side_label}策略目標停利 ({self.active_take_profit:.2f})",
                reduce_only=True,
                prefer_maker=True,
            )
            if executed is not False:
                self._record_close_state(side)
                return True
            return False

        # P97 Fix: Ratchet stops using live current_price instead of intrabar wick spike fav_px
        self._init_or_ratchet_stops(side, current_price, atr)
        return False

    def apply_structural_chart_brackets(self, side: str, entry_px: float, atr: float, row: Any) -> None:
        """Anchor initial SL behind swing S/R or trendline support & extend TP toward Fib 1.272/1.618 when R:R >= 1.8."""
        import math

        if row is None or entry_px <= 0.0 or atr <= 0.0:
            return
        _getter = row.get if hasattr(row, "get") else (lambda k, d=None: getattr(row, k, d))
        _eff_max_sl_pct = float(getattr(self.strategy, "max_stop_loss_pct", 0.0) or self.max_stop_loss_pct or 0.08)
        _sl_mult = float(getattr(self.strategy, "sl_atr_mult", 0.0) or 2.0)

        def _num(key: str) -> float:
            try:
                v = float(_getter(key, float("nan")))
                return v if (math.isfinite(v) and v > 0.0) else float("nan")
            except (TypeError, ValueError):
                return float("nan")

        if side == "LONG":
            sup_cands = [x for x in (_num("sr_support"), _num("tl_up_support")) if math.isfinite(x)]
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
                    self.active_take_profit = float(best_tp)
        elif side == "SHORT" and not bool(getattr(self, "pyramid_managed_stop", False)):
            res_cands = [x for x in (_num("sr_resistance"), _num("tl_dn_resist")) if math.isfinite(x)]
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
                    self.active_take_profit = float(best_tp)

    def ratchet_trendline_stop(self, side: str, current_price: float, atr: float, row: Any) -> None:
        """Snap trailing stop along confirmed causal ascending/descending trendline once in >= 1.0*ATR profit."""
        import math

        if row is None or current_price <= 0.0 or atr <= 0.0 or self.entry_price <= 0.0:
            return
        if bool(getattr(self, "pyramid_managed_stop", False)):
            return
        _getter = row.get if hasattr(row, "get") else (lambda k, d=None: getattr(row, k, d))
        try:
            if side == "LONG" and (current_price - self.entry_price) >= 1.0 * atr:
                tl = float(_getter("tl_up_support", float("nan")))
                if math.isfinite(tl) and self.entry_price < tl < current_price - 0.35 * atr:
                    self.active_stop_loss = max(self.active_stop_loss, tl - 0.25 * atr)
            elif side == "SHORT" and (self.entry_price - current_price) >= 1.0 * atr:
                tl = float(_getter("tl_dn_resist", float("nan")))
                if math.isfinite(tl) and (current_price + 0.35 * atr) < tl < self.entry_price:
                    cand_sl = tl + 0.25 * atr
                    self.active_stop_loss = min(self.active_stop_loss, cand_sl) if self.active_stop_loss > 0.0 else cand_sl
        except (TypeError, ValueError):
            pass


__all__ = ["PositionLifecycleMixin"]
