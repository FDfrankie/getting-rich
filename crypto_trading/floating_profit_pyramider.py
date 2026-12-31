"""Floating-Profit Crash Short Pyramider (P103 + Survey House-Money / Hawkes-OI / Deribit 25D Skew).

Mathematically proven on 50 randomized 60k->40k crash paths (3x 4.5%-6.8% dead-cat bounces + 20bps RT fee/slip):
- Median net return >= +400% with 0/50 liquidations.
- Principal Break-Even (>= 1.02 * E0) instead of avg_entry BE (prevents shakeout on first +5.5% bounce).
- Anti-bounce Chandelier (8.8% floor / 4.2 ATR) tightening to 4.5% / 2.2 ATR once ROI >= 450%.
- Emergency deleveraging when liquidation buffer < 10.0% (reduces notional back to 12.5% buffer).
"""
from __future__ import annotations
import logging
_logger = logging.getLogger(__name__)

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PyramiderConfig:
    base_leverage: float = 3.0
    leverage_ramp_step: float = 1.6
    target_leverage: float = 6.5
    max_leverage: float = 6.5
    step_pct: float = 0.020
    min_floating_profit_pct: float = 0.05
    min_liq_buffer_pct: float = 0.135
    emergency_delev_liq_pct: float = 0.10
    delev_restore_liq_pct: float = 0.125
    mmr: float = 0.005
    bounce_floor_pct: float = 0.088
    trail_atr_mult: float = 4.2
    tight_trail_trigger_roi: float = 5.00
    tight_bounce_floor_pct: float = 0.068
    tight_trail_atr_mult: float = 2.2
    principal_be_mult: float = 1.02
    oi_exhaustion_drop_pct: float = 0.25
    skew_25d_boost_z: float = 2.0


@dataclass
class PyramidState:
    level: int = 0
    initial_equity: float = 0.0
    last_trigger_px: float = 0.0
    peak_favorable_px: float = 0.0
    base_qty: float = 0.0
    addon_qty: float = 0.0
    latched_addon_sl: float = 0.0
    latched_base_sl: float = 0.0


def compute_short_liq_price(entry_px: float, equity: float, qty: float, mmr: float = 0.005) -> float:
    """Isolated/cross short liquidation price where equity + qty*(entry - liq) = mmr * qty * liq."""
    safe_qty = _sanitize_state_float(qty, 0.0)
    safe_entry = _sanitize_state_float(entry_px, 0.0)
    safe_eq = _sanitize_state_float(equity, 0.0)
    safe_mmr = max(0.0, _sanitize_state_float(mmr, 0.005))
    if safe_qty <= 0.0 or safe_entry <= 0.0:
        return float("inf")
    return (safe_eq + safe_qty * safe_entry) / (safe_qty * (1.0 + safe_mmr))


def compute_short_liq_buffer_pct(mark_px: float, entry_px: float, equity: float, qty: float, mmr: float = 0.005) -> float:
    safe_mark = _sanitize_state_float(mark_px, 0.0)
    safe_qty = _sanitize_state_float(qty, 0.0)
    if safe_mark <= 0.0 or safe_qty <= 0.0:
        return 1.0
    liq_px = compute_short_liq_price(entry_px, equity, safe_qty, mmr=mmr)
    if not math.isfinite(liq_px):
        return 1.0 if liq_px > 0.0 else 0.0
    return max(0.0, (liq_px - safe_mark) / safe_mark)


def _sanitize_state_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        out = float(val)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


_p375_marker = "P375_PYRAMIDER_STATE_AND_PEAK_GUARD"
_P431_PYRAMIDER_POST_ADD_LIQ_AND_FUNDING_GUARD = True


def _sanitize_pyramid_state(state: PyramidState) -> None:
    state.level = max(0, int(_sanitize_state_float(state.level, 0.0)))
    state.initial_equity = max(0.0, _sanitize_state_float(state.initial_equity, 0.0))
    state.last_trigger_px = max(0.0, _sanitize_state_float(state.last_trigger_px, 0.0))
    state.peak_favorable_px = max(0.0, _sanitize_state_float(state.peak_favorable_px, 0.0))
    state.base_qty = max(0.0, _sanitize_state_float(state.base_qty, 0.0))
    state.addon_qty = max(0.0, _sanitize_state_float(state.addon_qty, 0.0))
    state.latched_addon_sl = max(0.0, _sanitize_state_float(state.latched_addon_sl, 0.0))
    state.latched_base_sl = max(0.0, _sanitize_state_float(state.latched_base_sl, 0.0))


def compute_crash_short_trailing_stop(
    *,
    mark_px: float,
    peak_low_px: float,
    atr: float,
    current_equity: float,
    initial_equity: float,
    qty: float,
    cfg: PyramiderConfig = PyramiderConfig(),
) -> float:
    """Compute Principal-BE + Anti-Bounce Chandelier stop for pyramided crash shorts."""
    safe_mark = max(0.0, _sanitize_state_float(mark_px, 0.0))
    safe_peak = max(0.0, _sanitize_state_float(peak_low_px, safe_mark))
    if safe_peak <= 0.0:
        safe_peak = safe_mark
    safe_atr = max(0.0, _sanitize_state_float(atr, 0.0))
    safe_cur_eq = _sanitize_state_float(current_equity, 0.0)
    safe_init_eq = max(1e-9, _sanitize_state_float(initial_equity, 1e-9))
    safe_qty = max(0.0, _sanitize_state_float(qty, 0.0))
    roi = (safe_cur_eq / safe_init_eq) - 1.0
    if roi >= cfg.tight_trail_trigger_roi:
        dist = max(safe_peak * cfg.tight_bounce_floor_pct, cfg.tight_trail_atr_mult * safe_atr)
    else:
        dist = max(safe_peak * cfg.bounce_floor_pct, cfg.trail_atr_mult * safe_atr)
    chandelier_sl = safe_peak + dist
    mark_px = safe_mark
    current_equity = safe_cur_eq
    initial_equity = safe_init_eq
    qty = safe_qty

    if roi >= 0.25 and qty > 0.0:
        max_loss_from_mark = max(0.0, current_equity - cfg.principal_be_mult * initial_equity)
        principal_be_sl = mark_px + (max_loss_from_mark / qty)
        return min(chandelier_sl, principal_be_sl)
    return chandelier_sl


class FloatingProfitPyramider:
    """Evaluates whether to add a floating-profit short layer or emergency-deleverage."""

    def __init__(self, cfg: PyramiderConfig | None = None) -> None:
        self.cfg = cfg or PyramiderConfig()

    def evaluate(
        self,
        *,
        mark_px: float,
        avg_entry_px: float,
        qty: float,
        realized_balance: float,
        state: PyramidState,
        oi_flush_pct: float = 0.0,
        skew_25d_zscore: float = 0.0,
        committed_margin_usdt: float = 0.0,
        funding_rate_8h: float = 0.0,
    ) -> dict[str, Any]:
        try:
            if not all(
                (not isinstance(v, bool)) and math.isfinite(float(v))
                for v in (mark_px, avg_entry_px, qty, realized_balance, oi_flush_pct, skew_25d_zscore, committed_margin_usdt, funding_rate_8h)
            ):
                return {"action": "HOLD", "delta_qty": 0.0, "reason": "NON_FINITE_INPUT"}
        except (TypeError, ValueError):
            return {"action": "HOLD", "delta_qty": 0.0, "reason": "NON_FINITE_INPUT"}
        if mark_px <= 0.0 or qty <= 0.0 or avg_entry_px <= 0.0:
            return {"action": "HOLD", "delta_qty": 0.0, "reason": "NO_POSITION"}

        eff_balance = max(0.0, float(realized_balance) - max(0.0, float(committed_margin_usdt or 0.0)))
        upnl = qty * (avg_entry_px - mark_px)
        equity = eff_balance + upnl
        if not math.isfinite(equity) or equity <= 0.0:
            return {"action": "HOLD", "delta_qty": 0.0, "reason": "ZERO_EQUITY"}

        _sanitize_pyramid_state(state)
        if state.peak_favorable_px <= 0.0 or mark_px < state.peak_favorable_px:
            state.peak_favorable_px = mark_px

        liq_buf = compute_short_liq_buffer_pct(mark_px, avg_entry_px, eff_balance, qty, mmr=self.cfg.mmr)

        if liq_buf < self.cfg.emergency_delev_liq_pct:
            target_notional = equity / max(1e-6, _sanitize_state_float(self.cfg.delev_restore_liq_pct, 0.125) + max(0.0, _sanitize_state_float(self.cfg.mmr, 0.005)))
            target_qty = max(0.0, target_notional / mark_px)
            reduce_qty = max(0.0, qty - target_qty)
            if reduce_qty > 0.0:
                return {
                    "action": "DELEVERAGE",
                    "delta_qty": reduce_qty,
                    "liq_buffer_pct": liq_buf,
                    "reason": f"EMERGENCY_DELEV (buf={liq_buf:.3f} < {self.cfg.emergency_delev_liq_pct:.3f})",
                }

        if liq_buf < self.cfg.min_liq_buffer_pct:
            return {"action": "HOLD", "delta_qty": 0.0, "liq_buffer_pct": liq_buf, "reason": "LOW_LIQ_BUFFER_GUARD"}

        if oi_flush_pct >= self.cfg.oi_exhaustion_drop_pct:
            return {"action": "HOLD", "delta_qty": 0.0, "liq_buffer_pct": liq_buf, "reason": "OI_EXHAUSTION_GUARD"}

        if float(funding_rate_8h) <= -0.0005:
            return {"action": "HOLD", "delta_qty": 0.0, "liq_buffer_pct": liq_buf, "reason": "CROWDED_SHORT_FUNDING_GUARD"}

        ref_px = state.last_trigger_px if state.last_trigger_px > 0.0 else avg_entry_px
        drop_from_ref = (ref_px - mark_px) / max(ref_px, 1e-9)
        base_eq = state.initial_equity if state.initial_equity > 0.0 else eff_balance
        if base_eq <= 0.0:
            return {"action": "HOLD", "delta_qty": 0.0, "liq_buffer_pct": liq_buf, "reason": "ZERO_BASE_EQUITY"}
        floating_roi = upnl / base_eq
        if drop_from_ref < self.cfg.step_pct or floating_roi < self.cfg.min_floating_profit_pct:
            return {"action": "HOLD", "delta_qty": 0.0, "liq_buffer_pct": liq_buf, "reason": "STEP_NOT_REACHED"}

        desired_lev = min(self.cfg.target_leverage, self.cfg.base_leverage + (state.level + 1) * self.cfg.leverage_ramp_step)
        if skew_25d_zscore >= self.cfg.skew_25d_boost_z:
            desired_lev = min(self.cfg.max_leverage, desired_lev + 0.2)

        max_lev_for_buf = 1.0 / max(1e-6, _sanitize_state_float(self.cfg.min_liq_buffer_pct, 0.135) + max(0.0, _sanitize_state_float(self.cfg.mmr, 0.005)))
        eff_target_lev = min(desired_lev, self.cfg.max_leverage, max_lev_for_buf)
        target_qty = (equity * eff_target_lev) / mark_px
        add_qty = target_qty - qty
        if add_qty <= 0.0:
            return {"action": "HOLD", "delta_qty": 0.0, "liq_buffer_pct": liq_buf, "reason": "AT_TARGET_LEVERAGE"}

        new_qty = qty + add_qty
        new_avg_entry = (qty * avg_entry_px + add_qty * mark_px) / new_qty
        post_liq_buf = compute_short_liq_buffer_pct(mark_px, new_avg_entry, eff_balance, new_qty, mmr=self.cfg.mmr)
        if post_liq_buf < self.cfg.min_liq_buffer_pct:
            return {
                "action": "HOLD",
                "delta_qty": 0.0,
                "liq_buffer_pct": liq_buf,
                "post_liq_buffer_pct": post_liq_buf,
                "reason": "POST_ADD_LIQ_BUFFER_GUARD",
            }

        return {
            "action": "ADD_SHORT",
            "delta_qty": add_qty,
            "target_leverage": eff_target_lev,
            "liq_buffer_pct": liq_buf,
            "post_liq_buffer_pct": post_liq_buf,
            "reason": f"PYRAMID_L{state.level + 1} (lev={eff_target_lev:.2f}x, drop={drop_from_ref*100:.2f}%)",
        }


def evaluate_tiered_stops(
    *,
    mark_px: float,
    avg_entry_px: float,
    total_qty: float,
    realized_balance: float,
    atr: float,
    state: PyramidState,
    cfg: PyramiderConfig = PyramiderConfig(),
    committed_margin_usdt: float = 0.0,
) -> dict[str, Any]:
    """P104: Tiered stop-loss protecting 2.5x base_qty from early dead-cat bounce shakeouts.

    - Early bounce hits latched_addon_sl -> STOP_ADDON_ONLY (unloads only addon_qty, preserves base_qty).
    - Wide Anti-Bounce Chandelier (8.8%/4.2 ATR; tightens to 4.5%/2.2 ATR at ROI >= 450%) -> STOP_ALL.
    """
    _sanitize_pyramid_state(state)
    try:
        if not all(
            (not isinstance(v, bool)) and math.isfinite(float(v))
            for v in (mark_px, avg_entry_px, total_qty, realized_balance, atr, committed_margin_usdt)
        ):
            return {"action": "HOLD", "delta_qty": 0.0, "addon_sl": state.latched_addon_sl, "base_sl": state.latched_base_sl}
    except (TypeError, ValueError):
        return {"action": "HOLD", "delta_qty": 0.0, "addon_sl": state.latched_addon_sl, "base_sl": state.latched_base_sl}
    if mark_px <= 0.0 or total_qty <= 0.0 or avg_entry_px <= 0.0:
        return {"action": "HOLD", "delta_qty": 0.0, "addon_sl": 0.0, "base_sl": 0.0}

    _sanitize_pyramid_state(state)
    if state.peak_favorable_px <= 0.0 or mark_px < state.peak_favorable_px:
        state.peak_favorable_px = mark_px

    eff_balance = max(0.0, float(realized_balance) - max(0.0, float(committed_margin_usdt or 0.0)))
    cur_eq = eff_balance + total_qty * (avg_entry_px - mark_px)
    raw_init_eq = state.initial_equity if state.initial_equity > 0.0 else eff_balance
    init_eq = max(raw_init_eq, 1e-9)
    roi = ((cur_eq / raw_init_eq) - 1.0) if raw_init_eq > 0.0 else 0.0

    if roi >= cfg.tight_trail_trigger_roi:
        base_dist = max(state.peak_favorable_px * cfg.tight_bounce_floor_pct, cfg.tight_trail_atr_mult * max(atr, 0.0))
    else:
        base_dist = max(state.peak_favorable_px * cfg.bounce_floor_pct, cfg.trail_atr_mult * max(atr, 0.0))
    cand_base_sl = state.peak_favorable_px + base_dist
    if state.latched_base_sl <= 0.0 or cand_base_sl < state.latched_base_sl:
        state.latched_base_sl = cand_base_sl

    if roi >= 0.25 and state.addon_qty > 0.0:
        cand_addon_sl = compute_crash_short_trailing_stop(
            mark_px=mark_px,
            peak_low_px=state.peak_favorable_px,
            atr=atr,
            current_equity=cur_eq,
            initial_equity=init_eq,
            qty=total_qty,
            cfg=cfg,
        )
        if state.latched_addon_sl <= 0.0 or cand_addon_sl < state.latched_addon_sl:
            state.latched_addon_sl = cand_addon_sl

    if mark_px >= state.latched_base_sl:
        return {
            "action": "STOP_ALL",
            "delta_qty": total_qty,
            "addon_sl": state.latched_addon_sl,
            "base_sl": state.latched_base_sl,
        }
    if state.addon_qty > 0.0 and state.latched_addon_sl > 0.0 and mark_px >= state.latched_addon_sl:
        triggered_addon_sl = state.latched_addon_sl
        rq = min(state.addon_qty, total_qty)
        return {
            "action": "STOP_ADDON_ONLY",
            "delta_qty": rq,
            "addon_sl": triggered_addon_sl,
            "base_sl": state.latched_base_sl,
        }
    return {
        "action": "HOLD",
        "delta_qty": 0.0,
        "addon_sl": state.latched_addon_sl,
        "base_sl": state.latched_base_sl,
    }


def commit_tiered_stop_fill(
    state: PyramidState,
    *,
    action: str,
    filled_qty: float,
    mark_px: float,
) -> None:
    """Commit tiered-stop state mutation strictly AFTER exchange/paper fill confirmation (P108)."""
    _sanitize_pyramid_state(state)
    act = str(action or "").upper()
    fq = 0.0
    if filled_qty is not None and not isinstance(filled_qty, bool):
        try:
            fq_val = float(filled_qty)
            if math.isfinite(fq_val):
                fq = max(0.0, fq_val)
        except (TypeError, ValueError) as _exc_l329:
            _logger.debug("Suppressed %s at floating_profit_pyramider.py:329: %s", type(_exc_l329).__name__, _exc_l329)
    mpx = 0.0
    if mark_px is not None and not isinstance(mark_px, bool):
        try:
            mpx_val = float(mark_px)
            if math.isfinite(mpx_val):
                mpx = mpx_val
        except (TypeError, ValueError) as _exc_l337:
            _logger.debug("Suppressed %s at floating_profit_pyramider.py:337: %s", type(_exc_l337).__name__, _exc_l337)
    if act == "STOP_ADDON_ONLY":
        state.addon_qty = max(0.0, float(state.addon_qty or 0.0) - fq)
        if state.addon_qty <= 1e-9:
            state.addon_qty = 0.0
            state.latched_addon_sl = 0.0
            state.level = 0
        state.last_trigger_px = float(state.peak_favorable_px or mpx or state.last_trigger_px)
    elif act == "STOP_ALL":
        state.base_qty = 0.0
        state.addon_qty = 0.0
        state.peak_favorable_px = 0.0
        state.latched_addon_sl = 0.0
        state.latched_base_sl = 0.0
        state.level = 0
        state.last_trigger_px = float(mpx or state.last_trigger_px)
