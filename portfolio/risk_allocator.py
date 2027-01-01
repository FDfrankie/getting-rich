"""Portfolio-level risk allocator across multiple crypto symbols (BTC, ETH, SOL, etc.)."""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

_logger = logging.getLogger(__name__)


DEFAULT_DUST_NOTIONAL_USDT: float = 5.0


_P674_RISK_ALLOCATOR_OVERFLOW_AND_MAPPING_GUARD = True


def _safe_finite_float(val: Any, default: float) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError):
        return default
    return out if math.isfinite(out) else default


def compute_conformal_var_leverage_cap(
    returns_series: Sequence[float] | Any,
    *,
    target_alpha: float = 0.025,
    max_tail_loss_pct: float = 0.04,
    decay: float = 0.94,
    min_leverage: float = 0.25,
    max_leverage: float = 3.0,
    proposed_side: str = "LONG",
) -> dict[str, Any]:
    """Regime-weighted Conformal 97.5% Tail-Risk VaR dynamic leverage cap."""
    import numpy as np

    _cvar_vals = []
    _p403_cvar_marker = "P403_RISK_ALLOCATOR_STR_SERIES_GUARD"
    _p414_cvar_marker = "P414_RISK_ALLOCATOR_CVAR_BYTEARRAY_AND_VOL_RATIO_GUARD"
    if returns_series is not None and not isinstance(returns_series, (str, bytes, bytearray, Mapping)):
        try:
            for _item in returns_series:
                if _is_finite_number(_item):
                    _cvar_vals.append(float(_item))
        except Exception:
            _cvar_vals = []
    arr = np.asarray(_cvar_vals, dtype=np.float64)

    n = int(len(arr))
    if n < 5:
        return {
            "conformal_var_pct": 0.0,
            "leverage_cap": 1.0,
            "sample_size": n,
            "regime_vol_ratio": 1.0,
        }

    _side_s = -1.0 if str(proposed_side or "LONG").strip().upper() in ("SHORT", "SELL") else 1.0
    losses = np.maximum(0.0, -(_side_s * arr))
    alpha = max(1e-4, min(0.25, _safe_finite_float(target_alpha, 0.025)))
    q_target = 1.0 - alpha
    q_conformal = min(1.0, max(q_target, math.ceil((n + 1) * q_target) / max(1, n)))

    exponents = np.arange(n - 1, -1, -1, dtype=np.float64)
    decay_f = max(0.5, min(0.999, _safe_finite_float(decay, 0.94)))
    weights = np.power(decay_f, exponents)
    w_sum = float(np.sum(weights))
    weights = weights / w_sum if (math.isfinite(w_sum) and w_sum > 0.0) else np.full(n, 1.0 / n)

    order = np.argsort(losses, kind="mergesort")
    sorted_losses = losses[order]
    cum_w = np.cumsum(weights[order])
    idx = int(np.searchsorted(cum_w, q_conformal, side="left"))
    idx = min(max(0, idx), n - 1)
    conformal_var = float(sorted_losses[idx])

    _p414_vol_marker = "P414_RISK_ALLOCATOR_VOL_RATIO_FINITE_GUARD"
    recent_vol = float(np.std(arr[-min(n, 10):])) if n >= 5 else 0.01
    full_vol = float(np.std(arr)) if n >= 5 else 0.01
    if not (math.isfinite(recent_vol) and math.isfinite(full_vol)):
        vol_ratio = 1.0
    else:
        vol_ratio = recent_vol / max(full_vol, 1e-8)
        if not math.isfinite(vol_ratio):
            vol_ratio = 1.0

    tail_loss_f = max(0.0, _safe_finite_float(max_tail_loss_pct, 0.04))
    min_lev_f = max(0.0, _safe_finite_float(min_leverage, 0.25))
    max_lev_f = max(min_lev_f, _safe_finite_float(max_leverage, 3.0))
    raw_cap = tail_loss_f / max(conformal_var, 1e-4)
    lev_cap = max(min_lev_f, min(max_lev_f, raw_cap))
    return {
        "conformal_var_pct": round(conformal_var, 6),
        "leverage_cap": round(lev_cap, 4),
        "sample_size": n,
        "regime_vol_ratio": round(vol_ratio, 4),
    }


def _normalize_symbol(symbol: str) -> str:
    """Strip exchange settlement suffixes (e.g. 'BTC/USDT:USDT' -> 'BTC/USDT') and normalize case."""
    s = str(symbol or "").strip().upper()
    if ":" in s:
        s = s.split(":", 1)[0]
    return s


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError, OverflowError):
        return False


def _parse_bool_flag(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        try:
            fv = float(val)
        except OverflowError:
            return False
        return math.isfinite(fv) and fv != 0.0
    if isinstance(val, str):
        return val.strip().lower() in {"1", "true", "yes", "on"}
    return False


def apply_correlation_discount(
    symbol: str,
    requested_notional: float,
    active_positions: Mapping[str, float],
    corr_matrix: Mapping[str, Mapping[str, float]] | None,
    *,
    corr_threshold: float = 0.75,
    proposed_side: str = "LONG",
) -> dict[str, Any]:
    """HRP / Pairwise Correlation Discount preventing hidden multi-coin stacked bets."""
    if not _is_finite_number(requested_notional) or not _is_finite_number(corr_threshold):
        return {
            "adjusted_notional": 0.0,
            "discount_factor": 0.0,
            "correlated_peers": [],
            "error": "NON_FINITE_INPUT",
        }
    _P397_RISK_ALLOCATOR_GUARD = True
    req = max(0.0, float(requested_notional))
    corr_threshold = max(-1.0, min(1.0, float(corr_threshold)))
    if corr_matrix is not None and not isinstance(corr_matrix, Mapping):
        return {
            "adjusted_notional": 0.0,
            "discount_factor": 0.0,
            "correlated_peers": [],
            "error": "INVALID_CORR_MATRIX",
        }
    if active_positions is not None and not isinstance(active_positions, Mapping):
        return {
            "adjusted_notional": 0.0,
            "discount_factor": 0.0,
            "correlated_peers": [],
            "error": "INVALID_ACTIVE_POSITIONS",
        }
    if not corr_matrix or not active_positions:
        return {"adjusted_notional": req, "discount_factor": 1.0, "correlated_peers": []}

    sym_u = _normalize_symbol(symbol)
    side_sign = -1.0 if str(proposed_side or "LONG").strip().upper() in ("SHORT", "SELL") else 1.0
    corr_sum = 0.0
    peers: list[dict[str, Any]] = []

    norm_corr: dict[str, dict[str, float]] = {}
    for rk, row in corr_matrix.items():
        if not isinstance(row, Mapping):
            return {
                "adjusted_notional": 0.0,
                "discount_factor": 0.0,
                "correlated_peers": [],
                "error": "INVALID_CORR_MATRIX",
            }
        rk_norm = _normalize_symbol(rk)
        dest_row = norm_corr.setdefault(rk_norm, {})
        for ck, rho_val in row.items():
            if not _is_finite_number(rho_val):
                return {
                    "adjusted_notional": 0.0,
                    "discount_factor": 0.0,
                    "correlated_peers": [],
                    "error": "NON_FINITE_INPUT",
                }
            ck_norm = _normalize_symbol(ck)
            clamped_rho = max(-1.0, min(1.0, float(rho_val)))
            if ck_norm in dest_row:
                dest_row[ck_norm] = max(dest_row[ck_norm], clamped_rho)
            else:
                dest_row[ck_norm] = clamped_rho

    norm_positions: dict[str, float] = {}
    for other, pos_val in active_positions.items():
        if pos_val is not None and not _is_finite_number(pos_val):
            return {
                "adjusted_notional": 0.0,
                "discount_factor": 0.0,
                "correlated_peers": [],
                "error": "NON_FINITE_INPUT",
            }
        other_u = _normalize_symbol(other)
        _p421_disc_sum = norm_positions.get(other_u, 0.0) + float(pos_val or 0.0)
        if not math.isfinite(_p421_disc_sum):
            return {
                "adjusted_notional": 0.0,
                "discount_factor": 0.0,
                "correlated_peers": [],
                "error": "NON_FINITE_INPUT",
            }
        norm_positions[other_u] = _p421_disc_sum

    sym_row = norm_corr.get(sym_u, {})
    for other_u, p_f in norm_positions.items():
        if other_u == sym_u or abs(p_f) < DEFAULT_DUST_NOTIONAL_USDT:
            continue
        other_sign = -1.0 if p_f < 0.0 else 1.0
        if other_sign != side_sign:
            continue
        rho = sym_row.get(other_u)
        if rho is None:
            rho = norm_corr.get(other_u, {}).get(sym_u, 0.0)
        rho_f = float(rho)
        if rho_f > float(corr_threshold):
            corr_sum += rho_f
            peers.append({"symbol": other_u, "rho": round(rho_f, 4)})

    discount_factor = 1.0 / (1.0 + max(0.0, corr_sum))
    return {
        "adjusted_notional": round(req * discount_factor, 2),
        "discount_factor": round(discount_factor, 4),
        "correlated_peers": peers,
    }


@dataclass(frozen=True, slots=True)
class PortfolioAllocationDecision:
    allowed: bool
    symbol: str
    approved_notional_usdt: float
    reason: str


class PortfolioRiskAllocator:
    """Enforces cross-symbol position count, single-asset cap, and total portfolio exposure cap."""

    def __init__(
        self,
        *,
        total_equity_usdt: float = 10000.0,
        max_open_positions: int = 3,
        max_total_exposure_pct: float = 1.50,
        max_single_symbol_pct: float = 0.50,
        trading_state: str = "ACTIVE",
        soft_drawdown_pct: float = 0.08,
        hard_drawdown_pct: float = 0.15,
    ) -> None:
        self.total_equity_usdt = max(0.0, _safe_finite_float(total_equity_usdt, 0.0))
        self.max_open_positions = max(1, int(_safe_finite_float(max_open_positions, 3.0)))
        self.max_total_exposure_pct = max(0.1, _safe_finite_float(max_total_exposure_pct, 1.50))
        self.max_single_symbol_pct = max(0.05, _safe_finite_float(max_single_symbol_pct, 0.50))
        self.trading_state = str(trading_state or "ACTIVE").strip().upper()
        self.soft_drawdown_pct = max(0.0, _safe_finite_float(soft_drawdown_pct, 0.08))
        self.hard_drawdown_pct = max(self.soft_drawdown_pct, _safe_finite_float(hard_drawdown_pct, 0.15))

    def update_equity(self, new_equity_usdt: float) -> None:
        if isinstance(new_equity_usdt, bool):
            return
        try:
            val = float(new_equity_usdt)
        except (TypeError, ValueError, OverflowError):
            return
        if not math.isfinite(val):
            return
        self.total_equity_usdt = max(0.0, val)

    def evaluate_allocation(
        self,
        symbol: str,
        requested_notional_usdt: float,
        active_positions_notional: Mapping[str, float],
        *,
        is_reduce_only: bool = False,
        min_notional_usdt: float = 0.0,
        current_drawdown_pct: float = 0.0,
        corr_matrix: Mapping[str, Mapping[str, float]] | None = None,
        returns_series: Sequence[float] | Any = None,
        proposed_side: str = "LONG",
        above_principal: bool = False,
        allow_pyramid_leverage: bool = False,
        slot_exempt_symbols: Sequence[str] | set[str] | None = None,
    ) -> PortfolioAllocationDecision:
        if (
            not _is_finite_number(requested_notional_usdt)
            or not _is_finite_number(current_drawdown_pct)
            or not _is_finite_number(self.total_equity_usdt)
            or not _is_finite_number(min_notional_usdt)
        ):
            return PortfolioAllocationDecision(False, symbol, 0.0, "NON_FINITE_INPUT")

        _p336_marker = "P336_ALLOCATOR_EMPTY_SYMBOL_GUARD"
        norm_sym = _normalize_symbol(symbol)
        if not norm_sym:
            return PortfolioAllocationDecision(False, symbol, 0.0, "EMPTY_SYMBOL")
        if active_positions_notional is not None and not isinstance(active_positions_notional, Mapping):
            return PortfolioAllocationDecision(False, symbol, 0.0, "INVALID_ACTIVE_POSITIONS")
        norm_positions: dict[str, float] = {}
        _p421_pos_sum_marker = "P421_RISK_ALLOCATOR_POS_SUM_OVERFLOW_GUARD"
        for k, v in (active_positions_notional or {}).items():
            if not _is_finite_number(v):
                return PortfolioAllocationDecision(False, symbol, 0.0, "NON_FINITE_INPUT")
            nk = _normalize_symbol(k)
            _p421_acc = norm_positions.get(nk, 0.0) + float(v)
            if not math.isfinite(_p421_acc):
                return PortfolioAllocationDecision(False, symbol, 0.0, "NON_FINITE_INPUT")
            norm_positions[nk] = _p421_acc

        if corr_matrix is not None and not isinstance(corr_matrix, Mapping):
            return PortfolioAllocationDecision(False, symbol, 0.0, "INVALID_CORR_MATRIX")
        if corr_matrix:
            for row in corr_matrix.values():
                if not isinstance(row, Mapping):
                    return PortfolioAllocationDecision(False, symbol, 0.0, "INVALID_CORR_MATRIX")
                for rho in row.values():
                    if not _is_finite_number(rho):
                        return PortfolioAllocationDecision(False, symbol, 0.0, "NON_FINITE_INPUT")

        reduce_only_flag = _parse_bool_flag(is_reduce_only)
        above_principal_flag = _parse_bool_flag(above_principal)
        pyramid_lev_flag = _parse_bool_flag(allow_pyramid_leverage)
        current_sym = abs(norm_positions.get(norm_sym, 0.0))
        req = max(0.0, float(requested_notional_usdt))

        if reduce_only_flag:
            if current_sym <= 0.0:
                return PortfolioAllocationDecision(False, symbol, 0.0, "REDUCE_ONLY_NO_POSITION")
            if req <= 0.0:
                return PortfolioAllocationDecision(False, symbol, 0.0, "REDUCE_ONLY_NON_POSITIVE")
            return PortfolioAllocationDecision(
                allowed=True,
                symbol=symbol,
                approved_notional_usdt=round(min(req, current_sym), 2),
                reason="REDUCE_ONLY_EXEMPT",
            )

        state = str(self.trading_state or "ACTIVE").strip().upper()
        if state in {"HALTED", "PAUSED", "STOPPED", "EMERGENCY", "LOCKED"}:
            try:
                from notifications.alert_manager import AlertSeverity, notify_alert
                notify_alert(
                    "CRYPTO_PORTFOLIO_HALTED",
                    f"Blocked {symbol}: PortfolioRiskAllocator state={state} (drawdown={float(current_drawdown_pct):.2%})",
                    severity=AlertSeverity.CRITICAL,
                )
            except Exception as _alert_exc:
                _logger.warning("notify_alert failed for CRYPTO_PORTFOLIO_HALTED (%s): %s", symbol, _alert_exc)
            return PortfolioAllocationDecision(False, symbol, 0.0, "TRADING_STATE_HALTED")

        eff_dd_pct = 0.0 if above_principal_flag else float(current_drawdown_pct)
        if state == "REDUCING" or eff_dd_pct >= self.hard_drawdown_pct:
            try:
                from notifications.alert_manager import AlertSeverity, notify_alert
                notify_alert(
                    "CRYPTO_HARD_DRAWDOWN",
                    f"Blocked {symbol}: state={state}, drawdown={eff_dd_pct:.2%} >= hard={self.hard_drawdown_pct:.2%}",
                    severity=AlertSeverity.CRITICAL,
                )
            except Exception as _alert_exc:
                _logger.warning("notify_alert failed for CRYPTO_HARD_DRAWDOWN (%s): %s", symbol, _alert_exc)
            return PortfolioAllocationDecision(False, symbol, 0.0, "DRAWDOWN_OR_REDUCING_BLOCK_NEW_RISK")

        if req <= 0.0:
            return PortfolioAllocationDecision(False, symbol, 0.0, "NON_POSITIVE_REQUEST")
        if req > 0.0:
            if corr_matrix:
                corr_adj = apply_correlation_discount(
                    symbol,
                    req,
                    norm_positions,
                    corr_matrix,
                    proposed_side=proposed_side,
                )
                if corr_adj.get("error"):
                    return PortfolioAllocationDecision(False, symbol, 0.0, str(corr_adj["error"]))
                req = float(corr_adj["adjusted_notional"])
            if returns_series is not None:
                cvar_info = compute_conformal_var_leverage_cap(
                    returns_series,
                    max_leverage=(6.2 if pyramid_lev_flag else 3.0),
                    proposed_side=proposed_side,
                )
                var_cap_notional = self.total_equity_usdt * float(cvar_info["leverage_cap"])
                if not math.isfinite(var_cap_notional):
                    return PortfolioAllocationDecision(False, symbol, 0.0, "NON_FINITE_CAP")
                eff_var_cap = var_cap_notional if pyramid_lev_flag else max(0.0, var_cap_notional - current_sym)
                req = min(req, eff_var_cap)

        if self.total_equity_usdt <= 0:
            return PortfolioAllocationDecision(False, symbol, 0.0, "ZERO_EQUITY")

        open_syms = {k for k, v in norm_positions.items() if abs(v) >= DEFAULT_DUST_NOTIONAL_USDT}
        _p403_exempt_marker = "P403_RISK_ALLOCATOR_EXEMPT_ITER_GUARD"
        if isinstance(slot_exempt_symbols, str):
            _exempt_iter = [slot_exempt_symbols]
        elif isinstance(slot_exempt_symbols, (bytes, bytearray)) or slot_exempt_symbols is None:
            _exempt_iter = ()
        else:
            try:
                _exempt_iter = list(slot_exempt_symbols)
            except TypeError:
                _exempt_iter = ()
        _slot_exempt = {_normalize_symbol(s) for s in _exempt_iter if str(s or '').strip()}
        counted_open_syms = {k for k in open_syms if k not in _slot_exempt}
        if norm_sym not in open_syms and norm_sym not in _slot_exempt and len(counted_open_syms) >= self.max_open_positions:
            return PortfolioAllocationDecision(
                allowed=False,
                symbol=symbol,
                approved_notional_usdt=0.0,
                reason=f"MAX_OPEN_POSITIONS_REACHED:{len(counted_open_syms)}/{self.max_open_positions}",
            )

        current_total = sum(abs(v) for v in norm_positions.values() if abs(v) >= DEFAULT_DUST_NOTIONAL_USDT)
        dd_scale = 0.5 if eff_dd_pct >= self.soft_drawdown_pct else 1.0
        if dd_scale < 1.0:
            try:
                from notifications.alert_manager import AlertSeverity, notify_alert
                notify_alert(
                    "CRYPTO_SOFT_DRAWDOWN",
                    f"Scaled {symbol} exposure 0.5x: drawdown={eff_dd_pct:.2%} >= soft={self.soft_drawdown_pct:.2%}",
                    severity=AlertSeverity.WARNING,
                )
            except Exception as _alert_exc:
                _logger.warning("notify_alert failed for CRYPTO_SOFT_DRAWDOWN (%s): %s", symbol, _alert_exc)
        eff_total_pct = max(self.max_total_exposure_pct, 6.2) if pyramid_lev_flag else self.max_total_exposure_pct
        eff_sym_pct = max(self.max_single_symbol_pct, 6.2) if pyramid_lev_flag else self.max_single_symbol_pct
        max_total_cap = self.total_equity_usdt * eff_total_pct * dd_scale
        max_sym_cap = self.total_equity_usdt * eff_sym_pct * dd_scale
        if not (math.isfinite(max_total_cap) and math.isfinite(max_sym_cap)):
            return PortfolioAllocationDecision(False, symbol, 0.0, "NON_FINITE_CAP")

        remaining_total = max(0.0, max_total_cap - current_total)
        remaining_sym = max(0.0, max_sym_cap - current_sym)
        approved = min(req, remaining_total, remaining_sym)

        if approved <= 0.0:
            return PortfolioAllocationDecision(
                allowed=False,
                symbol=symbol,
                approved_notional_usdt=0.0,
                reason="EXPOSURE_CAP_EXHAUSTED",
            )
        if min_notional_usdt > 0.0 and approved < float(min_notional_usdt):
            return PortfolioAllocationDecision(
                allowed=False,
                symbol=symbol,
                approved_notional_usdt=0.0,
                reason=f"BELOW_MIN_NOTIONAL:{approved:.2f}<{float(min_notional_usdt):.2f}",
            )

        return PortfolioAllocationDecision(
            allowed=True,
            symbol=symbol,
            approved_notional_usdt=round(approved, 2),
            reason="APPROVED" if approved >= req - 1e-6 else "SCALED_TO_PORTFOLIO_CAP",
        )


def compute_hrp_herc_weights(
    returns_matrix: dict[str, list[float]],
    *,
    shrinkage: float = 0.20,
    min_weight: float = 0.05,
    max_weight: float = 0.65,
) -> dict[str, float]:
    """Inverse-variance / HRP-style regularized allocation with linear-to-diagonal covariance shrinkage."""
    _p380_marker = "P380_HRP_ARRAY_TRUTHINESS_GUARD"
    _p403_hrp_marker = "P403_RISK_ALLOCATOR_HRP_MAPPING_GUARD"
    if not isinstance(returns_matrix, Mapping):
        return {}
    clean_matrix: dict[str, list[float]] = {}
    _p421_hrp_marker = "P421_RISK_ALLOCATOR_HRP_BYTEARRAY_GUARD"
    for s, vals in returns_matrix.items():
        if not str(s or "").strip():
            continue
        if vals is None or isinstance(vals, (str, bytes, bytearray)):
            continue
        try:
            clean_matrix[s] = [float(x) for x in vals if _is_finite_number(x)]
        except TypeError:
            continue
    symbols = [s for s, vals in clean_matrix.items() if len(vals) >= 5]
    if not symbols:
        return {}
    if len(symbols) == 1:
        return {symbols[0]: 1.0}
    n = min(len(clean_matrix[s]) for s in symbols)
    shrink_f = max(0.0, min(1.0, _safe_finite_float(shrinkage, 0.20)))
    min_w = max(0.0, _safe_finite_float(min_weight, 0.05))
    max_w = max(min_w, _safe_finite_float(max_weight, 0.65))
    _p414_hrp_marker = "P414_RISK_ALLOCATOR_HRP_VARIANCE_OVERFLOW_GUARD"
    means = {s: sum(x / n for x in clean_matrix[s][-n:]) for s in symbols}
    variances = {}
    for s in symbols:
        xs = clean_matrix[s][-n:]
        mu = means[s]
        try:
            var = sum((x - mu) ** 2 for x in xs) / max(1, n - 1)
        except OverflowError:
            var = 1e12
        variances[s] = max(1e-10, min(1e12, var) if math.isfinite(var) else 1e12)
    avg_var = sum(variances.values()) / len(variances)
    shrunk_var = {
        s: (1.0 - shrink_f) * variances[s] + shrink_f * avg_var
        for s in symbols
    }
    inv_v = {s: 1.0 / math.sqrt(shrunk_var[s]) for s in symbols}
    tot = sum(inv_v.values())
    if not math.isfinite(tot) or tot <= 0.0:
        eq = round(1.0 / len(symbols), 6)
        weights = {s: eq for s in symbols}
    else:
        raw = {s: inv_v[s] / tot for s in symbols}
        n_sym = len(symbols)
        if min_w * n_sym <= 1.0 <= max_w * n_sym:
            cur = dict(raw)
            for _ in range(n_sym + 2):
                cur = {s: max(min_w, min(max_w, w)) for s, w in cur.items()}
                residual = 1.0 - sum(cur.values())
                if abs(residual) <= 1e-12:
                    break
                if residual > 0.0:
                    free = [s for s in symbols if cur[s] < max_w - 1e-12]
                    headroom = sum(max_w - cur[s] for s in free)
                else:
                    free = [s for s in symbols if cur[s] > min_w + 1e-12]
                    headroom = sum(cur[s] - min_w for s in free)
                if not free or headroom <= 1e-12:
                    break
                free_tot = sum(cur[s] for s in free)
                if free_tot > 1e-12:
                    for s in free:
                        cur[s] += residual * (cur[s] / free_tot)
                else:
                    step = residual / len(free)
                    for s in free:
                        cur[s] += step
            weights = {s: round(max(min_w, min(max_w, cur[s])), 6) for s in symbols}
        else:
            clipped = {s: max(min_w, min(max_w, w)) for s, w in raw.items()}
            ctot = sum(clipped.values())
            if not math.isfinite(ctot) or ctot <= 0.0:
                eq = round(1.0 / n_sym, 6)
                weights = {s: eq for s in symbols}
            else:
                weights = {s: round(w / ctot, 6) for s, w in clipped.items()}
    diff = round(1.0 - sum(weights.values()), 6)
    if diff != 0.0 and weights:
        if diff > 0.0:
            cands = [s for s in weights if weights[s] + diff <= max_w + 1e-9] or list(weights.keys())
            adj_sym = max(cands, key=lambda k: weights[k])
        else:
            cands = [s for s in weights if weights[s] + diff >= min_w - 1e-9] or list(weights.keys())
            adj_sym = max(cands, key=lambda k: weights[k])
        weights[adj_sym] = round(max(0.0, weights[adj_sym] + diff), 6)
    return weights


def compute_wasserstein_cvar_cap(
    returns_series: Sequence[float] | Any,
    *,
    epsilon: float = 0.0015,
    alpha: float = 0.05,
    max_cvar: float = 0.04,
    proposed_side: str = "LONG",
) -> float:
    """Distributionally robust Wasserstein-1 CVaR leverage multiplier (NaN/Inf safe, direction-aware)."""
    if (
        not (_is_finite_number(epsilon) and _is_finite_number(alpha) and _is_finite_number(max_cvar))
        or float(epsilon) < 0.0
        or float(alpha) <= 0.0
        or float(max_cvar) <= 0.0
    ):
        return 0.20
    side_sign = -1.0 if str(proposed_side or "LONG").strip().upper() in ("SHORT", "SELL") else 1.0
    _p403_wass_marker = "P403_RISK_ALLOCATOR_WASS_ITER_ALPHA_GUARD"
    alpha_f = min(1.0, float(alpha))
    vals_list: list[float] = []
    _p414_wass_marker = "P414_RISK_ALLOCATOR_WASS_ALPHA_CLAMP_AND_SUM_GUARD"
    if returns_series is not None and not isinstance(returns_series, (str, bytes, bytearray, Mapping)):
        try:
            _wass_iter = iter(returns_series)
        except TypeError:
            _wass_iter = iter(())
        for x in _wass_iter:
            if x is None or isinstance(x, bool):
                continue
            try:
                fx = float(x)
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(fx):
                vals_list.append(side_sign * fx)
    vals = sorted(vals_list)
    if len(vals) < 10:
        return 1.0
    k = min(len(vals), max(1, int(len(vals) * alpha_f)))
    _p414_wass_denom_marker = "P414_RISK_ALLOCATOR_WASS_PENALTY_DENOM_GUARD"
    emp_cvar = abs(min(0.0, sum(v / k for v in vals[:k])))
    robust_cvar = emp_cvar + float(epsilon) / max(1e-6, alpha_f)
    if not math.isfinite(robust_cvar):
        return 0.20
    if robust_cvar <= float(max_cvar):
        return 1.0
    return round(max(0.20, min(1.0, float(max_cvar) / robust_cvar)), 6)
