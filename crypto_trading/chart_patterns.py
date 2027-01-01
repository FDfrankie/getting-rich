"""Strictly Causal Trader Chart-Drawing Engine ("模擬一般交易員畫線並交易").

Implements classical discretionary trader charting tools cleanly and causally
(zero future leakage: pivot k with confirmation radius R is emitted strictly at
bar j = k + R):
  1. Confirmed Causal Swing Highs / Swing Lows (ZigZag / Pivot Peaks & Troughs)
  2. Clustered Horizontal Support & Resistance Zones + Psychological Round Walls
  3. Ray-Projected Diagonal Uptrend Support & Downtrend Resistance Trendlines
     (touch count, ATR-normalized distance, wedge / channel bounds)
  4. Swing-Anchored Fibonacci Retracements (0.382 / 0.500 / 0.618 / 0.786)
     and Structural Fibonacci Extensions (1.272 / 1.618) for TP placement
  5. Breakout-Retest (S/R Flip) & Liquidity Sweep (Swing Failure Pattern)
  6. Confirmed-Pivot RSI(14) & Taker-Volume CVD Divergences
"""
from __future__ import annotations

import math
from typing import Any
import numpy as np
import pandas as pd


def _safe_int(value: Any, default: int, *, minimum: int = 1) -> int:
    if value is None or isinstance(value, bool):
        return max(minimum, default)
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return max(minimum, default)
    if not math.isfinite(num):
        return max(minimum, default)
    return max(minimum, int(num))


def compute_wilder_atr(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    span: int = 14,
) -> np.ndarray:
    """Standard Wilder ATR matching exchange charting platforms (strictly causal)."""
    h = pd.Series(high, dtype="float64").replace([np.inf, -np.inf], np.nan)
    l = pd.Series(low, dtype="float64").replace([np.inf, -np.inf], np.nan)
    c = pd.Series(close, dtype="float64").replace([np.inf, -np.inf], np.nan)
    prev = c.shift(1)
    tr = pd.concat([(h - l).abs(), (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    tr = tr.replace([np.inf, -np.inf], np.nan)
    eff_span = _safe_int(span, 14, minimum=2)
    a = tr.ewm(alpha=1.0 / float(eff_span), adjust=False, min_periods=eff_span).mean()
    causal_warmup = tr.expanding(min_periods=1).mean()
    return a.fillna(causal_warmup).replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float64)


def compute_wilder_rsi(close: np.ndarray, span: int = 14) -> np.ndarray:
    c = pd.Series(close, dtype="float64").replace([np.inf, -np.inf], np.nan)
    delta = c.diff().replace([np.inf, -np.inf], np.nan)
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    eff_span = _safe_int(span, 14, minimum=2)
    alpha = 1.0 / float(eff_span)
    avg_g = gain.ewm(alpha=alpha, adjust=False, min_periods=eff_span).mean()
    avg_l = loss.ewm(alpha=alpha, adjust=False, min_periods=eff_span).mean()
    rs = avg_g / avg_l.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    rsi = rsi.where(~((avg_l == 0.0) & (avg_g > 0.0)), 100.0)
    rsi = rsi.where(~((avg_l == 0.0) & (avg_g == 0.0)), 50.0)
    return rsi.replace([np.inf, -np.inf], np.nan).fillna(50.0).to_numpy(dtype=np.float64)


def extract_causal_pivots(
    high: np.ndarray,
    low: np.ndarray,
    *,
    left: int = 4,
    right: int = 2,
) -> tuple[list[tuple[int, int, float]], list[tuple[int, int, float]]]:
    """Return confirmed causal pivot highs and lows as ``(confirm_idx, pivot_idx, price)``."""
    n = min(len(high), len(low))
    l_w = _safe_int(left, 4, minimum=1)
    r_w = _safe_int(right, 2, minimum=1)
    piv_highs: list[tuple[int, int, float]] = []
    piv_lows: list[tuple[int, int, float]] = []
    for j in range(l_w + r_w, n):
        k = j - r_w
        win_h = high[k - l_w : j + 1]
        win_l = low[k - l_w : j + 1]
        hk = float(high[k])
        lk = float(low[k])
        if np.isfinite(hk) and np.all(np.isfinite(win_h)) and hk >= float(np.max(win_h)):
            if not piv_highs or piv_highs[-1][1] != k:
                piv_highs.append((j, k, hk))
        if np.isfinite(lk) and np.all(np.isfinite(win_l)) and lk <= float(np.min(win_l)):
            if not piv_lows or piv_lows[-1][1] != k:
                piv_lows.append((j, k, lk))
    return piv_highs, piv_lows


def _cluster_sr_level(
    pivots: list[tuple[int, int, float]],
    ref_price: float,
    atr: float,
    *,
    want_support: bool,
) -> tuple[float, int]:
    """Select the strongest horizontal S/R level clustered within 0.45*ATR."""
    if not pivots or (not math.isfinite(atr)) or atr <= 0.0 or (not math.isfinite(ref_price)):
        return (np.nan, 0)
    band = max(0.45 * atr, ref_price * 0.0015)
    cands = [p for p in pivots if (p[2] <= ref_price + 0.15 * atr if want_support else p[2] >= ref_price - 0.15 * atr)]
    if not cands:
        cands = pivots[-4:]
    clusters: list[list[tuple[int, int, float]]] = []
    for piv in cands[-10:]:
        placed = False
        for cl in clusters:
            mean_px = sum(x[2] for x in cl) / len(cl)
            if abs(piv[2] - mean_px) <= band:
                cl.append(piv)
                placed = True
                break
        if not placed:
            clusters.append([piv])
    best_lvl = np.nan
    best_score = -float("inf")
    best_touches = 0
    for cl in clusters:
        avg_px = sum(x[2] for x in cl) / len(cl)
        touches = len(cl)
        dist = abs(ref_price - avg_px) / max(atr, 1e-9)
        score = touches * 2.0 - 0.18 * dist + 0.01 * (cl[-1][1] / 100.0)
        if score > best_score:
            best_score = score
            best_lvl = avg_px
            best_touches = touches
    return (float(best_lvl), int(best_touches))


def _project_trendline(
    pivots: list[tuple[int, int, float]],
    bar_idx: int,
    *,
    want_rising_support: bool,
    min_span: int = 4,
    max_span: int = 160,
) -> tuple[float, float, int]:
    """Fit a causal ray connecting two valid recent pivots and count historical touches."""
    if len(pivots) < 2:
        return (np.nan, 0.0, 0)
    recent = pivots[-8:]
    best_pair: tuple[tuple[int, int, float], tuple[int, int, float]] | None = None
    for idx2 in range(len(recent) - 1, 0, -1):
        p2 = recent[idx2]
        for idx1 in range(idx2 - 1, -1, -1):
            p1 = recent[idx1]
            span = p2[1] - p1[1]
            if span < min_span or span > max_span:
                continue
            slope = (p2[2] - p1[2]) / float(span)
            if want_rising_support and slope > 0.0:
                best_pair = (p1, p2)
                break
            if (not want_rising_support) and slope < 0.0:
                best_pair = (p1, p2)
                break
        if best_pair is not None:
            break
    if best_pair is None:
        return (np.nan, 0.0, 0)
    p1, p2 = best_pair
    slope = (p2[2] - p1[2]) / float(max(1, p2[1] - p1[1]))
    proj = p2[2] + slope * float(bar_idx - p2[1])
    if proj <= 0.0 or not np.isfinite(proj):
        return (np.nan, 0.0, 0)
    touches = 2
    tol = max(abs(p2[2] - p1[2]) * 0.08, p2[2] * 0.002)
    for piv in recent:
        if piv[1] in (p1[1], p2[1]):
            continue
        ray_at_k = p1[2] + slope * float(piv[1] - p1[1])
        if abs(piv[2] - ray_at_k) <= tol:
            touches += 1
    return (float(proj), float(slope), int(touches))


def _nearest_psych_round_levels(price: float) -> tuple[float, float]:
    """Return nearest psychological round-number support & resistance levels (KB JBEF 2024 / FRL 2020)."""
    import math

    if not math.isfinite(price) or price <= 0.0:
        return (np.nan, np.nan)
    mag = 10.0 ** math.floor(math.log10(price))
    lead = price / mag
    step = mag * (0.5 if lead < 2.5 else 1.0) * 0.1
    if step <= 0.0:
        return (np.nan, np.nan)
    low_rnd = math.floor(price / step) * step
    high_rnd = math.ceil(price / step) * step
    if abs(high_rnd - low_rnd) < 1e-12:
        low_rnd -= step
        high_rnd += step
    return (float(low_rnd), float(high_rnd))


def compute_trader_chart_features(
    df: pd.DataFrame,
    *,
    swing_left: int = 4,
    swing_right: int = 2,
    atr_span: int = 14,
    rsi_span: int = 14,
    div_lookback: int = 18,
    retest_memory_bars: int = 10,
) -> pd.DataFrame:
    """Compute strictly causal trader chart-drawing signals aligned to ``df.index``."""
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame()
    n = len(df)
    idx = df.index if n > 0 else pd.RangeIndex(0)
    cols: dict[str, np.ndarray] = {
        "sr_support": np.full(n, np.nan, dtype=np.float64),
        "sr_resistance": np.full(n, np.nan, dtype=np.float64),
        "sr_sup_touches": np.zeros(n, dtype=np.int16),
        "sr_res_touches": np.zeros(n, dtype=np.int16),
        "tl_up_support": np.full(n, np.nan, dtype=np.float64),
        "tl_up_slope": np.zeros(n, dtype=np.float64),
        "tl_up_touches": np.zeros(n, dtype=np.int16),
        "tl_dn_resist": np.full(n, np.nan, dtype=np.float64),
        "tl_dn_slope": np.zeros(n, dtype=np.float64),
        "tl_dn_touches": np.zeros(n, dtype=np.int16),
        "sr_flip_long": np.zeros(n, dtype=bool),
        "sr_flip_short": np.zeros(n, dtype=bool),
        "liq_sweep_long": np.zeros(n, dtype=bool),
        "liq_sweep_short": np.zeros(n, dtype=bool),
        "wedge_break_long": np.zeros(n, dtype=bool),
        "wedge_break_short": np.zeros(n, dtype=bool),
        "double_bottom_long": np.zeros(n, dtype=bool),
        "double_top_short": np.zeros(n, dtype=bool),
        "psych_round_support": np.full(n, np.nan, dtype=np.float64),
        "psych_round_resist": np.full(n, np.nan, dtype=np.float64),
        "rsi_bull_div": np.zeros(n, dtype=bool),
        "rsi_bear_div": np.zeros(n, dtype=bool),
        "cvd_bull_div": np.zeros(n, dtype=bool),
        "cvd_bear_div": np.zeros(n, dtype=bool),
        "fib_swing_hi": np.full(n, np.nan, dtype=np.float64),
        "fib_swing_lo": np.full(n, np.nan, dtype=np.float64),
        "fib_retr": np.full(n, 0.5, dtype=np.float64),
        "fib_618_px": np.full(n, np.nan, dtype=np.float64),
        "fib_382_px": np.full(n, np.nan, dtype=np.float64),
        "fib_ext_1272_long": np.full(n, np.nan, dtype=np.float64),
        "fib_ext_1618_long": np.full(n, np.nan, dtype=np.float64),
        "fib_ext_1272_short": np.full(n, np.nan, dtype=np.float64),
        "fib_ext_1618_short": np.full(n, np.nan, dtype=np.float64),
        "chart_confluence_long": np.zeros(n, dtype=np.float64),
        "chart_confluence_short": np.zeros(n, dtype=np.float64),
    }
    if n < 10 or "Close" not in df.columns:
        return pd.DataFrame(cols, index=idx)

    close = pd.to_numeric(df["Close"], errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float64)
    high = pd.to_numeric(df["High"], errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float64) if "High" in df.columns else close.copy()
    low = pd.to_numeric(df["Low"], errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float64) if "Low" in df.columns else close.copy()
    _valid_hl = np.isfinite(high) & np.isfinite(low)
    high, low = (
        np.where(_valid_hl, np.maximum(high, low), high),
        np.where(_valid_hl, np.minimum(high, low), low),
    )
    div_lb = _safe_int(div_lookback, 18, minimum=1)
    retest_mem = _safe_int(retest_memory_bars, 10, minimum=1)
    open_ = pd.to_numeric(df["Open"], errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float64) if "Open" in df.columns else close.copy()
    vol = pd.to_numeric(df["Volume"], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float64) if "Volume" in df.columns else np.ones(n, dtype=np.float64)

    if "TakerBuyBaseVol" in df.columns:
        tbv = pd.to_numeric(df["TakerBuyBaseVol"], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float64)
        bar_delta = 2.0 * tbv - vol
    else:
        rng = np.maximum(high - low, 1e-9)
        bar_delta = ((close - open_) / rng) * vol
    cvd = np.cumsum(np.where(np.isfinite(bar_delta), bar_delta, 0.0))

    atr = compute_wilder_atr(high, low, close, span=atr_span)
    rsi = compute_wilder_rsi(close, span=rsi_span)
    vol_ma = pd.Series(vol).rolling(20, min_periods=3).mean().fillna(0.0).to_numpy(dtype=np.float64)
    piv_highs, piv_lows = extract_causal_pivots(high, low, left=swing_left, right=swing_right)

    ph_ptr = 0
    pl_ptr = 0
    active_highs: list[tuple[int, int, float]] = []
    active_lows: list[tuple[int, int, float]] = []

    broken_res_lvl = np.nan
    broken_res_bar = -999
    broken_sup_lvl = np.nan
    broken_sup_bar = -999

    for j in range(1, n):
        while ph_ptr < len(piv_highs) and piv_highs[ph_ptr][0] <= j:
            active_highs.append(piv_highs[ph_ptr])
            ph_ptr += 1
        while pl_ptr < len(piv_lows) and piv_lows[pl_ptr][0] <= j:
            active_lows.append(piv_lows[pl_ptr])
            pl_ptr += 1

        c = float(close[j])
        c_prev = float(close[j - 1])
        h = float(high[j])
        l = float(low[j])
        o = float(open_[j])
        if not (
            np.isfinite(c)
            and np.isfinite(c_prev)
            and np.isfinite(h)
            and np.isfinite(l)
            and np.isfinite(o)
            and c > 0.0
            and h > 0.0
            and l > 0.0
            and o > 0.0
        ):
            continue
        atr_val = float(atr[j]) if np.isfinite(atr[j]) else 0.0
        a = max(atr_val, c * 0.001, 1e-9)
        v_rel = float(vol[j]) / max(float(vol_ma[j]), 1e-9)

        sup, sup_t = _cluster_sr_level(active_lows, c, a, want_support=True)
        res, res_t = _cluster_sr_level(active_highs, c, a, want_support=False)
        cols["sr_support"][j] = sup
        cols["sr_resistance"][j] = res
        cols["sr_sup_touches"][j] = sup_t
        cols["sr_res_touches"][j] = res_t

        tl_up, tl_up_slp, tl_up_t = _project_trendline(active_lows, j, want_rising_support=True)
        tl_dn, tl_dn_slp, tl_dn_t = _project_trendline(active_highs, j, want_rising_support=False)
        cols["tl_up_support"][j] = tl_up
        cols["tl_up_slope"][j] = tl_up_slp
        cols["tl_up_touches"][j] = tl_up_t
        cols["tl_dn_resist"][j] = tl_dn
        cols["tl_dn_slope"][j] = tl_dn_slp
        cols["tl_dn_touches"][j] = tl_dn_t

        sw_hi = max((p[2] for p in active_highs[-3:]), default=np.nan)
        sw_lo = min((p[2] for p in active_lows[-3:]), default=np.nan)
        if np.isfinite(sw_hi) and np.isfinite(sw_lo) and sw_hi > sw_lo:
            span = sw_hi - sw_lo
            cols["fib_swing_hi"][j] = sw_hi
            cols["fib_swing_lo"][j] = sw_lo
            cols["fib_retr"][j] = float(np.clip((sw_hi - c) / span, 0.0, 1.0))
            cols["fib_618_px"][j] = sw_hi - 0.618 * span
            cols["fib_382_px"][j] = sw_hi - 0.382 * span
            cols["fib_ext_1272_long"][j] = sw_lo + 1.272 * span
            cols["fib_ext_1618_long"][j] = sw_lo + 1.618 * span
            cols["fib_ext_1272_short"][j] = sw_hi - 1.272 * span
            cols["fib_ext_1618_short"][j] = sw_hi - 1.618 * span

        upper_gate = res if np.isfinite(res) else tl_dn
        if np.isfinite(upper_gate) and c_prev <= upper_gate and c > upper_gate + 0.12 * a and v_rel >= 1.05:
            broken_res_lvl = upper_gate
            broken_res_bar = j
        elif np.isfinite(broken_res_lvl) and 1 <= (j - broken_res_bar) <= retest_mem:
            if l <= broken_res_lvl + 0.30 * a and c > broken_res_lvl - 0.10 * a and c >= o:
                cols["sr_flip_long"][j] = True

        lower_gate = sup if np.isfinite(sup) else tl_up
        if np.isfinite(lower_gate) and c_prev >= lower_gate and c < lower_gate - 0.12 * a and v_rel >= 1.05:
            broken_sup_lvl = lower_gate
            broken_sup_bar = j
        elif np.isfinite(broken_sup_lvl) and 1 <= (j - broken_sup_bar) <= retest_mem:
            if h >= broken_sup_lvl - 0.30 * a and c < broken_sup_lvl + 0.10 * a and c <= o:
                cols["sr_flip_short"][j] = True

        if active_lows:
            recent_low = min(p[2] for p in active_lows[-4:])
            if l < recent_low - 0.08 * a and c > recent_low and c > o and (min(o, c) - l) >= 0.35 * max(h - l, 1e-9):
                cols["liq_sweep_long"][j] = True
        if active_highs:
            recent_high = max(p[2] for p in active_highs[-4:])
            if h > recent_high + 0.08 * a and c < recent_high and c < o and (h - max(o, c)) >= 0.35 * max(h - l, 1e-9):
                cols["liq_sweep_short"][j] = True

        if len(active_lows) >= 2:
            _, k1, l1 = active_lows[-2]
            c2_j, k2, l2 = active_lows[-1]
            if (j - c2_j) <= div_lb and l2 < l1:
                if rsi[k2] > rsi[k1] + 1.5:
                    cols["rsi_bull_div"][j] = True
                if cvd[k2] > cvd[k1]:
                    cols["cvd_bull_div"][j] = True
            if (j - c2_j) <= div_lb and (k2 - k1) >= 4 and abs(l2 - l1) <= 0.45 * a:
                mid_highs = [ph[2] for ph in active_highs if k1 < ph[1] < k2]
                if mid_highs:
                    neckline = max(mid_highs)
                else:
                    _seg_h = high[k1 : k2 + 1]
                    _fin_h = _seg_h[np.isfinite(_seg_h)]
                    neckline = float(np.max(_fin_h)) if len(_fin_h) > 0 else np.nan
                if np.isfinite(neckline) and neckline >= max(l1, l2) + 0.8 * a and c_prev <= neckline and c > neckline + 0.08 * a and v_rel >= 1.05:
                    cols["double_bottom_long"][j] = True
        if len(active_highs) >= 2:
            _, k1, h1 = active_highs[-2]
            c2_j, k2, h2 = active_highs[-1]
            if (j - c2_j) <= div_lb and h2 > h1:
                if rsi[k2] < rsi[k1] - 1.5:
                    cols["rsi_bear_div"][j] = True
                if cvd[k2] < cvd[k1]:
                    cols["cvd_bear_div"][j] = True
            if (j - c2_j) <= div_lb and (k2 - k1) >= 4 and abs(h2 - h1) <= 0.45 * a:
                mid_lows = [pl[2] for pl in active_lows if k1 < pl[1] < k2]
                if mid_lows:
                    neckline = min(mid_lows)
                else:
                    _seg_l = low[k1 : k2 + 1]
                    _fin_l = _seg_l[np.isfinite(_seg_l)]
                    neckline = float(np.min(_fin_l)) if len(_fin_l) > 0 else np.nan
                if np.isfinite(neckline) and neckline <= min(h1, h2) - 0.8 * a and c_prev >= neckline and c < neckline - 0.08 * a and v_rel >= 1.05:
                    cols["double_top_short"][j] = True

        p_sup, p_res = _nearest_psych_round_levels(c)
        cols["psych_round_support"][j] = p_sup
        cols["psych_round_resist"][j] = p_res
        if np.isfinite(tl_dn) and tl_dn_slp < 0.0:
            prev_dn = tl_dn - tl_dn_slp
            _tight = (not np.isfinite(tl_up)) or (0.0 < (tl_dn - tl_up) <= 4.0 * a and tl_dn_slp < tl_up_slp)
            if _tight and c_prev <= prev_dn and c > tl_dn + 0.12 * a and v_rel >= 1.10:
                cols["wedge_break_long"][j] = True
        if np.isfinite(tl_up) and tl_up_slp > 0.0:
            prev_up = tl_up - tl_up_slp
            _tight_s = (not np.isfinite(tl_dn)) or (0.0 < (tl_dn - tl_up) <= 4.0 * a and tl_dn_slp < tl_up_slp)
            if _tight_s and c_prev >= prev_up and c < tl_up - 0.12 * a and v_rel >= 1.10:
                cols["wedge_break_short"][j] = True

        l_sc = 0.0
        s_sc = 0.0
        if np.isfinite(tl_up) and abs(l - tl_up) <= 0.45 * a and c >= tl_up and tl_up_slp > 0.0:
            l_sc += 0.30
        if cols["sr_flip_long"][j] or cols["wedge_break_long"][j] or cols["double_bottom_long"][j]:
            l_sc += 0.30
        if cols["liq_sweep_long"][j]:
            l_sc += 0.25
        if cols["rsi_bull_div"][j] or cols["cvd_bull_div"][j]:
            l_sc += 0.20
        if np.isfinite(cols["fib_618_px"][j]) and abs(c - cols["fib_618_px"][j]) <= 0.65 * a:
            l_sc += 0.20
        if np.isfinite(p_sup) and 0.0 <= (l - p_sup) <= 0.30 * a and c > p_sup:
            l_sc += 0.10

        if np.isfinite(tl_dn) and abs(h - tl_dn) <= 0.45 * a and c <= tl_dn and tl_dn_slp < 0.0:
            s_sc += 0.30
        if cols["sr_flip_short"][j] or cols["wedge_break_short"][j] or cols["double_top_short"][j]:
            s_sc += 0.30
        if cols["liq_sweep_short"][j]:
            s_sc += 0.25
        if cols["rsi_bear_div"][j] or cols["cvd_bear_div"][j]:
            s_sc += 0.20
        if np.isfinite(cols["fib_382_px"][j]) and abs(c - cols["fib_382_px"][j]) <= 0.65 * a:
            s_sc += 0.20
        if np.isfinite(p_res) and 0.0 <= (p_res - h) <= 0.30 * a and c < p_res:
            s_sc += 0.10

        cols["chart_confluence_long"][j] = float(min(1.0, l_sc))
        cols["chart_confluence_short"][j] = float(min(1.0, s_sc))

    return pd.DataFrame(cols, index=idx)


__all__ = [
    "compute_trader_chart_features",
    "compute_wilder_atr",
    "compute_wilder_rsi",
    "extract_causal_pivots",
]
