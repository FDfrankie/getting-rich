# py_alpha_03_stateful_asymmetric_drawdown_rebound.py
from brain.alphas import alpha
import numpy as np
import numpy.typing as npt


def _pasteurize(a: npt.NDArray[np.float32], u: npt.NDArray) -> npt.NDArray[np.float32]:
    out = a.astype(np.float32, copy=True)
    out[~u.astype(bool)] = np.nan
    return out


def _neutralize_scale(a: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    valid = np.isfinite(a)
    if not np.any(valid):
        return np.zeros_like(a, dtype=np.float32)
    out = a.copy()
    mean_val = float(np.mean(out[valid], dtype=np.float64))
    out[valid] = out[valid] - np.float32(mean_val)
    a0 = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    norm = float(np.linalg.norm(a0, ord=1))
    if norm > 0.0:
        out = (out / np.float32(norm)).astype(np.float32)
    return out.astype(np.float32)


@alpha(
    data=["returns", "close", "vwap"],
    store=[
        {"name": "cum_log_ret", "dims": "i", "extend": np.float32(0)},
        {"name": "peak_log_ret", "dims": "i", "extend": np.float32(0)},
        {"name": "down_streak", "dims": "i", "extend": np.float32(0)},
        {"name": "prev_alpha", "dims": "i", "extend": np.float32(0)},
    ],
)
def stateful_asymmetric_drawdown_rebound(data, store) -> npt.NDArray[np.float32]:
    r_raw = data.returns[-1].astype(np.float32)
    close_raw = data.close[-1].astype(np.float32)
    vwap_raw = data.vwap[-1].astype(np.float32)
    u = data.universe[-1].astype(bool)
    n = r_raw.shape[0]

    if store.cum_log_ret is None:
        store.cum_log_ret = np.zeros(n, dtype=np.float32)
        store.peak_log_ret = np.zeros(n, dtype=np.float32)
        store.down_streak = np.zeros(n, dtype=np.float32)
        store.prev_alpha = np.zeros(n, dtype=np.float32)

    r = np.clip(np.nan_to_num(r_raw, nan=0.0, posinf=0.0, neginf=0.0), -0.25, 0.25).astype(np.float32)
    log_r = np.log1p(r).astype(np.float32)

    # Decayed cumulative log-return & decaying running peak (forgets stale peaks)
    cum_log_ret = (np.float32(0.985) * store.cum_log_ret + log_r).astype(np.float32)
    decayed_peak = (np.float32(0.985) * store.peak_log_ret).astype(np.float32)
    peak_log_ret = np.maximum(decayed_peak, cum_log_ret).astype(np.float32)
    drawdown = np.clip(peak_log_ret - cum_log_ret, np.float32(0.0), np.float32(0.5)).astype(np.float32)

    # Track consecutive down-day stress to avoid catching falling knives
    is_down = (r < np.float32(-0.002)).astype(np.float32)
    down_streak = np.where(is_down > 0.5, store.down_streak + np.float32(1.0), np.float32(0.0)).astype(np.float32)
    knife_damp = np.where(down_streak > np.float32(4.0), np.float32(0.35), np.float32(1.0)).astype(np.float32)

    # Split-invariant intraday dislocation: close vs vwap
    safe_vwap = np.where(np.isfinite(vwap_raw) & (vwap_raw > np.float32(1e-4)), vwap_raw, np.float32(1.0))
    safe_close = np.where(np.isfinite(close_raw) & (close_raw > np.float32(1e-4)), close_raw, safe_vwap)
    vwap_gap = np.clip((safe_close - safe_vwap) / safe_vwap, np.float32(-0.1), np.float32(0.1)).astype(np.float32)

    # Rebound signal: moderate drawdown + closing below VWAP, damped on prolonged selloffs
    raw_sig = ((drawdown - np.float32(2.0) * vwap_gap) * knife_damp).astype(np.float32)
    blend = np.float32(0.22)
    smoothed = ((np.float32(1.0) - blend) * store.prev_alpha + blend * raw_sig).astype(np.float32)

    store.cum_log_ret = cum_log_ret
    store.peak_log_ret = peak_log_ret
    store.down_streak = down_streak
    store.prev_alpha = np.nan_to_num(smoothed, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    out = _pasteurize(smoothed, u)
    return _neutralize_scale(out)
