# py_alpha_01_stateful_ewma_vol_reversion.py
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
    data=["returns"],
    store=[
        {"name": "ewma_ret", "dims": "i", "extend": np.float32(0)},
        {"name": "ewma_var", "dims": "i", "extend": np.float32(0)},
        {"name": "prev_alpha", "dims": "i", "extend": np.float32(0)},
    ],
)
def stateful_ewma_vol_reversion(data, store) -> npt.NDArray[np.float32]:
    r_raw = data.returns[-1].astype(np.float32)
    u = data.universe[-1].astype(bool)
    n = r_raw.shape[0]

    if store.ewma_ret is None:
        store.ewma_ret = np.zeros(n, dtype=np.float32)
        store.ewma_var = np.full(n, 0.0004, dtype=np.float32)
        store.prev_alpha = np.zeros(n, dtype=np.float32)

    r = np.nan_to_num(r_raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    r = np.clip(r, np.float32(-0.25), np.float32(0.25))

    # Cross-sectional market return and dispersion regime
    if np.any(u):
        mkt_r = np.float32(np.mean(r[u], dtype=np.float64))
        cs_disp = np.float32(np.std(r[u], dtype=np.float64))
    else:
        mkt_r = np.float32(0.0)
        cs_disp = np.float32(0.01)

    idio = (r - mkt_r).astype(np.float32)

    # Online EWMA mean and variance (half-life ~5d for ret, ~20d for variance)
    lam_ret = np.float32(0.84)
    lam_var = np.float32(0.95)
    ewma_ret = (lam_ret * store.ewma_ret + (np.float32(1.0) - lam_ret) * idio).astype(np.float32)
    diff = (idio - ewma_ret).astype(np.float32)
    ewma_var = (lam_var * store.ewma_var + (np.float32(1.0) - lam_var) * (diff * diff)).astype(np.float32)
    ewma_var = np.maximum(ewma_var, np.float32(1e-6)).astype(np.float32)

    # Volatility-normalized contrarian z-score gated by dispersion regime
    vol = np.sqrt(ewma_var).astype(np.float32)
    z = np.clip(-ewma_ret / (vol + np.float32(1e-4)), np.float32(-3.0), np.float32(3.0))
    regime_gate = np.float32(np.clip(float(cs_disp) / 0.015, 0.4, 1.5))
    raw_sig = (z * regime_gate / (np.float32(1.0) + np.float32(15.0) * vol)).astype(np.float32)

    # Stateful turnover-damping blend
    blend = np.float32(0.25)
    smoothed = ((np.float32(1.0) - blend) * store.prev_alpha + blend * raw_sig).astype(np.float32)

    store.ewma_ret = ewma_ret
    store.ewma_var = ewma_var
    store.prev_alpha = np.nan_to_num(smoothed, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    out = _pasteurize(smoothed, u)
    return _neutralize_scale(out)
