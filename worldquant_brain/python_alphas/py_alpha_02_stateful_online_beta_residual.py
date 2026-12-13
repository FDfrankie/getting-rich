# py_alpha_02_stateful_online_beta_residual.py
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
    data=["returns", "volume", "adv20"],
    store=[
        {"name": "ewma_cov", "dims": "i", "extend": np.float32(0)},
        {"name": "ewma_mkt_var", "dims": "i", "extend": np.float32(0)},
        {"name": "ewma_resid", "dims": "i", "extend": np.float32(0)},
        {"name": "prev_alpha", "dims": "i", "extend": np.float32(0)},
    ],
)
def stateful_online_beta_residual(data, store) -> npt.NDArray[np.float32]:
    r_raw = data.returns[-1].astype(np.float32)
    vol_raw = data.volume[-1].astype(np.float32)
    adv_raw = data.adv20[-1].astype(np.float32)
    u = data.universe[-1].astype(bool)
    n = r_raw.shape[0]

    if store.ewma_cov is None:
        store.ewma_cov = np.full(n, 0.00015, dtype=np.float32)
        store.ewma_mkt_var = np.full(n, 0.00015, dtype=np.float32)
        store.ewma_resid = np.zeros(n, dtype=np.float32)
        store.prev_alpha = np.zeros(n, dtype=np.float32)

    r = np.clip(np.nan_to_num(r_raw, nan=0.0, posinf=0.0, neginf=0.0), -0.25, 0.25).astype(np.float32)
    vol = np.maximum(np.nan_to_num(vol_raw, nan=0.0, posinf=0.0, neginf=0.0), 0.0).astype(np.float32)
    adv = np.maximum(np.nan_to_num(adv_raw, nan=0.0, posinf=0.0, neginf=0.0), 1.0).astype(np.float32)

    mkt_r = np.float32(np.mean(r[u], dtype=np.float64)) if np.any(u) else np.float32(0.0)

    # Online recursive beta estimation (60-day EWMA decay ~0.97)
    lam_beta = np.float32(0.97)
    ewma_cov = (lam_beta * store.ewma_cov + (np.float32(1.0) - lam_beta) * (r * mkt_r)).astype(np.float32)
    ewma_mkt_var = (
        lam_beta * store.ewma_mkt_var + (np.float32(1.0) - lam_beta) * (mkt_r * mkt_r)
    ).astype(np.float32)
    ewma_mkt_var = np.maximum(ewma_mkt_var, np.float32(1e-6)).astype(np.float32)

    beta = np.clip(ewma_cov / ewma_mkt_var, np.float32(0.2), np.float32(2.5)).astype(np.float32)
    resid = (r - beta * mkt_r).astype(np.float32)

    # Split-invariant volume surprise weighting: low-volume drift fades faster than high-volume shocks
    vol_ratio = np.clip(vol / adv, np.float32(0.1), np.float32(6.0)).astype(np.float32)
    vol_surprise = np.log1p(vol_ratio).astype(np.float32)

    lam_res = np.float32(0.88)
    ewma_resid = (lam_res * store.ewma_resid + (np.float32(1.0) - lam_res) * resid).astype(np.float32)

    # Mean-revert high-volume idiosyncratic overreactions
    raw_sig = (-ewma_resid * vol_surprise).astype(np.float32)
    blend = np.float32(0.20)
    smoothed = ((np.float32(1.0) - blend) * store.prev_alpha + blend * raw_sig).astype(np.float32)

    store.ewma_cov = ewma_cov
    store.ewma_mkt_var = ewma_mkt_var
    store.ewma_resid = ewma_resid
    store.prev_alpha = np.nan_to_num(smoothed, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    out = _pasteurize(smoothed, u)
    return _neutralize_scale(out)
