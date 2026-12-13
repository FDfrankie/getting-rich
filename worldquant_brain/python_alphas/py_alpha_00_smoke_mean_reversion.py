# py_alpha_00_smoke_mean_reversion.py
from brain.alphas import alpha
import numpy as np
import numpy.typing as npt


def pasteurize(a: npt.NDArray[np.float32], u: npt.NDArray) -> npt.NDArray[np.float32]:
    out = a.copy()
    out[~u.astype(bool)] = np.nan
    return out


def neutralize(a: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    valid = np.isfinite(a)
    if not np.any(valid):
        return a
    out = a.copy()
    out[valid] = out[valid] - np.mean(out[valid], dtype=np.float64)
    return out.astype(np.float32)


def scale(a: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    a0 = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    norm = float(np.linalg.norm(a0, ord=1))
    if norm > 0.0:
        return (a / np.float32(norm)).astype(np.float32)
    return a.astype(np.float32)


@alpha(
    data=["returns"],
    store=[],
)
def mean_reversion(data, store) -> npt.NDArray[np.float32]:
    a = -np.nanmean(data.returns, axis=0).astype(np.float32)
    a = pasteurize(a, data.universe[-1])
    a = scale(neutralize(a))
    return a.astype(np.float32)
