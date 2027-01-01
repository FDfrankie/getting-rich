from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize

_EPS = 1e-6
_TOK_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _clip_prob(probs: np.ndarray) -> np.ndarray:
    arr = np.asarray(probs, dtype=np.float64)
    arr = np.where(np.isfinite(arr), arr, 0.5)
    return np.clip(arr, _EPS, 1.0 - _EPS)


def _logit(probs: np.ndarray) -> np.ndarray:
    p = _clip_prob(probs)
    return np.log(p / (1.0 - p))


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(logits, dtype=np.float64), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def compute_brier_and_ece(
    y_true: Sequence[float] | np.ndarray,
    probs: Sequence[float] | np.ndarray,
    *,
    n_bins: int = 10,
) -> tuple[float, float]:
    y = np.asarray(y_true, dtype=np.float64)
    p = _clip_prob(np.asarray(probs, dtype=np.float64))
    if y.size == 0 or y.size != p.size:
        return 1.0, 1.0
    brier = float(np.mean((p - y) ** 2))
    bins = np.linspace(0.0, 1.0, max(2, int(n_bins)) + 1)
    ece = 0.0
    n = float(y.size)
    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i + 1]
        if i == len(bins) - 2:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
    return round(brier, 4), round(ece, 4)


class MonotonicTemperatureCalibrator:
    def __init__(
        self,
        *,
        t_bounds: tuple[float, float] = (0.15, 10.0),
        b_bounds: tuple[float, float] = (-4.0, 4.0),
        brier_weight: float = 0.15,
    ) -> None:
        self.t_bounds = (max(0.05, float(t_bounds[0])), max(float(t_bounds[0]) + 0.1, float(t_bounds[1])))
        self.b_bounds = (float(b_bounds[0]), float(b_bounds[1]))
        self.brier_weight = max(0.0, float(brier_weight))
        self.temperature: float = 1.0
        self.bias: float = 0.0
        self.fitted: bool = False

    def fit(self, probs: Sequence[float] | np.ndarray, y_true: Sequence[float] | np.ndarray) -> MonotonicTemperatureCalibrator:
        p = _clip_prob(np.asarray(probs, dtype=np.float64))
        y = np.asarray(y_true, dtype=np.float64)
        mask = np.isfinite(y) & np.isfinite(p)
        p = p[mask]
        y = np.clip(y[mask], 0.0, 1.0)
        if p.size < 20 or len(np.unique(y)) < 2:
            self.temperature = 1.0
            self.bias = 0.0
            self.fitted = False
            return self
        z = _logit(p)

        def _obj(params: np.ndarray) -> float:
            temp, bias = float(params[0]), float(params[1])
            q = np.clip(_sigmoid(z / temp + bias), _EPS, 1.0 - _EPS)
            logloss = -float(np.mean(y * np.log(q) + (1.0 - y) * np.log(1.0 - q)))
            brier = float(np.mean((q - y) ** 2))
            reg = 1e-4 * ((temp - 1.0) ** 2 + bias ** 2)
            return logloss + self.brier_weight * brier + reg

        res = minimize(
            _obj,
            x0=np.array([1.0, 0.0], dtype=np.float64),
            method="L-BFGS-B",
            bounds=[self.t_bounds, self.b_bounds],
        )
        t_opt = float(res.x[0]) if math.isfinite(float(res.x[0])) else 1.0
        b_opt = float(res.x[1]) if math.isfinite(float(res.x[1])) else 0.0
        self.temperature = max(self.t_bounds[0], min(self.t_bounds[1], t_opt))
        self.bias = max(self.b_bounds[0], min(self.b_bounds[1], b_opt))
        self.fitted = True
        return self

    def transform(self, probs: Sequence[float] | np.ndarray) -> np.ndarray:
        z = _logit(np.asarray(probs, dtype=np.float64))
        t = self.temperature if (math.isfinite(self.temperature) and self.temperature > 0.0) else 1.0
        b = self.bias if math.isfinite(self.bias) else 0.0
        return _sigmoid(z / t + b)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "monotonic_temperature",
            "temperature": round(float(self.temperature), 6),
            "bias": round(float(self.bias), 6),
            "fitted": bool(self.fitted),
        }


class EmpiricalBayesSliceCalibrator:
    def __init__(self, *, prior_strength: float = 20.0, max_abs_shift: float = 1.25) -> None:
        self.prior_strength = max(1.0, float(prior_strength))
        self.max_abs_shift = max(0.1, float(max_abs_shift))
        self.global_rate: float = 0.25
        self.slice_shifts: dict[str, float] = {}

    def fit(
        self,
        slices: Sequence[str],
        y_true: Sequence[float] | np.ndarray,
    ) -> EmpiricalBayesSliceCalibrator:
        y = np.asarray(y_true, dtype=np.float64)
        if y.size == 0 or len(slices) != y.size:
            return self
        g = float(np.clip(np.mean(np.where(np.isfinite(y), y, 0.0)), 0.01, 0.99))
        self.global_rate = g
        g_logit = math.log(g / (1.0 - g))
        buckets: dict[str, list[float]] = {}
        for sk, yv in zip(slices, y):
            if math.isfinite(float(yv)):
                buckets.setdefault(str(sk or "UNK"), []).append(float(yv))
        self.slice_shifts = {}
        for sk, vals in buckets.items():
            n = float(len(vals))
            pos = float(sum(vals))
            eb_rate = (pos + self.prior_strength * g) / (n + self.prior_strength)
            eb_rate = max(0.01, min(0.99, eb_rate))
            shift = math.log(eb_rate / (1.0 - eb_rate)) - g_logit
            self.slice_shifts[sk] = max(-self.max_abs_shift, min(self.max_abs_shift, shift))
        return self

    def apply(
        self,
        probs: Sequence[float] | np.ndarray,
        slices: Sequence[str],
    ) -> np.ndarray:
        z = _logit(np.asarray(probs, dtype=np.float64))
        shifts = np.array([self.slice_shifts.get(str(sk or "UNK"), 0.0) for sk in slices], dtype=np.float64)
        return _sigmoid(z + shifts)


def _ast_skeleton_key(expr: str) -> str:
    s = str(expr or "").strip().lower()
    if not s:
        return "empty"
    s = re.sub(r"\b\d+(?:\.\d+)?\b", "N", s)
    toks = _TOK_RE.findall(s)
    return "|".join(toks[:6]) if toks else "empty"


def extract_fold_safe_crowding_features(
    train_rows: Sequence[Mapping[str, Any]],
    target_rows: Sequence[Mapping[str, Any]],
    *,
    prior_strength: float = 15.0,
) -> np.ndarray:
    n_tr = len(train_rows)
    if n_tr == 0:
        return np.zeros((len(target_rows), 3), dtype=np.float64)
    g_y = [float(r.get("y", 0.0)) for r in train_rows if math.isfinite(float(r.get("y", 0.0)))]
    global_rate = float(np.clip(np.mean(g_y), 0.01, 0.99)) if g_y else 0.25
    ast_cnt: Counter[str] = Counter()
    ds_tot: Counter[str] = Counter()
    ds_pos: Counter[str] = Counter()
    rd_tot: Counter[str] = Counter()
    rd_pos: Counter[str] = Counter()
    for r in train_rows:
        sk = _ast_skeleton_key(str(r.get("expression") or ""))
        ds = str(r.get("dataset_id") or "unk").strip().lower()
        rd = f"{str(r.get('region') or 'USA').strip().upper()}|D{int(r.get('delay') if r.get('delay') is not None else 1)}"
        yv = float(r.get("y", 0.0))
        ast_cnt[sk] += 1
        ds_tot[ds] += 1
        rd_tot[rd] += 1
        if yv > 0.5:
            ds_pos[ds] += 1
            rd_pos[rd] += 1
    out = np.zeros((len(target_rows), 3), dtype=np.float64)
    m = max(1.0, float(prior_strength))
    for i, r in enumerate(target_rows):
        sk = _ast_skeleton_key(str(r.get("expression") or ""))
        ds = str(r.get("dataset_id") or "unk").strip().lower()
        rd = f"{str(r.get('region') or 'USA').strip().upper()}|D{int(r.get('delay') if r.get('delay') is not None else 1)}"
        out[i, 0] = math.log1p(ast_cnt.get(sk, 0)) / math.log1p(max(1, n_tr))
        out[i, 1] = (ds_pos.get(ds, 0) + m * global_rate) / (ds_tot.get(ds, 0) + m)
        out[i, 2] = (rd_pos.get(rd, 0) + m * global_rate) / (rd_tot.get(rd, 0) + m)
    return out
