from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


def _finite(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError):
        return default
    return out if math.isfinite(out) else default


@dataclass(frozen=True)
class OrthogonalPortfolioConfig:
    trend_budget_trend_regime: float = 0.70
    cs_budget_trend_regime: float = 0.30
    trend_budget_chop_regime: float = 0.15
    cs_budget_chop_regime: float = 0.85
    max_abs_net_beta_chop: float = 0.10
    target_gross_chop_min: float = 0.35
    target_gross_chop_max: float = 0.65
    max_gross_total: float = 1.00
    cs_funding_weight: float = 0.35


class OrthogonalPortfolioV2:
    def __init__(self, config: OrthogonalPortfolioConfig | None = None) -> None:
        self.config = config or OrthogonalPortfolioConfig()

    def synthesize_weights(
        self,
        sleeve_a_weights: Mapping[str, float] | None,
        sleeve_c_weights: Mapping[str, float] | None,
        regime_name: str,
        *,
        vol_scale: float = 1.0,
    ) -> tuple[dict[str, float], dict[str, Any]]:
        reg = str(regime_name or "TRANSITION").strip().upper()
        sa: dict[str, float] = {}
        for k, v in (sleeve_a_weights or {}).items():
            fv = _finite(v, 0.0)
            if abs(fv) > 1e-9:
                sa[str(k)] = fv
        sc: dict[str, float] = {}
        for k, v in (sleeve_c_weights or {}).items():
            fv = _finite(v, 0.0)
            if abs(fv) > 1e-9:
                sc[str(k)] = fv

        if reg == "CHOP_RANGE":
            wa, wc = self.config.trend_budget_chop_regime, self.config.cs_budget_chop_regime
        elif "TREND" in reg:
            wa, wc = self.config.trend_budget_trend_regime, self.config.cs_budget_trend_regime
        else:
            wa, wc = 0.45, 0.55

        if not sc:
            wc = 0.0
        elif not sa:
            wa = 0.0

        sc_gross = sum(abs(v) for v in sc.values())
        if sc and sc_gross > 1e-9:
            target_sc_g = (
                self.config.target_gross_chop_max * wc
                if reg == "CHOP_RANGE"
                else min(0.80, max(0.25, sc_gross))
            )
            sc_norm = {s: (v / sc_gross) * target_sc_g for s, v in sc.items()}
        else:
            sc_norm = {}

        syms = sorted(set(sa.keys()) | set(sc_norm.keys()))
        vs = max(0.25, min(1.25, _finite(vol_scale, 1.0)))
        combined: dict[str, float] = {}
        for s in syms:
            w = (sa.get(s, 0.0) * wa + sc_norm.get(s, 0.0)) * vs
            if abs(w) > 1e-6:
                combined[s] = w

        if reg == "CHOP_RANGE" and combined:
            net_exp = sum(combined.values())
            if abs(net_exp) > self.config.max_abs_net_beta_chop:
                excess = net_exp - math.copysign(self.config.max_abs_net_beta_chop, net_exp)
                adj = excess / float(len(combined))
                combined = {s: w - adj for s, w in combined.items()}
            gross = sum(abs(w) for w in combined.values())
            if 1e-9 < gross < self.config.target_gross_chop_min and sc_norm:
                scale_up = min(self.config.target_gross_chop_max / gross, 2.2)
                combined = {s: w * scale_up for s, w in combined.items()}
                net_after = sum(combined.values())
                if abs(net_after) > self.config.max_abs_net_beta_chop:
                    adj2 = (net_after - math.copysign(self.config.max_abs_net_beta_chop, net_after)) / float(len(combined))
                    combined = {s: w - adj2 for s, w in combined.items()}

        gross = sum(abs(w) for w in combined.values())
        if gross > self.config.max_gross_total and gross > 1e-9:
            g_sc = self.config.max_gross_total / gross
            combined = {s: w * g_sc for s, w in combined.items()}

        combined = {s: round(w, 6) for s, w in combined.items() if abs(w) > 1e-6}
        final_gross = round(sum(abs(w) for w in combined.values()), 6)
        final_net = round(sum(combined.values()), 6)
        meta = {
            "regime": reg,
            "trend_budget": round(wa, 4),
            "cs_budget": round(wc, 4),
            "gross_exposure": final_gross,
            "net_beta_exposure": final_net,
            "beta_neutral_enforced": bool(reg == "CHOP_RANGE"),
            "active_symbols": len(combined),
        }
        return combined, meta


def compute_cscv_pbo(
    returns_matrix: np.ndarray,
    *,
    n_splits: int = 8,
) -> float:
    mat = np.asarray(returns_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] < 2:
        return 1.0
    t_len, n_cfg = mat.shape
    s = max(4, int(n_splits))
    if s % 2 != 0:
        s += 1
    blk = t_len // s
    if blk < 10:
        return 1.0
    mat = mat[: blk * s, :]
    blocks = [mat[i * blk : (i + 1) * blk, :] for i in range(s)]
    half = s // 2
    combos = list(itertools.combinations(range(s), half))
    if len(combos) > 128:
        step = max(1, len(combos) // 128)
        combos = combos[::step]
    overfit = 0
    valid = 0
    for is_idx in combos:
        oos_idx = [j for j in range(s) if j not in is_idx]
        r_is = np.vstack([blocks[j] for j in is_idx])
        r_oos = np.vstack([blocks[j] for j in oos_idx])
        sd_is = np.std(r_is, axis=0)
        sd_oos = np.std(r_oos, axis=0)
        sr_is = np.where(sd_is > 1e-12, np.mean(r_is, axis=0) / sd_is, -1e9)
        sr_oos = np.where(sd_oos > 1e-12, np.mean(r_oos, axis=0) / sd_oos, -1e9)
        best_i = int(np.argmax(sr_is))
        oos_rank = float(np.sum(sr_oos <= sr_oos[best_i])) / float(n_cfg)
        valid += 1
        if oos_rank < 0.50:
            overfit += 1
    return round(overfit / float(max(1, valid)), 4)
