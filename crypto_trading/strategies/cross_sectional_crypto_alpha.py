"""Cross-Sectional Crypto Alpha: 20d Fibonacci Band Trend Rotation + Residual Momentum + Funding/OI Crowding + InvVol Sizing."""
from __future__ import annotations

import logging
import math
import os
import time
from pathlib import Path
from typing import Any, Mapping, Sequence


def _cs_safe_float(value: Any, default: float) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    return num if math.isfinite(num) else default

import numpy as np
import pandas as pd

_logger = logging.getLogger(__name__)

STATARB_ALT_UNIVERSE: tuple[str, ...] = (
    "BNB/USDT",
    "AVAX/USDT",
    "ADA/USDT",
    "LTC/USDT",
    "DOT/USDT",
    "UNI/USDT",
    "NEAR/USDT",
    "ARB/USDT",
    "SUI/USDT",
)


class CrossSectionalCryptoAlpha:
    """Multi-symbol cross-sectional factor engine for liquid perpetual futures."""

    def __init__(
        self,
        *,
        benchmark_symbol: str = "BTC/USDT",
        beta_window: int = 72,
        mom_window: int = 168,
        fib_window: int = 120,
        resid_window: int = 12,
        ic_lookback: int = 24,
        ic_threshold: float = 0.02,
        alpha_mode: str = "fib_trend_invvol",
        funding_z_window: int = 168,
        target_ann_vol: float | None = None,
        bars_per_year: float = 2190.0,
        max_weight_per_asset: float = 0.25,
        long_short_quantile: float = 0.25,
    ) -> None:
        from crypto_trading.risk_manager import load_crypto_kb_runtime_rules

        _kb_cfg = load_crypto_kb_runtime_rules()
        self._kb_rules = _kb_cfg
        self.benchmark_symbol = benchmark_symbol
        self.beta_window = int(beta_window)
        self.mom_window = int(mom_window)
        self.fib_window = max(20, int(fib_window))
        self.resid_window = max(4, int(resid_window))
        self.ic_lookback = max(12, int(ic_lookback))
        self.ic_threshold = max(0.0, float(ic_threshold))
        self.alpha_mode = str(alpha_mode or "fib_trend_invvol").strip().lower()
        self.funding_z_window = int(funding_z_window)
        _kb_vol = float(_kb_cfg.get("target_ann_vol", 0.32) or 0.32)
        self.target_ann_vol = float(target_ann_vol if target_ann_vol is not None else _kb_vol)
        self.bars_per_year = float(bars_per_year)
        self.max_weight_per_asset = float(max_weight_per_asset)
        self.long_short_quantile = float(long_short_quantile)

    def compute_target_weights(self, ohlcv_map: Mapping[str, pd.DataFrame]) -> dict[str, float]:
        """Return volatility-scaled, dollar-neutral target weights in [-max_w, +max_w] using ONLY causal data."""
        from crypto_trading.derivatives_data_loader import normalize_derivative_columns

        closes: dict[str, pd.Series] = {}
        highs: dict[str, pd.Series] = {}
        lows: dict[str, pd.Series] = {}
        fundings: dict[str, pd.Series] = {}
        basis_map: dict[str, pd.Series] = {}
        oi_chg: dict[str, pd.Series] = {}
        if self.alpha_mode == "adaptive_ic_resid":
            min_bars = max(self.resid_window + self.ic_lookback + 10, 60)
        elif self.alpha_mode == "fib_trend_invvol":
            min_bars = max(self.fib_window, 60) + 5
        else:
            min_bars = max(self.beta_window, self.mom_window) + 5

        if not isinstance(ohlcv_map, Mapping):
            return {}
        for sym, raw_df in ohlcv_map.items():
            if not isinstance(raw_df, pd.DataFrame) or len(raw_df) < min_bars:
                continue
            df = normalize_derivative_columns(raw_df)
            c = pd.to_numeric(df["Close"], errors="coerce").replace([np.inf, -np.inf], np.nan)
            tail_c = c.tail(10)
            if tail_c.isna().any() or (tail_c <= 0.0).any():
                continue
            closes[sym] = c
            highs[sym] = pd.to_numeric(df["High"], errors="coerce").fillna(c) if "High" in df.columns else c
            lows[sym] = pd.to_numeric(df["Low"], errors="coerce").fillna(c) if "Low" in df.columns else c
            if "funding_rate" in df.columns:
                fr_raw = pd.to_numeric(df["funding_rate"], errors="coerce")
                _fr_deadband = float(self._kb_rules.get("max_crowding_funding_rate", 0.0005) or 0.0005)
                fr = fr_raw.where(fr_raw.abs() > _fr_deadband, 0.0)
                fr_z = (fr - fr.rolling(self.funding_z_window, min_periods=24).mean()) / (
                    fr.rolling(self.funding_z_window, min_periods=24).std(ddof=1) + 1e-8
                )
                fundings[sym] = fr_z
            if "basis" in df.columns:
                bs_raw = pd.to_numeric(df["basis"], errors="coerce")
                bs_z = (bs_raw - bs_raw.rolling(self.funding_z_window, min_periods=24).mean()) / (
                    bs_raw.rolling(self.funding_z_window, min_periods=24).std(ddof=1) + 1e-8
                )
                basis_map[sym] = bs_z
            if "open_interest" in df.columns:
                oi = pd.to_numeric(df["open_interest"], errors="coerce")
                oi_chg[sym] = oi.pct_change(24).replace([np.inf, -np.inf], np.nan)

        if len(closes) < 3:
            return {sym: 0.0 for sym in ohlcv_map}

        price_panel = pd.DataFrame(closes).sort_index().ffill(limit=2)
        high_panel = pd.DataFrame(highs).reindex(price_panel.index).ffill(limit=2)
        low_panel = pd.DataFrame(lows).reindex(price_panel.index).ffill(limit=2)
        ret_panel = price_panel.pct_change().dropna(how="all")

        factor_vals: dict[str, float] = {}
        realized_vol: dict[str, float] = {}

        confidence_scale = 1.0
        if self.alpha_mode == "adaptive_ic_resid":
            bench_series = (
                ret_panel[self.benchmark_symbol]
                if self.benchmark_symbol in ret_panel.columns
                else ret_panel.mean(axis=1)
            )
            resid_panel = ret_panel.sub(bench_series, axis=0)
            raw_fac = resid_panel.rolling(self.resid_window, min_periods=max(4, self.resid_window // 2)).sum()
            shifted_fac = raw_fac.shift(1)
            ic_vals: list[float] = []
            tail_start = max(0, len(ret_panel) - self.ic_lookback)
            for idx_i in range(tail_start, len(ret_panel)):
                f_row = shifted_fac.iloc[idx_i]
                r_row = ret_panel.iloc[idx_i]
                valid = f_row.notna() & r_row.notna()
                if int(valid.sum()) >= 3 and float(f_row[valid].std()) > 1e-12 and float(r_row[valid].std()) > 1e-12:
                    corr_v = float(f_row[valid].corr(r_row[valid], method="spearman"))
                    if np.isfinite(corr_v):
                        ic_vals.append(corr_v)
            mean_ic = float(np.mean(ic_vals)) if len(ic_vals) >= 8 else 0.0
            std_ic = float(np.std(ic_vals, ddof=1)) if len(ic_vals) >= 8 else 1.0
            ic_ir = abs(mean_ic) / max(std_ic, 1e-6)
            if self.ic_threshold > 0.0 and abs(mean_ic) < self.ic_threshold:
                return {sym: 0.0 for sym in ohlcv_map}
            if self.ic_threshold > 0.0 and ic_ir < 0.20:
                return {sym: 0.0 for sym in ohlcv_map}
            sign_dir = 1.0 if mean_ic >= 0.0 else -1.0
            ir_damp = min(1.0, max(0.45, ic_ir / 0.50)) if self.ic_threshold > 0.0 else 1.0
            confidence_scale = (max(0.35, min(1.0, abs(mean_ic) / 0.05)) * ir_damp) if self.ic_threshold > 0.0 else 1.0
            last_row = raw_fac.iloc[-1]
            for sym in price_panel.columns:
                r = ret_panel[sym].dropna()
                vol = float(r.tail(60).std(ddof=1) * np.sqrt(self.bars_per_year))
                val = float(last_row.get(sym, np.nan))
                if np.isfinite(vol) and vol > 1e-6 and np.isfinite(val):
                    factor_vals[sym] = sign_dir * val
                    realized_vol[sym] = vol
        elif self.alpha_mode == "fib_trend_invvol":
            for sym in price_panel.columns:
                r = ret_panel[sym].dropna()
                vol = float(r.tail(60).std(ddof=1) * np.sqrt(self.bars_per_year))
                if not np.isfinite(vol) or vol <= 1e-6:
                    continue
                c_s = price_panel[sym]
                h_max = float(high_panel[sym].tail(self.fib_window).max())
                l_min = float(low_panel[sym].tail(self.fib_window).min())
                last_c = float(c_s.iloc[-1])
                retr = 1.0 - ((last_c - l_min) / max(h_max - l_min, 1e-9))
                mom_hint = float(r.tail(min(self.mom_window, len(r))).sum()) / max(
                    vol / np.sqrt(self.bars_per_year / max(1.0, float(min(self.mom_window, len(r))))),
                    1e-6,
                )
                mom_score = float(np.tanh(mom_hint * 0.5))
                if retr > 0.85:
                    gp_quality = -0.60 * min(1.0, (retr - 0.85) / 0.15)
                elif retr < 0.15:
                    gp_quality = 0.60 * min(1.0, (0.15 - retr) / 0.15)
                elif 0.50 <= retr <= 0.786:
                    gp_quality = 0.50 * max(-0.5, min(1.0, mom_score + 0.25))
                else:
                    gp_quality = (0.50 - retr) * 0.60
                fib_pos = 0.60 * mom_score + 0.40 * gp_quality
                if np.isfinite(fib_pos):
                    factor_vals[sym] = fib_pos
                    realized_vol[sym] = vol
        else:
            bench_col = self.benchmark_symbol if self.benchmark_symbol in ret_panel.columns else ret_panel.columns[0]
            bench_ret = ret_panel[bench_col]
            bench_var = bench_ret.rolling(self.beta_window, min_periods=24).var(ddof=1) + 1e-12
            for sym in price_panel.columns:
                r = ret_panel[sym]
                cov = r.rolling(self.beta_window, min_periods=24).cov(bench_ret)
                beta = (cov / bench_var).clip(-3.0, 3.0).shift(1).fillna(1.0)
                resid = r - beta * bench_ret
                vol = float(r.tail(self.beta_window).std(ddof=1) * np.sqrt(self.bars_per_year))
                if not np.isfinite(vol) or vol <= 1e-6:
                    continue
                rm = float(resid.tail(self.mom_window).sum()) / (
                    vol / np.sqrt(self.bars_per_year / self.mom_window) + 1e-8
                )
                if np.isfinite(rm):
                    factor_vals[sym] = rm
                    realized_vol[sym] = vol

        if len(factor_vals) < 3:
            return {sym: 0.0 for sym in ohlcv_map}

        scores = pd.Series(factor_vals).rank(pct=True) - 0.5
        if len(fundings) >= 3:
            last_fz = pd.Series(
                {s: float(v.iloc[-1]) for s, v in fundings.items() if s in scores.index and np.isfinite(v.iloc[-1])}
            )
            if len(last_fz) >= 3:
                crowd_score = -(last_fz.rank(pct=True) - 0.5)
                if len(oi_chg) >= 3:
                    last_oi = pd.Series(
                        {s: float(v.iloc[-1]) for s, v in oi_chg.items() if s in crowd_score.index and np.isfinite(v.iloc[-1])}
                    )
                    if len(last_oi) >= 3:
                        oi_boost = 1.0 + 0.25 * np.sign(last_oi.reindex(crowd_score.index).fillna(0.0))
                        crowd_score = crowd_score * oi_boost
                scores = 0.65 * scores + 0.35 * crowd_score.reindex(scores.index).fillna(0.0)
        if len(basis_map) >= 3:
            last_bz = pd.Series(
                {s: float(v.iloc[-1]) for s, v in basis_map.items() if s in scores.index and np.isfinite(v.iloc[-1])}
            )
            if len(last_bz) >= 3:
                carry_tilt = -(last_bz.rank(pct=True) - 0.5)
                scores = 0.85 * scores + 0.15 * carry_tilt.reindex(scores.index).fillna(0.0)

        q_hi = scores.quantile(1.0 - self.long_short_quantile)
        q_lo = scores.quantile(self.long_short_quantile)
        tail_damp: dict[str, float] = {}
        for sym in scores.index:
            r_s = ret_panel[sym].dropna() if sym in ret_panel.columns else pd.Series(dtype=float)
            damp = 1.0
            if len(r_s) >= 60:
                vs = float(r_s.tail(24).std(ddof=1))
                vl = float(r_s.tail(180).std(ddof=1))
                if np.isfinite(vs) and np.isfinite(vl) and vl > 1e-8 and (vs / vl) > 1.35:
                    damp *= max(0.55, 1.35 / (vs / vl))
                kurt_v = float(r_s.tail(120).kurt())
                if np.isfinite(kurt_v) and kurt_v > 6.0:
                    damp *= max(0.60, 1.0 - min(0.40, (kurt_v - 6.0) * 0.04))
            tail_damp[sym] = damp

        raw_w: dict[str, float] = {}
        for sym, sc in scores.items():
            d_scale = tail_damp.get(sym, 1.0)
            if sc >= q_hi and sc > 0:
                raw_w[sym] = d_scale / realized_vol[sym]
            elif sc <= q_lo and sc < 0:
                raw_w[sym] = -d_scale / realized_vol[sym]
            else:
                raw_w[sym] = 0.0

        w_ser = pd.Series(raw_w)
        long_sum = w_ser[w_ser > 0].sum()
        short_sum = abs(w_ser[w_ser < 0].sum())
        if long_sum > 0:
            w_ser[w_ser > 0] = 0.5 * w_ser[w_ser > 0] / long_sum
        if short_sum > 0:
            w_ser[w_ser < 0] = 0.5 * w_ser[w_ser < 0] / short_sum

        sub_ret = ret_panel[w_ser.index].tail(min(self.beta_window, len(ret_panel))).fillna(0.0)
        cov_mat = sub_ret.cov().to_numpy() * self.bars_per_year
        raw_var = float(w_ser.to_numpy() @ cov_mat @ w_ser.to_numpy())
        port_vol = float(np.sqrt(raw_var)) if (np.isfinite(raw_var) and raw_var > 1e-12) else 1e-6
        eff_target_vol = self.target_ann_vol
        ew_port_ret = ret_panel[w_ser.index].fillna(0.0).mean(axis=1)
        if len(ew_port_ret) >= 60:
            v_short = float(ew_port_ret.tail(24).std(ddof=1))
            v_long = float(ew_port_ret.tail(180).std(ddof=1))
            if np.isfinite(v_short) and np.isfinite(v_long) and v_long > 1e-8 and (v_short / v_long) > 1.25:
                eff_target_vol *= max(0.55, 1.25 / (v_short / v_long))
            tail_r = ew_port_ret.tail(180)
            lev_corr = float(tail_r.corr(tail_r.abs()))
            if np.isfinite(lev_corr) and lev_corr > 0.05:
                eff_target_vol *= max(0.75, 1.0 - min(0.25, lev_corr * 0.5))
        scale = min(1.5, eff_target_vol / port_vol) * confidence_scale
        w_final = (w_ser * scale).clip(-self.max_weight_per_asset, self.max_weight_per_asset)
        for _ in range(5):
            if abs(float(w_final.sum())) <= 1e-4 or not (w_final != 0.0).any():
                break
            nz = w_final != 0.0
            w_final[nz] = (w_final[nz] - float(w_final[nz].mean())).clip(-self.max_weight_per_asset, self.max_weight_per_asset)
        return {sym: round(_cs_safe_float(w_final.get(sym, 0.0), 0.0), 4) for sym in ohlcv_map}


class CrossSectionalStatArbRunner:
    """Periodic 72h market-neutral Fibonacci cross-sectional rebalancer on non-overlapping altcoins."""

    def __init__(
        self,
        *,
        universe: Sequence[str] = STATARB_ALT_UNIVERSE,
        excluded_symbols: Sequence[str] = (),
        rebalance_interval_sec: float = 12.0 * 3600.0,
        gross_sleeve_pct: float = 0.35,
        min_trade_notional_usdt: float = 25.0,
        state_path: str | Path | None = None,
        order_manager: Any | None = None,
        leg_stop_loss_pct: float | None = None,
        leg_take_profit_pct: float | None = None,
        max_leg_loss_usdt: float | None = None,
        min_rebalance_edge_bps: float | None = None,
        alpha_mode: str | None = None,
    ) -> None:
        self.order_manager = order_manager
        from crypto_trading.risk_manager import load_crypto_kb_runtime_rules

        _sa_kb = load_crypto_kb_runtime_rules()
        self._kb_rules = _sa_kb
        _kb_cost_floor_bps = (
            _cs_safe_float(_sa_kb.get("maker_fee_bps", 2.0), 2.0) * 2.0
            + _cs_safe_float(_sa_kb.get("default_slippage_bps", 1.5), 1.5)
        ) * _cs_safe_float(_sa_kb.get("min_edge_cost_mult", 1.5), 1.5)
        _default_edge = max(12.0, round(_kb_cost_floor_bps, 2))
        _env_edge = _cs_safe_float(os.getenv("CRYPTO_STATARB_MIN_EDGE_BPS", ""), _default_edge)
        self.min_rebalance_edge_bps = max(0.0, _cs_safe_float(min_rebalance_edge_bps, _env_edge))
        _env_sl = _cs_safe_float(os.getenv("STATARB_LEG_STOP_LOSS_PCT", ""), 0.025)
        self.leg_stop_loss_pct = max(0.015, min(0.25, _cs_safe_float(leg_stop_loss_pct, _env_sl)))
        _env_tp = _cs_safe_float(os.getenv("STATARB_LEG_TAKE_PROFIT_PCT", ""), 0.10)
        self.leg_take_profit_pct = max(0.04, min(0.50, _cs_safe_float(leg_take_profit_pct, _env_tp)))
        _env_max_loss = _cs_safe_float(os.getenv("STATARB_MAX_LEG_LOSS_USDT", ""), 12.0)
        self.max_leg_loss_usdt = max(0.0, _cs_safe_float(max_leg_loss_usdt, _env_max_loss))
        _kb_leg_cap = _cs_safe_float(_sa_kb.get("max_single_leg_notional_pct", 0.10), 0.10)
        _env_leg_cap = _cs_safe_float(os.getenv("STATARB_MAX_LEG_NOTIONAL_PCT", ""), _kb_leg_cap)
        self.max_leg_notional_pct = max(0.03, min(0.25, _env_leg_cap))
        excl = {self._norm_sym(s) for s in (excluded_symbols or ())}
        self.universe: tuple[str, ...] = tuple(
            self._norm_sym(s) for s in universe if self._norm_sym(s) not in excl
        )
        self.rebalance_interval_sec = max(60.0, float(rebalance_interval_sec))
        self.gross_sleeve_pct = max(0.05, min(0.60, float(gross_sleeve_pct)))
        self.min_trade_notional_usdt = max(10.0, float(min_trade_notional_usdt))
        state_dir = Path(os.getenv("QUANT_LOCAL_STATE_DIR", "") or "data_persistence")
        self.state_path = Path(state_path) if state_path else (state_dir / "statarb_rebalance_state.json")
        resolved_mode = str(alpha_mode or os.getenv("STATARB_ALPHA_MODE", "adaptive_ic_resid") or "adaptive_ic_resid").strip().lower()
        _sa_ic_thr = float(os.getenv("STATARB_IC_THRESHOLD", "0.04") or "0.04")
        self.engine = CrossSectionalCryptoAlpha(
            fib_window=120,
            resid_window=12,
            ic_lookback=24,
            ic_threshold=max(0.0, _sa_ic_thr),
            alpha_mode=resolved_mode,
            bars_per_year=2190.0,
            long_short_quantile=0.25,
            max_weight_per_asset=0.25,
        )

    @staticmethod
    def _norm_sym(sym: str) -> str:
        s = str(sym or "").strip().upper().replace(":USDT", "").replace(":USDC", "").replace("_", "/")
        if "/" not in s and s.endswith("USDT") and len(s) > 4:
            s = f"{s[:-4]}/USDT"
        return s

    def _is_rebalance_due(self, now_ts: float | None = None) -> bool:
        t = _cs_safe_float(now_ts, time.time())
        if not self.state_path.exists():
            return True
        try:
            import json
            raw = json.loads(self.state_path.read_text(encoding="utf-8-sig"))
            if not isinstance(raw, Mapping):
                return True
            last_ts = _cs_safe_float(raw.get("last_rebalance_ts", 0.0), 0.0)
            failed_orders = max(0, int(_cs_safe_float(raw.get("failed_orders", 0), 0.0)))
            if failed_orders > 0:
                return (t - last_ts) >= min(self.rebalance_interval_sec, 300.0)
            return (t - last_ts) >= self.rebalance_interval_sec
        except Exception:
            return True

    def _save_state(self, weights: Mapping[str, float], now_ts: float, *, failed_orders: int = 0) -> None:
        import json
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        clean_weights = {
            str(k): _cs_safe_float(v, 0.0)
            for k, v in (weights.items() if isinstance(weights, Mapping) else ())
        }
        payload = {
            "last_rebalance_ts": _cs_safe_float(now_ts, time.time()),
            "failed_orders": max(0, int(_cs_safe_float(failed_orders, 0.0))),
            "weights": clean_weights,
        }
        tmp_path = self.state_path.parent / f".{self.state_path.name}.{os.getpid()}.tmp"
        try:
            tmp_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8", newline="\n")
            os.replace(tmp_path, self.state_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError as _silent_exc:
                    _logger.debug("Suppressed %s at cross_sectional_crypto_alpha.py:389: %s", type(_silent_exc).__name__, _silent_exc)

    def maybe_rebalance(
        self,
        *,
        adapter: Any | None = None,
        recon_svc: Any | None = None,
        account_equity: float = 0.0,
        mode_str: str = "LOCAL_PAPER",
        bot_logger: logging.Logger | None = None,
        ohlcv_map: Mapping[str, pd.DataFrame] | None = None,
    ) -> dict[str, float] | None:
        if len(self.universe) < 3 or not self._is_rebalance_due():
            return None
        panel = dict(ohlcv_map or {})
        if not panel:
            from crypto_trading.data_loader import CryptoDataLoader
            from crypto_trading.derivatives_data_loader import (
                enrich_ohlcv_with_derivatives,
                fetch_funding_rate_history,
                fetch_open_interest_history,
            )

            _deriv_cache = self.state_path.parent / "deriv_cache"
            for sym in self.universe:
                try:
                    df = CryptoDataLoader(sym).fetch_ohlcv(limit=240, timeframe="4h", allow_synthetic=False, allow_cache=False)
                    if df is not None and len(df) >= 125:
                        try:
                            ex_sym = sym.replace("/", "").replace(":USDT", "")
                            f_df = fetch_funding_rate_history(ex_sym, limit=240, cache_dir=_deriv_cache)
                            oi_df = fetch_open_interest_history(ex_sym, period="4h", limit=240, cache_dir=_deriv_cache)
                            df = enrich_ohlcv_with_derivatives(df, funding_df=f_df, oi_df=oi_df)
                        except Exception as _d_exc:
                            _logger.debug("StatArb derivatives attach skipped for %s: %s", sym, _d_exc)
                        panel[sym] = df
                except Exception as _exc:
                    _logger.debug("StatArb fetch skipped for %s: %s", sym, _exc)
        if len(panel) < 3:
            return None
        weights = self.engine.compute_target_weights(panel)
        now_ts = time.time()
        gross_budget = max(0.0, float(account_equity)) * self.gross_sleeve_pct
        sum_abs = sum(abs(v) for v in weights.values())
        if gross_budget <= 0.0:
            self._save_state(weights, now_ts)
            return weights
        if sum_abs <= 1e-6 and (adapter is None or "LOCAL_PAPER" in str(mode_str).upper()):
            if bot_logger:
                bot_logger.info(f"[STATARB_FIB_PAPER] budget={gross_budget:.2f} USDT weights={weights}")
            self._save_state(weights, now_ts)
            return weights

        if adapter is None or "LOCAL_PAPER" in str(mode_str).upper():
            if bot_logger:
                bot_logger.info(f"[STATARB_FIB_PAPER] budget={gross_budget:.2f} USDT weights={weights}")
            self._save_state(weights, now_ts)
            return weights

        if recon_svc is not None and hasattr(recon_svc, "is_ready_for_trading") and not recon_svc.is_ready_for_trading():
            return None
        if getattr(adapter, "mock_mode", True) or not getattr(adapter, "is_connected", False):
            return None

        remote_pos: dict[str, float] = {}
        remote_entry: dict[str, float] = {}
        try:
            for rp in (adapter.fetch_positions() or []):
                ns = self._norm_sym(str(rp.get("symbol", "")))
                amt = abs(float(rp.get("contracts") or rp.get("amount") or 0.0))
                sd = str(rp.get("side", "LONG")).upper()
                if ns in self.universe and amt > 0.0:
                    remote_pos[ns] = amt if sd in ("LONG", "BUY") else -amt
                    remote_entry[ns] = float(rp.get("entryPrice") or rp.get("entry_price") or 0.0)
        except Exception as _pos_exc:
            if bot_logger:
                bot_logger.warning(f"[STATARB_POS_WARN] {_pos_exc}")
            return None

        try:
            from crypto_trading.instruments import get_instrument_spec
        except ImportError:
            from crypto_trading.instrument_registry import get_instrument_spec

        max_leg_usdt = (float(account_equity) * self.max_leg_notional_pct) if float(account_equity) > 0.0 else 0.0
        target_notionals: dict[str, float] = {}
        live_prices: dict[str, float] = {}
        for sym, w in weights.items():
            if sym not in panel:
                continue
            panel_px = float(pd.to_numeric(panel[sym]["Close"], errors="coerce").iloc[-1])
            px = panel_px
            if callable(getattr(adapter, "fetch_ticker", None)):
                try:
                    _tk_live = adapter.fetch_ticker(sym) or {}
                    for _pk in ("markPrice", "last", "close", "bid", "ask"):
                        _cand = float(_tk_live.get(_pk) or 0.0)
                        if _cand > 0.0 and np.isfinite(_cand):
                            px = _cand
                            break
                except Exception as _silent_exc:
                    _logger.debug("Suppressed %s at cross_sectional_crypto_alpha.py:490: %s", type(_silent_exc).__name__, _silent_exc)
            if px <= 0.0 or not np.isfinite(px):
                continue
            live_prices[sym] = px
            raw_tn = ((w / sum_abs) * gross_budget) if sum_abs > 1e-6 else 0.0
            if max_leg_usdt > 0.0:
                raw_tn = max(-max_leg_usdt, min(max_leg_usdt, raw_tn))
            target_notionals[sym] = raw_tn

        long_sum = sum(v for v in target_notionals.values() if v > 0.0)
        short_sum = sum(-v for v in target_notionals.values() if v < 0.0)
        max_net = gross_budget * 0.25
        if long_sum > 0.0 and short_sum > 0.0 and abs(long_sum - short_sum) > max_net:
            if long_sum > short_sum:
                scale = (short_sum + max_net) / long_sum
                for sym, v in list(target_notionals.items()):
                    if v > 0.0:
                        target_notionals[sym] = v * scale
            else:
                scale = (long_sum + max_net) / short_sum
                for sym, v in list(target_notionals.items()):
                    if v < 0.0:
                        target_notionals[sym] = v * scale

        executed = 0
        failed = 0
        for sym, w in weights.items():
            if sym not in live_prices:
                continue
            px = live_prices[sym]
            target_notional = target_notionals.get(sym, 0.0)
            cur_notional = remote_pos.get(sym, 0.0) * px
            delta_notional = target_notional - cur_notional
            if max_leg_usdt > 0.0:
                projected = cur_notional + delta_notional
                if abs(projected) > max_leg_usdt * 1.05 and abs(projected) > abs(cur_notional):
                    capped_proj = max(-max_leg_usdt, min(max_leg_usdt, projected))
                    delta_notional = capped_proj - cur_notional
            if abs(delta_notional) < self.min_trade_notional_usdt:
                continue
            side = "BUY" if delta_notional > 0 else "SELL"
            reduce_only = (cur_notional > 0 and delta_notional < 0 and abs(delta_notional) <= cur_notional) or (
                cur_notional < 0 and delta_notional > 0 and abs(delta_notional) <= abs(cur_notional)
            )
            if (not reduce_only) and self.min_rebalance_edge_bps > 0.0 and abs(target_notional) > 0.0:
                est_signal_edge_bps = abs(float(w)) * 1000.0
                if est_signal_edge_bps < self.min_rebalance_edge_bps:
                    continue
            if cur_notional != 0.0 and (cur_notional * target_notional) > 0.0:
                if abs(delta_notional) < (0.35 * abs(cur_notional)):
                    continue
                if self.min_rebalance_edge_bps > 0.0 and abs(float(w)) * 100.0 < (self.min_rebalance_edge_bps * 0.10):
                    if abs(delta_notional) < (0.50 * abs(cur_notional)):
                        continue
            spec = get_instrument_spec(sym)
            try:
                qty = float(spec.normalize_quantity(abs(delta_notional) / px))
            except Exception:
                step = float(spec.quantity_step) if float(spec.quantity_step) > 0 else 0.001
                qty = round(abs(delta_notional) / px / step) * step
            if qty < float(spec.min_quantity) or qty * px < self.min_trade_notional_usdt:
                continue
            try:
                _placed_maker = False
                _maker_rejected_post_only = False
                _om = getattr(self, "order_manager", None)
                if callable(getattr(adapter, "fetch_ticker", None)):
                    try:
                        _tkr = adapter.fetch_ticker(sym) or {}
                        _b = float(_tkr.get("bid") or 0.0)
                        _a = float(_tkr.get("ask") or 0.0)
                        _tk = max(float(getattr(spec, "price_tick", 0.0) or getattr(spec, "tick_size", 0.0) or 0.0), 1e-8)
                        for _gtx_try in (1, 3):
                            _step_tk = _tk * float(_gtx_try)
                            _lim_px = (min(_b, _a - _step_tk) if _b > 0 and _a > 0 else (px - _step_tk)) if side == "BUY" else (max(_a, _b + _step_tk) if _b > 0 and _a > 0 else (px + _step_tk))
                            if hasattr(spec, "normalize_price") and _lim_px > 0.0:
                                _lim_px = float(spec.normalize_price(_lim_px))
                            if _lim_px <= 0.0:
                                break
                            if _om is not None and hasattr(_om, "execute_with_idempotency"):
                                _m_res = _om.execute_with_idempotency(
                                    client=adapter, symbol=sym, side=side, order_type="limit", amount=qty,
                                    price=_lim_px, reduce_only=reduce_only, post_only=True, time_in_force="GTX",
                                    client_tag=f"sa_gtx_{_gtx_try}_{int(now_ts // 60)}_{sym}",
                                )
                            else:
                                _m_res = adapter.place_order(symbol=sym, side=side, order_type="limit", amount=qty, price=_lim_px, reduce_only=reduce_only, post_only=True, time_in_force="GTX")
                            if isinstance(_m_res, dict) and _m_res.get("success") is not False:
                                ord_res = _m_res
                                _placed_maker = True
                                break
                            _m_err = str((_m_res or {}).get("error") or (_m_res or {}).get("message") or "").lower() if isinstance(_m_res, dict) else ""
                            if "-5022" in _m_err or "post only" in _m_err:
                                _maker_rejected_post_only = True
                                continue
                            ord_res = _m_res if isinstance(_m_res, dict) else {"success": False, "error": "maker_failed"}
                            _placed_maker = True
                            break
                    except Exception:
                        _placed_maker = False
                if not _placed_maker and _maker_rejected_post_only:
                    if bot_logger:
                        bot_logger.info(f"[STATARB_MAKER_SKIP] {sym} {side} skipped market fallback after GTX post-only reject to protect fees")
                    continue
                if (not _placed_maker) and (not reduce_only) and callable(getattr(adapter, "fetch_ticker", None)):
                    if bot_logger:
                        bot_logger.info(f"[STATARB_MAKER_ONLY] {sym} {side} skipped taker market fallback on non-reduce-only open to protect fees")
                    continue
                if not _placed_maker:
                    if _om is not None and hasattr(_om, "execute_with_idempotency"):
                        ord_res = _om.execute_with_idempotency(
                            client=adapter, symbol=sym, side=side, order_type="market", amount=qty,
                            price=px, reduce_only=reduce_only, post_only=False, time_in_force="IOC",
                            client_tag=f"sa_mkt_{int(now_ts // 60)}_{sym}",
                        )
                    else:
                        ord_res = adapter.place_order(symbol=sym, side=side, order_type="market", amount=qty, reduce_only=reduce_only)
                if isinstance(ord_res, dict) and ord_res.get("success") is False:
                    failed += 1
                    if bot_logger:
                        bot_logger.warning(
                            f"[STATARB_ORDER_WARN] {sym} {side} qty={qty}: {ord_res.get('message') or ord_res.get('error') or ord_res}"
                        )
                else:
                    executed += 1
                    _raw_nested = ord_res.get("raw") if (isinstance(ord_res, dict) and isinstance(ord_res.get("raw"), Mapping)) else {}
                    _nested_ord = (
                        ord_res.get("order")
                        if (isinstance(ord_res, dict) and isinstance(ord_res.get("order"), Mapping))
                        else (_raw_nested.get("order") if isinstance(_raw_nested.get("order"), Mapping) else {})
                    )
                    _ord_state = str(ord_res.get("state") or "").strip().lower() if isinstance(ord_res, dict) else ""
                    _ord_status = (
                        str(ord_res.get("status") or _nested_ord.get("status") or _ord_state or "").strip().lower()
                        if isinstance(ord_res, dict)
                        else ""
                    )
                    try:
                        _ord_filled = float(
                            (ord_res.get("filled") if isinstance(ord_res, dict) else None)
                            or _nested_ord.get("executedQty")
                            or _nested_ord.get("filled")
                            or 0.0
                        )
                    except (TypeError, ValueError):
                        _ord_filled = 0.0
                    if _placed_maker and (_ord_state == "acknowledged" or _ord_status in {"open", "new", "accepted", "pending", "acknowledged"}) and _ord_filled <= 0.0:
                        if bot_logger:
                            bot_logger.info(f"[STATARB_MAKER_OPEN] {sym} {side} qty={qty} status={_ord_status}; awaiting fill")
                    else:
                        self._record_statarb_fill(
                            sym=sym,
                            side=side,
                            qty=float(qty),
                            ref_px=float(px),
                            cur_qty=float(remote_pos.get(sym, 0.0)),
                            entry_px=float(remote_entry.get(sym, 0.0)),
                            ord_res=ord_res if isinstance(ord_res, dict) else {},
                            is_maker=bool(_placed_maker),
                            reason="statarb_rebalance",
                        )
            except Exception as _ord_exc:
                failed += 1
                if bot_logger:
                    bot_logger.warning(f"[STATARB_ORDER_WARN] {sym} {side} qty={qty}: {_ord_exc}")

        if bot_logger:
            bot_logger.info(f"[STATARB_FIB_REBALANCE] mode={mode_str} orders={executed} failed={failed} weights={weights}")
        self._save_state(weights, now_ts, failed_orders=failed)
        return weights
    @staticmethod
    def _record_statarb_fill(
        *,
        sym: str,
        side: str,
        qty: float,
        ref_px: float,
        cur_qty: float,
        entry_px: float,
        ord_res: Mapping[str, Any],
        is_maker: bool,
        reason: str = "statarb_rebalance",
    ) -> dict[str, Any]:
        """P270: Record StatArb order (with fee) and closing trade_log (net PnL) into SQLite."""
        raw_wrap = ord_res.get("raw") if isinstance(ord_res.get("raw"), Mapping) else {}
        nested_ord = (
            ord_res.get("order")
            if isinstance(ord_res.get("order"), Mapping)
            else (raw_wrap.get("order") if isinstance(raw_wrap.get("order"), Mapping) else {})
        )
        raw_fill_px = (
            nested_ord.get("avgPrice")
            or nested_ord.get("average")
            or ord_res.get("average")
            or ord_res.get("fill_price")
            or ord_res.get("price")
            or nested_ord.get("price")
            or ref_px
        )
        try:
            _px_cand = float(raw_fill_px)
            fill_px = _px_cand if (np.isfinite(_px_cand) and _px_cand > 0.0) else float(ref_px)
        except (TypeError, ValueError):
            fill_px = float(ref_px)
        if not np.isfinite(fill_px) or fill_px <= 0.0:
            return {"order_recorded": False, "close_recorded": False, "fee_usdt": 0.0, "net_pnl_usdt": 0.0}
        notional = abs(float(qty) * fill_px)
        fee_obj = ord_res.get("fee") or nested_ord.get("fee")
        fee_usdt = 0.0
        if isinstance(fee_obj, Mapping) and fee_obj.get("cost") is not None:
            try:
                _fc = abs(float(fee_obj.get("cost") or 0.0))
                fee_usdt = _fc if np.isfinite(_fc) else 0.0
            except (TypeError, ValueError):
                fee_usdt = 0.0
        elif ord_res.get("fee_usdt") is not None or nested_ord.get("fee_paid") is not None:
            try:
                _fc = abs(float(ord_res.get("fee_usdt") if ord_res.get("fee_usdt") is not None else nested_ord.get("fee_paid") or 0.0))
                fee_usdt = _fc if np.isfinite(_fc) else 0.0
            except (TypeError, ValueError):
                fee_usdt = 0.0
        if fee_usdt <= 0.0 and notional > 0.0:
            fee_rate = 0.0002 if is_maker else 0.0005
            fee_usdt = notional * fee_rate
        exch_oid = str(
            ord_res.get("exchange_order_id")
            or raw_wrap.get("exchange_order_id")
            or nested_ord.get("orderId")
            or nested_ord.get("id")
            or ord_res.get("order_id")
            or ord_res.get("id")
            or ""
        ).strip()
        order_type = "limit" if is_maker else "market"

        persisted = {"order_recorded": False, "close_recorded": False, "fee_usdt": round(fee_usdt, 6), "net_pnl_usdt": 0.0}
        try:
            from data_persistence.gdrive_sync import LocalPersistenceService
            svc = LocalPersistenceService()
            svc.record_order(
                symbol=sym,
                side=side,
                order_type=order_type,
                price=round(fill_px, 6),
                amount=round(float(qty), 6),
                status="FILLED",
                exchange_order_id=exch_oid or None,
                cost=round(notional, 4),
                fee=round(fee_usdt, 6),
                reason=reason,
            )
            persisted["order_recorded"] = True
            is_closing = (cur_qty > 0.0 and side == "SELL") or (cur_qty < 0.0 and side == "BUY")
            if is_closing:
                closed_qty = min(abs(cur_qty), float(qty))
                if closed_qty > 0.0 and entry_px > 0.0:
                    direction = 1.0 if cur_qty > 0.0 else -1.0
                    gross_pnl = closed_qty * (fill_px - entry_px) * direction
                    close_fee = fee_usdt * (closed_qty / max(float(qty), 1e-12))
                    net_pnl = gross_pnl - close_fee
                    pnl_pct = ((fill_px - entry_px) / entry_px) * 100.0 * direction
                    action_lbl = "CLOSE_LONG" if cur_qty > 0.0 else "CLOSE_SHORT"
                    try:
                        svc.record_trade_log(
                            symbol=sym,
                            action=action_lbl,
                            side=side,
                            price=round(fill_px, 6),
                            amount=round(closed_qty, 6),
                            pnl=round(net_pnl, 4),
                            pnl_pct=round(pnl_pct, 4),
                            reason=reason,
                            exchange_order_id=exch_oid or None,
                        )
                    except TypeError:
                        svc.record_trade_log(
                            symbol=sym,
                            action=action_lbl,
                            side=side,
                            price=round(fill_px, 6),
                            amount=round(closed_qty, 6),
                            pnl=round(net_pnl, 4),
                            pnl_pct=round(pnl_pct, 4),
                            reason=reason,
                        )
                    persisted["close_recorded"] = True
                    persisted["net_pnl_usdt"] = round(net_pnl, 4)
        except Exception as _rec_exc:
            _logger.debug("StatArb SQLite fill record skipped for %s: %s", sym, _rec_exc)
        return persisted

    def check_and_cut_losers(
        self,
        *,
        adapter: Any | None = None,
        recon_svc: Any | None = None,
        account_equity: float = 0.0,
        mode_str: str = "LOCAL_PAPER",
        bot_logger: logging.Logger | None = None,
    ) -> list[dict[str, Any]]:
        """P270: Per-cycle hard stop-loss guard for open StatArb legs so single losers cannot bleed for 72h."""
        if adapter is None or "LOCAL_PAPER" in str(mode_str).upper():
            return []
        if recon_svc is not None and hasattr(recon_svc, "is_ready_for_trading") and not recon_svc.is_ready_for_trading():
            return []
        if getattr(adapter, "mock_mode", True) or not getattr(adapter, "is_connected", False):
            return []
        cuts: list[dict[str, Any]] = []
        try:
            positions = adapter.fetch_positions() or []
        except Exception as _exc:
            _logger.debug("StatArb leg SL fetch_positions skipped: %s", _exc)
            return []
        for rp in positions:
            if not isinstance(rp, Mapping):
                continue
            ns = self._norm_sym(str(rp.get("symbol", "")))
            if ns not in self.universe:
                continue
            try:
                raw_amt = rp.get("contracts")
                if raw_amt is None:
                    raw_amt = rp.get("amount")
                if raw_amt is None:
                    raw_amt = rp.get("positionAmt")
                if raw_amt is None:
                    raw_amt = rp.get("position_amt")
                amt_signed = float(raw_amt or 0.0)
                qty = abs(amt_signed)
                entry_px = float(rp.get("entryPrice") or rp.get("entry_price") or 0.0)
                raw_mark = rp.get("markPrice") if rp.get("markPrice") is not None else rp.get("mark_price")
                mark_px = float(raw_mark) if raw_mark is not None else 0.0
            except (TypeError, ValueError):
                continue
            if not (np.isfinite(qty) and np.isfinite(entry_px) and np.isfinite(mark_px)):
                continue
            if qty <= 0.0 or entry_px <= 0.0:
                continue
            raw_sd = str(rp.get("side") or "").strip().upper()
            if raw_sd in ("LONG", "BUY"):
                is_long = True
                sd = "LONG"
            elif raw_sd in ("SHORT", "SELL"):
                is_long = False
                sd = "SHORT"
            else:
                is_long = amt_signed >= 0.0
                sd = "LONG" if is_long else "SHORT"
            if mark_px <= 0.0:
                raw_upnl = rp.get("unrealized_pnl")
                if raw_upnl is None:
                    raw_upnl = rp.get("unrealizedPnl")
                if raw_upnl is None:
                    raw_upnl = rp.get("unRealizedProfit")
                if raw_upnl is not None:
                    try:
                        upnl_val = float(raw_upnl)
                        if np.isfinite(upnl_val):
                            derived_px = entry_px + (upnl_val / qty) * (1.0 if is_long else -1.0)
                            if np.isfinite(derived_px) and derived_px > 0.0:
                                mark_px = derived_px
                    except (TypeError, ValueError) as _silent_exc:
                        _logger.debug("Suppressed %s at cross_sectional_crypto_alpha.py:852: %s", type(_silent_exc).__name__, _silent_exc)
            if mark_px <= 0.0 and hasattr(adapter, "fetch_ticker"):
                try:
                    tk = adapter.fetch_ticker(ns) or {}
                    tk_px = float(tk.get("markPrice") or tk.get("last") or tk.get("close") or 0.0)
                    if np.isfinite(tk_px) and tk_px > 0.0:
                        mark_px = tk_px
                except Exception as _silent_exc:
                    _logger.debug("Suppressed %s at cross_sectional_crypto_alpha.py:860: %s", type(_silent_exc).__name__, _silent_exc)
            if not np.isfinite(mark_px) or mark_px <= 0.0:
                continue
            ret = ((mark_px - entry_px) / entry_px) if is_long else ((entry_px - mark_px) / entry_px)
            leg_pnl_usdt = qty * (mark_px - entry_px) * (1.0 if is_long else -1.0)
            if not (np.isfinite(ret) and np.isfinite(leg_pnl_usdt)):
                continue
            _hit_pct_sl = ret <= -float(self.leg_stop_loss_pct)
            _hit_usdt_sl = (self.max_leg_loss_usdt > 0.0) and (leg_pnl_usdt <= -float(self.max_leg_loss_usdt))
            _leg_notional = qty * mark_px
            _max_leg_usdt = (float(account_equity) * float(self.max_leg_notional_pct)) if float(account_equity) > 0.0 else 0.0
            _is_oversized = _max_leg_usdt > 0.0 and _leg_notional > (_max_leg_usdt * 1.25)
            if _hit_pct_sl or _hit_usdt_sl:
                trigger = "stop_loss"
                close_reason = "statarb_leg_stop_loss" if _hit_pct_sl else "statarb_leg_usdt_stop_loss"
                tag_prefix = "sa_sl"
            elif ret >= float(self.leg_take_profit_pct):
                trigger = "take_profit"
                close_reason = "statarb_leg_take_profit"
                tag_prefix = "sa_tp"
            elif _is_oversized:
                _excess_usdt = _leg_notional - _max_leg_usdt
                _trim_qty = _excess_usdt / mark_px
                try:
                    try:
                        from crypto_trading.instruments import get_instrument_spec
                    except ImportError:
                        from crypto_trading.instrument_registry import get_instrument_spec
                    _tspec = get_instrument_spec(ns)
                    _trim_qty = float(_tspec.normalize_quantity(_trim_qty))
                except Exception:
                    _trim_qty = round(_trim_qty, 4)
                if _trim_qty <= 0.0 or (_trim_qty * mark_px) < self.min_trade_notional_usdt:
                    continue
                qty = min(qty, _trim_qty)
                trigger = "oversized_trim"
                close_reason = "statarb_leg_notional_cap_trim"
                tag_prefix = "sa_trim"
            elif 0.0 < _leg_notional < max(5.0, float(os.getenv("STATARB_DUST_CLEANUP_USDT", str(self.min_trade_notional_usdt)) or self.min_trade_notional_usdt)):
                _P416_STATARB_DUST_CLEANUP = True
                trigger = "dust_cleanup"
                close_reason = "statarb_dust_cleanup"
                tag_prefix = "sa_dust"
            else:
                continue
            close_side = "SELL" if is_long else "BUY"
            try:
                _om = getattr(self, "order_manager", None)
                if _om is not None and hasattr(_om, "execute_with_idempotency"):
                    ord_res = _om.execute_with_idempotency(
                        client=adapter,
                        symbol=ns,
                        side=close_side,
                        order_type="market",
                        amount=qty,
                        price=mark_px,
                        reduce_only=True,
                        post_only=False,
                        time_in_force="IOC",
                        client_tag=f"{tag_prefix}_{int(time.time() // 60)}_{ns}",
                    )
                else:
                    ord_res = adapter.place_order(
                        symbol=ns,
                        side=close_side,
                        order_type="market",
                        amount=qty,
                        reduce_only=True,
                    )
                if isinstance(ord_res, dict) and ord_res.get("success") is False:
                    if bot_logger:
                        bot_logger.warning(f"[STATARB_LEG_{trigger.upper()}_FAIL] {ns} {close_side} qty={qty}: {ord_res}")
                    continue
                rec = self._record_statarb_fill(
                    sym=ns,
                    side=close_side,
                    qty=qty,
                    ref_px=mark_px,
                    cur_qty=(qty if is_long else -qty),
                    entry_px=entry_px,
                    ord_res=ord_res if isinstance(ord_res, dict) else {},
                    is_maker=False,
                    reason=close_reason,
                )
                cuts.append({"symbol": ns, "side": close_side, "qty": qty, "trigger": trigger, "ret_pct": round(ret * 100.0, 2), **rec})
                if bot_logger:
                    bot_logger.warning(
                        f"[STATARB_LEG_{trigger.upper()}] {ns} {sd} ret={ret*100.0:+.2f}% -> closed qty={qty} net_pnl={rec.get('net_pnl_usdt')}"
                    )
            except Exception as _sl_exc:
                if bot_logger:
                    bot_logger.warning(f"[STATARB_LEG_SL_ERR] {ns}: {_sl_exc}")
        return cuts
