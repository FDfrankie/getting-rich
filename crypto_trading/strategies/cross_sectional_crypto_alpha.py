"""Cross-Sectional Crypto Alpha: 20d Fibonacci Band Trend Rotation + Residual Momentum + Funding/OI Crowding + InvVol Sizing."""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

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
        alpha_mode: str = "fib_trend_invvol",
        funding_z_window: int = 168,
        target_ann_vol: float = 0.35,
        bars_per_year: float = 2190.0,
        max_weight_per_asset: float = 0.25,
        long_short_quantile: float = 0.25,
    ) -> None:
        self.benchmark_symbol = benchmark_symbol
        self.beta_window = int(beta_window)
        self.mom_window = int(mom_window)
        self.fib_window = max(20, int(fib_window))
        self.alpha_mode = str(alpha_mode or "fib_trend_invvol").strip().lower()
        self.funding_z_window = int(funding_z_window)
        self.target_ann_vol = float(target_ann_vol)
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
        oi_chg: dict[str, pd.Series] = {}
        min_bars = (
            max(self.fib_window, 60) + 5
            if self.alpha_mode == "fib_trend_invvol"
            else max(self.beta_window, self.mom_window) + 5
        )

        for sym, raw_df in ohlcv_map.items():
            if raw_df is None or len(raw_df) < min_bars:
                continue
            df = normalize_derivative_columns(raw_df)
            c = pd.to_numeric(df["Close"], errors="coerce")
            if c.isna().tail(10).any():
                continue
            closes[sym] = c
            highs[sym] = pd.to_numeric(df["High"], errors="coerce").fillna(c) if "High" in df.columns else c
            lows[sym] = pd.to_numeric(df["Low"], errors="coerce").fillna(c) if "Low" in df.columns else c
            if "funding_rate" in df.columns:
                fr_raw = pd.to_numeric(df["funding_rate"], errors="coerce")
                # Crypto KB funding_basis_and_carry: suppress <=0.05% Binance funding clamp deadband jitter
                fr = fr_raw.where(fr_raw.abs() > 0.0005, 0.0)
                fr_z = (fr - fr.rolling(self.funding_z_window, min_periods=24).mean()) / (
                    fr.rolling(self.funding_z_window, min_periods=24).std(ddof=1) + 1e-8
                )
                fundings[sym] = fr_z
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

        if self.alpha_mode == "fib_trend_invvol":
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
                # Presto Fib-band scoring: overweight Golden Pocket (0.618-0.786) dip longs and stretched 0.236 resistance shorts
                fib_dist = (retr - 0.50) * 2.0 + 0.35 * (retr - 0.618)
                mom_hint = float(r.tail(min(self.mom_window, len(r))).sum()) / max(vol / np.sqrt(self.bars_per_year), 1e-6)
                fib_pos = 0.70 * fib_dist + 0.30 * float(np.tanh(mom_hint))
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

        q_hi = scores.quantile(1.0 - self.long_short_quantile)
        q_lo = scores.quantile(self.long_short_quantile)
        raw_w: dict[str, float] = {}
        for sym, sc in scores.items():
            if sc >= q_hi and sc > 0:
                raw_w[sym] = 1.0 / realized_vol[sym]
            elif sc <= q_lo and sc < 0:
                raw_w[sym] = -1.0 / realized_vol[sym]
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
        scale = min(1.5, self.target_ann_vol / port_vol)
        w_final = (w_ser * scale).clip(-self.max_weight_per_asset, self.max_weight_per_asset)
        # P151 / P229: Preserve dollar-neutrality after weight clipping (2-pass residual recenter)
        for _ in range(2):
            if abs(float(w_final.sum())) <= 1e-4 or not (w_final != 0.0).any():
                break
            nz = w_final != 0.0
            w_final[nz] = (w_final[nz] - float(w_final[nz].mean())).clip(-self.max_weight_per_asset, self.max_weight_per_asset)
        return {sym: round(float(w_final.get(sym, 0.0)), 4) for sym in ohlcv_map}


class CrossSectionalStatArbRunner:
    """Periodic 72h market-neutral Fibonacci cross-sectional rebalancer on non-overlapping altcoins."""

    def __init__(
        self,
        *,
        universe: Sequence[str] = STATARB_ALT_UNIVERSE,
        excluded_symbols: Sequence[str] = (),
        rebalance_interval_sec: float = 72.0 * 3600.0,
        gross_sleeve_pct: float = 0.25,
        min_trade_notional_usdt: float = 25.0,
        state_path: str | Path | None = None,
        order_manager: Any | None = None,
    ) -> None:
        self.order_manager = order_manager
        excl = {self._norm_sym(s) for s in (excluded_symbols or ())}
        self.universe: tuple[str, ...] = tuple(
            self._norm_sym(s) for s in universe if self._norm_sym(s) not in excl
        )
        self.rebalance_interval_sec = max(60.0, float(rebalance_interval_sec))
        self.gross_sleeve_pct = max(0.05, min(0.60, float(gross_sleeve_pct)))
        self.min_trade_notional_usdt = max(10.0, float(min_trade_notional_usdt))
        state_dir = Path(os.getenv("QUANT_LOCAL_STATE_DIR", "") or "data_persistence")
        self.state_path = Path(state_path) if state_path else (state_dir / "statarb_rebalance_state.json")
        self.engine = CrossSectionalCryptoAlpha(
            fib_window=120,
            alpha_mode="fib_trend_invvol",
            bars_per_year=2190.0,
            long_short_quantile=0.30,
            max_weight_per_asset=0.25,
        )

    @staticmethod
    def _norm_sym(sym: str) -> str:
        s = str(sym or "").strip().upper().replace(":USDT", "").replace(":USDC", "").replace("_", "/")
        if "/" not in s and s.endswith("USDT") and len(s) > 4:
            s = f"{s[:-4]}/USDT"
        return s

    def _is_rebalance_due(self, now_ts: float | None = None) -> bool:
        t = float(now_ts if now_ts is not None else time.time())
        if not self.state_path.exists():
            return True
        try:
            import json
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            last_ts = float(raw.get("last_rebalance_ts", 0.0) or 0.0)
            failed_orders = int(raw.get("failed_orders", 0) or 0)
            if failed_orders > 0:
                return (t - last_ts) >= min(self.rebalance_interval_sec, 300.0)
            return (t - last_ts) >= self.rebalance_interval_sec
        except Exception:
            return True

    def _save_state(self, weights: Mapping[str, float], now_ts: float, *, failed_orders: int = 0) -> None:
        import json
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "last_rebalance_ts": float(now_ts),
            "failed_orders": int(failed_orders),
            "weights": dict(weights),
        }
        tmp_path = self.state_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8", newline="\n")
        os.replace(tmp_path, self.state_path)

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
            for sym in self.universe:
                try:
                    df = CryptoDataLoader(sym).fetch_ohlcv(limit=240, timeframe="4h", allow_synthetic=False, allow_cache=False)
                    if df is not None and len(df) >= 125:
                        panel[sym] = df
                except Exception as _exc:
                    _logger.debug("StatArb fetch skipped for %s: %s", sym, _exc)
        if len(panel) < 3:
            return None
        weights = self.engine.compute_target_weights(panel)
        now_ts = time.time()
        gross_budget = max(0.0, float(account_equity)) * self.gross_sleeve_pct
        sum_abs = sum(abs(v) for v in weights.values())
        if sum_abs <= 1e-6 or gross_budget <= 0.0:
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
        try:
            for rp in (adapter.fetch_positions() or []):
                ns = self._norm_sym(str(rp.get("symbol", "")))
                amt = abs(float(rp.get("contracts") or rp.get("amount") or 0.0))
                sd = str(rp.get("side", "LONG")).upper()
                if ns in self.universe and amt > 0.0:
                    remote_pos[ns] = amt if sd in ("LONG", "BUY") else -amt
        except Exception as _pos_exc:
            if bot_logger:
                bot_logger.warning(f"[STATARB_POS_WARN] {_pos_exc}")
            return None

        try:
            from crypto_trading.instruments import get_instrument_spec
        except ImportError:
            from crypto_trading.instrument_registry import get_instrument_spec

        executed = 0
        failed = 0
        for sym, w in weights.items():
            if sym not in panel:
                continue
            px = float(pd.to_numeric(panel[sym]["Close"], errors="coerce").iloc[-1])
            if px <= 0.0 or not np.isfinite(px):
                continue
            target_notional = (w / sum_abs) * gross_budget
            cur_notional = remote_pos.get(sym, 0.0) * px
            delta_notional = target_notional - cur_notional
            if abs(delta_notional) < self.min_trade_notional_usdt:
                continue
            # P170_STATARB_DEADBAND_15PCT: Skip minor same-sign weight drifts (<15%) to slash fee churn
            if cur_notional != 0.0 and (cur_notional * target_notional) > 0.0:
                if abs(delta_notional) < (0.15 * abs(cur_notional)):
                    continue
            spec = get_instrument_spec(sym)
            try:
                qty = float(spec.normalize_quantity(abs(delta_notional) / px))
            except Exception:
                step = float(spec.quantity_step) if float(spec.quantity_step) > 0 else 0.001
                qty = round(abs(delta_notional) / px / step) * step
            if qty < float(spec.min_quantity) or qty * px < self.min_trade_notional_usdt:
                continue
            side = "BUY" if delta_notional > 0 else "SELL"
            reduce_only = (cur_notional > 0 and delta_notional < 0 and abs(delta_notional) <= cur_notional) or (
                cur_notional < 0 and delta_notional > 0 and abs(delta_notional) <= abs(cur_notional)
            )
            try:
                _placed_maker = False
                _om = getattr(self, "order_manager", None)
                if callable(getattr(adapter, "fetch_ticker", None)):
                    try:
                        _tkr = adapter.fetch_ticker(sym) or {}
                        _b = float(_tkr.get("bid") or 0.0)
                        _a = float(_tkr.get("ask") or 0.0)
                        _tk = max(float(getattr(spec, "price_tick", 0.0) or getattr(spec, "tick_size", 0.0) or 0.0), 1e-8)
                        _lim_px = (min(_b, _a - _tk) if _b > 0 and _a > 0 else (px - _tk)) if side == "BUY" else (max(_a, _b + _tk) if _b > 0 and _a > 0 else (px + _tk))
                        if hasattr(spec, "normalize_price") and _lim_px > 0.0:
                            _lim_px = float(spec.normalize_price(_lim_px))
                        if _lim_px > 0.0:
                            if _om is not None and hasattr(_om, "execute_with_idempotency"):
                                _m_res = _om.execute_with_idempotency(
                                    client=adapter, symbol=sym, side=side, order_type="limit", amount=qty,
                                    price=_lim_px, reduce_only=reduce_only, post_only=True, time_in_force="GTX",
                                    client_tag=f"sa_gtx_{int(now_ts // 60)}_{sym}",
                                )
                            else:
                                _m_res = adapter.place_order(symbol=sym, side=side, order_type="limit", amount=qty, price=_lim_px, reduce_only=reduce_only, post_only=True, time_in_force="GTX")
                            if isinstance(_m_res, dict) and _m_res.get("success") is not False:
                                ord_res = _m_res
                                _placed_maker = True
                    except Exception:
                        _placed_maker = False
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
            except Exception as _ord_exc:
                failed += 1
                if bot_logger:
                    bot_logger.warning(f"[STATARB_ORDER_WARN] {sym} {side} qty={qty}: {_ord_exc}")

        if bot_logger:
            bot_logger.info(f"[STATARB_FIB_REBALANCE] mode={mode_str} orders={executed} failed={failed} weights={weights}")
        self._save_state(weights, now_ts, failed_orders=failed)
        return weights
